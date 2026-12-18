//! NemoChonk's STQ routed experts (a `bento pack --experts-mode stq` pack): two trellis banks a block, the source `w1`
//! as `gate_proj` `[latent -> hidden]` and `w2` as `down_proj` `[hidden -> latent]`, no up projection. Each (token,
//! expert) pair runs the indexed STQ chain the shared kernels serve: `prepareIndexed` (input sign/scale and rotation),
//! the cooperative indexed gemv on its expert's tiles, `finishIndexedAs` (inverse rotation and output scale). The
//! gate's product is rounded to BF16, takes the f32 clamped ReLU^2 with one BF16 rounding, and the down product is
//! rounded to BF16 again, as `nemochonk_moe.expertsNative` rounds its MXFP4 products; the picks' products are summed
//! in f32 with their weights. The loader has put the pair-major tiles in the pack order these kernels read
//! (`nemochonk_load.packOrderTrellis`).
const std = @import("std");
const api = @import("../tensor/api.zig");
const Ops = @import("../mlx_ops.zig").Ops;
const exl3 = @import("sushi_exl3");
const model_weights = @import("../model_weights.zig");
const moe = @import("nemochonk_moe.zig");
const Arr = api.Arr;
const kernels = exl3.kernels;

/// A block's routed experts: `gate` (`w1`) and `down` (`w2`) banks, trellis U16 `[E, in/16, out/16, n]`, `suh` F16
/// `[E, in]`, `svh` F16 `[E, out]`.
pub const Bank = struct { gate: exl3.Proj, down: exl3.Proj, dec: exl3.format.Decode };

/// The STQ banks under `pre` (`model.layers.<b>.`) when the pack's experts are STQ (`dec`), else null. One rate group
/// (`g0`) a bank: a rate-grouped layer is refused by name.
pub fn bankOf(w: *const model_weights.Weights, comptime pre_fmt: []const u8, pre_args: anytype, dec: ?exl3.format.Decode) !?Bank {
    const d = dec orelse return null;
    const log = @import("../log.zig");
    var pbuf: [96]u8 = undefined;
    const pre = try std.fmt.bufPrint(&pbuf, pre_fmt, pre_args);
    var projs: [2]exl3.Proj = undefined;
    for ([_][]const u8{ "gate_proj", "down_proj" }, &projs) |proj, *p| {
        var parts: [3]Arr = undefined;
        for ([_][]const u8{ "trellis", "suh", "svh" }, &parts) |leaf, *a| {
            var buf: [160]u8 = undefined;
            const name = try std.fmt.bufPrint(&buf, "{s}mlp.switch_mlp.{s}.g0.{s}", .{ pre, proj, leaf });
            a.* = w.get(name) orelse {
                log.err("nemochonk: the STQ pack lacks {s}\n", .{name});
                return error.NemochonkTensorMissing;
            };
        }
        var gbuf: [160]u8 = undefined;
        if (w.get(try std.fmt.bufPrint(&gbuf, "{s}mlp.switch_mlp.{s}.g1.suh", .{ pre, proj })) != null) {
            log.err("nemochonk: {s}mlp.switch_mlp.{s} is written in rate groups, which the STQ experts do not read\n", .{ pre, proj });
            return error.NemochonkExpertGroups;
        }
        p.* = .{ .trellis = parts[0], .suh = parts[1], .svh = parts[2] };
    }
    return .{ .gate = projs[0], .down = projs[1], .dec = d };
}

/// One projection of the `slots` experts over `x [N, in]`: `[N, out]` in `out_dt`.
fn project(o: *Ops, x: Arr, p: exl3.Proj, slots: Arr, out_dt: api.Dtype) !Arr {
    const prepared = try o.own(try kernels.prepareIndexed(o.s, x, p.suh, slots));
    const inner = try o.own(try kernels.indexedGemvCoopF16(o.s, prepared, p.trellis, slots));
    return o.own(try kernels.finishIndexedAs(o.s, inner, p.svh, slots, out_dt));
}

/// `expertsNative`'s contract over STQ banks: `latent [T, L]` BF16 with picks/weights `[T, k]` -> f32 sum `[T, L]`.
pub fn experts(o: *Ops, g: moe.Geometry, b: Bank, latent: Arr, picks: Arr, weights: Arr) !Arr {
    kernels.setDecodeParams(b.dec);
    const t = api.getShape(latent)[0];
    const l = api.getShape(latent)[1];
    const k: c_int = @intCast(g.top_k);
    const rows = try o.own(try api.arange(0, @floatFromInt(t), 1, .uint32));
    const rep = try o.reshape(try o.broadcast(try o.reshape(rows, &.{ t, 1 }), &.{ t, k }), &.{t * k});
    const x = try o.contiguous(try o.take(latent, rep, 0));
    const slots = try o.contiguous(try o.cast(try o.reshape(try o.contiguous(picks), &.{t * k}), .uint32));
    const h = try project(o, x, b.gate, slots, .bfloat16);
    const a = try moe.relu2(o, h, g.clamp);
    const y = try project(o, a, b.down, slots, .bfloat16);
    const yk = try o.cast(try o.reshape(y, &.{ t, k, l }), .float32);
    const wk = try o.reshape(weights, &.{ t, k, 1 });
    return o.reduce(try o.binary(.mul, yk, wk), 1, false, false);
}

const testing = std.testing;
const format = exl3.format;

fn bf16Round(v: f32) f32 {
    const b: u32 = @bitCast(v);
    return @bitCast((b +% 0x7fff +% ((b >> 16) & 1)) & 0xffff0000);
}

fn relu2Host(x: f32, s: f32) f32 {
    const c = s * std.math.tanh(x / s);
    const r = @max(c, 0);
    return r * r;
}

const HostBank = struct { trellis: []u16, suh: []u16, svh: []u16, public: []f32 };

/// `experts` random banks of `[in -> out]` at `rate`, and each expert's public `[in, out]` weights decoded on the host.
fn hostBank(a: std.mem.Allocator, rnd: std.Random, experts_n: usize, in: usize, out: usize, rate: format.Rate, dec: format.Decode) !HostBank {
    const tiles = (in / 16) * (out / 16) * rate.n;
    const b: HostBank = .{
        .trellis = try a.alloc(u16, experts_n * tiles),
        .suh = try a.alloc(u16, experts_n * in),
        .svh = try a.alloc(u16, experts_n * out),
        .public = try a.alloc(f32, experts_n * in * out),
    };
    exl3.synth.randomWords(rnd, b.trellis);
    for (b.suh) |*v| v.* = format.f32ToF16Bits((if (rnd.boolean()) @as(f32, 1) else -1) * (0.5 + rnd.float(f32)) * 0.05);
    for (b.svh) |*v| v.* = format.f32ToF16Bits((if (rnd.boolean()) @as(f32, 1) else -1) * (0.5 + rnd.float(f32)));
    const bits = try a.alloc(u16, in * out);
    defer a.free(bits);
    for (0..experts_n) |e| {
        try format.reconstructPublic(a, b.trellis[e * tiles ..][0..tiles], b.suh[e * in ..][0..in], b.svh[e * out ..][0..out], in, out, rate, dec, bits);
        for (bits, b.public[e * in * out ..][0 .. in * out]) |x, *p| p.* = format.f16BitsToF32(x);
    }
    return b;
}

fn freeHostBank(a: std.mem.Allocator, b: HostBank) void {
    a.free(b.trellis);
    a.free(b.suh);
    a.free(b.svh);
    a.free(b.public);
}

fn deviceProj(b: HostBank, experts_n: c_int, in: c_int, out: c_int, n: c_int) !exl3.Proj {
    return .{
        .trellis = try api.newData(b.trellis.ptr, &.{ experts_n, @divExact(in, 16), @divExact(out, 16), n }, .uint16),
        .suh = try api.newData(b.suh.ptr, &.{ experts_n, in }, .float16),
        .svh = try api.newData(b.svh.ptr, &.{ experts_n, out }, .float16),
    };
}

test "nemochonk STQ: two-bank experts follow their decoded weights through the clamped ReLU^2 chain, row by row" {
    try api.requireGpu();
    const a = testing.allocator;
    const e_n = 6;
    const lat = 128;
    const inter = 256;
    const k_n = 3;
    const rate = format.Rate{ .n = 64 };
    const dec = format.Decode{ .codebook = .pair1, .window = .w16, .table = exl3.codebook_tables.indexOf("pair1-w16-v1") };
    var prng = std.Random.DefaultPrng.init(0x4e53_5451);
    const rnd = prng.random();
    const hg = try hostBank(a, rnd, e_n, lat, inter, rate, dec);
    defer freeHostBank(a, hg);
    const hd = try hostBank(a, rnd, e_n, inter, lat, rate, dec);
    defer freeHostBank(a, hd);

    const was_en = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_en);
    const stream = api.stream();
    const scope = api.enter(stream);
    defer scope.end();
    const b: Bank = .{ .gate = try deviceProj(hg, e_n, lat, inter, rate.n), .down = try deviceProj(hd, e_n, inter, lat, rate.n), .dec = dec };
    defer inline for (.{ b.gate, b.down }) |p| inline for (.{ p.trellis, p.suh, p.svh }) |arr| api.free(arr);
    const g: moe.Geometry = .{ .experts = e_n, .top_k = k_n, .routed_scale = 1, .clamp = 16, .eps = 1e-5 };

    // One decode row and a four-row verify: every row is its own decode's sum.
    for ([_]usize{ 1, 4 }) |t_n| {
        const x = try a.alloc(u16, t_n * lat);
        defer a.free(x);
        for (x) |*v| v.* = @intCast(@as(u32, @bitCast(bf16Round(rnd.floatNorm(f32)))) >> 16);
        const picks = try a.alloc(u32, t_n * k_n);
        defer a.free(picks);
        const wts = try a.alloc(f32, t_n * k_n);
        defer a.free(wts);
        for (0..t_n) |t| for (0..k_n) |j| {
            picks[t * k_n + j] = @intCast((t * 2 + j * 3 + 1) % e_n);
            wts[t * k_n + j] = 0.25 + rnd.float(f32);
        };
        var o: Ops = .{ .s = stream };
        defer o.deinit();
        const xa = try o.own(try api.newData(x.ptr, &.{ @intCast(t_n), lat }, .bfloat16));
        const pa = try o.own(try api.newData(picks.ptr, &.{ @intCast(t_n), k_n }, .uint32));
        const wa = try o.own(try api.newData(wts.ptr, &.{ @intCast(t_n), k_n }, .float32));
        const got = try experts(&o, g, b, xa, pa, wa);
        try api.eval(got);
        const gv = try api.data(f32, got);
        var top: f32 = 0;
        var worst: f32 = 0;
        for (0..t_n) |t| {
            var want: [lat]f32 = @splat(0);
            for (0..k_n) |j| {
                const e = picks[t * k_n + j];
                var act: [inter]f32 = undefined;
                for (0..inter) |c| {
                    var s: f32 = 0;
                    for (0..lat) |r| s += @as(f32, @bitCast(@as(u32, x[t * lat + r]) << 16)) * hg.public[(e * lat + r) * inter + c];
                    act[c] = bf16Round(relu2Host(bf16Round(s), 16));
                }
                for (0..lat) |c| {
                    var s: f32 = 0;
                    for (0..inter) |r| s += act[r] * hd.public[(e * inter + r) * lat + c];
                    want[c] += bf16Round(s) * wts[t * k_n + j];
                }
            }
            for (0..lat) |c| {
                top = @max(top, @abs(want[c]));
                worst = @max(worst, @abs(want[c] - gv[t * lat + c]));
            }
        }
        // The kernels carry their products through f16 inner sums: about a part in a thousand of the row's scale.
        try testing.expect(top > 0);
        try testing.expect(worst <= top * 1e-2);
    }
}
