//! NemoChonk microbenches on synthetic tensors at release geometry (hidden 3072; GDP 24 heads, Dk 128, Dv 64, R 3;
//! DSA 16 heads of 256 over FP8 528-byte rows, top-k 2048; 512 MXFP4 latent experts 768 -> 4096, top 10; vocab
//! 262144), registered for `sushi-ubench`. Never carries `test` blocks (per `testsuite.md`); each arm's correctness is
//! its file's tests.
const std = @import("std");
const api = @import("../tensor/api.zig");
const Ops = @import("../mlx_ops.zig").Ops;
const report = @import("../ubench_report.zig");
const io_util = @import("../io_util.zig");
const gdp = @import("nemochonk_gdp.zig");
const dsa_kern = @import("nemochonk_dsa_kernels.zig");
const moe = @import("nemochonk_moe.zig");
const experts = @import("nemochonk_experts.zig");
const head = @import("nemochonk_head.zig");

const Arr = api.Arr;

pub const benches = [_]report.Bench{ gdp_decode, gdp_prefill, dsa, moe_bench, head_bench };

const hidden: c_int = 3072;
const vocab: c_int = 262144;
const gdp_geom: gdp.Geometry = .{ .heads = 24, .dk = 128, .dv = 64, .r = 3, .kernel = 4, .eps = 1e-5 };
const q_heads: c_int = 16;
const head_dim: c_int = 256;
const topk: u32 = 2048;
const kv_shape: dsa_kern.KvShape = .{ .d = head_dim, .gs = 128, .fp8 = true };
const moe_geom: moe.Geometry = .{ .experts = 512, .top_k = 10, .routed_scale = 3.16, .clamp = 16, .eps = 1e-5 };
const latent: c_int = 768;
const inter: c_int = 4096;

pub const gdp_decode: report.Bench = .{
    .name = "nemochonk.gdp_decode",
    .scope = .nemochonk,
    .what = "one GDP layer's mix (conv + SiLU, serial Householder-3 recurrence, gate norm) over decode and verify rows, its state carried step to step",
    .unit = .us,
    .steps = 16,
    .axes = &.{.{ .name = "rows", .values = &.{ "1", "4" } }},
    .arms = &.{"served"},
    .ref = "served",
    .run = runGdpDecode,
};

pub const gdp_prefill: report.Bench = .{
    .name = "nemochonk.gdp_prefill",
    .scope = .nemochonk,
    .what = "one GDP layer's mix over a prefill chunk: the blocked long recurrence as served (`long`) against the serial kernel over the whole chunk, which also stores each token's state (`serial`, the verify capture path)",
    .unit = .ms,
    .steps = 2,
    .axes = &.{.{ .name = "rows", .values = &.{ "64", "512", "2048" } }},
    .arms = &.{ "long", "serial" },
    .ref = "serial",
    .run = runGdpPrefill,
};

pub const dsa: report.Bench = .{
    .name = "nemochonk.dsa",
    .scope = .nemochonk,
    .what = "DSA sparse MQA (16 heads of 256, 2048 picks a row) over an FP8 cache of `keys` rows: the split-K kernel reading the FP8 rows (`direct`) against the rows dequantized to a bf16 workspace first (`workspace`)",
    .unit = .us,
    .steps = 4,
    .axes = &.{
        .{ .name = "rows", .values = &.{ "1", "4", "512" } },
        .{ .name = "keys", .values = &.{ "4096", "32768" } },
    },
    .arms = &.{ "direct", "workspace" },
    .ref = "direct",
    .run = runDsa,
};

pub const moe_bench: report.Bench = .{
    .name = "nemochonk.moe",
    .scope = .nemochonk,
    .what = "the routed latent experts (512 native MXFP4 experts 768 -> 4096 -> 768, top 10, clamped ReLU^2): one gather_qmv a pair (`gemv`, decode) against the pairs sorted by expert for the sorted gather_qmm (`sorted`, prefill)",
    .unit = .us,
    .steps = 4,
    .axes = &.{.{ .name = "rows", .values = &.{ "1", "4", "64", "512" } }},
    .arms = &.{ "gemv", "sorted" },
    .ref = "gemv",
    .run = runMoe,
};

pub const head_bench: report.Bench = .{
    .name = "nemochonk.head",
    .scope = .nemochonk,
    .what = "the bf16 LM head 3072 -> 262144 as f32 logits: the head kernel (bf16 products, f32 sums, one read for up to four rows) against the stock bf16 matmul (bf16 out)",
    .unit = .us,
    .steps = 4,
    .axes = &.{.{ .name = "rows", .values = &.{ "1", "4" } }},
    .arms = &.{ "kernel", "stock" },
    .ref = "stock",
    .run = runHead,
};

// ── Shared ────────────────────────────────────────────────────────────────────────────────────────────────────────

/// A bf16 tensor of random signs, mantissas and magnitudes in [2^-7, 2).
fn randBf16(a: std.mem.Allocator, rnd: std.Random, shape: []const c_int) !Arr {
    const v = try a.alloc(u16, count(shape));
    for (v) |*e| {
        const r = rnd.int(u16);
        e.* = (r & 0x807F) | (@as(u16, 120 + ((r >> 8) & 7)) << 7);
    }
    return api.newData(v.ptr, shape, .bfloat16);
}

fn randF32(a: std.mem.Allocator, rnd: std.Random, shape: []const c_int, lo: f32, hi: f32) !Arr {
    const v = try a.alloc(f32, count(shape));
    for (v) |*e| e.* = lo + (hi - lo) * rnd.float(f32);
    return api.newData(v.ptr, shape, .float32);
}

fn randBytes(comptime T: type, a: std.mem.Allocator, rnd: std.Random, shape: []const c_int, dt: api.Dtype) !Arr {
    const v = try a.alloc(T, count(shape));
    rnd.bytes(std.mem.sliceAsBytes(v));
    return api.newData(v.ptr, shape, dt);
}

fn count(shape: []const c_int) usize {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    return n;
}

/// A copy of `x0` that waits on `y`, `x0 + 0 * y[0]` on stock ops: the next step's input, so steps run one after
/// another as a forward's do.
fn link(s: api.Stream, x0: Arr, y: Arr) !Arr {
    var o: Ops = .{ .s = s };
    defer o.deinit();
    const n: c_int = @intCast(api.size(y));
    const first = try o.slice(try o.reshape(try o.contiguous(y), &.{n}), 0, 0, 1);
    const zero = try o.own(try api.zeros(&.{1}, api.dtype(x0)));
    return o.result(try o.binary(.add, x0, try o.binary(.mul, try o.cast(first, api.dtype(x0)), zero)));
}

/// Nanoseconds for `steps` dependent calls of `f`, each fed the link of the previous call's output, links included.
fn chainNs(s: api.Stream, x0: Arr, steps: usize, ctx: anytype, comptime f: fn (@TypeOf(ctx), api.Stream, usize, Arr) anyerror!Arr) !u64 {
    var x = try link(s, x0, x0);
    defer api.free(x);
    for (0..steps) |i| {
        const y = try f(ctx, s, i, x);
        defer api.free(y);
        const next = try link(s, x0, y);
        api.free(x);
        x = next;
    }
    const sw = io_util.Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
    try api.eval(x);
    return sw.read();
}

fn linkOnly(_: void, _: api.Stream, _: usize, x: Arr) anyerror!Arr {
    return api.contiguous(x);
}

/// Median ns of the links alone over `steps` steps of `x`.
fn linkNs(s: api.Stream, x: Arr, steps: usize) !f64 {
    var t: [5]u64 = undefined;
    for (&t) |*v| v.* = try chainNs(s, x, steps, {}, linkOnly);
    std.mem.sort(u64, &t, {}, std.sort.asc(u64));
    return @floatFromInt(t[2]);
}

fn Sample(comptime C: type) type {
    return struct {
        c: *C,
        x: Arr,
        steps: usize,
        link_ns: f64,

        fn ns(smp: @This(), arm: usize) anyerror!f64 {
            const s = api.stream();
            const total = try chainNs(s, smp.x, smp.steps, Arm(C){ .c = smp.c, .arm = arm }, Arm(C).step);
            return (@as(f64, @floatFromInt(total)) - smp.link_ns) / @as(f64, @floatFromInt(smp.steps));
        }
    };
}

fn Arm(comptime C: type) type {
    return struct {
        c: *C,
        arm: usize,

        fn step(a: @This(), s: api.Stream, _: usize, x: Arr) anyerror!Arr {
            return C.step(a.c, s, a.arm, x);
        }
    };
}

fn begin() @TypeOf(api.enter(api.stream())) {
    api.engine.enable();
    return api.enter(api.stream());
}

fn interleave(run: *report.Run, comptime C: type, c: *C, x: Arr, steps: usize, comptime fmt: []const u8, args: anytype) !void {
    const label = try std.fmt.allocPrint(run.a, fmt, args);
    const smp: Sample(C) = .{ .c = c, .x = x, .steps = steps, .link_ns = try linkNs(api.stream(), x, steps) };
    try run.interleave(label, smp, Sample(C).ns);
}

// ── GDP ───────────────────────────────────────────────────────────────────────────────────────────────────────────

const Gdp = struct {
    w: gdp.Weights,
    decay: Arr,
    beta: Arr,
    gate: Arr,
    rows: usize,
    states: [2]gdp.State = .{ .{}, .{} },
    capture: gdp.Capture = .{},

    fn init(a: std.mem.Allocator, rnd: std.Random, o: *Ops, rows: c_int) !Gdp {
        const g = gdp_geom;
        const h: c_int = @intCast(g.heads);
        return .{
            .w = .{
                .conv_w = try o.own(try randBf16(a, rnd, &.{ @intCast(g.convDim()), @intCast(g.kernel) })),
                .a_log = try o.own(try randF32(a, rnd, &.{h}, -1, 1)),
                .dt_bias = try o.own(try randF32(a, rnd, &.{h}, -1, 1)),
                .o_norm = try o.own(try randBf16(a, rnd, &.{@intCast(g.vInner())})),
            },
            .decay = try o.own(try randBf16(a, rnd, &.{ rows, h })),
            .beta = try o.own(try randBf16(a, rnd, &.{ rows, @intCast(g.r * g.heads) })),
            .gate = try o.own(try randBf16(a, rnd, &.{ rows, @intCast(g.vInner()) })),
            .rows = @intCast(rows),
        };
    }

    fn deinit(c: *Gdp) void {
        for (&c.states) |*st| st.deinit();
        c.capture.deinit();
    }

    /// Arm 0 the served mix; arm 1 the same rows with a capture, which runs the serial kernel storing every state.
    fn step(c: *Gdp, _: api.Stream, arm: usize, x: Arr) anyerror!Arr {
        const seg = [_]gdp.Seg{.{ .len = c.rows, .state = &c.states[arm], .capture = if (arm == 1) &c.capture else null }};
        return gdp.mix(gdp_geom, c.w, x, c.decay, c.beta, c.gate, &seg);
    }
};

fn runGdp(run: *report.Run, default_steps: usize) !void {
    const scope = begin();
    defer scope.end();
    var prng = std.Random.DefaultPrng.init(0x6d9_0001);
    const rnd = prng.random();
    for (run.axis("rows")) |rows_text| {
        const rows = try std.fmt.parseInt(c_int, rows_text, 10);
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var o: Ops = .{ .s = api.stream() };
        defer o.deinit();
        var c = try Gdp.init(a, rnd, &o, rows);
        defer c.deinit();
        const x = try o.own(try randBf16(a, rnd, &.{ rows, @intCast(gdp_geom.convDim()) }));
        try interleave(run, Gdp, &c, x, run.steps(default_steps), "GDP H24 Dk128 Dv64 R3 rows {d}", .{rows});
    }
}

fn runGdpDecode(run: *report.Run) anyerror!void {
    return runGdp(run, 16);
}

fn runGdpPrefill(run: *report.Run) anyerror!void {
    return runGdp(run, 2);
}

// ── DSA ───────────────────────────────────────────────────────────────────────────────────────────────────────────

const Dsa = struct {
    kv: Arr,
    keys: u32,
    sel: Arr,
    meta: []const i32,

    fn step(c: *Dsa, _: api.Stream, arm: usize, x: Arr) anyerror!Arr {
        const scale: f32 = @floatCast(std.math.log2e / @sqrt(@as(f64, @floatFromInt(head_dim))));
        if (arm == 0) return dsa_kern.attn(x, c.kv, c.sel, topk, c.meta, q_heads, kv_shape, scale);
        const ws = try dsa_kern.dequant(c.kv, 0, c.keys, kv_shape);
        defer api.free(ws);
        var bf = kv_shape;
        bf.fp8 = false;
        return dsa_kern.attn(x, ws, c.sel, topk, c.meta, q_heads, bf, scale);
    }
};

fn runDsa(run: *report.Run) anyerror!void {
    const scope = begin();
    defer scope.end();
    var prng = std.Random.DefaultPrng.init(0x6d9_0002);
    const rnd = prng.random();
    for (run.axis("keys")) |keys_text| {
        const keys = try std.fmt.parseInt(u32, keys_text, 10);
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var o: Ops = .{ .s = api.stream() };
        defer o.deinit();
        // The cache as served writes it: random bf16 K/V rows quantized to 528-byte FP8 rows.
        const kv = try o.own(try api.zerosOnGpu(&.{ @intCast(keys), @intCast(2 * head_dim + 4 * 4) }, .uint8));
        const idx = try o.own(try api.zerosOnGpu(&.{ 1, 4 }, .uint8));
        const k = try o.own(try randBf16(a, rnd, &.{ @intCast(keys), head_dim }));
        const v = try o.own(try randBf16(a, rnd, &.{ @intCast(keys), head_dim }));
        const at = try a.alloc(i32, keys);
        for (at, 0..) |*p, i| p.* = @intCast(i);
        try dsa_kern.write(k, v, k, at, kv, idx, kv_shape, .{ .heads = 4, .dim = 128, .fp8 = true }, false, 0, 0);
        try api.eval(kv);
        for (run.axis("rows")) |rows_text| {
            const rows = try std.fmt.parseInt(u32, rows_text, 10);
            // Each row's picks spread over the whole cache, ascending.
            const stride = keys / topk;
            const picks = try a.alloc(i32, rows * topk);
            for (0..rows) |r| for (0..topk) |j| {
                picks[r * topk + j] = @intCast(j * stride + rnd.uintLessThan(u32, stride));
            };
            const meta = try a.alloc(i32, 1 + 2 * rows);
            meta[0] = 0;
            for (0..rows) |r| {
                meta[1 + 2 * r] = 0;
                meta[2 + 2 * r] = @intCast(keys);
            }
            var c: Dsa = .{
                .kv = kv,
                .keys = keys,
                .sel = try o.own(try api.newData(picks.ptr, &.{ @intCast(rows), @intCast(topk) }, .int32)),
                .meta = meta,
            };
            const x = try o.own(try randBf16(a, rnd, &.{ @intCast(rows), q_heads * head_dim }));
            const steps = run.steps(if (rows > 4) 2 else 16);
            try interleave(run, Dsa, &c, x, steps, "rows {d} keys {d}", .{ rows, keys });
        }
    }
}

// ── MoE ───────────────────────────────────────────────────────────────────────────────────────────────────────────

const Moe = struct {
    bank: moe.Bank,
    picks: Arr,
    weights: Arr,

    fn step(c: *Moe, s: api.Stream, arm: usize, x: Arr) anyerror!Arr {
        var o: Ops = .{ .s = s };
        defer o.deinit();
        const y = if (arm == 0)
            try moe.expertsNative(&o, moe_geom, c.bank, x, c.picks, c.weights)
        else
            try experts.expertsSorted(&o, moe_geom, c.bank, x, c.picks, c.weights);
        return o.result(y);
    }
};

fn runMoe(run: *report.Run) anyerror!void {
    const scope = begin();
    defer scope.end();
    var prng = std.Random.DefaultPrng.init(0x6d9_0003);
    const rnd = prng.random();
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var o: Ops = .{ .s = api.stream() };
    defer o.deinit();
    const e: c_int = @intCast(moe_geom.experts);
    // E2M1 codes are all finite; UE8M0 exponents near 2^0 keep the products finite.
    const s1 = try a.alloc(u8, count(&.{ e, inter, @divExact(latent, 32) }));
    const s2 = try a.alloc(u8, count(&.{ e, latent, @divExact(inter, 32) }));
    for (s1) |*b| b.* = 120 + rnd.uintLessThan(u8, 6);
    for (s2) |*b| b.* = 120 + rnd.uintLessThan(u8, 6);
    var c: Moe = .{
        .bank = .{
            .w1 = try o.own(try randBytes(u32, a, rnd, &.{ e, inter, @divExact(latent, 8) }, .uint32)),
            .s1 = try o.own(try api.newData(s1.ptr, &.{ e, inter, @divExact(latent, 32) }, .uint8)),
            .w2 = try o.own(try randBytes(u32, a, rnd, &.{ e, latent, @divExact(inter, 8) }, .uint32)),
            .s2 = try o.own(try api.newData(s2.ptr, &.{ e, latent, @divExact(inter, 32) }, .uint8)),
        },
        .picks = undefined,
        .weights = undefined,
    };
    for (run.axis("rows")) |rows_text| {
        const rows = try std.fmt.parseInt(c_int, rows_text, 10);
        const k: usize = moe_geom.top_k;
        const t: usize = @intCast(rows);
        // Each row's top-10 are distinct experts drawn uniformly.
        const picks = try a.alloc(u32, t * k);
        for (0..t) |r| {
            var j: usize = 0;
            while (j < k) {
                const p = rnd.uintLessThan(u32, moe_geom.experts);
                if (std.mem.indexOfScalar(u32, picks[r * k ..][0..j], p) == null) {
                    picks[r * k + j] = p;
                    j += 1;
                }
            }
        }
        c.picks = try o.own(try api.newData(picks.ptr, &.{ rows, @intCast(k) }, .uint32));
        c.weights = try o.own(try randF32(a, rnd, &.{ rows, @intCast(k) }, 0, 0.3));
        const x = try o.own(try randBf16(a, rnd, &.{ rows, latent }));
        try interleave(run, Moe, &c, x, run.steps(if (rows > 4) 2 else 8), "E512 top10 768->4096 rows {d}", .{rows});
    }
}

// ── LM head ───────────────────────────────────────────────────────────────────────────────────────────────────────

const Head = struct {
    w: Arr,

    fn step(c: *Head, s: api.Stream, arm: usize, x: Arr) anyerror!Arr {
        if (arm == 0) return head.logits(x, c.w);
        var o: Ops = .{ .s = s };
        defer o.deinit();
        return o.result(try o.binary(.mm, x, try o.transpose(c.w, &.{ 1, 0 })));
    }
};

fn runHead(run: *report.Run) anyerror!void {
    const scope = begin();
    defer scope.end();
    var prng = std.Random.DefaultPrng.init(0x6d9_0004);
    const rnd = prng.random();
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var o: Ops = .{ .s = api.stream() };
    defer o.deinit();
    var c: Head = .{ .w = try o.own(try randBf16(a, rnd, &.{ vocab, hidden })) };
    for (run.axis("rows")) |rows_text| {
        const rows = try std.fmt.parseInt(c_int, rows_text, 10);
        const x = try o.own(try randBf16(a, rnd, &.{ rows, hidden }));
        try interleave(run, Head, &c, x, run.steps(4), "V262144 H3072 rows {d}", .{rows});
    }
}
