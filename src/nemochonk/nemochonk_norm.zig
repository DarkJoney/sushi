//! NemoChonk's LayerNorm and RMSNorm as the reference computes them (`layer_norm` / `rms_norm` in the official
//! modules): the row read in f32, mean and variance (or mean square) in f32, the affine in f32, ONE rounding to bf16
//! at the end. MLX's stock norms round the normalized row to the input dtype before the weight, which moves the
//! FP8-quantized indexer inputs by whole ulps.
const std = @import("std");
const api = @import("../tensor/api.zig");
const custom = @import("../tensor/metallib_custom.zig");
const Cache = @import("nemochonk_kcfg.zig").Cache;
const Arr = api.Arr;

const reads: c_int = 4;
pub const max_cols: c_int = 4096;

/// One threadgroup a row, `N_READS` columns a thread held in registers across both passes.
pub const norm_source: [:0]const u8 =
    \\constexpr int N_READS = 4;
    \\const uint gid = threadgroup_position_in_grid.x;
    \\const uint lid = thread_position_in_threadgroup.x;
    \\const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const uint nsg = (threads_per_threadgroup.x + 31u) / 32u;
    \\threadgroup float red[32];
    \\threadgroup float total[1];
    \\const size_t row = size_t(gid) * size_t(D);
    \\const float n = float(D);
    \\float v[N_READS];
    \\float acc = 0.0f;
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < N_READS; ++i) {
    \\  const uint c = lid * N_READS + uint(i);
    \\  v[i] = c < uint(D) ? sushi_fc_ld(x, row + size_t(c), X_DT) : 0.0f;
    \\  acc += v[i];
    \\}
    \\float mean = 0.0f;
    \\if (LAYER) {
    \\  acc = metal::simd_sum(acc);
    \\  if (lane == 0u) red[sg] = acc;
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (sg == 0u) {
    \\    acc = metal::simd_sum(lane < nsg ? red[lane] : 0.0f);
    \\    if (lane == 0u) total[0] = acc;
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  mean = metal::precise::divide(total[0], n);
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\}
    \\acc = 0.0f;
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < N_READS; ++i) {
    \\  const uint c = lid * N_READS + uint(i);
    \\  const float d = c < uint(D) ? v[i] - mean : 0.0f;
    \\  acc += d * d;
    \\}
    \\acc = metal::simd_sum(acc);
    \\if (lane == 0u) red[sg] = acc;
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  acc = metal::simd_sum(lane < nsg ? red[lane] : 0.0f);
    \\  if (lane == 0u) total[0] = acc;
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const float inv = metal::precise::rsqrt(metal::precise::divide(total[0], n) + as_type<float>(EPS));
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < N_READS; ++i) {
    \\  const uint c = lid * N_READS + uint(i);
    \\  if (c < uint(D)) {
    \\    float y = (v[i] - mean) * inv * sushi_fc_ld(w, size_t(c), W_DT);
    \\    if (LAYER) y += sushi_fc_ld(b, size_t(c), W_DT);
    \\    out[row + size_t(c)] = bfloat16_t(y);
    \\  }
    \\}
;

const f32_bf16: []const custom.Dtype = &.{ .float32, .bfloat16 };

pub const specs: []const custom.KernelSpec = &.{.{
    .name = "sushi_nemochonk_norm",
    .source = norm_source,
    .inputs = &.{
        .{ .name = "x", .ty = .{ .param = "X" } },
        .{ .name = "w", .ty = .{ .param = "W" } },
        .{ .name = "b", .ty = .{ .param = "W" } },
    },
    .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .bfloat16 } }},
    .params = &.{
        .{ .name = "X", .kind = .fc_dtype, .dtypes = f32_bf16 },
        .{ .name = "W", .kind = .fc_dtype, .dtypes = f32_bf16 },
        .{ .name = "D", .kind = .fc_int },
        .{ .name = "EPS", .kind = .fc_int },
        .{ .name = "LAYER", .kind = .fc_bool },
    },
}};

var kernel: ?api.Kernel = null;
const Key = struct { rows: c_int, d: c_int, x_dt: api.Dtype, w_dt: api.Dtype, eps: c_int, layer: bool };
var cfgs: Cache(Key) = .{};

fn build(k: Key) !*api.KernelConfig {
    const group = 32 * @divFloor(@divFloor(k.d + reads - 1, reads) + 31, 32);
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.rows, k.d }, .bfloat16);
    cfg.grid = .{ k.rows * group, 1, 1 };
    cfg.group = .{ group, 1, 1 };
    try cfg.addTemplate("X", .{ .dtype = k.x_dt });
    try cfg.addTemplate("W", .{ .dtype = k.w_dt });
    try cfg.addTemplate("D", .{ .int = k.d });
    try cfg.addTemplate("EPS", .{ .int = k.eps });
    try cfg.addTemplate("LAYER", .{ .boolean = k.layer });
    return cfg;
}

fn norm(x: Arr, w: Arr, b: Arr, eps: f32, layer: bool) !Arr {
    const sh = api.getShape(x);
    const fits = struct {
        fn dt(a: Arr) bool {
            return api.dtype(a) == .bfloat16 or api.dtype(a) == .float32;
        }
    }.dt;
    if (sh.len != 2 or sh[1] < 1 or sh[1] > max_cols or !fits(x) or !fits(w) or api.dtype(b) != api.dtype(w) or
        api.size(w) != @as(usize, @intCast(sh[1])) or api.size(b) != api.size(w)) return error.NemochonkNormShape;
    if (kernel == null) kernel = try api.createKernel("sushi_nemochonk_norm", &.{ "x", "w", "b" }, &.{"out"}, norm_source, "", true, false);
    const cfg = try cfgs.get(.{ .rows = sh[0], .d = sh[1], .x_dt = api.dtype(x), .w_dt = api.dtype(w), .eps = @bitCast(eps), .layer = layer }, build);
    return api.launch1(kernel.?, &.{ x, w, b }, cfg);
}

/// `((x - mean) * rsqrt(var + eps) * w + b)` per row of `x [T, D]`, in f32, rounded once to bf16. Caller frees.
pub fn layerNorm(x: Arr, w: Arr, b: Arr, eps: f32) !Arr {
    return norm(x, w, b, eps, true);
}

/// `x * rsqrt(mean(x^2) + eps) * w` per row of `x [T, D]`, in f32, rounded once to bf16. Caller frees.
pub fn rmsNorm(x: Arr, w: Arr, eps: f32) !Arr {
    return norm(x, w, w, eps, false);
}

const testing = std.testing;

fn bf16Round(v: f32) f32 {
    const bits: u32 = @bitCast(v);
    return @bitCast((bits +% 0x7fff +% ((bits >> 16) & 1)) & 0xffff0000);
}

fn fromBf16(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

/// `data` as an array of `dt` (bf16 rounds it), `[rows, cols]`.
fn arrOf(data: []f32, rows: usize, cols: usize, dt: api.Dtype) !Arr {
    if (dt == .float32) return api.newData(data.ptr, &.{ @intCast(rows), @intCast(cols) }, .float32);
    const h = try testing.allocator.alloc(u16, data.len);
    defer testing.allocator.free(h);
    for (data, h) |*x, *o| {
        x.* = bf16Round(x.*);
        o.* = @intCast(@as(u32, @bitCast(x.*)) >> 16);
    }
    return api.newData(h.ptr, &.{ @intCast(rows), @intCast(cols) }, .bfloat16);
}

test "nemochonk norm: LayerNorm and RMSNorm round once to bf16 from an f64 row at tiny and release widths" {
    try api.requireGpu();
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(17);
    const rnd = prng.random();
    const rows = 3;
    const eps: f32 = 1e-6;
    for ([_]usize{ 32, 128, 768, 3072, 4096 }) |d| {
        for ([_]api.Dtype{ .bfloat16, .float32 }) |x_dt| for ([_]api.Dtype{ .bfloat16, .float32 }) |w_dt| for ([_]bool{ true, false }) |layer| {
            const xs = try a.alloc(f32, rows * d);
            defer a.free(xs);
            const ws = try a.alloc(f32, d);
            defer a.free(ws);
            const bs = try a.alloc(f32, d);
            defer a.free(bs);
            // An offset row mean makes a one-pass variance lose what the two-pass one keeps.
            for (xs) |*x| x.* = 3.0 + rnd.floatNorm(f32) * 0.5;
            for (ws) |*x| x.* = 1.0 + rnd.floatNorm(f32) * 0.2;
            for (bs) |*x| x.* = rnd.floatNorm(f32) * 0.1;
            const xa = try arrOf(xs, rows, d, x_dt);
            defer api.free(xa);
            const wa = try arrOf(ws, 1, d, w_dt);
            defer api.free(wa);
            const ba = try arrOf(bs, 1, d, w_dt);
            defer api.free(ba);
            const wv = try api.reshape(wa, &.{@intCast(d)});
            defer api.free(wv);
            const bv = try api.reshape(ba, &.{@intCast(d)});
            defer api.free(bv);
            const out = if (layer) try layerNorm(xa, wv, bv, eps) else try rmsNorm(xa, wv, eps);
            defer api.free(out);
            const got = try api.data(u16, out);
            var off: usize = 0;
            for (0..rows) |r| {
                const x = xs[r * d ..][0..d];
                var mean: f64 = 0;
                if (layer) {
                    for (x) |v| mean += v;
                    mean /= @floatFromInt(d);
                }
                var ss: f64 = 0;
                for (x) |v| ss += (@as(f64, v) - mean) * (@as(f64, v) - mean);
                const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(d)) + eps);
                for (0..d) |c| {
                    var want = (@as(f64, x[c]) - mean) * inv * ws[c];
                    if (layer) want += bs[c];
                    const g: f64 = fromBf16(got[r * d + c]);
                    try testing.expect(@abs(g - want) <= @abs(want) / 256 + 1e-6);
                    if (g != bf16Round(@floatCast(want))) off += 1;
                }
            }
            // A single rounding leaves only values within f32 error of a bf16 midpoint off the f64 rounding.
            try testing.expect(off * 100 <= rows * d);
        };
    }
}
