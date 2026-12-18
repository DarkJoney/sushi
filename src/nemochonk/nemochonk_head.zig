//! NemoChonk's unembedding as the reference computes it (`unemb_logits_in_fp32`): `logits [T, V] f32 = x [T, H] bf16 @
//! W [V, H] bf16 ^T` with f32 products and f32 sums, read straight from the stored BF16 head. A bf16 x bf16 product is
//! exact in f32, so the only rounding is the f32 accumulation, as in the f32 matmul over a widened head, at half its
//! read (1.6 GB instead of 3.2 GB a decode row at the release's 262144 x 3072).
//!
//! One launch takes up to `max_rows` rows, the head read once for all of them. Each lane sums its own fixed columns of a
//! vocabulary row in f32 and the simdgroup reduces the lanes, so a row's sum does not depend on how many rows share the
//! launch: a verify row's logits are its one-row decode logits bit for bit.
const std = @import("std");
const api = @import("../tensor/api.zig");
const custom = @import("../tensor/metallib_custom.zig");
const Cache = @import("nemochonk_kcfg.zig").Cache;
const Arr = api.Arr;

/// Rows one launch takes (decode and the four-row verify).
pub const max_rows: c_int = 4;
/// Vocabulary rows a simdgroup sums, and simdgroups a threadgroup.
const tm: c_int = 8;
const nsg: c_int = 8;

/// Lane `l` reads columns `l*8 + k*256` (two bf16x4 loads), so `H` is a multiple of 8. Out-of-range vocabulary rows of
/// the last threadgroup read the last row and drop their sums.
pub const head_source: [:0]const u8 =
    \\using B4 = metal::vec<bfloat16_t, 4>;
    \\constexpr int MAX_ROWS = 4;
    \\constexpr int TM = 8;
    \\constexpr int NSG = 8;
    \\constexpr int BLOCK = 32 * 8;
    \\const uint lane = thread_index_in_simdgroup;
    \\const int v0 = (int(threadgroup_position_in_grid.x) * NSG + int(simdgroup_index_in_threadgroup)) * TM;
    \\if (v0 >= V) return;
    \\float acc[MAX_ROWS][TM];
    \\#pragma clang loop unroll(full)
    \\for (int t = 0; t < MAX_ROWS; ++t) {
    \\  #pragma clang loop unroll(full)
    \\  for (int m = 0; m < TM; ++m) acc[t][m] = 0.0f;
    \\}
    \\const device bfloat16_t* rows[TM];
    \\#pragma clang loop unroll(full)
    \\for (int m = 0; m < TM; ++m) rows[m] = w + size_t(metal::min(v0 + m, V - 1)) * size_t(H);
    \\for (int c = int(lane) * 8; c < H; c += BLOCK) {
    \\  float4 xa[MAX_ROWS], xb[MAX_ROWS];
    \\  #pragma clang loop unroll(full)
    \\  for (int t = 0; t < MAX_ROWS; ++t) {
    \\    if (t >= ROWS) break;
    \\    const device bfloat16_t* xr = x + size_t(t) * size_t(H) + size_t(c);
    \\    xa[t] = float4(*(const device B4*)xr);
    \\    xb[t] = float4(*(const device B4*)(xr + 4));
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int m = 0; m < TM; ++m) {
    \\    const float4 wa = float4(*(const device B4*)(rows[m] + c));
    \\    const float4 wb = float4(*(const device B4*)(rows[m] + c + 4));
    \\    #pragma clang loop unroll(full)
    \\    for (int t = 0; t < MAX_ROWS; ++t) {
    \\      if (t >= ROWS) break;
    \\      float s = acc[t][m];
    \\      s = metal::fma(wa.x, xa[t].x, s);
    \\      s = metal::fma(wa.y, xa[t].y, s);
    \\      s = metal::fma(wa.z, xa[t].z, s);
    \\      s = metal::fma(wa.w, xa[t].w, s);
    \\      s = metal::fma(wb.x, xb[t].x, s);
    \\      s = metal::fma(wb.y, xb[t].y, s);
    \\      s = metal::fma(wb.z, xb[t].z, s);
    \\      s = metal::fma(wb.w, xb[t].w, s);
    \\      acc[t][m] = s;
    \\    }
    \\  }
    \\}
    \\#pragma clang loop unroll(full)
    \\for (int t = 0; t < MAX_ROWS; ++t) {
    \\  if (t >= ROWS) break;
    \\  #pragma clang loop unroll(full)
    \\  for (int m = 0; m < TM; ++m) {
    \\    const float s = metal::simd_sum(acc[t][m]);
    \\    if (lane == 0u && v0 + m < V) out[size_t(t) * size_t(V) + size_t(v0 + m)] = s;
    \\  }
    \\}
;

pub const specs: []const custom.KernelSpec = &.{.{
    .name = "sushi_nemochonk_head",
    .source = head_source,
    .inputs = &.{
        .{ .name = "x", .ty = .{ .fixed = .bfloat16 } },
        .{ .name = "w", .ty = .{ .fixed = .bfloat16 } },
    },
    .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .float32 } }},
    .params = &.{
        .{ .name = "H", .kind = .fc_int },
        .{ .name = "V", .kind = .fc_int },
        .{ .name = "ROWS", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4 } },
    },
}};

var kernel: ?api.Kernel = null;
const Key = struct { rows: c_int, h: c_int, v: c_int };
var cfgs: Cache(Key) = .{};

fn build(k: Key) !*api.KernelConfig {
    const per_group = tm * nsg;
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.rows, k.v }, .float32);
    cfg.grid = .{ @divFloor(k.v + per_group - 1, per_group) * 32 * nsg, 1, 1 };
    cfg.group = .{ 32 * nsg, 1, 1 };
    try cfg.addTemplate("H", .{ .int = k.h });
    try cfg.addTemplate("V", .{ .int = k.v });
    try cfg.addTemplate("ROWS", .{ .int = k.rows });
    return cfg;
}

/// Whether `logits` takes `x [T, H]` bf16 (1 to `max_rows` rows) against the head `w [V, H]` bf16.
pub fn applies(x: Arr, w: Arr) bool {
    const xs = api.getShape(x);
    const ws = api.getShape(w);
    return xs.len == 2 and ws.len == 2 and xs[0] >= 1 and xs[0] <= max_rows and xs[1] == ws[1] and ws[0] >= 1 and
        @rem(xs[1], 8) == 0 and api.dtype(x) == .bfloat16 and api.dtype(w) == .bfloat16;
}

/// `x @ w^T` as f32 `[T, V]`: bf16 products and f32 sums, one launch for up to `max_rows` rows, each row's logits
/// independent of the others. Refuses what `applies` refuses. Caller frees.
pub fn logits(x: Arr, w: Arr) !Arr {
    if (!applies(x, w)) return error.NemochonkHeadShape;
    if (kernel == null) kernel = try api.createKernel("sushi_nemochonk_head", &.{ "x", "w" }, &.{"out"}, head_source, "", true, false);
    const xs = api.getShape(x);
    const cfg = try cfgs.get(.{ .rows = xs[0], .h = xs[1], .v = api.getShape(w)[0] }, build);
    return api.launch1(kernel.?, &.{ x, w }, cfg);
}

const testing = std.testing;
const Ops = @import("../mlx_ops.zig").Ops;

fn bf16Bits(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @intCast(((bits +% 0x7fff +% ((bits >> 16) & 1)) & 0xffff0000) >> 16);
}

fn fromBf16(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

test "nemochonk head: f32 logits from the bf16 head match an f64 oracle, each verify row its one-row logits, at tiny and release widths" {
    try api.requireGpu();
    const a = testing.allocator;
    const was_en = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_en);
    const stream = api.stream();
    const scope = api.enter(stream);
    defer scope.end();
    var prng = std.Random.DefaultPrng.init(29);
    const rnd = prng.random();
    // Tiny (H 128, a vocabulary off the 32-row threadgroup) and the release's H 3072 over a slice of its vocabulary.
    for ([_][2]usize{ .{ 1000, 128 }, .{ 4133, 3072 } }) |shape| {
        const v = shape[0];
        const h = shape[1];
        var o: Ops = .{ .s = stream };
        defer o.deinit();
        const wb = try a.alloc(u16, v * h);
        defer a.free(wb);
        const xb = try a.alloc(u16, @as(usize, max_rows) * h);
        defer a.free(xb);
        for (wb) |*e| e.* = bf16Bits(rnd.floatNorm(f32) * 0.02);
        // Final-norm rows: order-one values with a few large channels.
        for (xb, 0..) |*e, i| e.* = bf16Bits(rnd.floatNorm(f32) * (if (i % 97 == 0) @as(f32, 30) else 1));
        const w = try o.own(try api.newData(wb.ptr, &.{ @intCast(v), @intCast(h) }, .bfloat16));
        const x_all = try o.own(try api.newData(xb.ptr, &.{ max_rows, @intCast(h) }, .bfloat16));
        const one = try o.own(try logits(try o.slice(x_all, 0, 0, 1), w));
        try api.eval(one);
        const one_v = try a.dupe(f32, try api.data(f32, one));
        defer a.free(one_v);
        var r: c_int = 1;
        while (r <= max_rows) : (r += 1) {
            const xr = try o.contiguous(try o.slice(x_all, 0, 0, r));
            const before = api.engine.stats().dispatches;
            const got = try o.own(try logits(xr, w));
            try api.eval(got);
            try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - before);
            const gv = try api.data(f32, got);
            try testing.expectEqual(@as(usize, @intCast(r)) * v, gv.len);
            // Row 0 of every width is the one-row launch's bits.
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(one_v), std.mem.sliceAsBytes(gv[0..v]));
            for (0..@intCast(r)) |t| for (0..v) |j| {
                var want: f64 = 0;
                var mag: f64 = 0;
                for (0..h) |c| {
                    const p = @as(f64, fromBf16(xb[t * h + c])) * fromBf16(wb[j * h + c]);
                    want += p;
                    mag += @abs(p);
                }
                // f32 accumulation over H terms: within H * eps32 of the magnitude sum.
                try testing.expect(@abs(gv[t * v + j] - want) <= mag * @as(f64, @floatFromInt(h)) * 6e-8 + 1e-30);
            };
        }
        // Against the path it replaces (the rows cast to f32 times the widened head): f32 summation-order noise only.
        const old = try o.contiguous(try o.binary(.mm, try o.cast(x_all, .float32), try o.cast(try o.transpose(w, &.{ 1, 0 }), .float32)));
        const new = try o.own(try logits(x_all, w));
        try api.eval(old);
        try api.eval(new);
        const ov = try api.data(f32, old);
        const nv = try api.data(f32, new);
        var worst: f64 = 0;
        for (ov, nv, 0..) |p, q, i| {
            var mag: f64 = 0;
            const t = i / v;
            const j = i % v;
            for (0..h) |c| mag += @abs(@as(f64, fromBf16(xb[t * h + c])) * fromBf16(wb[j * h + c]));
            worst = @max(worst, @abs(@as(f64, p) - q) / mag);
        }
        try testing.expect(worst <= @as(f64, @floatFromInt(h)) * 1.2e-7);
    }
}
