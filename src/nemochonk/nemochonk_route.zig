//! NemoChonk MoE router kernel: f32 sigmoid scores, a selection-only bias in score or logit space, top-k with ties
//! broken by ascending expert id, then `weights = scores / sum(scores) * routed_scale` (the reference's
//! `sigmoid_bias_routing`: no epsilon in the denominator).
const std = @import("std");
const api = @import("../tensor/api.zig");
const metal_keys = @import("../metal_keys.zig");
const Arr = api.Arr;
const Cache = @import("nemochonk_kcfg.zig").Cache;
const custom = @import("../tensor/metallib_custom.zig");

pub const max_experts: c_int = 1024;
pub const max_k: c_int = 32;

const bar = "threadgroup_barrier(metal::mem_flags::mem_threadgroup);\n";

pub const header: [:0]const u8 = metal_keys.HEADER ++
    \\inline ulong nemochonk_sg_shuffle(ulong v, ushort l) {
    \\  return (ulong(metal::simd_shuffle(uint(v >> 32), l)) << 32) | ulong(metal::simd_shuffle(uint(v), l));
    \\}
    \\inline ulong nemochonk_sg_xor(ulong v, ushort j) {
    \\  return (ulong(metal::simd_shuffle_xor(uint(v >> 32), j)) << 32) | ulong(metal::simd_shuffle_xor(uint(v), j));
    \\}
    \\inline ulong nemochonk_sg_sort32(ulong key, uint lane) {
    \\  #pragma clang loop unroll(full)
    \\  for (uint k = 2; k <= 32; k <<= 1) {
    \\    #pragma clang loop unroll(full)
    \\    for (uint j = k >> 1; j > 0; j >>= 1) {
    \\      ulong other = nemochonk_sg_xor(key, ushort(j));
    \\      key = (((lane & j) == 0) == ((lane & k) == 0)) ? metal::min(key, other) : metal::max(key, other);
    \\    }
    \\  }
    \\  return key;
    \\}
    \\inline ulong nemochonk_sg_merge32(ulong key, uint lane) {
    \\  #pragma clang loop unroll(full)
    \\  for (uint j = 16; j > 0; j >>= 1) {
    \\    ulong other = nemochonk_sg_xor(key, ushort(j));
    \\    key = ((lane & j) == 0) ? metal::min(key, other) : metal::max(key, other);
    \\  }
    \\  return key;
    \\}
    \\inline ulong nemochonk_sg_best16_of4(threadgroup const ulong* lists, uint lane) {
    \\  ulong a = nemochonk_sg_merge32(lane < 16 ? lists[lane] : lists[16 + (31 - lane)], lane);
    \\  ulong b = nemochonk_sg_merge32(lane < 16 ? lists[32 + lane] : lists[48 + (31 - lane)], lane);
    \\  ulong b_rev = nemochonk_sg_shuffle(b, ushort(31 - lane));
    \\  return nemochonk_sg_merge32(lane < 16 ? a : b_rev, lane);
    \\}
;

const head =
    \\#pragma clang fp contract(off)
    \\const uint i = thread_position_in_threadgroup.x;
    \\const uint row = threadgroup_position_in_grid.y;
    \\const uint lane = i & 31u;
    \\#ifdef SUSHI_METALLIB
    \\threadgroup float sc[1024];
    \\threadgroup ulong keys[1024];
    \\threadgroup ulong cand[256];
    \\threadgroup ulong cand2[64];
    \\threadgroup uint picked_id[32];
    \\#else
    \\threadgroup float sc[E];
    \\threadgroup ulong keys[(N > 32 && !FAST) ? N : 1];
    \\threadgroup ulong cand[FAST ? 256 : 1];
    \\threadgroup ulong cand2[FAST ? 64 : 1];
    \\threadgroup uint picked_id[FAST ? 1 : K];
    \\#endif
    \\threadgroup float total[1];
    \\ulong key = ~0ul;
    \\if (i < uint(E)) {
    \\  const float x = logits[size_t(row) * size_t(E) + size_t(i)];
    \\  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    \\  const float s = (x < 0.0f) ? y : (1.0f - y);
    \\#ifdef SUSHI_METALLIB
    \\  const float b = sushi_fc_ld(bias, i, TB_DT);
    \\#else
    \\  const float b = static_cast<float>(bias[i]);
    \\#endif
    \\  const float biased = (LOGIT_BIAS ? x : s) + b;
    \\  sc[i] = s;
    \\  const uint hi = sushi_float_key_nan_high(-biased);
    \\  key = (ulong(hi) << 32) | ulong(i);
    \\}
    \\if (FAST) {
    \\
;

const fast_body =
    \\key = nemochonk_sg_sort32(key, lane);
    \\if (lane < 16u) cand[(i >> 5) * 16u + lane] = key;
    \\
++ bar ++
    \\if ((i >> 5) < 4u) {
    \\  ulong best = nemochonk_sg_best16_of4(cand + (i >> 5) * 64u, lane);
    \\  if (lane < 16u) cand2[(i >> 5) * 16u + lane] = best;
    \\}
    \\
++ bar ++
    \\if ((i >> 5) == 0u) {
    \\  const uint e = uint(nemochonk_sg_best16_of4(cand2, lane));
    \\  float t = 0.0f;
    \\  for (int r = 0; r < K; ++r) t = t + sc[metal::simd_shuffle(e, ushort(r))];
    \\  const float denom = NORM ? t : 1.0f;
    \\  if (lane < uint(K)) {
    \\    const size_t out_i = size_t(row) * size_t(K) + size_t(lane);
    \\    picks[out_i] = e;
    \\    weights[out_i] = (sc[e] / denom) * as_type<float>(SCALE);
    \\    if (MAP) slots[out_i] = static_cast<uint>(map[e]);
    \\  }
    \\}
    \\
;

const full_sort =
    \\} else {
    \\for (uint k = 2u; k <= uint(N); k <<= 1) {
    \\  for (uint j = k >> 1; j > 0u; j >>= 1) {
    \\    ulong other;
    \\    if (j < 32u) {
    \\      other = nemochonk_sg_xor(key, ushort(j));
    \\    } else {
    \\      keys[i] = key;
    \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\      other = keys[i ^ j];
    \\      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    }
    \\    const bool low = (i & j) == 0u;
    \\    const bool up = (i & k) == 0u;
    \\    key = (low == up) ? metal::min(key, other) : metal::max(key, other);
    \\  }
    \\}
    \\if (i < uint(K)) picked_id[i] = uint(key);
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (i == 0u) {
    \\  float t = 0.0f;
    \\  for (int r = 0; r < K; ++r) t = t + sc[picked_id[r]];
    \\  total[0] = NORM ? t : 1.0f;
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (i < uint(K)) {
    \\  const uint e = picked_id[i];
    \\  const size_t out_i = size_t(row) * size_t(K) + size_t(i);
    \\  picks[out_i] = e;
    \\  weights[out_i] = (sc[e] / total[0]) * as_type<float>(SCALE);
    \\  if (MAP) slots[out_i] = static_cast<uint>(map[e]);
    \\}
    \\}
;

pub const source: [:0]const u8 = head ++ fast_body ++ full_sort;

var kernel: ?api.Kernel = null;

fn getKernel() !api.Kernel {
    if (kernel) |k| return k;
    const k = try api.createKernel("sushi_nemochonk_route", &.{ "logits", "bias", "map" }, &.{ "picks", "weights", "slots" }, source, header, true, false);
    kernel = k;
    return k;
}

pub fn fastPath(e: c_int, k: c_int) bool {
    return e > 256 and e <= 512 and k <= 16;
}

pub fn applies(s: api.Stream, logits: Arr, bias: Arr, k: c_int) bool {
    const sh = api.getShape(logits);
    const bd = api.dtype(bias);
    return api.streamIsGpu(s) and sh.len == 2 and sh[0] >= 1 and api.dtype(logits) == .float32 and
        k >= 1 and k <= max_k and k <= sh[1] and sh[1] <= max_experts and
        api.size(bias) == @as(usize, @intCast(sh[1])) and (bd == .float32 or bd == .bfloat16);
}

const Key = struct { t: c_int, e: c_int, k: c_int, map: bool, fast: bool, norm: bool, logit_bias: bool, scale: c_int };
var cfgs: Cache(Key) = .{};

fn build(key: Key) !*api.KernelConfig {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    for ([_]api.Dtype{ .uint32, .float32, .uint32 }) |dt| {
        try cfg.addOutput(&.{ key.t, key.k }, dt);
    }
    const tg: c_int = @intCast(@max(32, std.math.ceilPowerOfTwoAssert(u32, @intCast(key.e))));
    cfg.grid = .{ tg, key.t, 1 };
    cfg.group = .{ tg, 1, 1 };
    try cfg.addTemplate("E", .{ .int = key.e });
    try cfg.addTemplate("N", .{ .int = tg });
    try cfg.addTemplate("K", .{ .int = key.k });
    try cfg.addTemplate("MAP", .{ .boolean = key.map });
    try cfg.addTemplate("FAST", .{ .boolean = key.fast });
    try cfg.addTemplate("NORM", .{ .boolean = key.norm });
    try cfg.addTemplate("LOGIT_BIAS", .{ .boolean = key.logit_bias });
    try cfg.addTemplate("SCALE", .{ .int = key.scale });
    return cfg;
}

pub const Picked = struct {
    picks: Arr,
    weights: Arr,
    slots: ?Arr,

    pub fn deinit(self: Picked) void {
        api.free(self.picks);
        api.free(self.weights);
        if (self.slots) |sl| api.free(sl);
    }
};

/// Selects top-`k` experts per row of `logits [T, E]` F32 with selection-only `bias [E]`.
pub fn pick(logits: Arr, bias: Arr, k: c_int, renormalize: bool, logit_bias: bool, scale: f32, map: ?Arr) !Picked {
    const sh = api.getShape(logits);
    const t = sh[0];
    const e = sh[1];
    if (t < 1 or e < 1 or e > max_experts or k < 1 or k > max_k or k > e) return error.NemochonkRouteBounds;
    const fast = fastPath(e, k);
    const kern = try getKernel();
    const cfg = try cfgs.get(.{
        .t = t,
        .e = e,
        .k = k,
        .map = map != null,
        .fast = fast,
        .norm = renormalize,
        .logit_bias = logit_bias,
        .scale = @bitCast(scale),
    }, build);
    const out = try api.launch3(kern, &.{ logits, bias, map orelse bias }, cfg);
    if (map == null) api.free(out[2]);
    return .{ .picks = out[0], .weights = out[1], .slots = if (map != null) out[2] else null };
}

const f32_bf16: []const custom.Dtype = &.{ .float32, .bfloat16 };
const map_dts: []const custom.Dtype = &.{ .int32, .uint32, .float32, .bfloat16 };

fn findInt(targs: []const custom.RuntimeTarg, name: []const u8) ?i32 {
    for (targs) |ta| if (std.mem.eql(u8, ta.name, name)) return switch (ta.value) {
        .int => |v| v,
        .boolean => |b| @intFromBool(b),
        .dtype => null,
    };
    return null;
}

fn fcFilter(targs: []const custom.RuntimeTarg) bool {
    const fast = findInt(targs, "FAST") orelse return false;
    const e = findInt(targs, "E") orelse return false;
    const n = findInt(targs, "N") orelse return false;
    const k = findInt(targs, "K") orelse return false;
    if (e < 1 or e > 1024 or k < 1 or k > 32 or k > e) return false;
    if (n < 32 or n > 1024 or (n & (n - 1)) != 0 or n < e) return false;
    if (fast != 0) return e > 256 and e <= 512 and n == 512 and k <= 16;
    return true;
}

pub const specs: []const custom.KernelSpec = &.{.{
    .name = "sushi_nemochonk_route",
    .header = header,
    .source = source,
    .inputs = &.{
        .{ .name = "logits", .ty = .{ .fixed = .float32 } },
        .{ .name = "bias", .ty = .{ .param = "TB" } },
        .{ .name = "map", .ty = .{ .param = "TM" } },
    },
    .outputs = &.{
        .{ .name = "picks", .ty = .{ .fixed = .uint32 } },
        .{ .name = "weights", .ty = .{ .fixed = .float32 } },
        .{ .name = "slots", .ty = .{ .fixed = .uint32 } },
    },
    .params = &.{
        .{ .name = "TB", .kind = .fc_io_dtype, .dtypes = f32_bf16 },
        .{ .name = "TM", .kind = .io_dtype, .dtypes = map_dts },
        .{ .name = "E", .kind = .fc_int },
        .{ .name = "N", .kind = .fc_int },
        .{ .name = "K", .kind = .fc_int },
        .{ .name = "MAP", .kind = .fc_bool },
        .{ .name = "FAST", .kind = .fc_bool },
        .{ .name = "NORM", .kind = .fc_bool },
        .{ .name = "LOGIT_BIAS", .kind = .fc_bool },
        .{ .name = "SCALE", .kind = .fc_int },
    },
    .fc_filter = fcFilter,
}};

const testing = std.testing;

test "nemochonk route: release 512 experts top-10 (fast path) and tiny 8 top-2 match the reference routing" {
    try api.requireGpu();
    const cases = [_]struct { e: c_int, k: c_int, t: c_int, logit: bool }{
        .{ .e = 512, .k = 10, .t = 4, .logit = false },
        .{ .e = 8, .k = 2, .t = 5, .logit = false },
        .{ .e = 8, .k = 2, .t = 3, .logit = true },
    };
    for (cases, 0..) |c, ci| {
        const eu: usize = @intCast(c.e);
        const ku: usize = @intCast(c.k);
        const tu: usize = @intCast(c.t);
        const lg = try testing.allocator.alloc(f32, tu * eu);
        defer testing.allocator.free(lg);
        const bs = try testing.allocator.alloc(f32, eu);
        defer testing.allocator.free(bs);
        var prng = std.Random.DefaultPrng.init(ci + 100);
        for (lg) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 2.0);
        for (bs) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.25);
        const logits = try api.newData(lg.ptr, &.{ c.t, c.e }, .float32);
        defer api.free(logits);
        const bias = try api.newData(bs.ptr, &.{c.e}, .float32);
        defer api.free(bias);
        const got = try pick(logits, bias, c.k, true, c.logit, 3.16, null);
        defer got.deinit();
        try api.evalAll(&.{ got.picks, got.weights });
        const got_ids = (try api.data(u32, got.picks))[0 .. tu * ku];
        const got_w = (try api.data(f32, got.weights))[0 .. tu * ku];
        const Pair = struct { key: f32, score: f32, idx: u32 };
        const pairs = try testing.allocator.alloc(Pair, eu);
        defer testing.allocator.free(pairs);
        for (0..tu) |r| {
            for (0..eu) |i| {
                const x = lg[r * eu + i];
                const sig: f32 = 1.0 / (1.0 + @exp(-x));
                pairs[i] = .{ .key = (if (c.logit) x else sig) + bs[i], .score = sig, .idx = @intCast(i) };
            }
            std.mem.sort(Pair, pairs, {}, struct {
                fn lt(_: void, a: Pair, b: Pair) bool {
                    return a.key > b.key or (a.key == b.key and a.idx < b.idx);
                }
            }.lt);
            var sum: f32 = 0;
            for (0..ku) |j| sum += pairs[j].score;
            for (0..ku) |j| {
                try testing.expectEqual(pairs[j].idx, got_ids[r * ku + j]);
                try testing.expectApproxEqAbs(pairs[j].score / sum * 3.16, got_w[r * ku + j], 1e-5);
            }
        }
    }
}
