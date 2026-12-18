//! NemoChonk's routed experts at prefill width, sorted by expert: the `T * top_k` (token, expert) pairs are ordered by
//! expert so the stock `gather_qmm` takes its sorted GEMM (`gather_qmm_rhs`: each expert's rows run as one tile set,
//! the expert read once per launch) instead of one gemv per pair (`gather_qmv`, every pair rereads its expert). The
//! results are put back in pair order and summed in slot order in f32, as `nemochonk_moe.expertsNative` sums them.
//!
//! The order is a stable counting sort by expert in three small AOT kernels whose only constants are the expert count
//! and top-k (one pipeline each for every prefill width): a per-block histogram, one scan to each block's start in
//! every expert's run, and the scatter of each pair to its run. A block of 256 pairs ranks a pair among its own
//! block's earlier pairs of the same expert, so pairs keep their order within an expert.
//!
//! Each pair's product is the same dot product with f32 sums, only tiled differently (k-blocks of 32 in the GEMM
//! against the gemv's lanes), so a row can differ from `expertsNative`'s by the f32 summation order before its BF16
//! rounding: about one BF16 ulp on the rare element that lands near a rounding midpoint.
const std = @import("std");
const api = @import("../tensor/api.zig");
const custom = @import("../tensor/metallib_custom.zig");
const Ops = @import("../mlx_ops.zig").Ops;
const Cache = @import("nemochonk_kcfg.zig").Cache;
const moe = @import("nemochonk_moe.zig");
const Arr = api.Arr;

/// Pairs a block (one threadgroup) ranks, and the most experts a histogram holds.
const block: c_int = 256;
pub const max_experts: c_int = 1024;

/// `counts [B, E]`: how many of block `b`'s pairs pick expert `e`.
pub const count_source: [:0]const u8 =
    \\constexpr int BS = 256;
    \\constexpr int E_CAP = 1024;
    \\threadgroup uint ids_tg[BS];
    \\threadgroup uint hist[E_CAP];
    \\const int P = ids_shape[0];
    \\const int tid = int(thread_index_in_threadgroup);
    \\const int b = int(threadgroup_position_in_grid.x);
    \\const int p = b * BS + tid;
    \\for (int e = tid; e < E; e += BS) hist[e] = 0u;
    \\const uint id = p < P ? ids[p] : 0xffffffffu;
    \\ids_tg[tid] = id;
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (p < P) {
    \\  bool first = true;
    \\  for (int j = 0; j < tid; ++j) if (ids_tg[j] == id) { first = false; break; }
    \\  if (first) {
    \\    uint c = 0u;
    \\    for (int j = tid; j < BS; ++j) c += ids_tg[j] == id ? 1u : 0u;
    \\    hist[id] = c;
    \\  }
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\for (int e = tid; e < E; e += BS) counts[size_t(b) * size_t(E) + size_t(e)] = hist[e];
;

/// `offsets [B, E]`: where block `b`'s pairs of expert `e` start in the sorted order (every lower expert's pairs, then
/// expert `e`'s pairs of the blocks before `b`). One threadgroup.
pub const scan_source: [:0]const u8 =
    \\constexpr int E_CAP = 1024;
    \\threadgroup uint base[E_CAP];
    \\const int nb = counts_shape[0];
    \\const int tid = int(thread_index_in_threadgroup);
    \\const int nt = int(threads_per_threadgroup.x);
    \\for (int e = tid; e < E; e += nt) {
    \\  uint run = 0u;
    \\  for (int b = 0; b < nb; ++b) run += counts[size_t(b) * size_t(E) + size_t(e)];
    \\  base[e] = run;
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (tid == 0) {
    \\  uint acc = 0u;
    \\  for (int e = 0; e < E; ++e) {
    \\    const uint c = base[e];
    \\    base[e] = acc;
    \\    acc += c;
    \\  }
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\for (int e = tid; e < E; e += nt) {
    \\  uint acc = base[e];
    \\  for (int b = 0; b < nb; ++b) {
    \\    const size_t i = size_t(b) * size_t(E) + size_t(e);
    \\    offsets[i] = acc;
    \\    acc += counts[i];
    \\  }
    \\}
;

/// Each pair to its place: `sorted [P]` the experts in order, `token [P]` the token each sorted pair reads (`p / K`),
/// `back [P]` each pair's sorted position.
pub const scatter_source: [:0]const u8 =
    \\constexpr int BS = 256;
    \\threadgroup uint ids_tg[BS];
    \\const int P = ids_shape[0];
    \\const int tid = int(thread_index_in_threadgroup);
    \\const int b = int(threadgroup_position_in_grid.x);
    \\const int p = b * BS + tid;
    \\const uint id = p < P ? ids[p] : 0xffffffffu;
    \\ids_tg[tid] = id;
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (p < P) {
    \\  uint r = 0u;
    \\  for (int j = 0; j < tid; ++j) r += ids_tg[j] == id ? 1u : 0u;
    \\  const uint pos = offsets[size_t(b) * size_t(E) + size_t(id)] + r;
    \\  sorted[pos] = id;
    \\  token[pos] = uint(p) / uint(K);
    \\  back[p] = pos;
    \\}
;

const u32_in: custom.TypeRef = .{ .fixed = .uint32 };

fn findInt(targs: []const custom.RuntimeTarg, name: []const u8) ?i32 {
    for (targs) |ta| if (std.mem.eql(u8, ta.name, name)) return switch (ta.value) {
        .int => |v| v,
        else => null,
    };
    return null;
}

fn expertsFit(targs: []const custom.RuntimeTarg) bool {
    const e = findInt(targs, "E") orelse return false;
    return e >= 1 and e <= max_experts;
}

fn scatterFit(targs: []const custom.RuntimeTarg) bool {
    return expertsFit(targs) and (findInt(targs, "K") orelse return false) >= 1;
}

pub const specs: []const custom.KernelSpec = &.{
    .{
        .name = "sushi_nemochonk_expert_count",
        .source = count_source,
        .inputs = &.{.{ .name = "ids", .ty = u32_in, .allow_i32_as_u32 = true }},
        .outputs = &.{.{ .name = "counts", .ty = u32_in }},
        .params = &.{.{ .name = "E", .kind = .fc_int }},
        .fc_filter = expertsFit,
    },
    .{
        .name = "sushi_nemochonk_expert_scan",
        .source = scan_source,
        .inputs = &.{.{ .name = "counts", .ty = u32_in }},
        .outputs = &.{.{ .name = "offsets", .ty = u32_in }},
        .params = &.{.{ .name = "E", .kind = .fc_int }},
        .fc_filter = expertsFit,
    },
    .{
        .name = "sushi_nemochonk_expert_scatter",
        .source = scatter_source,
        .inputs = &.{
            .{ .name = "ids", .ty = u32_in, .allow_i32_as_u32 = true },
            .{ .name = "offsets", .ty = u32_in },
        },
        .outputs = &.{
            .{ .name = "sorted", .ty = u32_in },
            .{ .name = "token", .ty = u32_in },
            .{ .name = "back", .ty = u32_in },
        },
        .params = &.{ .{ .name = "E", .kind = .fc_int }, .{ .name = "K", .kind = .fc_int } },
        .fc_filter = scatterFit,
    },
};

var count_kernel: ?api.Kernel = null;
var scan_kernel: ?api.Kernel = null;
var scatter_kernel: ?api.Kernel = null;
const Key = struct { pairs: c_int, e: c_int, k: c_int };
var count_cfgs: Cache(Key) = .{};
var scan_cfgs: Cache(Key) = .{};
var scatter_cfgs: Cache(Key) = .{};

fn blocksOf(pairs: c_int) c_int {
    return @divFloor(pairs + block - 1, block);
}

fn buildCount(k: Key) !*api.KernelConfig {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ blocksOf(k.pairs), k.e }, .uint32);
    cfg.grid = .{ blocksOf(k.pairs) * block, 1, 1 };
    cfg.group = .{ block, 1, 1 };
    try cfg.addTemplate("E", .{ .int = k.e });
    return cfg;
}

fn buildScan(k: Key) !*api.KernelConfig {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    const threads = @min(max_experts, 32 * @divFloor(k.e + 31, 32));
    try cfg.addOutput(&.{ blocksOf(k.pairs), k.e }, .uint32);
    cfg.grid = .{ threads, 1, 1 };
    cfg.group = .{ threads, 1, 1 };
    try cfg.addTemplate("E", .{ .int = k.e });
    return cfg;
}

fn buildScatter(k: Key) !*api.KernelConfig {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    inline for (0..3) |_| try cfg.addOutput(&.{k.pairs}, .uint32);
    cfg.grid = .{ blocksOf(k.pairs) * block, 1, 1 };
    cfg.group = .{ block, 1, 1 };
    try cfg.addTemplate("E", .{ .int = k.e });
    try cfg.addTemplate("K", .{ .int = k.k });
    return cfg;
}

pub const Order = struct {
    /// `[P]` the picked experts in ascending order, ties in pair order.
    sorted: Arr,
    /// `[P]` the token each sorted pair reads.
    token: Arr,
    /// `[P]` each pair's position in the sorted order.
    back: Arr,
};

/// The stable order by expert of the pairs `ids [P]` (`P = T * k`, pair `p` is token `p / k`'s slot `p % k`) over
/// `experts` experts. The caller frees the three arrays.
pub fn sortPairs(ids: Arr, experts: u32, k: u32) !Order {
    if (experts < 1 or experts > max_experts or k < 1 or api.getShape(ids).len != 1) return error.NemochonkExpertSortShape;
    if (count_kernel == null) count_kernel = try api.createKernel("sushi_nemochonk_expert_count", &.{"ids"}, &.{"counts"}, count_source, "", true, false);
    if (scan_kernel == null) scan_kernel = try api.createKernel("sushi_nemochonk_expert_scan", &.{"counts"}, &.{"offsets"}, scan_source, "", true, false);
    if (scatter_kernel == null) scatter_kernel = try api.createKernel("sushi_nemochonk_expert_scatter", &.{ "ids", "offsets" }, &.{ "sorted", "token", "back" }, scatter_source, "", true, false);
    const key: Key = .{ .pairs = api.getShape(ids)[0], .e = @intCast(experts), .k = @intCast(k) };
    const counts = try api.launch1(count_kernel.?, &.{ids}, try count_cfgs.get(key, buildCount));
    defer api.free(counts);
    const offsets = try api.launch1(scan_kernel.?, &.{counts}, try scan_cfgs.get(key, buildScan));
    defer api.free(offsets);
    const out = try api.launch3(scatter_kernel.?, &.{ ids, offsets }, try scatter_cfgs.get(key, buildScatter));
    return .{ .sorted = out[0], .token = out[1], .back = out[2] };
}

/// `sum_j weights[t, j] * w2[e_tj](relu2(w1[e_tj] latent[t]))` as f32 `[T, L]`, `expertsNative`'s contract, with the
/// pairs sorted by expert for the sorted `gather_qmm`.
pub fn expertsSorted(o: *Ops, g: moe.Geometry, b: moe.Bank, latent: Arr, picks: Arr, weights: Arr) !Arr {
    const t = api.getShape(latent)[0];
    const l = api.getShape(latent)[1];
    const k: c_int = @intCast(g.top_k);
    const pairs = t * k;
    const ord = try sortPairs(try o.reshape(try o.contiguous(picks), &.{pairs}), g.experts, g.top_k);
    const sorted_ids = try o.own(ord.sorted);
    const token = try o.own(ord.token);
    const back = try o.own(ord.back);
    const x = try o.reshape(try o.take(latent, token, 0), &.{ pairs, 1, l });
    const h = try o.own(try api.gatherQmm(x, b.w1, b.s1, api.none, api.none, sorted_ids, .mxfp4, true));
    const a = try moe.relu2(o, h, g.clamp);
    const y = try o.own(try api.gatherQmm(a, b.w2, b.s2, api.none, api.none, sorted_ids, .mxfp4, true));
    const yk = try o.cast(try o.reshape(try o.take(try o.reshape(y, &.{ pairs, l }), back, 0), &.{ t, k, l }), .float32);
    const wk = try o.reshape(weights, &.{ t, k, 1 });
    return o.reduce(try o.binary(.mul, yk, wk), 1, false, false);
}

const testing = std.testing;

fn bf16Round(v: f32) f32 {
    const bits: u32 = @bitCast(v);
    return @bitCast((bits +% 0x7fff +% ((bits >> 16) & 1)) & 0xffff0000);
}

test "nemochonk experts: sorted prefill experts equal the per-pair gemv rows within the BF16 rounding of their sums" {
    try api.requireGpu();
    const a = testing.allocator;
    // 16 experts, top-4, 64 tokens: 256 pairs, 16 a expert, so the sorted GEMM engages (pairs >= 16, pairs / E >= 4).
    const e_n = 16;
    const inter = 256;
    const lat = 128;
    const t_n = 64;
    const k_n = 4;
    var prng = std.Random.DefaultPrng.init(41);
    const rnd = prng.random();
    const w1c = try a.alloc(u8, e_n * inter * lat / 2);
    defer a.free(w1c);
    const w2c = try a.alloc(u8, e_n * lat * inter / 2);
    defer a.free(w2c);
    const s1 = try a.alloc(u8, e_n * inter * lat / 32);
    defer a.free(s1);
    const s2 = try a.alloc(u8, e_n * lat * inter / 32);
    defer a.free(s2);
    rnd.bytes(w1c);
    rnd.bytes(w2c);
    for (s1) |*v| v.* = 118 + rnd.uintLessThan(u8, 6);
    for (s2) |*v| v.* = 118 + rnd.uintLessThan(u8, 6);
    var x: [t_n * lat]u16 = undefined;
    for (&x) |*v| v.* = @intCast(@as(u32, @bitCast(bf16Round(rnd.floatNorm(f32)))) >> 16);
    var picks: [t_n * k_n]u32 = undefined;
    var wts: [t_n * k_n]f32 = undefined;
    for (0..t_n) |t| {
        // Distinct experts a token, skewed toward the low ids so the runs differ in length.
        var used: [e_n]bool = @splat(false);
        for (0..k_n) |j| {
            var e = @min(rnd.uintLessThan(u32, e_n), rnd.uintLessThan(u32, e_n));
            while (used[e]) e = (e + 1) % e_n;
            used[e] = true;
            picks[t * k_n + j] = e;
            wts[t * k_n + j] = 0.25 + rnd.float(f32);
        }
    }
    const b: moe.Bank = .{
        .w1 = try api.newData(w1c.ptr, &.{ e_n, inter, lat / 8 }, .uint32),
        .s1 = try api.newData(s1.ptr, &.{ e_n, inter, lat / 32 }, .uint8),
        .w2 = try api.newData(w2c.ptr, &.{ e_n, lat, inter / 8 }, .uint32),
        .s2 = try api.newData(s2.ptr, &.{ e_n, lat, inter / 32 }, .uint8),
    };
    defer inline for (.{ b.w1, b.s1, b.w2, b.s2 }) |arr| api.free(arr);
    const xa = try api.newData(&x, &.{ t_n, lat }, .bfloat16);
    defer api.free(xa);
    const pa = try api.newData(&picks, &.{ t_n, k_n }, .uint32);
    defer api.free(pa);
    const wa = try api.newData(&wts, &.{ t_n, k_n }, .float32);
    defer api.free(wa);
    const was_en = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_en);
    const stream = api.stream();
    const scope = api.enter(stream);
    defer scope.end();
    var o: Ops = .{ .s = stream };
    defer o.deinit();
    const g: moe.Geometry = .{ .experts = e_n, .top_k = k_n, .routed_scale = 1, .clamp = 16, .eps = 1e-5 };
    const want = try moe.expertsNative(&o, g, b, xa, pa, wa);
    const got = try expertsSorted(&o, g, b, xa, pa, wa);
    try api.eval(want);
    try api.eval(got);
    const wv = try api.data(f32, want);
    const gv = try api.data(f32, got);
    try testing.expectEqual(wv.len, gv.len);
    var differ: usize = 0;
    var worst: f32 = 0;
    var top: f32 = 0;
    for (wv) |p| top = @max(top, @abs(p));
    for (wv, gv) |p, q| {
        worst = @max(worst, @abs(p - q));
        if (p != q) differ += 1;
    }
    // A slot's BF16 product moves at most an ulp, and only where its f32 sum sits at a rounding midpoint: rare elements.
    try testing.expect(worst <= top / 256);
    try testing.expect(differ * 64 <= wv.len);
}

test "nemochonk experts: the counting sort is the stable order by expert, with each sorted pair's token and the way back" {
    try api.requireGpu();
    const a = testing.allocator;
    const was_en = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_en);
    const stream = api.stream();
    const scope = api.enter(stream);
    defer scope.end();
    var prng = std.Random.DefaultPrng.init(5);
    const rnd = prng.random();
    // Release experts and top-k over block-crossing widths (one pair, a partial block, several blocks), and the tiny's.
    for ([_][3]u32{ .{ 512, 10, 1 }, .{ 512, 10, 25 }, .{ 512, 10, 77 }, .{ 512, 10, 2048 }, .{ 8, 2, 13 } }) |c| {
        const e_n = c[0];
        const k = c[1];
        const p = c[1] * c[2];
        const ids = try a.alloc(u32, p);
        defer a.free(ids);
        // Skewed picks so runs differ in length and some experts are absent.
        for (ids) |*v| v.* = @min(rnd.uintLessThan(u32, e_n), rnd.uintLessThan(u32, e_n));
        const arr = try api.newData(ids.ptr, &.{@intCast(p)}, .uint32);
        defer api.free(arr);
        const ord = try sortPairs(arr, e_n, k);
        defer inline for (.{ ord.sorted, ord.token, ord.back }) |x| api.free(x);
        try api.eval(ord.back);
        const sorted = try api.data(u32, ord.sorted);
        const token = try api.data(u32, ord.token);
        const back = try api.data(u32, ord.back);
        const want = try a.alloc(u32, p);
        defer a.free(want);
        for (want, 0..) |*v, i| v.* = @intCast(i);
        std.sort.insertion(u32, want, ids, struct {
            fn lt(keys: []const u32, x: u32, y: u32) bool {
                return keys[x] < keys[y];
            }
        }.lt);
        for (want, 0..) |pair, pos| {
            try testing.expectEqual(ids[pair], sorted[pos]);
            try testing.expectEqual(pair / k, token[pos]);
            try testing.expectEqual(@as(u32, @intCast(pos)), back[pair]);
        }
    }
}
