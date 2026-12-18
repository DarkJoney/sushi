//! NemoChonk's FP8-grid projections served from MXFP8 storage: `w [N, K]` e4m3 codes and `scales [N, K / 32]` UE8M0
//! exponents (`2^(s - 127)`, `s` in 1..254), the weight being `code * 2^(s - 127)` exactly as the snapped BF16 weight
//! the reference serves (`fp8_grid.snapSpan`). Decode and verify rows (1..4) take a gemv that reads each code once and
//! decodes it to that exact value inside `nemochonk_moe.rows_source`'s fma order, so a row's bits equal the BF16 rows
//! kernel's on the snapped weight. Wider inputs dequantize the weight to that BF16 weight for the BF16 product.
const std = @import("std");
const api = @import("../tensor/api.zig");
const custom = @import("../tensor/metallib_custom.zig");
const dsa_kernels = @import("nemochonk_dsa_kernels.zig");
const Cache = @import("nemochonk_kcfg.zig").Cache;
const Arr = api.Arr;

/// Rows the gemv takes: `nemochonk_moe.verify_rows_max`.
pub const rows_max: c_int = 4;

/// `out [R, N] bf16 = x [R, K] bf16 @ (codes * scale) [N, K] ^T`: `nemochonk_moe.rows_source` with each lane's 8
/// columns (one 32-column scale block) read as 8 code bytes and one exponent byte.
pub const rows_source: [:0]const u8 =
    \\using B4 = metal::vec<bfloat16_t, 4>;
    \\constexpr int MAX_ROWS = 4;
    \\constexpr int TM = 4;
    \\constexpr int NSG = 4;
    \\constexpr int BLOCK = 32 * 8;
    \\const int K = x_shape[1];
    \\const int N = w_shape[0];
    \\const int KB = K / 32;
    \\const uint lane = thread_index_in_simdgroup;
    \\const int n0 = (int(threadgroup_position_in_grid.x) * NSG + int(simdgroup_index_in_threadgroup)) * TM;
    \\if (n0 >= N) return;
    \\float acc[MAX_ROWS][TM];
    \\#pragma clang loop unroll(full)
    \\for (int t = 0; t < MAX_ROWS; ++t) {
    \\  #pragma clang loop unroll(full)
    \\  for (int m = 0; m < TM; ++m) acc[t][m] = 0.0f;
    \\}
    \\const device uint8_t* wr[TM];
    \\const device uint8_t* sr[TM];
    \\#pragma clang loop unroll(full)
    \\for (int m = 0; m < TM; ++m) {
    \\  const size_t row = size_t(metal::min(n0 + m, N - 1));
    \\  wr[m] = w + row * size_t(K);
    \\  sr[m] = scales + row * size_t(KB);
    \\}
    \\for (int c = int(lane) * 8; c < K; c += BLOCK) {
    \\  float4 xa[MAX_ROWS], xb[MAX_ROWS];
    \\  #pragma clang loop unroll(full)
    \\  for (int t = 0; t < MAX_ROWS; ++t) {
    \\    if (t >= ROWS) break;
    \\    const device bfloat16_t* xr = x + size_t(t) * size_t(K) + size_t(c);
    \\    xa[t] = float4(*(const device B4*)xr);
    \\    xb[t] = float4(*(const device B4*)(xr + 4));
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int m = 0; m < TM; ++m) {
    \\    const uint2 cw = *(const device uint2*)(wr[m] + c);
    \\    const float sc = as_type<float>(uint(sr[m][c / 32]) << 23);
    \\    const float4 wa = float4(nemochonk_e4m3_f32(uint8_t(cw.x & 0xFFu)), nemochonk_e4m3_f32(uint8_t((cw.x >> 8) & 0xFFu)),
    \\                             nemochonk_e4m3_f32(uint8_t((cw.x >> 16) & 0xFFu)), nemochonk_e4m3_f32(uint8_t(cw.x >> 24))) * sc;
    \\    const float4 wb = float4(nemochonk_e4m3_f32(uint8_t(cw.y & 0xFFu)), nemochonk_e4m3_f32(uint8_t((cw.y >> 8) & 0xFFu)),
    \\                             nemochonk_e4m3_f32(uint8_t((cw.y >> 16) & 0xFFu)), nemochonk_e4m3_f32(uint8_t(cw.y >> 24))) * sc;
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
    \\    if (lane == 0u && n0 + m < N) out[size_t(t) * size_t(N) + size_t(n0 + m)] = bfloat16_t(s);
    \\  }
    \\}
;

/// The weight as BF16 `[N, K]`, each `code * 2^(s - 127)` (exact in BF16): a thread takes 8 codes of one scale block,
/// adjacent threads adjacent codes.
pub const dequant_source: [:0]const u8 =
    \\using B8 = metal::vec<bfloat16_t, 8>;
    \\const int K = w_shape[1];
    \\const size_t at = size_t(thread_position_in_grid.y) * size_t(K) + size_t(thread_position_in_grid.x) * 8u;
    \\if (int(thread_position_in_grid.x) * 8 >= K) return;
    \\const uint2 cw = *(const device uint2*)(w + at);
    \\const float sc = as_type<float>(uint(scales[at / 32u]) << 23);
    \\B8 o;
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < 4; ++i) {
    \\  o[i] = bfloat16_t(nemochonk_e4m3_f32(uint8_t((cw.x >> (8 * i)) & 0xFFu)) * sc);
    \\  o[i + 4] = bfloat16_t(nemochonk_e4m3_f32(uint8_t((cw.y >> (8 * i)) & 0xFFu)) * sc);
    \\}
    \\*(device B8*)(out + at) = o;
;

const u8_ty: custom.TypeRef = .{ .fixed = .uint8 };
const bf16_ty: custom.TypeRef = .{ .fixed = .bfloat16 };

pub const specs: []const custom.KernelSpec = &.{ .{
    .name = "sushi_nemochonk_fp8_rows",
    .header = dsa_kernels.E4M3_HEADER,
    .source = rows_source,
    .inputs = &.{ .{ .name = "x", .ty = bf16_ty }, .{ .name = "w", .ty = u8_ty }, .{ .name = "scales", .ty = u8_ty } },
    .outputs = &.{.{ .name = "out", .ty = bf16_ty }},
    .params = &.{.{ .name = "ROWS", .kind = .fc_int, .ints = &.{ 1, 2, 3, 4 } }},
}, .{
    .name = "sushi_nemochonk_fp8_dequant",
    .header = dsa_kernels.E4M3_HEADER,
    .source = dequant_source,
    .inputs = &.{ .{ .name = "w", .ty = u8_ty }, .{ .name = "scales", .ty = u8_ty } },
    .outputs = &.{.{ .name = "out", .ty = bf16_ty }},
} };

/// Whether `w [N, K]` u8 and `scales [N, K / 32]` u8 are an MXFP8 weight the kernels take.
pub fn isWeight(w: Arr, scales: Arr) bool {
    const ws = api.getShape(w);
    const ss = api.getShape(scales);
    return ws.len == 2 and ss.len == 2 and api.dtype(w) == .uint8 and api.dtype(scales) == .uint8 and
        @rem(ws[1], 32) == 0 and ss[0] == ws[0] and ss[1] * 32 == ws[1];
}

/// Whether `rows` takes `x`: 1 to `rows_max` bf16 rows of the weight's width. Decided by the row count's range and
/// the weight alone, so a decode row and a verify row take the same arm.
pub fn rowsApply(x: Arr, w: Arr) bool {
    const xs = api.getShape(x);
    return xs.len == 2 and xs[0] >= 1 and xs[0] <= rows_max and xs[1] == api.getShape(w)[1] and api.dtype(x) == .bfloat16;
}

var rows_kernel: ?api.Kernel = null;
const RowsKey = struct { rows: c_int, n: c_int, k: c_int };
var rows_cfgs: Cache(RowsKey) = .{};
const rows_tm: c_int = 4;
const rows_nsg: c_int = 4;

fn buildRows(k: RowsKey) !*api.KernelConfig {
    const per_group = rows_tm * rows_nsg;
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.rows, k.n }, .bfloat16);
    cfg.grid = .{ @divFloor(k.n + per_group - 1, per_group) * 32 * rows_nsg, 1, 1 };
    cfg.group = .{ 32 * rows_nsg, 1, 1 };
    try cfg.addTemplate("ROWS", .{ .int = k.rows });
    return cfg;
}

/// `x @ (w, scales)^T` as BF16 `[T, N]` in one launch, a row's bits its one-row bits. Caller frees.
pub fn rows(x: Arr, w: Arr, scales: Arr) !Arr {
    if (!isWeight(w, scales) or !rowsApply(x, w)) return error.NemochonkFp8Shape;
    if (rows_kernel == null) rows_kernel = try api.createKernel("sushi_nemochonk_fp8_rows", &.{ "x", "w", "scales" }, &.{"out"}, rows_source, dsa_kernels.E4M3_HEADER, true, false);
    const xs = api.getShape(x);
    const cfg = try rows_cfgs.get(.{ .rows = xs[0], .n = api.getShape(w)[0], .k = xs[1] }, buildRows);
    return api.launch1(rows_kernel.?, &.{ x, w, scales }, cfg);
}

var dequant_kernel: ?api.Kernel = null;
const DequantKey = struct { n: c_int, k: c_int };
var dequant_cfgs: Cache(DequantKey) = .{};

fn buildDequant(k: DequantKey) !*api.KernelConfig {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.n, k.k }, .bfloat16);
    const q8 = @divExact(k.k, 8);
    cfg.grid = .{ q8, k.n, 1 };
    cfg.group = .{ @min(q8, 256), 1, 1 };
    return cfg;
}

/// The weight as BF16 `[N, K]` (the snapped BF16 weight bit for bit). Caller frees.
pub fn dequant(w: Arr, scales: Arr) !Arr {
    if (!isWeight(w, scales)) return error.NemochonkFp8Shape;
    if (dequant_kernel == null) dequant_kernel = try api.createKernel("sushi_nemochonk_fp8_dequant", &.{ "w", "scales" }, &.{"out"}, dequant_source, dsa_kernels.E4M3_HEADER, true, false);
    const ws = api.getShape(w);
    const cfg = try dequant_cfgs.get(.{ .n = ws[0], .k = ws[1] }, buildDequant);
    return api.launch1(dequant_kernel.?, &.{ w, scales }, cfg);
}

/// Makes the gemv's four row-count pipelines and the dequant's before a load seals.
pub fn warm() !void {
    const w = try api.zeros(&.{ 8, 32 }, .uint8);
    defer api.free(w);
    const s = try api.zeros(&.{ 8, 1 }, .uint8);
    defer api.free(s);
    var r: c_int = 1;
    while (r <= rows_max) : (r += 1) {
        const x = try api.zeros(&.{ r, 32 }, .bfloat16);
        defer api.free(x);
        const y = try rows(x, w, s);
        defer api.free(y);
        try api.eval(y);
    }
    const d = try dequant(w, s);
    defer api.free(d);
    try api.eval(d);
}

const testing = std.testing;
const fp8_grid = @import("../fp8_grid.zig");

test "nemochonk fp8mm: MXFP8 rows equal the BF16 rows kernel on the snapped weight bit for bit and meet an f64 oracle; the dequant is the snapped weight" {
    try api.requireGpu();
    const moe = @import("nemochonk_moe.zig");
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(29);
    const rnd = prng.random();
    for ([_][2]c_int{ .{ 100, 3072 }, .{ 48, 4096 }, .{ 7, 32 } }) |shape| {
        const n: usize = @intCast(shape[0]);
        const k: usize = @intCast(shape[1]);
        const codes = try a.alloc(u8, n * k);
        defer a.free(codes);
        const exps = try a.alloc(u8, n * k / 32);
        defer a.free(exps);
        const wbf = try a.alloc(u16, n * k);
        defer a.free(wbf);
        const wf = try a.alloc(f32, n * k);
        defer a.free(wf);
        for (exps) |*e| e.* = 115 + rnd.uintLessThan(u8, 12);
        for (codes, 0..) |*c, i| {
            c.* = rnd.int(u8);
            if (c.* & 0x7F == 0x7F) c.* ^= 1;
            const v = (try fp8_grid.decode(c.*)) * @as(f32, @bitCast(@as(u32, exps[i / 32]) << 23));
            wf[i] = v;
            wbf[i] = @intCast(@as(u32, @bitCast(v)) >> 16);
        }
        const w8 = try api.newData(codes.ptr, &.{ @intCast(n), @intCast(k) }, .uint8);
        defer api.free(w8);
        const s8 = try api.newData(exps.ptr, &.{ @intCast(n), @intCast(k / 32) }, .uint8);
        defer api.free(s8);
        const wb = try api.newData(wbf.ptr, &.{ @intCast(n), @intCast(k) }, .bfloat16);
        defer api.free(wb);
        const deq = try dequant(w8, s8);
        defer api.free(deq);
        try testing.expectEqualSlices(u16, wbf, try api.data(u16, deq));

        for ([_]c_int{ 1, 2, 3, 4 }) |t| {
            const tu: usize = @intCast(t);
            const xh = try a.alloc(u16, tu * k);
            defer a.free(xh);
            for (xh) |*v| v.* = @intCast(@as(u32, @bitCast(rnd.floatNorm(f32))) >> 16);
            const x = try api.newData(xh.ptr, &.{ t, @intCast(k) }, .bfloat16);
            defer api.free(x);
            const got = try rows(x, w8, s8);
            defer api.free(got);
            const g = try api.data(u16, got);
            const ref = try moe.rowsLinear(x, wb);
            defer api.free(ref);
            try testing.expectEqualSlices(u16, try api.data(u16, ref), g);
            for (0..tu) |r| for (0..n) |o| {
                var want: f64 = 0;
                var mag: f64 = 0;
                for (0..k) |c| {
                    const p = @as(f64, @as(f32, @bitCast(@as(u32, xh[r * k + c]) << 16))) * wf[o * k + c];
                    want += p;
                    mag += @abs(p);
                }
                const gv: f64 = @as(f32, @bitCast(@as(u32, g[r * n + o]) << 16));
                try testing.expect(@abs(gv - want) <= @abs(want) / 256 + 1e-6 * mag);
            };
        }
    }
}
