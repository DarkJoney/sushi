//! NemoChonk wide residual: three residual streams a block reads (sigmoid-weighted mix + RMSNorm) and writes
//! (`stream * retain + update * write`), per the reference's fused CUDA kernel (`wide_residual.py`):
//! - read: each stream's factor `sigmoid(logit)` in f32, rounded to the stream dtype, then `mix = fma(factor, x, mix)`
//!   in f32 over the streams in order; the mix rounds to the norm weight's dtype before `x * rsqrt(mean(x^2) + eps) * w`.
//! - write: `x' = fma(update, 2 * sigmoid(write_logit), x * (1 - max_forget * sigmoid(-retention_logit)))` in f32,
//!   rounded once to the stream dtype; `update` is the f32 sum of the block's updates.
//! The f32 factors are the canonical tensors (`model.layers.<b>.{attn,ffn}_conn.*_weight`), computed once from raw
//! logits at load (`nemochonk_canon.readWeight`, `writeWeight`, `retainWeight`).
const std = @import("std");
const canon = @import("nemochonk_canon.zig");
const api = @import("../tensor/api.zig");
const custom = @import("../tensor/metallib_custom.zig");
const Arr = api.Arr;

pub const max_streams: u32 = 8;
const reads: c_int = 4;
pub const max_cols: c_int = 4096;

pub const read_source: [:0]const u8 =
    \\constexpr int N_READS = 4;
    \\constexpr int SIMD_SIZE = 32;
    \\const uint gid = threadgroup_position_in_grid.x;
    \\const uint lid = thread_position_in_threadgroup.x;
    \\const uint simd_lane_id = thread_index_in_simdgroup;
    \\const uint simd_group_id = simdgroup_index_in_threadgroup;
    \\const uint axis_size = uint(D);
    \\threadgroup float local_inv_rms[1];
    \\threadgroup float local_sums[SIMD_SIZE];
    \\float acc = 0.0f;
    \\float thread_x[N_READS];
    \\const size_t row = size_t(gid) * size_t(R) * size_t(axis_size);
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < N_READS; ++i) {
    \\  const uint c = lid * N_READS + uint(i);
    \\  float v = 0.0f;
    \\  if (c < axis_size) {
    \\    float mix = 0.0f;
    \\    for (int s = 0; s < R; ++s) {
    \\      const float f = sushi_fc_round(f_in[s], T_DT);
    \\      mix = metal::fma(f, sushi_fc_ld(x, row + size_t(s) * size_t(axis_size) + size_t(c), T_DT), mix);
    \\    }
    \\    v = sushi_fc_round(mix, SUSHI_DT_BF16);
    \\  }
    \\  thread_x[i] = v;
    \\  acc += v * v;
    \\}
    \\acc = metal::simd_sum(acc);
    \\if (simd_group_id == 0u) local_sums[simd_lane_id] = 0.0f;
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (simd_lane_id == 0u) local_sums[simd_group_id] = acc;
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (simd_group_id == 0u) {
    \\  acc = metal::simd_sum(local_sums[simd_lane_id]);
    \\  if (simd_lane_id == 0u) {
    \\    local_inv_rms[0] = metal::precise::rsqrt(acc / static_cast<float>(axis_size) + as_type<float>(EPS));
    \\  }
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const float inv_rms = local_inv_rms[0];
    \\const size_t out_base = size_t(gid) * size_t(axis_size);
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < N_READS; ++i) {
    \\  const uint c = lid * N_READS + uint(i);
    \\  if (c < axis_size) {
    \\    out[out_base + c] = bfloat16_t(thread_x[i] * inv_rms * float(w[c]));
    \\  }
    \\}
;

pub const write_source: [:0]const u8 =
    \\const uint c = thread_position_in_grid.x;
    \\const uint row = thread_position_in_grid.y;
    \\if (c >= uint(D)) return;
    \\const size_t at = size_t(row) * size_t(D) + size_t(c);
    \\float u = sushi_fc_ld(upd, at, TU_DT);
    \\if (HAS_EXTRA) u += sushi_fc_ld(extra, at, TU_DT);
    \\const size_t base = size_t(row) * size_t(R) * size_t(D) + size_t(c);
    \\for (int s = 0; s < R; ++s) {
    \\  const size_t i = base + size_t(s) * size_t(D);
    \\  const float x = sushi_fc_ld(x_in, i, T_DT);
    \\  sushi_fc_st(out, i, metal::fma(u, w_in[s], x * r_in[s]), T_DT);
    \\}
;

const f32_bf16: []const custom.Dtype = &.{ .float32, .bfloat16 };

pub const specs: []const custom.KernelSpec = &.{
    .{
        .name = "sushi_nemochonk_wide_read",
        .source = read_source,
        .inputs = &.{
            .{ .name = "x", .ty = .{ .param = "T" } },
            .{ .name = "f_in", .ty = .{ .fixed = .float32 } },
            .{ .name = "w", .ty = .{ .fixed = .bfloat16 } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .bfloat16 } }},
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "EPS", .kind = .fc_int },
        },
    },
    .{
        .name = "sushi_nemochonk_wide_write",
        .source = write_source,
        .inputs = &.{
            .{ .name = "x_in", .ty = .{ .param = "T" } },
            .{ .name = "upd", .ty = .{ .param = "TU" } },
            .{ .name = "extra", .ty = .{ .param = "TU" } },
            .{ .name = "w_in", .ty = .{ .fixed = .float32 } },
            .{ .name = "r_in", .ty = .{ .fixed = .float32 } },
        },
        .outputs = &.{.{ .name = "out", .ty = .{ .param = "T" } }},
        .params = &.{
            .{ .name = "T", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "TU", .kind = .fc_dtype, .dtypes = f32_bf16 },
            .{ .name = "R", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "HAS_EXTRA", .kind = .fc_bool },
        },
    },
};

const Cache = @import("nemochonk_kcfg.zig").Cache;

var read_kernel: ?api.Kernel = null;
var write_kernel: ?api.Kernel = null;

const ReadKey = struct { rows: c_int, r: c_int, d: c_int, x_dt: api.Dtype, eps: c_int };
var read_cfgs: Cache(ReadKey) = .{};

fn buildRead(k: ReadKey) !*api.KernelConfig {
    const group = 32 * @divFloor(@divFloor(k.d + reads - 1, reads) + 31, 32);
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.rows, k.d }, .bfloat16);
    cfg.grid = .{ k.rows * group, 1, 1 };
    cfg.group = .{ group, 1, 1 };
    try cfg.addTemplate("T", .{ .dtype = k.x_dt });
    try cfg.addTemplate("R", .{ .int = k.r });
    try cfg.addTemplate("D", .{ .int = k.d });
    try cfg.addTemplate("EPS", .{ .int = k.eps });
    return cfg;
}

/// `RMSNorm(sum_s bf16(f[s]) * streams[:, s, :]) * w`: `streams [T, R, D]`, `factors [R]` f32, `w [D]` bf16 -> `[T, D]` bf16.
pub fn read(streams: Arr, factors: Arr, w: Arr, eps: f32) !Arr {
    const sh = api.getShape(streams);
    if (sh.len != 3 or sh[2] > max_cols or sh[1] > max_streams or api.dtype(factors) != .float32 or api.dtype(w) != .bfloat16)
        return error.NemochonkWideShape;
    if (read_kernel == null) read_kernel = try api.createKernel("sushi_nemochonk_wide_read", &.{ "x", "f_in", "w" }, &.{"out"}, read_source, "", true, false);
    const cfg = try read_cfgs.get(.{ .rows = sh[0], .r = sh[1], .d = sh[2], .x_dt = api.dtype(streams), .eps = @bitCast(eps) }, buildRead);
    return api.launch1(read_kernel.?, &.{ streams, factors, w }, cfg);
}

const WriteKey = struct { rows: c_int, r: c_int, d: c_int, x_dt: api.Dtype, u_dt: api.Dtype, extra: bool };
var write_cfgs: Cache(WriteKey) = .{};

fn buildWrite(k: WriteKey) !*api.KernelConfig {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.rows, k.r, k.d }, k.x_dt);
    const tg: c_int = @min(256, k.d);
    cfg.grid = .{ k.d, k.rows, 1 };
    cfg.group = .{ tg, 1, 1 };
    try cfg.addTemplate("T", .{ .dtype = k.x_dt });
    try cfg.addTemplate("TU", .{ .dtype = k.u_dt });
    try cfg.addTemplate("R", .{ .int = k.r });
    try cfg.addTemplate("D", .{ .int = k.d });
    try cfg.addTemplate("HAS_EXTRA", .{ .boolean = k.extra });
    return cfg;
}

/// New streams `[T, R, D]` = `fma(update (+ extra), write[s], streams * retain[s])` per stream, in f32.
pub fn write(streams: Arr, update: Arr, extra: ?Arr, write_w: Arr, retain_w: Arr) !Arr {
    const sh = api.getShape(streams);
    const us = api.getShape(update);
    if (sh.len != 3 or us.len != 2 or us[0] != sh[0] or us[1] != sh[2] or sh[1] > max_streams) return error.NemochonkWideShape;
    if (extra) |e| if (api.dtype(e) != api.dtype(update) or !std.mem.eql(c_int, api.getShape(e), us)) return error.NemochonkWideShape;
    if (write_kernel == null) write_kernel = try api.createKernel("sushi_nemochonk_wide_write", &.{ "x_in", "upd", "extra", "w_in", "r_in" }, &.{"out"}, write_source, "", true, false);
    const cfg = try write_cfgs.get(.{ .rows = sh[0], .r = sh[1], .d = sh[2], .x_dt = api.dtype(streams), .u_dt = api.dtype(update), .extra = extra != null }, buildWrite);
    return api.launch1(write_kernel.?, &.{ streams, update, extra orelse update, write_w, retain_w }, cfg);
}

const testing = std.testing;

fn bf16Round(v: f32) f32 {
    const b: u32 = @bitCast(v);
    const r = b +% 0x7fff +% ((b >> 16) & 1);
    return @bitCast(r & 0xffff0000);
}

fn toBf16(v: f32) u16 {
    return @intCast(@as(u32, @bitCast(bf16Round(v))) >> 16);
}

fn fromBf16(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

test "nemochonk wide: read and write match the reference's f32 rounding points" {
    try api.requireGpu();
    const t_rows = 3;
    const r_n = 3;
    const d = 160;
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    var streams: [t_rows * r_n * d]u16 = undefined;
    for (&streams) |*v| v.* = toBf16(rnd.floatNorm(f32) * 3);
    var upd: [t_rows * d]u16 = undefined;
    for (&upd) |*v| v.* = toBf16(rnd.floatNorm(f32));
    var extra: [t_rows * d]u16 = undefined;
    for (&extra) |*v| v.* = toBf16(rnd.floatNorm(f32) * 0.5);
    var norm_w: [d]u16 = undefined;
    for (&norm_w) |*v| v.* = toBf16(1 + rnd.floatNorm(f32) * 0.1);
    const logits = [_]f32{ 0.3, -1.7, 2.2 };
    var fr: [r_n]f32 = undefined;
    var fw: [r_n]f32 = undefined;
    var fk: [r_n]f32 = undefined;
    for (logits, 0..) |l, i| {
        fr[i] = canon.readWeight(l);
        fw[i] = canon.writeWeight(l * 0.5);
        fk[i] = canon.retainWeight(-l, 0.1);
    }
    const eps: f32 = 1e-5;

    const s_arr = try api.newData(&streams, &.{ t_rows, r_n, d }, .bfloat16);
    defer api.free(s_arr);
    const u_arr = try api.newData(&upd, &.{ t_rows, d }, .bfloat16);
    defer api.free(u_arr);
    const e_arr = try api.newData(&extra, &.{ t_rows, d }, .bfloat16);
    defer api.free(e_arr);
    const nw = try api.newData(&norm_w, &.{d}, .bfloat16);
    defer api.free(nw);
    const fr_a = try api.newData(&fr, &.{r_n}, .float32);
    defer api.free(fr_a);
    const fw_a = try api.newData(&fw, &.{r_n}, .float32);
    defer api.free(fw_a);
    const fk_a = try api.newData(&fk, &.{r_n}, .float32);
    defer api.free(fk_a);

    const got_read = try read(s_arr, fr_a, nw, eps);
    defer api.free(got_read);
    const new_s = try write(s_arr, u_arr, e_arr, fw_a, fk_a);
    defer api.free(new_s);
    try api.evalAll(&.{ got_read, new_s });
    const rd = try api.data(u16, got_read);
    const ws = try api.data(u16, new_s);

    for (0..t_rows) |t| {
        var mixed: [d]f32 = undefined;
        var ss: f64 = 0;
        for (0..d) |c| {
            var mix: f32 = 0;
            for (0..r_n) |s| mix = @mulAdd(f32, bf16Round(fr[s]), fromBf16(streams[(t * r_n + s) * d + c]), mix);
            mixed[c] = bf16Round(mix);
            ss += @as(f64, mixed[c]) * mixed[c];
        }
        const inv: f32 = @floatCast(1.0 / @sqrt(ss / d + eps));
        for (0..d) |c| {
            const want = bf16Round(mixed[c] * inv * fromBf16(norm_w[c]));
            const got = fromBf16(rd[t * d + c]);
            try testing.expect(@abs(want - got) <= @abs(want) * (1.0 / 128.0) + 1e-6);
        }
        for (0..d) |c| {
            const u = fromBf16(upd[t * d + c]) + fromBf16(extra[t * d + c]);
            for (0..r_n) |s| {
                const x = fromBf16(streams[(t * r_n + s) * d + c]);
                const want = toBf16(@mulAdd(f32, u, fw[s], x * fk[s]));
                try testing.expectEqual(want, ws[(t * r_n + s) * d + c]);
            }
        }
    }
}
