//! NemoChonk DSA kernels (`sushi.metallib`), ported from the official Mistral vLLM reference
//! (`sparse_mqa_fp8_cache.py`, `indexer.py`, `sparse_mqa_triton.py`):
//! - `write`: a token's K/V into its cache row, FP8 `[K e4m3 D | V e4m3 D | f32 scale per GS values]` (528 bytes at
//!   D 256) or BF16 `[K | V]`, and its indexer key, FP8 `[e4m3 Di | f32 scale]` (132 bytes at Di 128) or BF16. A scale
//!   is `amax / 448` rounded up to a power of two (`_ue8m0_scale_from_amax`); a code is `clamp(x / scale)` to e4m3, RNE.
//! - `score`: `sum_h w_h * relu(q_h . k)` in f32 over a row's visible keys; an FP8 indexer quantizes each q head the
//!   same way and folds its scale into `w_h`, the key's scale multiplying the sum.
//! - `topk`: a row's `topk` best keys, ascending, ties to the lower index (`sparse_select.TOPK_BODY`), -1 past its keys;
//!   -0 ranks as +0, as the reference's float comparison does.
//! - `attn` + `merge`: split-K MQA over a row's picked (or all visible) keys, f32 scores and online softmax in base 2,
//!   `split_keys` keys a split merged in split order. The split size is fixed, so a row's bits depend only on its own
//!   keys, never on the rows launched with it. FP8 rows decode to their exact values as they are staged, so an FP8
//!   row and its `dequant` workspace row attend alike.
//! - `put`: raw rows into a cache (prefix restore).
//!
//! Pure Zig apart from the launch wrappers' tensor API; `gen-metallib` reads only `specs`.
const std = @import("std");
const api = @import("../tensor/api.zig");
const custom = @import("../tensor/metallib_custom.zig");
const sparse = @import("../sparse_select.zig");
const Cache = @import("nemochonk_kcfg.zig").Cache;
const Arr = api.Arr;

pub const fp8_max: f32 = 448.0;
/// Values per FP8 scale (`_GROUP` / `quant_block_size`); a narrower head is one group.
pub const max_group: u32 = 128;

pub const E4M3_HEADER =
    \\static inline uint8_t nemochonk_e4m3(float f) {
    \\  uint32_t bits = as_type<uint32_t>(f);
    \\  const uint32_t sign = bits & 0x80000000u;
    \\  bits ^= sign;
    \\  uint8_t r;
    \\  if (bits < (121u << 23)) {
    \\    r = uint8_t(as_type<uint32_t>(as_type<float>(bits) + as_type<float>(141u << 23)) - (141u << 23));
    \\  } else {
    \\    const uint32_t odd = (bits >> 20) & 1u;
    \\    bits += 0xC4000000u + 0x7FFFFu + odd;
    \\    r = uint8_t(bits >> 20);
    \\  }
    \\  return r | uint8_t(sign >> 24);
    \\}
    \\static inline float nemochonk_e4m3_f32(uint8_t b) {
    \\  const ushort h = ushort((uint(b & 0x7Fu) << 7) | (uint(b & 0x80u) << 8));
    \\  return float(as_type<half>(h)) * 256.0f;
    \\}
    \\static inline float nemochonk_pow2_scale(float amax, float floor_v) {
    \\  const float s = metal::precise::divide(metal::max(amax, floor_v), 448.0f);
    \\  return as_type<float>((as_type<uint32_t>(s) + 0x007FFFFFu) & 0x7F800000u);
    \\}
    \\static inline uint8_t nemochonk_fp8_code(float x, float inv) {
    \\  return nemochonk_e4m3(metal::clamp(x * inv, -448.0f, 448.0f));
    \\}
;

/// One simdgroup a scale group: groups `[0, 2 * D / GS)` are K then V, the last the indexer key.
pub const write_source: [:0]const u8 =
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint g = threadgroup_position_in_grid.x;
    \\const uint t = threadgroup_position_in_grid.y;
    \\const uint per_part = uint(D / GS);
    \\const uint kvg = 2u * per_part;
    \\const size_t dst = size_t(rows[t]);
    \\float x[4];
    \\float amax = 0.0f;
    \\if (g < kvg) {
    \\  const int per = GS / 32;
    \\  const uint part = g / per_part, gi = g % per_part;
    \\  const device bfloat16_t* src = (part == 0u ? k : v) + size_t(t) * size_t(D) + size_t(gi) * size_t(GS);
    \\  for (int i = 0; i < 4; ++i) {
    \\    if (i >= per) break;
    \\    x[i] = float(src[i * 32 + int(lane)]);
    \\    amax = metal::max(amax, metal::abs(x[i]));
    \\  }
    \\  const size_t off = size_t(part) * size_t(D) + size_t(gi) * size_t(GS) + size_t(lane);
    \\  if (FP8_KV) {
    \\    device uint8_t* row = kv + dst * size_t(2 * D + 4 * int(kvg));
    \\    const float scale = nemochonk_pow2_scale(metal::simd_max(amax), as_type<float>(KV_FLOOR));
    \\    const float inv = scale == 0.0f ? 0.0f : metal::precise::divide(1.0f, scale);
    \\    for (int i = 0; i < 4; ++i) {
    \\      if (i >= per) break;
    \\      row[off + size_t(i * 32)] = nemochonk_fp8_code(x[i], inv);
    \\    }
    \\    if (lane == 0u) ((device float*)(row + 2 * D))[g] = scale;
    \\  } else {
    \\    device bfloat16_t* row = (device bfloat16_t*)(kv + dst * size_t(4 * D));
    \\    for (int i = 0; i < 4; ++i) {
    \\      if (i >= per) break;
    \\      row[off + size_t(i * 32)] = bfloat16_t(x[i]);
    \\    }
    \\  }
    \\} else if (HAS_IDX) {
    \\  const int per = DI / 32;
    \\  const device bfloat16_t* src = ik + size_t(t) * size_t(DI);
    \\  for (int i = 0; i < 4; ++i) {
    \\    if (i >= per) break;
    \\    x[i] = float(src[i * 32 + int(lane)]);
    \\    amax = metal::max(amax, metal::abs(x[i]));
    \\  }
    \\  if (FP8_IDX) {
    \\    device uint8_t* row = idx + dst * size_t(DI + 4);
    \\    const float scale = nemochonk_pow2_scale(metal::simd_max(amax), as_type<float>(K_FLOOR));
    \\    const float inv = scale == 0.0f ? 0.0f : metal::precise::divide(1.0f, scale);
    \\    for (int i = 0; i < 4; ++i) {
    \\      if (i >= per) break;
    \\      row[size_t(i * 32) + size_t(lane)] = nemochonk_fp8_code(x[i], inv);
    \\    }
    \\    if (lane == 0u) *(device float*)(row + DI) = scale;
    \\  } else {
    \\    device bfloat16_t* row = (device bfloat16_t*)(idx + dst * size_t(2 * DI));
    \\    for (int i = 0; i < 4; ++i) {
    \\      if (i >= per) break;
    \\      row[i * 32 + int(lane)] = bfloat16_t(x[i]);
    \\    }
    \\  }
    \\}
;

/// One thread a key of row r's `n` visible keys; `meta = {stride, (base, n) per row}`.
pub const score_source: [:0]const u8 =
    \\constexpr int QCAP = 4096;
    \\constexpr int HCAP = 64;
    \\threadgroup float qs[QCAP];
    \\threadgroup float ws[HCAP];
    \\const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int tgn = int(threads_per_threadgroup.x);
    \\const int nsg = tgn / 32;
    \\const int r = int(threadgroup_position_in_grid.y);
    \\const int base = meta[1 + 2 * r], n = meta[2 + 2 * r];
    \\if (int(threadgroup_position_in_grid.x) * tgn >= n) return;
    \\const int QD = HI * DI;
    \\for (int i = int(tid); i < QD; i += tgn) qs[i] = float(iq[size_t(r) * size_t(QD) + size_t(i)]);
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (FP8) {
    \\  for (int h = int(sg); h < HI; h += nsg) {
    \\    float amax = 0.0f;
    \\    for (int c = int(lane); c < DI; c += 32) amax = metal::max(amax, metal::abs(qs[h * DI + c]));
    \\    const float scale = nemochonk_pow2_scale(metal::simd_max(amax), as_type<float>(Q_FLOOR));
    \\    const float inv = scale == 0.0f ? 0.0f : metal::precise::divide(1.0f, scale);
    \\    for (int c = int(lane); c < DI; c += 32) qs[h * DI + c] = nemochonk_e4m3_f32(nemochonk_fp8_code(qs[h * DI + c], inv));
    \\    if (lane == 0u) ws[h] = float(iw[size_t(r) * size_t(HI) + size_t(h)]) * scale * as_type<float>(WSC);
    \\  }
    \\} else {
    \\  for (int h = int(tid); h < HI; h += tgn) ws[h] = float(iw[size_t(r) * size_t(HI) + size_t(h)]) * as_type<float>(WSC);
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const int nk = int(thread_position_in_grid.x);
    \\if (nk >= n) return;
    \\float s = 0.0f;
    \\if (FP8) {
    \\  const device uint8_t* kr = idx + size_t(base + nk) * size_t(DI + 4);
    \\  const device uint* kw = (const device uint*)kr;
    \\  for (int h = 0; h < HI; ++h) {
    \\    const threadgroup float* qh = qs + h * DI;
    \\    float dot = 0.0f;
    \\    for (int j = 0; j < DI / 4; ++j) {
    \\      const uint w = kw[j];
    \\      dot += qh[4 * j] * nemochonk_e4m3_f32(uint8_t(w & 0xFFu));
    \\      dot += qh[4 * j + 1] * nemochonk_e4m3_f32(uint8_t((w >> 8) & 0xFFu));
    \\      dot += qh[4 * j + 2] * nemochonk_e4m3_f32(uint8_t((w >> 16) & 0xFFu));
    \\      dot += qh[4 * j + 3] * nemochonk_e4m3_f32(uint8_t(w >> 24));
    \\    }
    \\    s += ws[h] * metal::max(dot, 0.0f);
    \\  }
    \\  s *= *(const device float*)(kr + DI);
    \\} else {
    \\  const device bfloat16_t* kr = (const device bfloat16_t*)(idx + size_t(base + nk) * size_t(2 * DI));
    \\  for (int h = 0; h < HI; ++h) {
    \\    const threadgroup float* qh = qs + h * DI;
    \\    float dot = 0.0f;
    \\    for (int j = 0; j < DI; ++j) dot += qh[j] * float(kr[j]);
    \\    s += ws[h] * metal::max(dot, 0.0f);
    \\  }
    \\}
    \\scores[size_t(r) * size_t(meta[0]) + size_t(nk)] = s;
;

/// The `kk[0]` best of row l's keys before `kk[1] + x_shape[1]`: its running picks `pi` (scores `ps`) over keys
/// before `c0 = kk[1]`, then the scores `x [rows, C]` of keys `[c0, c0 + C)`, of its `meta[2 + 2 l]` visible keys.
/// Picks are ascending, ties to the lower key (the running picks precede every key of the chunk), -1 past the keys.
pub const topk_source: [:0]const u8 = sparse.TOPK_PRE ++
    \\const int l = int(threadgroup_position_in_grid.y);
    \\const int kb = kk[0], c0 = kk[1], C = x_shape[1];
    \\const int vis = meta[2 + 2 * l];
    \\const int na = metal::min(kb, metal::min(vis, c0));
    \\const int n = na + metal::clamp(vis - c0, 0, C);
    \\const device float* xr = x + size_t(l) * size_t(C);
    \\const device float* par = ps + size_t(l) * size_t(kb);
    \\const device int* pir = pi + size_t(l) * size_t(kb);
    \\device int* dst = out + size_t(l) * size_t(kb);
    \\device float* dsc = os + size_t(l) * size_t(kb);
    \\for (int i = n + int(tid); i < kb; i += TG) dst[i] = -1;
    \\#define VAL(i) ((i) < na ? par[(i)] : xr[(i) - na])
    \\#define ELEM(i) sushi_key(nemochonk_plus_zero(VAL(i)))
    \\#define EMIT(p, i) { dst[(p)] = (i) < na ? pir[(i)] : c0 + (i) - na; dsc[(p)] = VAL(i); }
    \\
++ sparse.TOPK_BODY;

/// A score's key bits with -0 made +0 in integer arithmetic, which no float rewrite can undo.
const TOPK_HEADER = sparse.TOPK_HEADER ++
    \\static inline float nemochonk_plus_zero(float f) {
    \\  const uint32_t b = as_type<uint32_t>(f);
    \\  return as_type<float>((b << 1) == 0u ? 0u : b);
    \\}
;

/// Stages columns `[off, off + D)` of block rows `[j0, j0 + rows)` (`ids` positions; rows at or past `nb` are zero)
/// as exact values in `T` (bf16 or f32), four columns a thread.
pub const STAGE_HEADER = E4M3_HEADER ++
    \\template <typename T>
    \\static inline void nemochonk_stage(threadgroup T* dst0, int ks, const device uint8_t* kv, int base,
    \\                                   const threadgroup int* ids, int j0, int rows, int nb, int off, uint tid,
    \\                                   int tgn, int D, int GS, bool FP8) {
    \\  const int RB = FP8 ? 2 * D + 8 * D / GS : 4 * D;
    \\  const int q4 = D / 4;
    \\  for (int e = int(tid); e < rows * q4; e += tgn) {
    \\    const int jj = e / q4, c = (e - jj * q4) * 4, j = j0 + jj;
    \\    threadgroup T* dst = dst0 + jj * ks + c;
    \\    float4 v = float4(0.0f);
    \\    if (j < nb) {
    \\      const device uint8_t* row = kv + size_t(base + ids[j]) * size_t(RB);
    \\      if (FP8) {
    \\        const uint w = *(const device uint*)(row + off + c);
    \\        const float sc = ((const device float*)(row + 2 * D))[(off + c) / GS];
    \\        v = float4(nemochonk_e4m3_f32(uint8_t(w & 0xFFu)), nemochonk_e4m3_f32(uint8_t((w >> 8) & 0xFFu)),
    \\                   nemochonk_e4m3_f32(uint8_t((w >> 16) & 0xFFu)), nemochonk_e4m3_f32(uint8_t(w >> 24))) * sc;
    \\      } else {
    \\        const device bfloat16_t* src = (const device bfloat16_t*)row + off + c;
    \\        v = float4(float(src[0]), float(src[1]), float(src[2]), float(src[3]));
    \\      }
    \\    }
    \\    dst[0] = T(v.x);
    \\    dst[1] = T(v.y);
    \\    dst[2] = T(v.z);
    \\    dst[3] = T(v.w);
    \\  }
    \\}
;

/// Split-K MQA (flash decoding): threadgroup (row r, split z) attends picks `[z * SPLIT, (z + 1) * SPLIT)` of the
/// row's `cnt` in blocks of 32 keys staged as exact values. Scores `Q K^T` (bf16 operands, f32 sums) and `P V` (f32 P
/// and V) run on 8x8 simdgroup matrices over heads padded to a multiple of 8; one simdgroup a head keeps its f32
/// online softmax. It leaves the split's max `m`, sum `l` and unnormalized `acc` for `merge`. SPLIT is fixed, so a
/// row's splits, and its bits, follow from its key count alone.
pub const attn_source: [:0]const u8 =
    \\constexpr int BN = 32;
    \\constexpr int HB = 16;
    \\constexpr int D_CAP = 256;
    \\constexpr int Q_CAP = 4096;
    \\constexpr int ACC_CAP = 8;
    \\threadgroup bfloat16_t qb[Q_CAP];
    \\threadgroup float stage_mem[BN * (D_CAP + 8) / 2];
    \\threadgroup float sS[32 * BN];
    \\threadgroup float sDiag[4 * 64];
    \\threadgroup int ids[BN];
    \\const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    \\const int sg = int(simdgroup_index_in_threadgroup);
    \\const int r = int(threadgroup_position_in_grid.y);
    \\const int z = int(threadgroup_position_in_grid.z);
    \\const int S = int(threadgroups_per_grid.z);
    \\const int tgn = 32 * HQ;
    \\const int HQP = (HQ + 7) / 8 * 8;
    \\const int ks = D + 8, vs = D + 4;
    \\const int DT = D / 8;
    \\const int ntile = HQP / 8 * DT;
    \\threadgroup bfloat16_t* kb = (threadgroup bfloat16_t*)stage_mem;
    \\threadgroup float* vb = stage_mem;
    \\const int base = meta[1 + 2 * r], n = meta[2 + 2 * r];
    \\const int cnt = DENSE ? n : metal::min(KSEL, n);
    \\const int k0 = z * SPLIT;
    \\if (k0 >= cnt) return;
    \\const int k1 = metal::min(cnt, k0 + SPLIT);
    \\for (int i = int(tid); i < HQP * D; i += tgn) qb[i] = i < HQ * D ? q[size_t(r) * size_t(HQ * D) + size_t(i)] : bfloat16_t(0.0f);
    \\for (int i = int(tid); i < HQP / 8 * 64; i += tgn) sDiag[i] = 0.0f;
    \\metal::simdgroup_matrix<float, 8, 8> acc[ACC_CAP];
    \\for (int i = 0; i < ACC_CAP; ++i) acc[i] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\float m = -INFINITY, l = 0.0f;
    \\for (int b0 = k0; b0 < k1; b0 += BN) {
    \\  const int nb = metal::min(BN, k1 - b0);
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (int(tid) < nb) ids[tid] = DENSE ? b0 + int(tid) : sel[size_t(r) * size_t(KSEL) + size_t(b0) + tid];
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  nemochonk_stage(kb, ks, kv, base, ids, 0, BN, nb, 0, tid, tgn, D, GS, FP8);
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  for (int t = sg; t < HQP / 8 * (BN / 8); t += HQ) {
    \\    const int rt = t / (BN / 8), ct = t % (BN / 8);
    \\    metal::simdgroup_matrix<float, 8, 8> s = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    for (int d = 0; d < D; d += 8) {
    \\      metal::simdgroup_matrix<bfloat16_t, 8, 8> a, b;
    \\      metal::simdgroup_load(a, qb + rt * 8 * D + d, D);
    \\      metal::simdgroup_load(b, kb + ct * 8 * ks + d, ks, ulong2(0, 0), true);
    \\      metal::simdgroup_multiply_accumulate(s, a, b, s);
    \\    }
    \\    metal::simdgroup_store(s, sS + rt * 8 * BN + ct * 8, BN);
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (sg < HQ) {
    \\    const float s = int(lane) < nb ? sS[sg * BN + int(lane)] * as_type<float>(SCALE) : -INFINITY;
    \\    const float mn = metal::max(m, metal::simd_max(s));
    \\    const float alpha = metal::exp2(m - mn);
    \\    const float p = int(lane) < nb ? metal::exp2(s - mn) : 0.0f;
    \\    l = l * alpha + metal::simd_sum(p);
    \\    m = mn;
    \\    sS[sg * BN + int(lane)] = p;
    \\    if (lane == 0u) sDiag[(sg / 8) * 64 + (sg % 8) * 9] = alpha;
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  for (int i = 0; i < ACC_CAP; ++i) {
    \\    const int t = sg + i * HQ;
    \\    if (t >= ntile) break;
    \\    metal::simdgroup_matrix<float, 8, 8> dg, tmp;
    \\    metal::simdgroup_load(dg, sDiag + (t / DT) * 64, 8);
    \\    metal::simdgroup_multiply(tmp, dg, acc[i]);
    \\    acc[i] = tmp;
    \\  }
    \\  for (int hb = 0; hb < BN / HB; ++hb) {
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    nemochonk_stage(vb, vs, kv, base, ids, hb * HB, HB, nb, D, tid, tgn, D, GS, FP8);
    \\    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    for (int i = 0; i < ACC_CAP; ++i) {
    \\      const int t = sg + i * HQ;
    \\      if (t >= ntile) break;
    \\      const int rt = t / DT, ct = t % DT;
    \\      for (int kk = 0; kk < HB; kk += 8) {
    \\        metal::simdgroup_matrix<float, 8, 8> pm, vm;
    \\        metal::simdgroup_load(pm, sS + rt * 8 * BN + hb * HB + kk, BN);
    \\        metal::simdgroup_load(vm, vb + kk * vs + ct * 8, vs);
    \\        metal::simdgroup_multiply_accumulate(acc[i], pm, vm, acc[i]);
    \\      }
    \\    }
    \\  }
    \\}
    \\const size_t part = (size_t(r) * size_t(S) + size_t(z)) * size_t(HQP);
    \\if (sg < HQ && lane == 0u) {
    \\  ml[2 * (part + size_t(sg))] = m;
    \\  ml[2 * (part + size_t(sg)) + 1] = l;
    \\}
    \\for (int i = 0; i < ACC_CAP; ++i) {
    \\  const int t = sg + i * HQ;
    \\  if (t >= ntile) break;
    \\  metal::simdgroup_store(acc[i], pacc + (part + size_t((t / DT) * 8)) * size_t(D) + size_t((t % DT) * 8), D);
    \\}
;

/// One thread an output column: a row's splits combined in split order,
/// `sum_z acc_z * 2^(m_z - M) / sum_z l_z * 2^(m_z - M)` in f32, rounded once to bf16.
pub const merge_source: [:0]const u8 =
    \\const int c = int(thread_position_in_grid.x);
    \\const int h = int(thread_position_in_grid.y);
    \\const int r = int(thread_position_in_grid.z);
    \\if (c >= D) return;
    \\const int S = ml_shape[1];
    \\const int HQP = (HQ + 7) / 8 * 8;
    \\const int n = meta[2 + 2 * r];
    \\const int cnt = DENSE ? n : metal::min(KSEL, n);
    \\const int ns = metal::min(S, (cnt + SPLIT - 1) / SPLIT);
    \\const size_t p0 = size_t(r) * size_t(S) * size_t(HQP) + size_t(h);
    \\float mx = -INFINITY;
    \\for (int z = 0; z < ns; ++z) mx = metal::max(mx, ml[2 * (p0 + size_t(z) * size_t(HQP))]);
    \\float l = 0.0f, a = 0.0f;
    \\for (int z = 0; z < ns; ++z) {
    \\  const size_t p = p0 + size_t(z) * size_t(HQP);
    \\  const float w = metal::exp2(ml[2 * p] - mx);
    \\  l += ml[2 * p + 1] * w;
    \\  a += pacc[p * size_t(D) + size_t(c)] * w;
    \\}
    \\o[size_t(r) * size_t(HQ * D) + size_t(h * D) + size_t(c)] = bfloat16_t(l > 0.0f ? metal::precise::divide(a, l) : 0.0f);
;

/// FP8 rows `[meta[0], meta[0] + n)` as bf16 `[K | V]` workspace rows (exact: an e4m3 code times a power of two).
pub const dequant_source: [:0]const u8 =
    \\const int c = int(thread_position_in_grid.x);
    \\const int j = int(thread_position_in_grid.y);
    \\if (c >= 2 * D) return;
    \\const device uint8_t* row = kv + size_t(meta[0] + j) * size_t(2 * D + 8 * D / GS);
    \\device bfloat16_t* dst = (device bfloat16_t*)(ws + size_t(j) * size_t(4 * D));
    \\dst[c] = bfloat16_t(nemochonk_e4m3_f32(row[c]) * ((const device float*)(row + 2 * D))[c / GS]);
;

/// Raw rows `src [n, row bytes]` into a cache from row `meta[0]` on.
pub const put_source: [:0]const u8 =
    \\const uint c = thread_position_in_grid.x, j = thread_position_in_grid.y;
    \\const uint rb = uint(src_shape[1]);
    \\if (c >= rb) return;
    \\dst[size_t(uint(meta[0]) + j) * size_t(rb) + size_t(c)] = src[size_t(j) * size_t(rb) + size_t(c)];
;

fn findInt(targs: []const custom.RuntimeTarg, name: []const u8) ?i32 {
    for (targs) |ta| if (std.mem.eql(u8, ta.name, name)) return switch (ta.value) {
        .int => |v| v,
        .boolean => |b| @intFromBool(b),
        .dtype => null,
    };
    return null;
}

/// A KV head's geometry: D a multiple of 32 up to 256, split in groups of `min(D, 128)`.
fn kvFits(d: i32, gs: i32) bool {
    return d >= 32 and d <= 256 and @rem(d, 32) == 0 and gs == @min(d, @as(i32, max_group)) and @rem(d, gs) == 0;
}

fn idxFits(di: i32) bool {
    return di >= 32 and di <= max_group and @rem(di, 32) == 0;
}

fn writeFilter(targs: []const custom.RuntimeTarg) bool {
    return kvFits(findInt(targs, "D") orelse return false, findInt(targs, "GS") orelse return false) and
        idxFits(findInt(targs, "DI") orelse return false);
}

fn scoreFilter(targs: []const custom.RuntimeTarg) bool {
    const hi = findInt(targs, "HI") orelse return false;
    const di = findInt(targs, "DI") orelse return false;
    return idxFits(di) and hi >= 1 and hi <= 64 and hi * di <= 4096;
}

fn attnFilter(targs: []const custom.RuntimeTarg) bool {
    const hq = findInt(targs, "HQ") orelse return false;
    const d = findInt(targs, "D") orelse return false;
    const ksel = findInt(targs, "KSEL") orelse return false;
    const split = findInt(targs, "SPLIT") orelse return false;
    return kvFits(d, findInt(targs, "GS") orelse return false) and attnFits(hq, d) and ksel >= 1 and
        split >= 32 and @rem(split, 32) == 0;
}

fn mergeFilter(targs: []const custom.RuntimeTarg) bool {
    const hq = findInt(targs, "HQ") orelse return false;
    const d = findInt(targs, "D") orelse return false;
    const split = findInt(targs, "SPLIT") orelse return false;
    return hq >= 1 and hq <= 32 and d >= 32 and d <= 256 and (findInt(targs, "KSEL") orelse return false) >= 1 and
        split >= 32 and @rem(split, 32) == 0;
}

fn dequantFilter(targs: []const custom.RuntimeTarg) bool {
    return kvFits(findInt(targs, "D") orelse return false, findInt(targs, "GS") orelse return false);
}

const u8_ty: custom.TypeRef = .{ .fixed = .uint8 };
const bf16_ty: custom.TypeRef = .{ .fixed = .bfloat16 };
const i32_ty: custom.TypeRef = .{ .fixed = .int32 };
const f32_ty: custom.TypeRef = .{ .fixed = .float32 };

pub const specs: []const custom.KernelSpec = &.{
    .{
        .name = "sushi_nemochonk_dsa_write",
        .header = E4M3_HEADER,
        .source = write_source,
        .inputs = &.{ .{ .name = "k", .ty = bf16_ty }, .{ .name = "v", .ty = bf16_ty }, .{ .name = "ik", .ty = bf16_ty }, .{ .name = "rows", .ty = i32_ty } },
        .outputs = &.{ .{ .name = "kv", .ty = u8_ty }, .{ .name = "idx", .ty = u8_ty } },
        .params = &.{
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "GS", .kind = .fc_int },
            .{ .name = "DI", .kind = .fc_int },
            .{ .name = "KV_FLOOR", .kind = .fc_int },
            .{ .name = "K_FLOOR", .kind = .fc_int },
            .{ .name = "FP8_KV", .kind = .fc_bool },
            .{ .name = "FP8_IDX", .kind = .fc_bool },
            .{ .name = "HAS_IDX", .kind = .fc_bool },
        },
        .fc_filter = writeFilter,
    },
    .{
        .name = "sushi_nemochonk_dsa_score",
        .header = E4M3_HEADER,
        .source = score_source,
        .inputs = &.{ .{ .name = "iq", .ty = bf16_ty }, .{ .name = "iw", .ty = bf16_ty }, .{ .name = "idx", .ty = u8_ty }, .{ .name = "meta", .ty = i32_ty } },
        .outputs = &.{.{ .name = "scores", .ty = .{ .fixed = .float32 } }},
        .params = &.{
            .{ .name = "HI", .kind = .fc_int },
            .{ .name = "DI", .kind = .fc_int },
            .{ .name = "WSC", .kind = .fc_int },
            .{ .name = "Q_FLOOR", .kind = .fc_int },
            .{ .name = "FP8", .kind = .fc_bool },
        },
        .fc_filter = scoreFilter,
    },
    .{
        .name = "sushi_nemochonk_dsa_topk",
        .header = TOPK_HEADER,
        .source = topk_source,
        .inputs = &.{
            .{ .name = "x", .ty = f32_ty },
            .{ .name = "ps", .ty = f32_ty },
            .{ .name = "pi", .ty = i32_ty },
            .{ .name = "kk", .ty = i32_ty },
            .{ .name = "meta", .ty = i32_ty },
        },
        .outputs = &.{ .{ .name = "out", .ty = i32_ty }, .{ .name = "os", .ty = f32_ty } },
        .params = &.{.{ .name = "TG", .kind = .fc_int }},
    },
    .{
        .name = "sushi_nemochonk_dsa_attn",
        .header = STAGE_HEADER,
        .source = attn_source,
        .inputs = &.{ .{ .name = "q", .ty = bf16_ty }, .{ .name = "kv", .ty = u8_ty }, .{ .name = "sel", .ty = i32_ty }, .{ .name = "meta", .ty = i32_ty } },
        .outputs = &.{ .{ .name = "pacc", .ty = f32_ty }, .{ .name = "ml", .ty = f32_ty } },
        .params = &.{
            .{ .name = "HQ", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "GS", .kind = .fc_int },
            .{ .name = "KSEL", .kind = .fc_int },
            .{ .name = "SPLIT", .kind = .fc_int },
            .{ .name = "SCALE", .kind = .fc_int },
            .{ .name = "FP8", .kind = .fc_bool },
            .{ .name = "DENSE", .kind = .fc_bool },
        },
        .fc_filter = attnFilter,
    },
    .{
        .name = "sushi_nemochonk_dsa_merge",
        .source = merge_source,
        .inputs = &.{ .{ .name = "pacc", .ty = f32_ty }, .{ .name = "ml", .ty = f32_ty }, .{ .name = "meta", .ty = i32_ty } },
        .outputs = &.{.{ .name = "o", .ty = bf16_ty }},
        .params = &.{
            .{ .name = "HQ", .kind = .fc_int },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "KSEL", .kind = .fc_int },
            .{ .name = "SPLIT", .kind = .fc_int },
            .{ .name = "DENSE", .kind = .fc_bool },
        },
        .fc_filter = mergeFilter,
    },
    .{
        .name = "sushi_nemochonk_dsa_dequant",
        .header = E4M3_HEADER,
        .source = dequant_source,
        .inputs = &.{ .{ .name = "kv", .ty = u8_ty }, .{ .name = "meta", .ty = i32_ty } },
        .outputs = &.{.{ .name = "ws", .ty = u8_ty }},
        .params = &.{ .{ .name = "D", .kind = .fc_int }, .{ .name = "GS", .kind = .fc_int } },
        .fc_filter = dequantFilter,
    },
    .{
        .name = "sushi_nemochonk_dsa_put",
        .source = put_source,
        .inputs = &.{ .{ .name = "src", .ty = u8_ty }, .{ .name = "meta", .ty = i32_ty } },
        .outputs = &.{.{ .name = "dst", .ty = u8_ty }},
    },
};

/// The value of an e4m3fn code (no NaN code is ever written).
pub fn e4m3Value(b: u8) f32 {
    const e: i32 = (b >> 3) & 0xF;
    const m: f32 = @floatFromInt(b & 7);
    const mag = if (e == 0) std.math.ldexp(m, -9) else std.math.ldexp(8 + m, e - 10);
    return if (b & 0x80 != 0) -mag else mag;
}

// ── launches ─────────────────────────────────────────────────────────────────────────────────────

fn kernelOf(slot: *?api.Kernel, name: []const u8, ins: []const []const u8, outs: []const []const u8, source: []const u8, header: []const u8) !api.Kernel {
    if (slot.*) |k| return k;
    slot.* = try api.createKernel(name, ins, outs, source, header, true, false);
    return slot.*.?;
}

pub const KvShape = struct { d: c_int, gs: c_int, fp8: bool };
pub const IdxShape = struct { heads: c_int, dim: c_int, fp8: bool };

var write_kernel: ?api.Kernel = null;
const WriteKey = struct { rows: c_int, kv: KvShape, di: c_int, fp8_idx: bool, has_idx: bool, kv_floor: c_int, k_floor: c_int };
var write_cfgs: Cache(WriteKey) = .{};

fn buildWrite(k: WriteKey) !*api.KernelConfig {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ 1, 1 }, .uint8);
    try cfg.addOutput(&.{ 1, 1 }, .uint8);
    cfg.grid = .{ 32 * (2 * @divExact(k.kv.d, k.kv.gs) + 1), k.rows, 1 };
    cfg.group = .{ 32, 1, 1 };
    try cfg.addTemplate("D", .{ .int = k.kv.d });
    try cfg.addTemplate("GS", .{ .int = k.kv.gs });
    try cfg.addTemplate("DI", .{ .int = k.di });
    try cfg.addTemplate("KV_FLOOR", .{ .int = k.kv_floor });
    try cfg.addTemplate("K_FLOOR", .{ .int = k.k_floor });
    try cfg.addTemplate("FP8_KV", .{ .boolean = k.kv.fp8 });
    try cfg.addTemplate("FP8_IDX", .{ .boolean = k.fp8_idx });
    try cfg.addTemplate("HAS_IDX", .{ .boolean = k.has_idx });
    return cfg;
}

/// Writes rows `k`, `v` `[T, D]` (and `ik` `[T, Di]` when `has_idx`) at cache rows `rows[t]` of `kv` and `idx`.
/// `kv_amax_floor` is the reference's `448 * kv_scale_floor`.
pub fn write(k: Arr, v: Arr, ik: Arr, rows: []const i32, kv: Arr, idx: Arr, shape: KvShape, ish: IdxShape, has_idx: bool, kv_amax_floor: f32, k_amax_floor: f32) !void {
    const kern = try kernelOf(&write_kernel, "sushi_nemochonk_dsa_write", &.{ "k", "v", "ik", "rows" }, &.{ "kv", "idx" }, write_source, E4M3_HEADER);
    const cfg = try write_cfgs.get(.{
        .rows = @intCast(rows.len),
        .kv = shape,
        .di = ish.dim,
        .fp8_idx = ish.fp8,
        .has_idx = has_idx,
        .kv_floor = @bitCast(kv_amax_floor),
        .k_floor = @bitCast(k_amax_floor),
    }, buildWrite);
    const r = try api.newData(rows.ptr, &.{@intCast(rows.len)}, .int32);
    defer api.free(r);
    try api.launchInPlace(kern, &.{ k, v, ik, r }, cfg, &.{ kv, idx });
}

var score_kernel: ?api.Kernel = null;
const ScoreKey = struct { rows: c_int, stride: c_int, idx: IdxShape, wsc: c_int, q_floor: c_int };
var score_cfgs: Cache(ScoreKey) = .{};
const score_tg = 256;

fn buildScore(k: ScoreKey) !*api.KernelConfig {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.rows, k.stride }, .float32);
    cfg.grid = .{ @divFloor(k.stride + score_tg - 1, score_tg) * score_tg, k.rows, 1 };
    cfg.group = .{ score_tg, 1, 1 };
    try cfg.addTemplate("HI", .{ .int = k.idx.heads });
    try cfg.addTemplate("DI", .{ .int = k.idx.dim });
    try cfg.addTemplate("WSC", .{ .int = k.wsc });
    try cfg.addTemplate("Q_FLOOR", .{ .int = k.q_floor });
    try cfg.addTemplate("FP8", .{ .boolean = k.idx.fp8 });
    return cfg;
}

/// Indexer scores `[rows, meta[0]]` f32 of `iq [rows, Hi * Di]`, `iw [rows, Hi]` against the cached keys `idx`;
/// a row's entries past its `n` are left unwritten. `meta = {stride, (base, n) per row}`.
pub fn score(iq: Arr, iw: Arr, idx: Arr, meta: []const i32, ish: IdxShape, weight_scale: f32, q_amax_floor: f32) !Arr {
    const kern = try kernelOf(&score_kernel, "sushi_nemochonk_dsa_score", &.{ "iq", "iw", "idx", "meta" }, &.{"scores"}, score_source, E4M3_HEADER);
    const cfg = try score_cfgs.get(.{
        .rows = @intCast((meta.len - 1) / 2),
        .stride = meta[0],
        .idx = ish,
        .wsc = @bitCast(weight_scale),
        .q_floor = @bitCast(q_amax_floor),
    }, buildScore);
    const m = try api.newData(meta.ptr, &.{@intCast(meta.len)}, .int32);
    defer api.free(m);
    return api.launch1(kern, &.{ iq, iw, idx, m }, cfg);
}

var topk_kernel: ?api.Kernel = null;
const TopkKey = struct { rows: c_int, k: c_int, tg: c_int };
var topk_cfgs: Cache(TopkKey) = .{};
/// Threads a top-k threadgroup runs, halved where the GPU grants fewer (M1, M2).
var topk_tg: c_int = 1024;

fn buildTopk(k: TopkKey) !*api.KernelConfig {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.rows, k.k }, .int32);
    try cfg.addOutput(&.{ k.rows, k.k }, .float32);
    cfg.grid = .{ k.tg, k.rows, 1 };
    cfg.group = .{ k.tg, 1, 1 };
    try cfg.addTemplate("TG", .{ .int = k.tg });
    return cfg;
}

/// A row's running picks: `idx [rows, k]` i32 key positions (ascending, -1 past its keys) and their `scores`.
pub const Picks = struct {
    idx: Arr,
    scores: Arr,

    pub fn deinit(self: Picks) void {
        api.free(self.idx);
        api.free(self.scores);
    }
};

/// The `k` best keys of each row among `prev`'s picks over its keys before `c0` and `scores [rows, C]` of its keys
/// `[c0, c0 + C)` (`prev` null when `c0` is 0); `meta = {_, (base, n) per row}`, `n` the row's visible keys. Ties go
/// to the lower position, so a row's picks are the same whichever key chunks it is scored in.
pub fn topk(scores: Arr, prev: ?Picks, c0: u32, meta: []const i32, k: u32) !Picks {
    const kern = try kernelOf(&topk_kernel, "sushi_nemochonk_dsa_topk", &.{ "x", "ps", "pi", "kk", "meta" }, &.{ "out", "os" }, topk_source, TOPK_HEADER);
    if ((prev == null) != (c0 == 0)) return error.NemochonkDsaShape;
    const m = try api.newData(meta.ptr, &.{@intCast(meta.len)}, .int32);
    defer api.free(m);
    const kv = [_]i32{ @intCast(k), @intCast(c0) };
    const kk = try api.newData(&kv, &.{2}, .int32);
    defer api.free(kk);
    const ps = if (prev) |p| p.scores else scores;
    const pi = if (prev) |p| p.idx else m;
    while (true) {
        const cfg = try topk_cfgs.get(.{ .rows = @intCast((meta.len - 1) / 2), .k = @intCast(k), .tg = topk_tg }, buildTopk);
        const out = api.launch2(kern, &.{ scores, ps, pi, kk, m }, cfg) catch |e| {
            if (e != error.ThreadGroupTooLarge or topk_tg <= 32) return e;
            topk_tg = @divExact(topk_tg, 2);
            continue;
        };
        return .{ .idx = out[0], .scores = out[1] };
    }
}

/// Keys one attention split covers. Fixed: a row's splits, and so its bits, follow from its key count alone, never
/// from the rows launched beside it (joined requests, verify widths, prefill tiles).
pub const split_keys: c_int = 64;
/// Bytes of split partials one launch may hold; a wider call runs in row tiles.
const partial_budget: u64 = 64 << 20;

var attn_kernel: ?api.Kernel = null;
var merge_kernel: ?api.Kernel = null;
const AttnKey = struct { rows: c_int, splits: c_int, hq: c_int, kv: KvShape, ksel: c_int, scale: c_int, dense: bool };
var attn_cfgs: Cache(AttnKey) = .{};
var merge_cfgs: Cache(AttnKey) = .{};

fn buildAttn(k: AttnKey) !*api.KernelConfig {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.rows, k.splits, padHeads(k.hq), k.kv.d }, .float32);
    try cfg.addOutput(&.{ k.rows, k.splits, padHeads(k.hq), 2 }, .float32);
    cfg.grid = .{ 32 * k.hq, k.rows, k.splits };
    cfg.group = .{ 32 * k.hq, 1, 1 };
    try cfg.addTemplate("HQ", .{ .int = k.hq });
    try cfg.addTemplate("D", .{ .int = k.kv.d });
    try cfg.addTemplate("GS", .{ .int = k.kv.gs });
    try cfg.addTemplate("KSEL", .{ .int = k.ksel });
    try cfg.addTemplate("SPLIT", .{ .int = split_keys });
    try cfg.addTemplate("SCALE", .{ .int = k.scale });
    try cfg.addTemplate("FP8", .{ .boolean = k.kv.fp8 });
    try cfg.addTemplate("DENSE", .{ .boolean = k.dense });
    return cfg;
}

fn buildMerge(k: AttnKey) !*api.KernelConfig {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.rows, k.hq * k.kv.d }, .bfloat16);
    cfg.grid = .{ k.kv.d, k.hq, k.rows };
    cfg.group = .{ k.kv.d, 1, 1 };
    try cfg.addTemplate("HQ", .{ .int = k.hq });
    try cfg.addTemplate("D", .{ .int = k.kv.d });
    try cfg.addTemplate("KSEL", .{ .int = k.ksel });
    try cfg.addTemplate("SPLIT", .{ .int = split_keys });
    try cfg.addTemplate("DENSE", .{ .boolean = k.dense });
    return cfg;
}

/// MQA `[rows, Hq * D]` bf16 of `q` over cache rows `kv`: each row's first `n` keys from `base` when `sel` is null,
/// else its picks `sel [rows, ksel]` (cache positions, -1 past its keys). `scale_log2` is `log2(e) / sqrt(D)`.
/// Each row's keys run in `split_keys` splits merged in order.
pub fn attn(q: Arr, kv: Arr, sel: ?Arr, ksel: u32, meta: []const i32, hq: c_int, shape: KvShape, scale_log2: f32) !Arr {
    const rows: u32 = @intCast((meta.len - 1) / 2);
    var widest: i32 = 1;
    for (0..rows) |r| widest = @max(widest, if (sel == null) meta[2 + 2 * r] else @min(@as(i32, @intCast(ksel)), meta[2 + 2 * r]));
    const splits: u32 = @intCast(@divFloor(widest + split_keys - 1, split_keys));
    const per_row: u64 = @as(u64, splits) * @as(u64, @intCast(padHeads(hq))) * @as(u64, @intCast(shape.d + 2)) * 4;
    const tile: u32 = @intCast(std.math.clamp(partial_budget / per_row, 1, rows));
    if (tile == rows) return attnRows(q, kv, sel, ksel, meta, splits, hq, shape, scale_log2);
    var outs: std.ArrayList(Arr) = .empty;
    defer {
        for (outs.items) |a| api.free(a);
        outs.deinit(std.heap.c_allocator);
    }
    const tm = try std.heap.c_allocator.alloc(i32, 1 + 2 * tile);
    defer std.heap.c_allocator.free(tm);
    var r0: u32 = 0;
    while (r0 < rows) : (r0 += tile) {
        const n = @min(tile, rows - r0);
        tm[0] = meta[0];
        @memcpy(tm[1..][0 .. 2 * n], meta[1 + 2 * r0 ..][0 .. 2 * n]);
        const qs = try rowSlice(q, r0, n);
        defer api.free(qs);
        const ss = if (sel) |s| try rowSlice(s, r0, n) else null;
        defer if (ss) |s| api.free(s);
        const o = try attnRows(qs, kv, ss, ksel, tm[0 .. 1 + 2 * n], splits, hq, shape, scale_log2);
        outs.append(std.heap.c_allocator, o) catch |e| {
            api.free(o);
            return e;
        };
    }
    return api.concat(outs.items, 0);
}

/// Query heads as the attention's 8x8 matrix tiles hold them.
pub fn padHeads(hq: c_int) c_int {
    return @divFloor(hq + 7, 8) * 8;
}

/// Whether `hq` heads of `d` fit the attention kernel: padded heads within its q buffer, and each simdgroup (one a
/// head) holding at most 8 of the output's 8x8 tiles.
pub fn attnFits(hq: c_int, d: c_int) bool {
    const hqp = padHeads(hq);
    return hq >= 1 and hq <= 32 and hqp * d <= 4096 and @divFloor(hqp, 8) * @divFloor(d, 8) <= 8 * hq;
}

fn rowSlice(a: Arr, r0: u32, n: u32) !Arr {
    const cols = api.getShape(a)[1];
    return api.slice(a, &.{ @intCast(r0), 0 }, &.{ @intCast(r0 + n), cols }, &.{ 1, 1 });
}

fn attnRows(q: Arr, kv: Arr, sel: ?Arr, ksel: u32, meta: []const i32, splits: u32, hq: c_int, shape: KvShape, scale_log2: f32) !Arr {
    const kern = try kernelOf(&attn_kernel, "sushi_nemochonk_dsa_attn", &.{ "q", "kv", "sel", "meta" }, &.{ "pacc", "ml" }, attn_source, STAGE_HEADER);
    const merge = try kernelOf(&merge_kernel, "sushi_nemochonk_dsa_merge", &.{ "pacc", "ml", "meta" }, &.{"o"}, merge_source, "");
    const m = try api.newData(meta.ptr, &.{@intCast(meta.len)}, .int32);
    defer api.free(m);
    const key: AttnKey = .{
        .rows = @intCast((meta.len - 1) / 2),
        .splits = @intCast(splits),
        .hq = hq,
        .kv = shape,
        .ksel = @intCast(@max(ksel, 1)),
        .scale = @bitCast(scale_log2),
        .dense = sel == null,
    };
    const parts = try api.launch2(kern, &.{ q, kv, sel orelse m, m }, try attn_cfgs.get(key, buildAttn));
    defer for (parts) |p| api.free(p);
    var mkey = key;
    mkey.scale = 0;
    mkey.kv.gs = 0;
    mkey.kv.fp8 = false;
    return api.launch1(merge, &.{ parts[0], parts[1], m }, try merge_cfgs.get(mkey, buildMerge));
}

var dequant_kernel: ?api.Kernel = null;
const DequantKey = struct { rows: c_int, d: c_int, gs: c_int };
var dequant_cfgs: Cache(DequantKey) = .{};

fn buildDequant(k: DequantKey) !*api.KernelConfig {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.rows, 4 * k.d }, .uint8);
    cfg.grid = .{ 2 * k.d, k.rows, 1 };
    cfg.group = .{ @min(2 * k.d, 256), 1, 1 };
    try cfg.addTemplate("D", .{ .int = k.d });
    try cfg.addTemplate("GS", .{ .int = k.gs });
    return cfg;
}

/// FP8 cache rows `[first, first + rows)` of `kv` as bf16 `[K | V]` rows (`[rows, 4 * D]` bytes).
pub fn dequant(kv: Arr, first: u32, rows: u32, shape: KvShape) !Arr {
    const kern = try kernelOf(&dequant_kernel, "sushi_nemochonk_dsa_dequant", &.{ "kv", "meta" }, &.{"ws"}, dequant_source, E4M3_HEADER);
    const cfg = try dequant_cfgs.get(.{ .rows = @intCast(rows), .d = shape.d, .gs = shape.gs }, buildDequant);
    const mv = [_]i32{@intCast(first)};
    const m = try api.newData(&mv, &.{1}, .int32);
    defer api.free(m);
    return api.launch1(kern, &.{ kv, m }, cfg);
}

var put_kernel: ?api.Kernel = null;
const PutKey = struct { rows: c_int, bytes: c_int };
var put_cfgs: Cache(PutKey) = .{};

fn buildPut(k: PutKey) !*api.KernelConfig {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ 1, 1 }, .uint8);
    cfg.grid = .{ k.bytes, k.rows, 1 };
    cfg.group = .{ @min(k.bytes, 256), 1, 1 };
    return cfg;
}

/// Copies raw rows `src [n, row bytes]` u8 into `dst` from row `first` on.
pub fn put(src: Arr, dst: Arr, first: u32) !void {
    const sh = api.getShape(src);
    const kern = try kernelOf(&put_kernel, "sushi_nemochonk_dsa_put", &.{ "src", "meta" }, &.{"dst"}, put_source, "");
    const cfg = try put_cfgs.get(.{ .rows = sh[0], .bytes = sh[1] }, buildPut);
    const mv = [_]i32{@intCast(first)};
    const m = try api.newData(&mv, &.{1}, .int32);
    defer api.free(m);
    try api.launchInPlace(kern, &.{ src, m }, cfg, &.{dst});
}
