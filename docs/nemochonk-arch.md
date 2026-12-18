# NemoChonk (`nemochonk`): Mistral 5 Nano on Sushi Cooler

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [pack-format](pack-format.md#nemochonk-pack),
[encoder](encoder.md#nemochonk), [quality-kld](quality-kld.md#nemochonk-kld), [engine-arch-seam](engine-arch-seam.md),
[engine-own-forward](engine-own-forward.md), [server-tool-calling](server-tool-calling.md).

> Constraints: **Sushi Cooler only** (`cooler = .{ .opt_out = null }`, no MLX route), resident experts (no expert
> streaming yet), one request per forward (`sched.coolerRows` = 1).

## Status

**Experimental / unshipped** (`packs.published = false`, no `sushi pull` alias). Served from:

- the **raw Mistral release** (`params.json`, `tekken.json`, `consolidated-*.safetensors` + its index) directly:
  `sushi --model <dir>`; no `config.json` needed (`arch_config.readConfigFile` derives it from `params.json`);
- a **native pack** written by `bento pack` (canonical tensors, experts kept MXFP4 byte for byte);
- an **STQ pack** (`bento pack --experts-mode stq`, see [encoder](encoder.md#nemochonk)).

Model license: Mistral 5 Ecosystem Open-Weight License (a modified MIT license; see the release's `LICENSE.md`).

## 1. Release geometry (NemoChonk Nano 95B-A7B Preview)

| part | value |
|---|---|
| hidden, vocab | 3072, 262,144 (Tekken v15, 1,000 specials) |
| pattern | `hybrid_layer_pattern` of 72 sublayers → **40 blocks**: 32 GDP (`M`), 8 DSA (`*`); 28 latent-MoE FFNs (`E`), 4 dense FFNs (`-`) |
| wide residual | 3 streams, `max_forget` 0.1; every block reads and writes through learned per-stream logits |
| GDP | Gated DeltaProduct, 24 heads, Dk 128, Dv 64, **3 Householder updates** a token, causal conv K=4, softplus decay, Mamba-2 gated RMSNorm output |
| DSA | NoPE sparse MQA: 16 query heads × 256, one KV head; indexer 4 heads × 128, top-2048 keys; FP8 K/V cache (528-byte rows) and FP8 index rows (132 bytes) |
| MoE | 512 routed experts, top-10, sigmoid scores, selection bias, `routed_scale` 3.16; two projections (`w1`, `w2`) of a **768-wide latent** (shortcut read → `down` → experts → RMSNorm → `up`); 1 shared expert on the post-mixer read |
| activations | clamped squared ReLU `relu(16·tanh(x/16))²` |
| experts on disk | MXFP4 (E2M1 codes, UE8M0 scales, group 32): 47 GB of the 59 GB release |
| dense weights | BF16 with an FP8 grid (`.qscale_weight`) on DSA, indexer `wq_b`, dense, shared-expert and MTP projections |
| MTP | one physical module (single-stream DSA + latent MoE), chained to depth 3 |
| vision | Pixtral tower: 30 layers × 2048, patch 14, 2D RoPE, 2×2 merge, GELU-tanh adapter |

## 2. Forward and precision contract

Per block: `x = RMSNorm(Σ_s bf16(sigmoid(read_s)) · stream_s)` (f32 fma, one BF16 rounding before the norm),
mixer, then each stream `fma(update, 2·sigmoid(write_s), stream_s · (1 − max_forget·sigmoid(−retain_s)))` in f32.
A MoE block also reads a **shortcut** of the pre-mixer streams for the router and the latent experts; the shared
expert reads the post-mixer streams; `routed + shared` is added in f32 by the write.

- Wide factors, `A_log`, `dt_bias`, router weight and bias are held in **f32**; routing logits, scores
  and weights are f32 (no epsilon in the renormalisation, as the reference).
- GDP: L2 norms with eps 1e-6 on the sum of squares, `q · Dk^-0.5`, f32 state, f32 decay and beta (the reference's
  decode path; mlx-lm narrows them to BF16), gated RMSNorm in f32 with one rounding.
- DSA: K/V and indexer rows quantized exactly as `sparse_mqa_fp8_cache.py`/`indexer.py` (power-of-two scales, RNE
  codes); scores and softmax in f32; ties at the top-k cut go to the lower position. The indexer's LayerNorms and the
  latent RMSNorm run `nemochonk_norm` (f32 throughout, one rounding): MLX's stock norms round twice and swapped
  indexer picks on the tiny fixture.
- Dense BF16 weights that carry a `.qscale_weight` are snapped onto their FP8 grid at load (`fp8_grid.snapSpan`):
  the release's BF16 values are not on the grid (~94% of values move) and the reference serves the snapped values.
- Logits: `hidden · W_out` with BF16 operands, f32 products and sums (`nemochonk_head`), f32 out: the same values as the reference's f32 head, reading half the bytes.

## 3. Loading

`nemochonk_canon` maps the raw release onto canonical tensors (fused update-major GDP `qkv_proj`/`conv1d`, f32 wide
factors, the FP8-grid dense weights as lossless MXFP8 (codes and UE8M0 block scales whose products equal the snapped values), the BF16 head, stacked native MXFP4 expert banks `mlp.switch_mlp.{gate,down}_proj.{weight,scales}`);
the runtime loader reads a raw checkpoint straight into those (`nemochonk_load.rawWeightsFromCatalog`, one parallel
read, no second copy), and a pack tensor for tensor. `bento pack` writes the same canonical tensors.

## 4. Serving

- Chat: the pinned mistral_common v15 template (`nemochonk_chat.zig`); reasoning effort `low|high|max` (default
  `high`, no `off`), thoughts in `[THINK]…[/THINK]`, tool calls `[TOOL_CALLS]name[ARGS]{json}`
  ([server-tool-calling](server-tool-calling.md)).
- Sampling defaults (no `generation_config.json`): temperature 1.0, top_p 1.0, min_p 0.005.
- `--kv-quant`: the cache keeps the checkpoint's width (FP8); only `off` and the engine default are taken.
- Images: `[IMG]` expands to the Pixtral row layout (`[IMG]×cols [IMG_BREAK]`, last row `[IMG_END]`); the tower's rows
  replace the `[IMG]` embeddings before the streams are formed.
- MTP (`nemochonk_mtp.zig`, `nemochonk_drafter.zig`, [engine-mtp](engine-mtp.md)): on by default when the checkpoint
  ships the head (`--no-mtp` keeps it unloaded). One physical module (megatron norms on the token embedding and the
  trunk's final normed hidden, `mtp.linear`, one single-stream DSA + latent-MoE layer with its own BF16 cache) chained
  3 deep; the trunk verifies `[token, drafts]` in one forward, capturing every GDP layer's state, and a partial accept
  restores GDP from the capture and truncates the DSA caches without re-running a row. Verify rows equal decode rows
  bit for bit: every 1–4-row product reads its weight once in one launch with a fixed per-row sum order.
- Prefix cache (`nemochonk_prefix.zig`, [engine-prefix-cache](engine-prefix-cache.md#arch-seam)): the model's request
  state is the restore target. A restore point is the whole trunk state at one position, one snapshot layer per block:
  a GDP block's fixed conv tail and recurrent state, a DSA block's raw cache rows (K/V and index), which the SSD tier
  stores by span (`points_hold_state`, SSD namespace `nemochonk-state-v1-kv<width>-ix<width>`). RAM keeps detached
  points; an SSD restore reads a point straight into the caches. The MTP head's draft state is never part of a point:
  a restore resets it and the head drafts again from the next committed hidden.

## 5. Verification

| check | result |
|---|---|
| tiny raw fixture (`NEMOCHONK_BF16_TINY`) vs the torch port of the official code | every row within 2% of the logit scale, same argmax; whole prompt = row by row bit for bit |
| real checkpoint vs torch teacher (`standard4`, 4 × 48 tokens, FP8 cache) | mean KLD 0.00086 nats, top-1 192/192 ([quality-kld](quality-kld.md#nemochonk-kld)) |
| real checkpoint, one-shot | prefill 141 tok/s (27 tokens), decode 28.4 tok/s (M2 Max, eager Cooler ops) |
| prefix restore, tiny fixture (RAM point, SSD-segmented point, MTP on) | logits after the restore = the fresh prefill's, bit for bit |
| prefix restore, real checkpoint (defaults: SSD on, RAM off) | 2,215-token prompt repeated: 2,184 reused from SSD, prefill 3,982 → 184 ms, same greedy reply; after a restart with `--mtp`: 2,207 reused, same reply |
| MTP on the real checkpoint (greedy, 40 tokens) | output byte-identical to `--no-mtp`; 83% of drafts accepted; decode 29.3 → 47.7 tok/s |
| image requests on the real checkpoint (448×336, 204 image tokens) | "A red circle on a white background…", "The number is **42**.", two images in one message answered per image |
| packs vs torch teacher (`standard4`) | native (MXFP4 experts, MXFP8 trunk): mean KLD 0.00100, top-1 190/192; STQ K2.5 identity Hessian: 0.042, 178/192 |

## 6. Performance

M2 Max 96 GB, real checkpoint on its static (ledger) load, full 1,048,576-token window:

| run | result |
|---|---|
| decode, one-sentence answer | 34.2 tok/s `--no-mtp`; 48.4 tok/s with depth-3 MTP |
| prefill, 1,724-token prompt (MTP on) | 555.8 tok/s; decode 37.4 tok/s |
| one decode forward (no MTP, no sampling) | 28–32 ms at 4k context |
| model bill (MTP on / off) | 60,958 / 58,699 MB; arena 1,502 / 1,045 MB at 2,048-row chunks |

The DSA scratch is fixed whatever the context: an indexer row tile holds at most 64 MiB (scores over 65,536-key
chunks, each chunk's top-k merged into the running picks), and a wide FP8 prefill dequantizes to its bf16 workspace
only up to 65,536 keys (at most `min(rows × 256 KiB, 64 MiB)`); a deeper request reads the FP8 rows directly, with
the same bits. FP8-grid projections stay MXFP8 in memory: decode and verify rows read the codes directly, and a wider
prefill dequantizes each weight once for the BF16 GEMM.

Microbenches (`sushi-ubench run nemochonk.<name>`, synthetic release-geometry tensors, 5 rounds; contended runs on a
dirty tree, so smoke numbers rather than baselines):

| bench | rung | result |
|---|---|---|
| `nemochonk.gdp_decode` | rows 1 / 4 | 26.8 / 70.8 µs per layer |
| `nemochonk.gdp_prefill` | rows 64 / 512 / 2048 | blocked `long` 0.2 / 1.2 / 4.7 ms against the serial kernel's 0.8 / 6.3 / 25.6 ms (0.18–0.20×) |
| `nemochonk.dsa` | 4,096 keys, rows 1 / 4 / 512 | direct FP8 52.9 / 84.6 / 8,234 µs; bf16 workspace 1.33× / 1.21× / 0.91× of that |
| `nemochonk.dsa` | 32,768 keys, rows 1 / 4 / 512 | direct FP8 41.3 / 86.4 / 8,282 µs; bf16 workspace 4.42× / 2.70× / 0.93× of that |
| `nemochonk.moe` | rows 1 / 4 / 64 / 512 | `gather_qmv` a pair 0.15 / 0.50 / 7.3 / 58.5 ms; sorted `gather_qmm` 1.04× / 1.02× / 1.00× / 0.38× of that |
| `nemochonk.head` | rows 1 / 4 | head kernel 4.41 / 4.39 ms; stock bf16 matmul 4.28 / 10.55 ms |
