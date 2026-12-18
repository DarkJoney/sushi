#!/usr/bin/env python3
"""Reference outputs for `src/nemochonk/nemochonk_vision.zig`'s tests, from the official Pixtral tower math.

The tower follows vLLM's `model_executor/models/pixtral.py` (`VisionTransformer`, `precompute_freqs_cis_2d`,
`_apply_rotary_emb_vit_complex`, `PatchMerger`/`get_sub_grids`, `VisionLanguageAdapter`) and the NemoChonk wrapper
(`projector_gelu_tanh_approximate`, `pre_mm_projector_norm` at the text `rms_norm_eps`), on the CPU in the weights'
dtype; BF16 runs keep the flash-attention contract (F32 scores and softmax, BF16 probabilities, F32 accumulation).

  tiny            deterministic BF16 2-layer tower (`tinyWeight` in the Zig test); prints the expected output literal.
  real <ckpt>     the checkpoint's tower, its BF16 weights widened to F32, on `synthImage(130, 70)` through
                  mistral_common's ImageEncoder; prints each output row's L2 norm and 32 sampled columns for the
                  `NEMOCHONK_VISION_REAL` test (an F32 reference, so the test's tolerance is the BF16 path's own error).

Needs torch, numpy, safetensors, mistral_common, pillow and opencv-python-headless. Writes only to stdout.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

BF = torch.bfloat16


def precompute_freqs_cis_2d(dim, height, width, theta):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    h = torch.arange(height)
    w = torch.arange(width)
    freqs_h = torch.outer(h, freqs[::2]).float()
    freqs_w = torch.outer(w, freqs[1::2]).float()
    freqs_2d = torch.cat([freqs_h[:, None, :].repeat(1, width, 1), freqs_w[None, :, :].repeat(height, 1, 1)], dim=-1)
    return torch.polar(torch.ones_like(freqs_2d), freqs_2d)


def rope(x, freqs_cis):
    x_ = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(x_ * freqs_cis[:, None, :]).flatten(2).type_as(x)


def rms(x, w, eps):
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return xf.to(x.dtype) * w


def attention(q, k, v):
    # q, k, v: [N, H, hd] -> [N, H*hd], probabilities rounded to the activation dtype.
    hd = q.shape[-1]
    s = torch.einsum("nhd,mhd->hnm", q.float(), k.float()) * (hd ** -0.5)
    p = torch.softmax(s, dim=-1).to(v.dtype).float()
    o = torch.einsum("hnm,mhd->nhd", p, v.float()).to(v.dtype)
    return o.reshape(q.shape[0], -1)


def tower(W, pixels, cfg, text_eps):
    """`pixels` [3, H, W] F32 -> [rows, text_hidden] BF16."""
    p = cfg["patch_size"]
    d = cfg["hidden_size"]
    heads = cfg["num_attention_heads"]
    hd = d // heads
    c, hgt, wid = pixels.shape
    rows, cols = hgt // p, wid // p
    patches = pixels.reshape(c, rows, p, cols, p).permute(1, 3, 0, 2, 4).reshape(rows * cols, -1)
    conv = W["vision_encoder.patch_conv.weight"]
    x = F.linear(patches.to(conv.dtype), conv.reshape(conv.shape[0], -1))
    x = rms(x, W["vision_encoder.ln_pre.weight"], 1e-5)
    maxp = cfg["image_size"] // p
    pos = torch.from_numpy(np.indices((rows, cols)).reshape(2, -1).T)
    fc = precompute_freqs_cis_2d(hd, maxp, maxp, cfg["rope_theta"])[pos[:, 0], pos[:, 1]]
    for i in range(cfg["num_hidden_layers"]):
        L = lambda leaf: W[f"vision_encoder.transformer.layers.{i}.{leaf}.weight"]
        h = rms(x, L("attention_norm"), 1e-5)
        q = F.linear(h, L("attention.wq")).reshape(-1, heads, hd)
        k = F.linear(h, L("attention.wk")).reshape(-1, heads, hd)
        v = F.linear(h, L("attention.wv")).reshape(-1, heads, hd)
        x = x + F.linear(attention(rope(q, fc), rope(k, fc), v), L("attention.wo"))
        h = rms(x, L("ffn_norm"), 1e-5)
        x = x + F.linear(F.silu(F.linear(h, L("feed_forward.w1"))) * F.linear(h, L("feed_forward.w3")), L("feed_forward.w2"))
    x = rms(x, W["pre_mm_projector_norm.weight"], text_eps)
    m = cfg["spatial_merge_size"]
    grid = x.view(rows, cols, d).permute(2, 0, 1)[None]
    x = F.unfold(grid, kernel_size=m, stride=m).view(d * m * m, -1).t()
    x = F.linear(x, W["patch_merger.merging_layer.weight"])
    gelu = torch.nn.GELU(approximate="tanh" if cfg.get("projector_gelu_tanh_approximate", False) else "none")
    return F.linear(gelu(F.linear(x, W["vision_language_adapter.w_in.weight"])), W["vision_language_adapter.w_out.weight"])


# Deterministic tiny tower, mirrored by `tinyWeight` in the Zig test: element i of tensor `seed` is
# ((hash % 2048) - 1024) / 1024 * amp (+ 1 for a norm), exact in F32, then rounded to BF16.
TINY = dict(hidden_size=64, num_attention_heads=2, intermediate_size=96, num_hidden_layers=2, patch_size=14,
            image_size=1540, rope_theta=10000.0, spatial_merge_size=2, projector_gelu_tanh_approximate=True)
TINY_TEXT = 48
TINY_W, TINY_H = 84, 56


def tiny_vals(seed, n):
    i = np.arange(n, dtype=np.uint64)
    v = (i * np.uint64(2654435761) + np.uint64(seed) * np.uint64(97531)) & np.uint64(0xFFFFFFFF)
    v ^= v >> np.uint64(13)
    v = (v * np.uint64(0x5BD1E995)) & np.uint64(0xFFFFFFFF)
    v ^= v >> np.uint64(15)
    return ((v % np.uint64(2048)).astype(np.int64) - 1024).astype(np.float32) / np.float32(1024)


def tiny_tensor(seed, shape, amp, norm=False):
    x = tiny_vals(seed, int(np.prod(shape))) * np.float32(amp)
    if norm:
        x = x + np.float32(1)
    return torch.from_numpy(x.reshape(shape)).to(BF)


def tiny_weights():
    d, it, t, p = TINY["hidden_size"], TINY["intermediate_size"], TINY_TEXT, TINY["patch_size"]
    W = {
        "vision_encoder.patch_conv.weight": tiny_tensor(1, (d, 3, p, p), 1 / 16),
        "vision_encoder.ln_pre.weight": tiny_tensor(2, (d,), 1 / 4, True),
        "pre_mm_projector_norm.weight": tiny_tensor(3, (d,), 1 / 4, True),
        "patch_merger.merging_layer.weight": tiny_tensor(4, (d, 4 * d), 1 / 8),
        "vision_language_adapter.w_in.weight": tiny_tensor(5, (t, d), 1 / 4),
        "vision_language_adapter.w_out.weight": tiny_tensor(6, (t, t), 1 / 4),
    }
    leaves = [("attention_norm", (d,), 1 / 4, True), ("attention.wq", (d, d), 1 / 4, False),
              ("attention.wk", (d, d), 1 / 4, False), ("attention.wv", (d, d), 1 / 4, False),
              ("attention.wo", (d, d), 1 / 4, False), ("ffn_norm", (d,), 1 / 4, True),
              ("feed_forward.w1", (it, d), 1 / 4, False), ("feed_forward.w2", (d, it), 1 / 8, False),
              ("feed_forward.w3", (it, d), 1 / 4, False)]
    for layer in range(TINY["num_hidden_layers"]):
        for j, (leaf, shape, amp, norm) in enumerate(leaves):
            W[f"vision_encoder.transformer.layers.{layer}.{leaf}.weight"] = tiny_tensor(10 + 16 * layer + j, shape, amp, norm)
    return W


def tiny():
    pixels = torch.from_numpy(tiny_vals(7, 3 * TINY_H * TINY_W).reshape(3, TINY_H, TINY_W) * np.float32(2))
    out = tower(tiny_weights(), pixels, TINY, 1e-5).float()
    print(f"// [{out.shape[0]}, {out.shape[1]}]")
    flat = out.flatten().tolist()
    for r in range(0, len(flat), 8):
        print("    " + " ".join(f"{v!r}," for v in flat[r:r + 8]))


def synth(w, h):
    y, x = np.mgrid[0:h, 0:w].astype(np.uint64)
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(3):
        v = (x * np.uint64(2654435761) ^ y * np.uint64(40503) ^ np.uint64((c + 1) * 0x9E3779B1)) & np.uint64(0xFFFFFFFF)
        v = ((v ^ (v >> np.uint64(15))) * np.uint64(0x2C1B3C6D)) & np.uint64(0xFFFFFFFF)
        out[:, :, c] = ((v >> np.uint64(24)) & np.uint64(255)).astype(np.uint8)
    return out


def real(ckpt):
    from PIL import Image
    from safetensors import safe_open
    from mistral_common.protocol.instruct.chunk import ImageChunk
    from mistral_common.tokens.tokenizers.image import ImageConfig, ImageEncoder, SpecialImageIDs

    params = json.load(open(os.path.join(ckpt, "params.json")))
    cfg = params["vision_encoder"]
    index = json.load(open(os.path.join(ckpt, "consolidated.safetensors.index.json")))["weight_map"]
    prefixes = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")
    W = {}
    for shard in sorted({f for k, f in index.items() if k.startswith(prefixes)}):
        with safe_open(os.path.join(ckpt, shard), framework="pt") as f:
            for k in f.keys():
                if k.startswith(prefixes):
                    W[k] = f.get_tensor(k).float()
    enc = ImageEncoder(ImageConfig(image_patch_size=cfg["patch_size"], max_image_size=cfg["max_image_size"],
                                   spatial_merge_size=cfg["spatial_merge_size"]),
                       SpecialImageIDs(img=cfg["image_token_id"], img_break=cfg["image_break_token_id"],
                                       img_end=cfg["image_end_token_id"]))
    e = enc(ImageChunk(image=Image.fromarray(synth(130, 70), "RGB")))
    with torch.no_grad():
        out = tower(W, torch.from_numpy(e.image.astype(np.float32)), cfg, params.get("norm_eps", 1e-5)).float()
    print(f"// [{out.shape[0]}, {out.shape[1]}]: L2 norm, then columns 0, 96, ..., 2976")
    cols = list(range(0, out.shape[1], out.shape[1] // 32))[:32]
    for row in out:
        vals = [row.norm().item()] + [row[c].item() for c in cols]
        print("    .{ " + ", ".join(f"{v!r}" for v in vals) + " },")


if __name__ == "__main__":
    torch.set_num_threads(os.cpu_count() or 1)
    if len(sys.argv) == 2 and sys.argv[1] == "tiny":
        tiny()
    elif len(sys.argv) == 3 and sys.argv[1] == "real":
        real(sys.argv[2])
    else:
        sys.exit(__doc__)
