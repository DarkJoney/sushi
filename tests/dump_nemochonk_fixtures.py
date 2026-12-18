#!/usr/bin/env python3
"""NemoChonk (Mistral 5 Nano) reference forward and fixture writer, from the official Mistral vLLM model math
(`vllm/models/mistral/mistral_large5/nvidia/{model,wide_residual,gdp,indexer,sparse_mqa,moe,mlp,mtp}.py`), run
eagerly in torch on CPU over a raw consolidated checkpoint (`params.json` + `consolidated*.safetensors`).

    # a tiny raw checkpoint with random weights, and its oracle logits
    python3 tests/dump_nemochonk_fixtures.py tiny --out "$DIR"
    # reference logits of the real checkpoint for a few prompt ids
    python3 tests/dump_nemochonk_fixtures.py real --model "$SUSHI_MODELS_DIR/NemoChonk-Nano-95B-A7B-Preview" \
        --ids 1,3,1010,1044,4 --out ref.safetensors

Rounding points follow the official CUDA kernels: wide-residual factors in f32 (read factors rounded to the stream
dtype), RMSNorm over the bf16-rounded mix, GDP gates and recurrence in f32, router and indexer in f32, clamped
ReLU^2 in f32 with one output cast. Weight-only: BF16 weights carrying `.qscale_weight` are snapped to their FP8
grid (as vLLM's MXFP8 conversion does) and MXFP4 experts are dequantized exactly; activations stay BF16.
"""
import argparse
import json
import math
import os
import pathlib
import struct
import sys

import numpy as np
import torch

torch.set_grad_enabled(False)
BF16 = torch.bfloat16
F32 = torch.float32

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=F32)


# ── checkpoint ──────────────────────────────────────────────────────────────────────────────────────────────────────

class Raw:
    """Raw consolidated tensors by name, read lazily."""

    def __init__(self, root):
        from safetensors import safe_open
        self.root = pathlib.Path(root)
        idx = self.root / "consolidated.safetensors.index.json"
        if idx.exists():
            self.where = {k: self.root / v for k, v in json.loads(idx.read_text())["weight_map"].items()}
        else:
            f = self.root / "consolidated.safetensors"
            with safe_open(f, "pt") as h:
                self.where = {k: f for k in h.keys()}
        self.files = {}
        self.safe_open = safe_open

    def has(self, k):
        return k in self.where

    def get(self, k):
        f = self.where[k]
        if f not in self.files:
            self.files[f] = self.safe_open(f, "pt")
        return self.files[f].get_tensor(k)


def snap_fp8(w, scale):
    """A BF16 weight on its FP8 E4M3 grid of block-32 power-of-two scales (vLLM `quantize_weight_to_mxfp8`)."""
    sc = scale.to(F32).repeat_interleave(w.shape[1] // scale.shape[1], dim=1)
    q = (w.to(F32) / sc).clamp(-448, 448).to(torch.float8_e4m3fn).to(F32)
    return (q * sc).to(BF16)


def linear_weight(raw, name):
    w = raw.get(name + ".weight")
    if raw.has(name + ".qscale_weight"):
        w = snap_fp8(w, raw.get(name + ".qscale_weight"))
    return w


def mxfp4(codes, scales):
    """`[out, in/2]` U8 codes (low nibble even) and `[out, in/32]` UE8M0 scales -> `[out, in]` f32."""
    lo = (codes & 0x0F).long()
    hi = (codes >> 4).long()
    vals = torch.stack([E2M1[lo], E2M1[hi]], dim=-1).reshape(codes.shape[0], -1)
    s = scales.to(torch.int32)
    sf = torch.where(s == 0, torch.zeros_like(s, dtype=F32), torch.exp2((s - 127).to(F32)))
    return vals * sf.repeat_interleave(32, dim=1)


def blocks_of(pattern):
    out = []
    i = 0
    while i < len(pattern):
        mixer = "gdp" if pattern[i] == "M" else "dsa"
        nxt = pattern[i + 1] if i + 1 < len(pattern) else ""
        if nxt == "-":
            out.append((mixer, "dense", i, i + 1))
            i += 2
        elif nxt == "E":
            out.append((mixer, "moe", i, i))
            i += 2
        else:
            out.append((mixer, None, i, None))
            i += 1
    return out


# ── math ────────────────────────────────────────────────────────────────────────────────────────────────────────────

def mm(x, w):
    """A BF16 linear: f32 accumulation, BF16 result."""
    return (x.to(F32) @ w.to(F32).T).to(BF16)


def rms_norm(x, w, eps):
    x = x.to(F32)
    out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w.to(F32)
    return out.to(w.dtype)


def wide_read(streams, logit, norm_w, eps):
    """streams [T, R, H] in the stream dtype."""
    f = torch.sigmoid(logit.to(F32)).to(streams.dtype).to(F32)
    mix = torch.zeros(streams.shape[0], streams.shape[2], dtype=F32)
    for s in range(streams.shape[1]):
        mix = f[s] * streams[:, s].to(F32) + mix
    return rms_norm(mix.to(norm_w.dtype), norm_w, eps)


def wide_write(streams, update_f32, write_logit, ret_logit, max_forget):
    write = torch.sigmoid(write_logit.to(F32)) * 2.0
    ret = torch.sigmoid(-ret_logit.to(F32)) * -max_forget + 1.0
    x = streams.to(F32)
    out = update_f32[:, None, :] * write[None, :, None] + x * ret[None, :, None]
    return out.to(streams.dtype)


def clamped_relu2(x, scale):
    c = scale * torch.tanh(x.to(F32) / scale)
    r = torch.clamp_min(c, 0.0)
    return (r * r).to(x.dtype)


def l2norm(x, eps=1e-6):
    x = x.to(F32)
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def gdp_mixer(p, raw, pre, x, g):
    H, Dk, Dv, R, K = g["n_qk_heads"], g["qk_head_dim"], g["v_head_dim"], g["num_householder"], g["conv_kernel_size"]
    T = x.shape[0]
    a = pre + "attention."
    q = mm(x, raw.get(a + "wq.weight"))
    k = mm(x, raw.get(a + "wk.weight"))
    v = mm(x, raw.get(a + "wv.weight"))
    gate = mm(x, raw.get(a + "wo_gate.weight"))
    decay = mm(x, raw.get(a + "w_decay.weight"))
    beta = mm(x, raw.get(a + "w_beta.weight"))
    qkv = torch.cat([q, k, v], -1).to(F32)
    conv_w = torch.cat([raw.get(a + "q_conv1d.weight"), raw.get(a + "k_conv1d.weight"), raw.get(a + "v_conv1d.weight")], 0).to(F32)
    padded = torch.cat([torch.zeros(K - 1, qkv.shape[1]), qkv], 0)
    conv = torch.zeros_like(qkv)
    for t in range(T):
        conv[t] = (padded[t:t + K] * conv_w.T).sum(0)
    mixed = torch.nn.functional.silu(conv).to(BF16)
    qd, kd = H * Dk, H * R * Dk
    qh = l2norm(mixed[:, :qd].reshape(T, H, Dk)) * Dk ** -0.5
    kh = l2norm(mixed[:, qd:qd + kd].reshape(T, H, R, Dk))
    vh = mixed[:, qd + kd:].reshape(T, H, R, Dv).to(F32)
    a_log = raw.get(a + "decay.A_log").to(F32)
    dt_bias = raw.get(a + "decay.dt_bias").to(F32)
    log_g = -a_log.exp() * torch.nn.functional.softplus(decay.to(F32) + dt_bias)
    if g.get("decay_lower_bound") is not None:
        log_g = log_g.clamp_min(g["decay_lower_bound"])
    gg = log_g.exp()
    bb = torch.sigmoid(beta.to(F32)).reshape(T, H, R)
    S = torch.zeros(H, Dv, Dk)
    y = torch.zeros(T, H, Dv)
    for t in range(T):
        S = S * gg[t][:, None, None]
        for r in range(R):
            kr = kh[t, :, r]
            kv = (S * kr[:, None, :]).sum(-1)
            delta = (vh[t, :, r] - kv) * bb[t, :, r][:, None]
            S = S + delta[:, :, None] * kr[:, None, :]
        y[t] = (S * qh[t][:, None, :]).sum(-1)
    y = y.to(BF16).to(F32).reshape(T, H, Dv)
    z = gate.to(F32).reshape(T, H, Dv)
    yz = y * torch.nn.functional.silu(z)
    yn = yz * torch.rsqrt(yz.pow(2).mean(-1, keepdim=True) + p["norm_eps"])
    o = (yn.reshape(T, H * Dv) * raw.get(a + "o_norm.weight").to(F32)).to(BF16)
    return mm(o, raw.get(a + "wo.weight"))


def layer_norm(x, w, b, eps):
    x = x.to(F32)
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    return ((x - mu) * torch.rsqrt(var + eps) * w.to(F32) + b.to(F32)).to(BF16)


def ue8m0_quant(x, floor=0.0):
    """Per-row block-128 FP8 quantization with an upward power-of-two scale."""
    amax = x.abs().amax(-1, keepdim=True).clamp_min(floor)
    scale = torch.where(amax > 0, torch.exp2(torch.ceil(torch.log2(amax / 448.0))), torch.ones_like(amax))
    q = (x / scale).clamp(-448, 448).to(torch.float8_e4m3fn).to(F32)
    return q, scale


def dsa_mixer(p, raw, pre, x, d, sharing, fp8_kv, shared_sel):
    T = x.shape[0]
    a = pre + "attention."
    nh, hd = p["n_heads"], p["head_dim"]
    q = mm(x, linear_weight(raw, a + "wq")).reshape(T, nh, hd)
    k = mm(x, linear_weight(raw, a + "wk")).reshape(T, hd)
    v = mm(x, linear_weight(raw, a + "wv")).reshape(T, hd)
    if fp8_kv:
        kq, ks = ue8m0_quant(k.to(F32).reshape(T, hd // 128, 128), d.get("fp8_kv_cache_scale_floor") or 0.0)
        vq, vs = ue8m0_quant(v.to(F32).reshape(T, hd // 128, 128), d.get("fp8_kv_cache_scale_floor") or 0.0)
        k = (kq * ks).reshape(T, hd).to(BF16)
        v = (vq * vs).reshape(T, hd).to(BF16)
    sel = None
    if sharing == "full" and T > d["topk"]:
        ih, idim = d["n_heads"], d["head_dim"]
        eps = d.get("norm_eps", 1e-6)
        ia = a + "indexer."
        iq = mm(layer_norm(x, raw.get(ia + "q_input_norm.weight"), raw.get(ia + "q_input_norm.bias"), eps), linear_weight(raw, ia + "wq_b")).reshape(T, ih, idim)
        ik = layer_norm(mm(x, raw.get(ia + "wk.weight")), raw.get(ia + "k_norm.weight"), raw.get(ia + "k_norm.bias"), eps).to(F32)
        iw = mm(x, raw.get(ia + "weights_proj.weight")).to(F32) * (idim ** -0.5 * ih ** -0.5)
        iqf = iq.to(F32)
        if d.get("fp8_indexer", True):
            iqq, iqs = ue8m0_quant(iqf, d.get("fp8_indexer_q_amax_floor") or 0.0)
            iqf = iqq
            iw = iw * iqs[..., 0]
            ikq, iks = ue8m0_quant(ik, d.get("fp8_indexer_k_amax_floor") or 0.0)
            ik = ikq * iks
        scores = torch.einsum("thd,sd->ths", iqf, ik).clamp_min(0)
        scores = (scores * iw[:, :, None]).sum(1)
        causal = torch.ones(T, T, dtype=torch.bool).tril()
        scores = scores.masked_fill(~causal, float("-inf"))
        sel = torch.zeros(T, T, dtype=torch.bool)
        for t in range(T):
            n = t + 1
            if n <= d["topk"]:
                sel[t, :n] = True
            else:
                order = sorted(range(n), key=lambda s: (-scores[t, s].item(), s))[: d["topk"]]
                sel[t, order] = True
    elif sharing == "shared":
        sel = shared_sel
    att = torch.einsum("thd,sd->ths", q.to(F32), k.to(F32)) * hd ** -0.5
    mask = torch.ones(T, T, dtype=torch.bool).tril()
    if sel is not None:
        mask = mask & sel
    att = att.masked_fill(~mask[:, None, :], float("-inf")).softmax(-1)
    out = torch.einsum("ths,sd->thd", att, v.to(F32)).to(BF16).reshape(T, nh * hd)
    return mm(out, linear_weight(raw, a + "wo")), (sel if sharing == "full" and sel is not None else shared_sel)


def moe_ffn(p, raw, pre, ffn_in, shortcut, m):
    T = ffn_in.shape[0]
    scale = p.get("squared_relu_tanh_clamp_scale", 16.0)
    shared = mm(clamped_relu2(mm(ffn_in, linear_weight(raw, pre + "shared_experts.w1")), scale), linear_weight(raw, pre + "shared_experts.w2"))
    logits = shortcut.to(F32) @ raw.get(pre + "gate.weight").to(F32).T
    scores = torch.sigmoid(logits)
    bias = raw.get(pre + "router_biases").to(F32)
    keys = (logits + bias) if m.get("router_bias_space", "score") == "logit" else (scores + bias)
    latent = mm(shortcut, raw.get(pre + "routed_expert_down_proj.weight"))
    routed = torch.zeros(T, latent.shape[1], dtype=F32)
    picks = []
    for t in range(T):
        ids = sorted(range(keys.shape[1]), key=lambda e: (-keys[t, e].item(), e))[: m["num_experts_per_tok"]]
        w = scores[t, ids]
        w = w / w.sum() * m["routed_scale"]
        picks.append(ids)
        for e, we in zip(ids, w):
            ep = f"{pre}experts.{e}."
            w1 = mxfp4(raw.get(ep + "w1.weight"), raw.get(ep + "w1.weight_scale"))
            w2 = mxfp4(raw.get(ep + "w2.weight"), raw.get(ep + "w2.weight_scale"))
            h = clamped_relu2(mm(latent[t:t + 1], w1), scale)
            routed[t] += we * mm(h, w2)[0].to(F32)
    routed = rms_norm(routed.to(BF16), raw.get(pre + "routed_expert_norm.weight"), p["norm_eps"])
    up = mm(routed, raw.get(pre + "routed_expert_up_proj.weight"))
    return up, shared, picks


def forward(raw, p, ids, fp8_kv=None, taps=None):
    """Logits `[T, vocab]` f32 for prompt `ids` from a fresh cache."""
    blocks = blocks_of(p["hybrid_layer_pattern"])
    wr = p["residual"]["wide_residual"]
    R, mf = wr["num_residuals"], wr["retention"]["max_forget"]
    eps = p["norm_eps"]
    d = p.get("dsa") or {}
    sharing = (d.get("sharing") or "").split(",") if d.get("sharing") else None
    fp8_kv = d.get("fp8_kv_cache", False) if fp8_kv is None else fp8_kv
    emb = raw.get("tok_embeddings.weight")[torch.tensor(ids)]
    streams = emb[:, None, :].repeat(1, R, 1)
    shared_sel = None
    for b, (mixer, ffn, ms, fs) in enumerate(blocks):
        mp = f"layers.{ms}."
        x = wide_read(streams, raw.get(mp + "attention_connection.reader.read_logit"), raw.get(mp + "attention_norm.weight"), eps)
        shortcut = None
        if ffn == "moe":
            shortcut = wide_read(streams, raw.get(f"layers.{fs}.shortcut_moe_reader.read_logit"), raw.get(f"layers.{fs}.shortcut_moe_pre_norm.weight"), eps)
        if mixer == "gdp":
            upd = gdp_mixer(p, raw, mp, x, p["gdp"])
        else:
            mode = sharing[ms % len(sharing)] if sharing else "full"
            upd, shared_sel = dsa_mixer(p, raw, mp, x, d, mode, fp8_kv, shared_sel)
        streams = wide_write(streams, upd.to(F32), raw.get(mp + "attention_connection.writer.write_logit"), raw.get(mp + "attention_connection.writer.discount.retention_logit"), mf)
        if ffn is not None:
            fp = f"layers.{fs}."
            fin = wide_read(streams, raw.get(fp + "ffn_connection.reader.read_logit"), raw.get(fp + "ffn_norm.weight"), eps)
            if ffn == "dense":
                upd = mm(clamped_relu2(mm(fin, linear_weight(raw, fp + "ffn.ffn.w1")), p.get("squared_relu_tanh_clamp_scale", 16.0)), linear_weight(raw, fp + "ffn.ffn.w2")).to(F32)
            else:
                up, shared, picks = moe_ffn(p, raw, fp, fin, shortcut, p["moe"])
                upd = up.to(F32) + shared.to(F32)
                if taps is not None:
                    taps[f"picks.{b}"] = torch.tensor(picks, dtype=torch.int32)
            streams = wide_write(streams, upd, raw.get(fp + "ffn_connection.writer.write_logit"), raw.get(fp + "ffn_connection.writer.discount.retention_logit"), mf)
        if taps is not None:
            taps[f"streams.{b}"] = streams.to(F32)
    h = wide_read(streams, raw.get("wide_residual_readout.read_logit"), raw.get("norm.weight"), eps)
    if taps is not None:
        taps["final_hidden"] = h.to(F32)
    return h.to(F32) @ raw.get("output.weight").to(F32).T


def mtp_rows(raw, p, next_ids, hidden):
    """The MTP head (`mtp.py` `MistralLarge5MTPModel`, megatron norms, one single-stream layer) over rows that each pair
    the token after a position with that position's hidden, from an empty head cache, causally. Row `i` reads
    `norm_e(embed(next_ids[i]))` beside `norm_h(hidden[i])`; `hidden` is the target's post-readout final-normed hidden
    (`target_activation_layers = -1`, what the target's forward returns) or, chained, the head's own output. Returns the
    head's output `[n, H]` bf16 (`mtp_norm(ffn + residual)`), whose f32 product with the target's LM head is the draft.

    The fused add-RMSNorms follow vLLM's `_fused_add_rms_norm`: the sum in f32, normalized from that f32 sum, the
    residual kept rounded to bf16 (the weight applied in f32 before one rounding, as every norm here);
    `routed + shared` is one bf16 add. The layer's DSA always indexes (`has_indexer`) and keeps BF16 K/V
    (`mtp.dsa.fp8_kv_cache = false`)."""
    eps = p["norm_eps"]
    mp = "mtp_layers.0."
    e = rms_norm(raw.get("tok_embeddings.weight")[torch.tensor(next_ids)], raw.get("mtp_norm_e.weight"), eps)
    h = rms_norm(hidden.to(BF16), raw.get("mtp_norm_h.weight"), eps)
    x = mm(torch.cat([e, h], -1), linear_weight(raw, "mtp_linear"))
    na = rms_norm(x, raw.get(mp + "attention_norm.weight"), eps)
    md = p["mtp"]["dsa"]
    attn, _ = dsa_mixer(p, raw, mp, na, md, "full", md.get("fp8_kv_cache", False), None)
    s = attn.to(F32) + x.to(F32)
    resid = s.to(BF16)
    nf = rms_norm(s, raw.get(mp + "ffn_norm.weight"), eps)
    routed_in = rms_norm(x, raw.get(mp + "shortcut_moe_pre_norm.weight"), eps)
    up, shared, _ = moe_ffn(p, raw, mp, nf, routed_in, p["moe"])
    ffn = (up.to(F32) + shared.to(F32)).to(BF16)
    return rms_norm(ffn.to(F32) + resid.to(F32), raw.get("mtp_norm.weight"), eps)


def mtp_chain(raw, p, ids, hidden, logits, depth):
    """Teacher-forced head rows over a prompt plus a `depth`-step chain at its end, as a draft round runs them: row
    `i < T` pairs `ids[i+1]` (the trunk's argmax `t1` for the last) with the trunk's `hidden[i]`; row `T + j` pairs the
    chain's previous draft with the head's own previous output. Returns the rows' token ids and draft logits."""
    head = raw.get("output.weight").to(F32)
    t1 = int(logits[-1].argmax())
    next_ids = list(ids[1:]) + [t1]
    hs = hidden.to(BF16)
    out = mtp_rows(raw, p, next_ids, hs)
    for _ in range(depth - 1):
        d = int((out[-1].to(F32) @ head.T).argmax())
        next_ids.append(d)
        hs = torch.cat([hs, out[-1:]], 0)
        out = mtp_rows(raw, p, next_ids, hs)
    return next_ids, out.to(F32) @ head.T


# ── tiny checkpoint ─────────────────────────────────────────────────────────────────────────────────────────────────

TINY = {
    "dim": 128, "n_layers": 8, "head_dim": 128, "hidden_dim": 256, "n_heads": 2, "n_kv_heads": 1, "rope_theta": 10000.0,
    "norm_eps": 1e-05, "vocab_size": 1024, "tied_embeddings": False, "max_position_embeddings": 65536, "nope": "nope",
    "dsa": {"topk": 4, "n_heads": 2, "head_dim": 128, "rope_head_dim": 0, "match_nope": True, "ssmax_scaling": False,
            "norm_eps": 1e-06, "sharing": "off,off,full,off,off,off,off,full", "fp8_indexer": True, "fp8_kv_cache": True},
    "moe": {"num_experts": 8, "num_experts_per_tok": 2, "routed_scale": 3.16, "expert_hidden_dim": 64, "num_shared_experts": 1,
            "expert_latent_dim": 64, "expert_latent_rms_norm": True, "shortcut_moe_pos1": True, "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True, "router_bias_space": "score"},
    "mtp": {"n_layers": 1, "depth": 3, "norm_strategy": "megatron", "is_moe": True, "nope": "nope", "shortcut_moe": True,
            "target_activation_layers": "-1",
            "dsa": {"topk": 4, "n_heads": 2, "head_dim": 128, "rope_head_dim": 0, "match_nope": True, "ssmax_scaling": False,
                    "norm_eps": 1e-06, "sharing": None, "fp8_indexer": True, "fp8_kv_cache": False}},
    "hybrid_layer_pattern": "M-*EMEM*", "layer_naming_convention": "megatron", "ffn_type": "squared_relu",
    "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": True,
    "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 32, "v_head_dim": 16, "conv_kernel_size": 4, "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": 3},
    "residual": {"residual_discount": None, "wide_residual": {"num_residuals": 3, "wide_embedding": False, "write_init_scale": 0.01,
                                                              "retention": {"init": 0.999, "max_forget": 0.1}}},
}


def rand_fp8_weight(gen, out, inn, std):
    """A BF16 weight and its power-of-two block-32 qscale, as the release stores qscaled projections."""
    w = (torch.randn(out, inn, generator=gen) * std).to(BF16)
    amax = w.to(F32).reshape(out, inn // 32, 32).abs().amax(-1)
    scale = torch.exp2(torch.ceil(torch.log2(amax.clamp_min(1e-12) / 448.0)))
    return w, scale


def rand_mxfp4(gen, out, inn):
    codes = torch.randint(0, 256, (out, inn // 2), generator=gen, dtype=torch.int32).to(torch.uint8)
    scales = torch.randint(118, 124, (out, inn // 32), generator=gen, dtype=torch.int32).to(torch.uint8)
    return codes, scales


def write_tiny(out_dir, seed=1):
    from safetensors.torch import save_file
    gen = torch.Generator().manual_seed(seed)
    p = TINY
    H, V = p["dim"], p["vocab_size"]
    g, d, m = p["gdp"], p["dsa"], p["moe"]
    R = p["residual"]["wide_residual"]["num_residuals"]
    t = {}

    def bf(*shape, std=0.05, mean=0.0):
        return (torch.randn(*shape, generator=gen) * std + mean).to(BF16)

    def qlin(name, out, inn):
        w, s = rand_fp8_weight(gen, out, inn, 0.05)
        t[name + ".weight"] = w
        t[name + ".qscale_weight"] = s

    def conn(pre):
        t[pre + "reader.read_logit"] = bf(R, std=0.5)
        t[pre + "writer.write_logit"] = bf(R, std=0.5, mean=-1.0)
        t[pre + "writer.discount.retention_logit"] = bf(R, std=0.5, mean=4.0)

    def moe(pre, latent, inter):
        t[pre + "gate.weight"] = bf(m["num_experts"], H, std=0.1)
        t[pre + "router_biases"] = (torch.randn(m["num_experts"], generator=gen) * 0.01).to(F32)
        t[pre + "routed_expert_down_proj.weight"] = bf(latent, H)
        t[pre + "routed_expert_up_proj.weight"] = bf(H, latent)
        t[pre + "routed_expert_norm.weight"] = bf(latent, std=0.1, mean=1.0)
        qlin(pre + "shared_experts.w1", inter, H)
        qlin(pre + "shared_experts.w2", H, inter)
        for e in range(m["num_experts"]):
            for wn, (o, i) in (("w1", (inter, latent)), ("w2", (latent, inter))):
                c, s = rand_mxfp4(gen, o, i)
                t[f"{pre}experts.{e}.{wn}.weight"] = c
                t[f"{pre}experts.{e}.{wn}.weight_scale"] = s

    def dsa(pre):
        nh, hd = p["n_heads"], p["head_dim"]
        qlin(pre + "attention.wq", nh * hd, H)
        qlin(pre + "attention.wk", hd, H)
        qlin(pre + "attention.wv", hd, H)
        qlin(pre + "attention.wo", H, nh * hd)
        ia = pre + "attention.indexer."
        t[ia + "q_input_norm.weight"] = bf(H, std=0.1, mean=1.0)
        t[ia + "q_input_norm.bias"] = bf(H, std=0.1)
        qlin(ia + "wq_b", d["n_heads"] * d["head_dim"], H)
        t[ia + "wk.weight"] = bf(d["head_dim"], H)
        t[ia + "k_norm.weight"] = bf(d["head_dim"], std=0.1, mean=1.0)
        t[ia + "k_norm.bias"] = bf(d["head_dim"], std=0.1)
        t[ia + "weights_proj.weight"] = bf(d["n_heads"], H, std=0.1)

    t["tok_embeddings.weight"] = bf(V, H, std=1.0)
    t["output.weight"] = bf(V, H)
    t["norm.weight"] = bf(H, std=0.1, mean=1.0)
    t["wide_residual_readout.read_logit"] = bf(R, std=0.5)
    Hh, Dk, Dv, Rr = g["n_qk_heads"], g["qk_head_dim"], g["v_head_dim"], g["num_householder"]
    for (mixer, ffn, ms, fs) in blocks_of(p["hybrid_layer_pattern"]):
        mp = f"layers.{ms}."
        t[mp + "attention_norm.weight"] = bf(H, std=0.1, mean=1.0)
        conn(mp + "attention_connection.")
        if mixer == "gdp":
            a = mp + "attention."
            t[a + "wq.weight"] = bf(Hh * Dk, H)
            t[a + "wk.weight"] = bf(Hh * Rr * Dk, H)
            t[a + "wv.weight"] = bf(Hh * Rr * Dv, H)
            t[a + "wo_gate.weight"] = bf(Hh * Dv, H)
            t[a + "wo.weight"] = bf(H, Hh * Dv)
            t[a + "w_decay.weight"] = bf(Hh, H, std=0.2)
            t[a + "w_beta.weight"] = bf(Hh * Rr, H, std=0.2)
            t[a + "q_conv1d.weight"] = bf(Hh * Dk, g["conv_kernel_size"], std=0.3)
            t[a + "k_conv1d.weight"] = bf(Hh * Rr * Dk, g["conv_kernel_size"], std=0.3)
            t[a + "v_conv1d.weight"] = bf(Hh * Rr * Dv, g["conv_kernel_size"], std=0.3)
            t[a + "decay.A_log"] = bf(Hh, std=0.5)
            t[a + "decay.dt_bias"] = bf(Hh, std=0.5)
            t[a + "o_norm.weight"] = bf(Hh * Dv, std=0.1, mean=1.0)
        else:
            dsa(mp)
        if ffn is not None:
            fp = f"layers.{fs}."
            t[fp + "ffn_norm.weight"] = bf(H, std=0.1, mean=1.0)
            conn(fp + "ffn_connection.")
            if ffn == "dense":
                qlin(fp + "ffn.ffn.w1", p["hidden_dim"], H)
                qlin(fp + "ffn.ffn.w2", H, p["hidden_dim"])
            else:
                t[fp + "shortcut_moe_reader.read_logit"] = bf(R, std=0.5)
                t[fp + "shortcut_moe_pre_norm.weight"] = bf(H, std=0.1, mean=1.0)
                moe(fp, m["expert_latent_dim"], m["expert_hidden_dim"])
    # MTP: one DSA + latent-MoE layer with BF16 KV.
    qlin("mtp_linear", H, 2 * H)
    t["mtp_norm_e.weight"] = bf(H, std=0.1, mean=1.0)
    t["mtp_norm_h.weight"] = bf(H, std=0.1, mean=1.0)
    # A head output 40x the trunk's norm scale makes its LM-head draft confident (a near-uniform random head's drafts
    # are never worth a verify row to the served width policy, so a served request would draft nothing). The same
    # one draw from `gen` keeps every other tensor's bytes.
    t["mtp_norm.weight"] = bf(H, std=4.0, mean=40.0)
    t["mtp_layers.0.attention_norm.weight"] = bf(H, std=0.1, mean=1.0)
    t["mtp_layers.0.ffn_norm.weight"] = bf(H, std=0.1, mean=1.0)
    t["mtp_layers.0.shortcut_moe_pre_norm.weight"] = bf(H, std=0.1, mean=1.0)
    dsa("mtp_layers.0.")
    moe("mtp_layers.0.", m["expert_latent_dim"], m["expert_hidden_dim"])

    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in t.items()}, str(out / "consolidated.safetensors"), metadata={"format": "pt"})
    (out / "params.json").write_text(json.dumps(p, indent=2) + "\n")
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("tiny")
    a.add_argument("--out", required=True)
    a.add_argument("--seed", type=int, default=1)
    # 128 puts the routed experts on the STQ grid, so the checkpoint also converts to an STQ pack.
    a.add_argument("--expert-dim", type=int, default=TINY["moe"]["expert_hidden_dim"])
    b = sub.add_parser("real")
    b.add_argument("--model", required=True)
    b.add_argument("--ids", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--bf16-kv", action="store_true")
    args = ap.parse_args()
    from safetensors.torch import save_file
    if args.cmd == "tiny":
        TINY["moe"]["expert_hidden_dim"] = TINY["moe"]["expert_latent_dim"] = args.expert_dim
        root = write_tiny(args.out, args.seed)
        raw = Raw(root)
        p = json.loads((root / "params.json").read_text())
        prompts = {"short": [1, 17, 40, 41, 18, 3, 900, 901, 4], "long": [1] + [(i * 37) % 1000 + 20 for i in range(23)]}
        res = {}
        for name, ids in prompts.items():
            for kv_name, fp8 in (("fp8kv", True), ("bf16kv", False)):
                taps = {}
                logits = forward(raw, p, ids, fp8_kv=fp8, taps=taps)
                res[f"{name}.{kv_name}.logits"] = logits
                res[f"{name}.{kv_name}.final_hidden"] = taps["final_hidden"]
                if fp8:
                    mtp_ids, mtp_logits = mtp_chain(raw, p, ids, taps["final_hidden"], logits, p["mtp"]["depth"])
                    res[f"{name}.mtp.ids"] = torch.tensor(mtp_ids, dtype=torch.int32)
                    res[f"{name}.mtp.logits"] = mtp_logits
            res[f"{name}.ids"] = torch.tensor(ids, dtype=torch.int32)
        # The shared Cooler contract's oracle prompt.
        res["ids"] = res["long.ids"].clone()
        save_file({k: v.contiguous() for k, v in res.items()}, str(root / "oracle.safetensors"))
    else:
        raw = Raw(args.model)
        p = json.loads((pathlib.Path(args.model) / "params.json").read_text())
        ids = [int(x) for x in args.ids.split(",")]
        taps = {}
        logits = forward(raw, p, ids, fp8_kv=not args.bf16_kv, taps=taps)
        taps["logits"] = logits
        taps["ids"] = torch.tensor(ids, dtype=torch.int32)
        save_file({k: v.contiguous() for k, v in taps.items()}, args.out)


if __name__ == "__main__":
    main()
