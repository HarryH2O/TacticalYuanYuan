# -*- coding: utf-8 -*-
"""ref_numpy.py —— MiniYuanYuan m12l_d384 的纯 numpy 参考实现。

目的有两个：
  1. 把 PyTorch 的 forward 逐层拆开，确认我们对架构的理解是对的（与 torch logits 对齐）。
  2. 作为后续纯 Java int8 内核的数值基准：Java 侧输出必须能对齐这里的 fp32 结果。

架构（configs/m12l_d384_stdgqa_kv2_bicrossgate1152_share2_w1088.json）：
  vocab 8302, d 384, 12 层, 12 Q 头 / 2 KV 头, head_dim 32, i 1152,
  ffn_share_group 2（6 组共享 BiCrossGateFFN）, RoPE theta 1e6, RMSNorm eps 1e-6,
  tie_word_embeddings=True（lm_head 复用 embed_tokens）。

用法：
  python ref_numpy.py                # 与 torch 对齐校验 + 单核延迟
  python ref_numpy.py --int8         # 额外跑 int8 权重量化版本，看精度损失
"""
import argparse
import io
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MINI = os.path.join(ROOT, "MiniYuanYuan")
# 默认用 SFT 后的权重做对齐基准：预训练权重和线上模型已经不是同一个分布，
# 拿它对齐只能证明「内核没写错」，证明不了「线上权重跑得对」。
# 需要回到预训练权重时用环境变量 TCBC_WEIGHTS 覆盖。
WEIGHTS = os.environ.get(
    "TCBC_WEIGHTS",
    os.path.join(ROOT, "runs", "sft_v16", "chosen_ep8.pt"))
VOCAB = os.path.join(MINI, "corpus", "vocab_v2.json")


# ---------------------------------------------------------------- 基础算子
def rms_norm(x, w, eps):
    """F.rms_norm(x, (dim,), w, eps)：x / sqrt(mean(x^2)+eps) * w"""
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + eps)) * w


def silu(x):
    return x / (1.0 + np.exp(-x))


def gelu(x):
    """F.gelu 默认 approximate='none'：0.5x(1+erf(x/sqrt2))"""
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def _erf(x):
    # numpy 没有 erf，用 math.erf 向量化；只有 FFN 里用，量不大
    return np.vectorize(math.erf, otypes=[np.float64])(x).astype(x.dtype)


def build_rope(head_dim, max_pos, theta):
    """对齐 precompute_freqs_cis：freqs 半维复制成 head_dim，再乘位置。"""
    inv = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    t = np.arange(max_pos, dtype=np.float64)
    freqs = np.outer(t, inv)                       # (max_pos, head_dim/2)
    cos = np.concatenate([np.cos(freqs), np.cos(freqs)], axis=-1).astype(np.float32)
    sin = np.concatenate([np.sin(freqs), np.sin(freqs)], axis=-1).astype(np.float32)
    return cos, sin


def apply_rope(x, cos, sin):
    """x: (T, H, D)；cos/sin: (T, D)。半维旋转。"""
    half = x.shape[-1] // 2
    c = cos[:, None, :half]
    s = sin[:, None, :half]
    x1 = x[..., :half]
    x2 = x[..., half:]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


# ---------------------------------------------------------------- 权重
class Weights(object):
    def __init__(self, path=WEIGHTS, int8=False):
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        sd = ck["model"]
        self.cfg = ck["cfg"]
        self.int8 = int8
        self.w = {}
        self.scale = {}
        for k, v in sd.items():
            a = v.to(torch.float32).numpy()
            # 词嵌入与 lm_head（tie）保持 fp32：量化它会让输入分布整体偏移，
            # 实测 top1 直接错；Java 内核同样只量化 attention/FFN 的线性层。
            quantizable = (int8 and a.ndim == 2 and "embed_tokens" not in k)
            if quantizable:
                # 逐输出通道对称量化（Java 内核会用同一套方案）
                amax = np.abs(a).max(axis=1, keepdims=True)
                s = np.maximum(amax / 127.0, 1e-8).astype(np.float32)
                q = np.clip(np.rint(a / s), -127, 127).astype(np.int8)
                self.w[k] = q
                self.scale[k] = s
            else:
                self.w[k] = a.astype(np.float32)

    def lin(self, x, name):
        """x @ W^T。int8 模式下走「反量化后 sgemm」，只为测精度，不代表 Java 真实速度。"""
        W = self.w[name]
        if not self.int8 or name not in self.scale:
            return x @ W.T
        s = self.scale[name]
        return (x @ W.astype(np.float32).T) * s.T


# ---------------------------------------------------------------- 前向
class Model(object):
    def __init__(self, weights):
        self.W = weights
        c = weights.cfg
        self.d = int(c["hidden_size"])
        self.n_layers = int(c["num_hidden_layers"])
        self.n_heads = int(c["num_attention_heads"])
        self.n_kv = int(c["num_key_value_heads"])
        self.hd = int(c["head_dim"])
        self.n_rep = self.n_heads // self.n_kv
        self.i = int(c["intermediate_size"])
        self.ffn_share = int(c["ffn_share_group"])
        self.eps = float(c["rms_norm_eps"])
        self.cos, self.sin = build_rope(self.hd, int(c["max_position_embeddings"]),
                                        float(c["rope_theta"]))
        self.scale = 1.0 / math.sqrt(self.hd)

    def forward(self, ids, verbose=False):
        """ids: list[int]，返回最后位置的 logits（fp32，长度 vocab）。"""
        W = self.W
        T = len(ids)
        x = W.w["model.embed_tokens.weight"][ids].astype(np.float32)   # (T, d)

        # KV cache 在本参考实现里直接每层重算全序列，T 很小无所谓
        for L in range(self.n_layers):
            p = "model.layers.%d." % L
            h = rms_norm(x, W.w[p + "input_layernorm.weight"], self.eps)

            q = W.lin(h, p + "self_attn.q_proj.weight").reshape(T, self.n_heads, self.hd)
            k = W.lin(h, p + "self_attn.k_proj.weight").reshape(T, self.n_kv, self.hd)
            v = W.lin(h, p + "self_attn.v_proj.weight").reshape(T, self.n_kv, self.hd)

            q = rms_norm(q, W.w[p + "self_attn.q_norm.weight"], self.eps)
            k = rms_norm(k, W.w[p + "self_attn.k_norm.weight"], self.eps)

            q = apply_rope(q, self.cos[:T], self.sin[:T])
            k = apply_rope(k, self.cos[:T], self.sin[:T])

            # GQA：KV 头复制 n_rep 份
            kk = np.repeat(k, self.n_rep, axis=1)      # (T, n_heads, hd)
            vv = np.repeat(v, self.n_rep, axis=1)

            # (heads, T, hd) @ (heads, hd, T) -> (heads, T, T)
            scores = np.einsum("thd,shd->hts", q, kk) * self.scale
            mask = np.triu(np.ones((T, T), dtype=bool), k=1)
            scores = np.where(mask[None, :, :], -np.inf, scores)
            scores = scores - scores.max(axis=-1, keepdims=True)
            prob = np.exp(scores)
            prob = prob / prob.sum(axis=-1, keepdims=True)
            attn = np.einsum("hts,shd->thd", prob, vv).reshape(T, self.n_heads * self.hd)
            x = x + W.lin(attn, p + "self_attn.o_proj.weight")

            h2 = rms_norm(x, W.w[p + "post_attention_layernorm.weight"], self.eps)
            g = "model.ffn_groups.%d." % (L // self.ffn_share)
            qq = W.lin(h2, g + "q.weight")                     # (T, 2d)
            q1, q2 = qq[:, :self.d], qq[:, self.d:]
            a = gelu(q1 * h2)
            c = silu(q2 * h2)
            gate = W.lin(np.concatenate([a, c], axis=-1), g + "gate_proj.weight")   # (T, i)
            up = W.lin(h2, g + "up_proj.weight")                                     # (T, i)
            x = x + W.lin(gate * up, g + "down_proj.weight")

        x = rms_norm(x, W.w["model.norm.weight"], self.eps)
        # lm_head 与 embed 共享权重
        return W.lin(x, "model.embed_tokens.weight")[ -1 ]


# ---------------------------------------------------------------- 对齐校验
def compare_torch(ids, np_logits):
    """用 PyTorch 原模型跑同一串 ids，比较最后位置 logits。"""
    import torch
    sys.path.insert(0, os.path.join(MINI, "moxing"))
    sys.path.insert(0, MINI)
    from moxing.model_p4 import LMP4
    ck = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    model = LMP4(ck["cfg"]).eval()
    model.load_state_dict(ck["model"])
    with torch.inference_mode():
        out = model(torch.tensor([ids], dtype=torch.long), logits_to_keep=1)
    t = out["logits"][0, -1].float().numpy()
    diff = np.abs(t - np_logits)
    denom = np.maximum(np.abs(t), 1e-6)
    print("  torch vs numpy : max|Δ| %.5f  mean|Δ| %.6f  max rel %.4f%%"
          % (diff.max(), diff.mean(), 100.0 * (diff / denom).max()))
    print("  argmax torch=%d numpy=%d  top1一致=%s"
          % (int(t.argmax()), int(np_logits.argmax()),
             int(t.argmax()) == int(np_logits.argmax())))
    return float(diff.max())


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--no-torch", action="store_true")
    ap.add_argument("--text", default="去B点")
    args = ap.parse_args()

    with io.open(VOCAB, encoding="utf-8") as f:
        voc = json.load(f)
    stoi = {t: i for i, t in enumerate(voc["tokens"])}
    ids = [stoi.get(ch, 1) for ch in args.text]
    print("文本 %r -> %d token" % (args.text, len(ids)))

    t0 = time.perf_counter()
    W = Weights(int8=args.int8)
    t_load = time.perf_counter() - t0
    m = Model(W)
    n_par = sum(int(np.prod(a.shape)) for a in W.w.values())
    print("加载 %.1f ms ｜ 权重 %d 个张量 ｜ %.2fM 参数 ｜ %s"
          % (t_load * 1000, len(W.w), n_par / 1e6, "int8" if args.int8 else "fp32"))

    t0 = time.perf_counter()
    logits = m.forward(ids)
    t_fwd = time.perf_counter() - t0
    print("前向 %d token 共 %.1f ms（含首次调用开销）" % (len(ids), t_fwd * 1000))

    if not args.no_torch:
        try:
            compare_torch(ids, logits)
        except Exception as exc:
            print("  torch 对齐跳过: %s" % exc)

    # 单 token 解码延迟：每次只跑 1 个 token，模拟 KV-cache 解码（这里没缓存，属于上界）
    m.forward(ids)
    n = 20
    t0 = time.perf_counter()
    for _ in range(n):
        m.forward(ids)
    per = (time.perf_counter() - t0) / n
    print("numpy 无缓存重算 %d token 全序列：%.1f ms/次" % (len(ids), per * 1000))


if __name__ == "__main__":
    main()
