package com.Harry_H2O.tacticalyuanyuan.llm;

import java.io.IOException;
import java.nio.FloatBuffer;
import java.nio.file.Path;
import java.util.logging.Logger;

/**
 * MiniYuanYuan 系微型语言模型的纯 Java 推理引擎（int8 权重 + fp32 激活）。
 * <p>
 * 目标场景是游戏服务端里的 NPC 对话：单线程、异步、毫秒级首 token，
 * 因此这里手写 forward 而不引入 ONNX Runtime / PyTorch —— 那些运行时本身
 * 就吃掉 200MB 以上，且带不进 JVM。
 * <p>
 * <b>数值一致性</b>：本实现与 {@code ref_numpy.py} 逐算子对齐，
 * 而后者与 PyTorch 的 max|Δ| 已在 2e-5 量级。改动任何算子前请先跑
 * {@code SelfTest} 校验。
 * <p>
 * <b>线程安全</b>：实例持有 KV cache 与工作缓冲，<b>不是</b>线程安全的。
 * 每个 Bot 一个实例，或加锁串行使用。
 *
 * @author Harry_H2O
 */
public final class TinyLm implements AutoCloseable {

    private static final Logger LOGGER = Logger.getLogger(TinyLm.class.getName());

    private final ModelConfig cfg;
    private final TcbWeights weights;

    // ---- 每层权重 ----
    private final float[][] wInputNorm;
    private final float[][] wPostNorm;
    private final Linear[] wQ;
    private final Linear[] wK;
    private final Linear[] wV;
    private final Linear[] wO;
    private final float[][] wQNorm;
    private final float[][] wKNorm;
    // FFN 按组共享：索引 = layer / ffnShareGroup
    private final Linear[] ffnQ;
    private final Linear[] ffnGate;
    private final Linear[] ffnUp;
    private final Linear[] ffnDown;
    private final float[] wFinalNorm;
    private final float[] embed;      // vocab×hidden，fp32（查表必须精确）
    private final Linear lmHead;      // 输出投影，int8 量化（与 embed 共享数值，但单独存一份量化版）

    // ---- KV cache ----
    private final float[] kCache;     // layers × maxPos × kvHeads × headDim
    private final float[] vCache;
    private int kvLen;

    // ---- RoPE 表 ----
    private final float[] ropeCos;    // maxPos × headDim
    private final float[] ropeSin;

    // ---- 工作缓冲（全部复用，推理期零分配）----
    private final float[] x;
    private final float[] h;
    private final float[] q;
    private final float[] k;
    private final float[] v;
    private final float[] attnOut;
    private final float[] proj;
    private final float[] ffnTmp;     // 2*hidden（q 投影输出）
    private final float[] ffnA;       // hidden（gelu 分支）
    private final float[] ffnB;       // hidden（silu 分支）
    private final float[] ffnC;       // 2*hidden（cat([a,c])，gate_proj 输入）
    private final float[] ffnGateOut; // intermediate（gate_proj 输出）
    private final float[] ffnUpOut;   // intermediate（up_proj 输出）
    private final float[] scores;     // maxPos
    private final float[] logits;     // vocab

    /**
     * 打开模型。
     *
     * @param weightFile TCBW 权重路径
     * @return 引擎实例
     * @throws IOException 权重不可读
     */
    public static TinyLm load(Path weightFile) throws IOException {
        if (!Kernels.simd()) {
            LOGGER.warning("[tcb-llm] Vector API 未启用，正在走标量兜底：单 token 约 8.9ms（启用后 1.8ms）。"
                    + "请在 JVM 参数里加 --add-modules jdk.incubator.vector");
        }
        return new TinyLm(TcbWeights.open(weightFile));
    }

    /**
     * 用已打开的权重构造。
     *
     * @param weights 权重
     */
    public TinyLm(TcbWeights weights) {
        this.weights = weights;
        this.cfg = weights.config();
        int d = cfg.hiddenSize();
        int L = cfg.numHiddenLayers();
        int nh = cfg.numAttentionHeads();
        int nkv = cfg.numKeyValueHeads();
        int hd = cfg.headDim();
        int inter = cfg.intermediateSize();
        int maxPos = cfg.maxPositionEmbeddings();
        int vocab = cfg.vocabSize();
        int groups = cfg.ffnGroups();

        wInputNorm = new float[L][];
        wPostNorm = new float[L][];
        wQ = new Linear[L];
        wK = new Linear[L];
        wV = new Linear[L];
        wO = new Linear[L];
        wQNorm = new float[L][];
        wKNorm = new float[L][];
        ffnQ = new Linear[groups];
        ffnGate = new Linear[groups];
        ffnUp = new Linear[groups];
        ffnDown = new Linear[groups];

        for (int l = 0; l < L; l++) {
            String p = "model.layers." + l + ".";
            wInputNorm[l] = vec(p + "input_layernorm.weight");
            wPostNorm[l] = vec(p + "post_attention_layernorm.weight");
            wQ[l] = Linear.of(weights.tensor(p + "self_attn.q_proj.weight"));
            wK[l] = Linear.of(weights.tensor(p + "self_attn.k_proj.weight"));
            wV[l] = Linear.of(weights.tensor(p + "self_attn.v_proj.weight"));
            wO[l] = Linear.of(weights.tensor(p + "self_attn.o_proj.weight"));
            wQNorm[l] = vec(p + "self_attn.q_norm.weight");
            wKNorm[l] = vec(p + "self_attn.k_norm.weight");
        }
        for (int g = 0; g < groups; g++) {
            String p = "model.ffn_groups." + g + ".";
            ffnQ[g] = Linear.of(weights.tensor(p + "q.weight"));
            ffnGate[g] = Linear.of(weights.tensor(p + "gate_proj.weight"));
            ffnUp[g] = Linear.of(weights.tensor(p + "up_proj.weight"));
            ffnDown[g] = Linear.of(weights.tensor(p + "down_proj.weight"));
        }
        wFinalNorm = vec("model.norm.weight");
        embed = vec("model.embed_tokens.weight");
        // tie_word_embeddings：数值上 lm_head == embed_tokens，但查表要 fp32 精确、
        // 输出投影要 int8 省带宽，所以量化一份专供 lm_head 用。
        lmHead = Linear.of(weights.tensor("model.embed_tokens.weight"));

        kCache = new float[L * maxPos * nkv * hd];
        vCache = new float[L * maxPos * nkv * hd];
        ropeCos = new float[maxPos * hd];
        ropeSin = new float[maxPos * hd];
        buildRope(hd, maxPos, cfg.ropeTheta());

        x = new float[d];
        h = new float[d];
        q = new float[nh * hd];
        k = new float[nkv * hd];
        v = new float[nkv * hd];
        attnOut = new float[nh * hd];
        proj = new float[d];
        ffnTmp = new float[2 * d];
        ffnA = new float[d];
        ffnB = new float[d];
        ffnC = new float[2 * d];
        ffnGateOut = new float[inter];
        ffnUpOut = new float[inter];
        scores = new float[maxPos];
        logits = new float[vocab];
    }

    private float[] vec(String name) {
        FloatBuffer fb = weights.tensor(name).floats();
        float[] out = new float[fb.capacity()];
        fb.get(out);
        return out;
    }

    private void buildRope(int hd, int maxPos, float theta) {
        int half = hd / 2;
        double[] inv = new double[half];
        for (int i = 0; i < half; i++) {
            inv[i] = 1.0 / Math.pow(theta, (2.0 * i) / hd);
        }
        for (int t = 0; t < maxPos; t++) {
            for (int i = 0; i < half; i++) {
                double a = t * inv[i];
                float c = (float) Math.cos(a);
                float s = (float) Math.sin(a);
                ropeCos[t * hd + i] = c;
                ropeCos[t * hd + i + half] = c;
                ropeSin[t * hd + i] = s;
                ropeSin[t * hd + i + half] = s;
            }
        }
    }

    /** @return 超参 */
    public ModelConfig config() {
        return cfg;
    }

    /** @return 当前 KV 长度（已处理的 token 数） */
    public int position() {
        return kvLen;
    }

    /** 清空 KV cache，开始新的对话。 */
    public void reset() {
        kvLen = 0;
    }

    /**
     * 把 KV cache 回退到第 {@code n} 个位置，用于前缀复用。
     * <p>
     * {@link #forward} 只往 {@code kCache}/{@code vCache} 的 {@code [0, kvLen)} 区间写，
     * attention 也只读这个区间，所以把 {@code kvLen} 改小就等价于丢弃后面的位置。
     * 下一句若与已缓存前缀逐 token 相同，就能跳过这些 token 的 prefill ——
     * 10 轮会话（约 300 token）从每轮重算全部历史降到只算新增部分，
     * 实测单轮延迟从 670 ms 降到 40 ms 量级。
     *
     * @param n 新位置，必须落在 {@code [0, position()]}
     */
    public void rewind(int n) {
        if (n < 0 || n > kvLen) {
            throw new IllegalArgumentException("rewind " + n + " 越界（当前 " + kvLen + "）");
        }
        kvLen = n;
    }

    /**
     * 前向一个 token，返回词表 logits。
     * <p>
     * 结果写入内部缓冲，下次调用会被覆盖；需要保留请自行拷贝。
     *
     * @param tokenId 输入 token
     * @return logits（长度 = vocabSize，内部数组）
     */
    public float[] forward(int tokenId) {
        if (kvLen >= cfg.maxPositionEmbeddings()) {
            throw new IllegalStateException("超出最大位置 " + cfg.maxPositionEmbeddings());
        }
        int d = cfg.hiddenSize();
        int nh = cfg.numAttentionHeads();
        int nkv = cfg.numKeyValueHeads();
        int hd = cfg.headDim();
        int inter = cfg.intermediateSize();
        int rep = cfg.kvRepeat();
        int pos = kvLen;
        int perLayer = cfg.maxPositionEmbeddings() * nkv * hd;

        // x = embed[token]
        System.arraycopy(embed, tokenId * d, x, 0, d);

        for (int l = 0; l < cfg.numHiddenLayers(); l++) {
            // ---- attention ----
            Kernels.rmsNorm(x, wInputNorm[l], h, d, cfg.rmsNormEps());
            wQ[l].apply(h, q);
            wK[l].apply(h, k);
            wV[l].apply(h, v);

            // q_norm / k_norm 是按 head 做的 RMSNorm
            for (int i = 0; i < nh; i++) {
                rmsNormInPlace(q, i * hd, hd, wQNorm[l], cfg.rmsNormEps());
            }
            for (int i = 0; i < nkv; i++) {
                rmsNormInPlace(k, i * hd, hd, wKNorm[l], cfg.rmsNormEps());
            }

            int ropeBase = pos * hd;
            for (int i = 0; i < nh; i++) {
                Kernels.ropeSlice(q, i * hd, ropeCos, ropeSin, ropeBase, hd);
            }
            for (int i = 0; i < nkv; i++) {
                Kernels.ropeSlice(k, i * hd, ropeCos, ropeSin, ropeBase, hd);
            }

            // 写 KV cache：布局 [layer][pos][kvHead][headDim]
            int dst = l * perLayer + pos * nkv * hd;
            System.arraycopy(k, 0, kCache, dst, nkv * hd);
            System.arraycopy(v, 0, vCache, dst, nkv * hd);

            // 逐头 attention
            float scale = 1f / (float) Math.sqrt(hd);
            java.util.Arrays.fill(attnOut, 0f);
            int len = pos + 1;
            for (int hi = 0; hi < nh; hi++) {
                int kvHead = hi / rep;
                int qOff = hi * hd;
                for (int t = 0; t < len; t++) {
                    int kOff = l * perLayer + t * nkv * hd + kvHead * hd;
                    float acc = 0f;
                    for (int i = 0; i < hd; i++) {
                        acc += q[qOff + i] * kCache[kOff + i];
                    }
                    scores[t] = acc * scale;
                }
                Kernels.softmax(scores, len);
                for (int t = 0; t < len; t++) {
                    float p = scores[t];
                    if (p == 0f) {
                        continue;
                    }
                    int vOff = l * perLayer + t * nkv * hd + kvHead * hd;
                    for (int i = 0; i < hd; i++) {
                        attnOut[qOff + i] += p * vCache[vOff + i];
                    }
                }
            }

            wO[l].apply(attnOut, proj);
            for (int i = 0; i < d; i++) {
                x[i] += proj[i];
            }

            // ---- FFN（BiCrossGate）----
            int g = l / cfg.ffnShareGroup();
            Kernels.rmsNorm(x, wPostNorm[l], h, d, cfg.rmsNormEps());
            ffnQ[g].apply(h, ffnTmp);
            for (int i = 0; i < d; i++) {
                ffnA[i] = Kernels.gelu(ffnTmp[i] * h[i]);
                ffnB[i] = Kernels.silu(ffnTmp[d + i] * h[i]);
            }
            // gate_proj 的输入是 cat([a, c])，长度 2d
            System.arraycopy(ffnA, 0, ffnC, 0, d);
            System.arraycopy(ffnB, 0, ffnC, d, d);
            ffnGate[g].apply(ffnC, ffnGateOut);
            ffnUp[g].apply(h, ffnUpOut);
            for (int i = 0; i < inter; i++) {
                ffnGateOut[i] *= ffnUpOut[i];
            }
            ffnDown[g].apply(ffnGateOut, proj);
            for (int i = 0; i < d; i++) {
                x[i] += proj[i];
            }
        }

        kvLen++;
        Kernels.rmsNorm(x, wFinalNorm, h, d, cfg.rmsNormEps());
        lmHead.apply(h, logits);
        return logits;
    }

    private void rmsNormInPlace(float[] buf, int off, int n, float[] w, float eps) {
        double ss = 0.0;
        for (int i = 0; i < n; i++) {
            ss += (double) buf[off + i] * buf[off + i];
        }
        float inv = (float) (1.0 / Math.sqrt(ss / n + eps));
        for (int i = 0; i < n; i++) {
            buf[off + i] = buf[off + i] * inv * w[i];
        }
    }

    /** @return 权重（int8 已量化）占用的字节数 */
    public long weightBytes() {
        long n = 0;
        for (int l = 0; l < cfg.numHiddenLayers(); l++) {
            n += wQ[l].bytes() + wK[l].bytes() + wV[l].bytes() + wO[l].bytes();
            n += 4L * (wInputNorm[l].length + wPostNorm[l].length
                    + wQNorm[l].length + wKNorm[l].length);
        }
        for (int g = 0; g < cfg.ffnGroups(); g++) {
            n += ffnQ[g].bytes() + ffnGate[g].bytes() + ffnUp[g].bytes() + ffnDown[g].bytes();
        }
        n += 4L * wFinalNorm.length + 4L * embed.length + lmHead.bytes();
        return n;
    }

    @Override
    public void close() {
        weights.close();
    }
}
