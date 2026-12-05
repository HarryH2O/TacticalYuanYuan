package com.Harry_H2O.tacticalyuanyuan.llm;

import java.util.Random;

/**
 * 贪心/采样式自回归生成器，包在 {@link TinyLm} 外面。
 * <p>
 * 设计要点（都是为了守住单核毫秒级与零分配）：
 * <ul>
 *   <li>只做「取最大」或 top-k 采样，不实现 top-p（核采样需要排序整张 8302 词表，
 *       单次就要 1.4ms，得不偿失）；</li>
 *   <li>生成上限默认 40 token —— 语料实测单段最长 27 token，40 足够且封顶延迟。</li>
 * </ul>
 * <b>刻意不做 3-gram 去重屏蔽。</b>{@code <cmd>} 不在词表里，是被拆成
 * {@code <}{@code c}{@code m}{@code d}{@code >} 五个字符 token 编码的。多轮历史里每轮都
 * 出现 {@code <cmd>}，于是 ({@code <}, {@code c}, {@code m}) 这个三元组反复出现，屏蔽规则
 * 会把 {@code m} 钉死在 -inf，模型只能退而求其次输出 {@code <md<}：实测多轮第 2 轮起全是
 * {@code 救你一把<md<RESCUE}、{@code 我压着<md<SUPPRESS}，意图名还会被切坏（{@code SUPPON}）。
 * 去掉屏蔽后同一批提示全部恢复正常，重复退化也并未出现。
 */
public final class TcbSampler {

    /** 生成结果。 */
    public static final class Result {
        public final int[] ids;
        public final int count;
        public final boolean stoppedByEos;

        Result(int[] ids, int count, boolean stoppedByEos) {
            this.ids = ids;
            this.count = count;
            this.stoppedByEos = stoppedByEos;
        }
    }

    private final TinyLm model;
    private final TcbTokenizer tk;
    private final Random rnd;

    /** 复用的输出缓冲。 */
    private final int[] out;

    public TcbSampler(TinyLm model, TcbTokenizer tk, int maxNewTokens, long seed) {
        this.model = model;
        this.tk = tk;
        this.rnd = new Random(seed);
        this.out = new int[maxNewTokens];
    }

    /**
     * 从给定前缀 token 续写。
     *
     * @param prefix  已编码的前缀（含 {@code <bos><user>…<sep><assistant>}）
     * @param maxNew  最多生成多少 token（不超过构造时的上限）
     * @param greedy  {@code true} 取 argmax（确定性，便于回归测试）；{@code false} 采样
     * @param topK    top-k（greedy 时忽略）
     * @param temp    温度（greedy 时忽略）
     * @return 生成结果（{@code ids} 是内部缓冲，下次调用会被覆盖）
     */
    public Result generate(int[] prefix, int maxNew, boolean greedy, int topK, float temp) {
        return generate(prefix, maxNew, greedy, topK, temp, true);
    }

    /**
     * 从给定前缀续写，可选择是否在 {@code <sep>} 处停止。
     * <p>
     * 训练格式是 {@code <assistant>回复<sep><cmd>意图 槽位…<eos>}：{@code <sep>} 只是
     * 「自然语言说完了」的分隔符，后面还有结构化指令。要一次拿到完整输出，
     * 必须传 {@code stopAtSep=false}，让模型继续写出 {@code <cmd>} 段直到 {@code <eos>}。
     *
     * @param prefix   已编码的前缀
     * @param maxNew   最多生成多少 token
     * @param greedy   {@code true} 取 argmax
     * @param topK     top-k（greedy 时忽略）
     * @param temp     温度（greedy 时忽略）
     * @param stopAtSep {@code true} 遇 {@code <sep>} 即停（只要自然语言）；{@code false} 继续到 {@code <eos>}
     * @return 生成结果
     */
    public Result generate(int[] prefix, int maxNew, boolean greedy, int topK, float temp, boolean stopAtSep) {
        return generate(prefix, 0, maxNew, greedy, topK, temp, stopAtSep);
    }

    /**
     * 带前缀复用的生成。
     * <p>
     * {@code reuse} 表示 KV cache 里<b>已经</b>缓存了 {@code prefix[0, reuse)} 这段，
     * 只需从 {@code prefix[reuse]} 开始 prefill。多轮对话里上一轮的提示是本轮提示的前缀
     * （每轮只是在末尾追加 {@code <user>…<sep><assistant>}），所以可以把上一轮 prefill
     * 的结果直接留下复用 —— 这是 10 轮会话仍能保持毫秒级的关键。
     * <p>
     * 调用方必须保证 {@code reuse <= model.position()} 且缓存内容确实与
     * {@code prefix[0, reuse)} 一致；否则输出会错乱（不会抛异常，模型只是看到错误历史）。
     *
     * @param prefix    已编码的完整前缀
     * @param reuse     已缓存的前缀长度
     * @param maxNew    最多生成多少 token
     * @param greedy    {@code true} 取 argmax
     * @param topK      top-k（greedy 时忽略）
     * @param temp      温度（greedy 时忽略）
     * @param stopAtSep {@code true} 遇 {@code <sep>} 即停
     * @return 生成结果
     */
    public Result generate(int[] prefix, int reuse, int maxNew, boolean greedy, int topK, float temp,
                           boolean stopAtSep) {
        return generate(prefix, reuse, maxNew, greedy, topK, temp, stopAtSep, null);
    }

    /**
     * 带语法约束的生成（严格版）。
     * <p>
     * 自然语言段照常按 {@code topK}/{@code temp} 采样；一旦模型写出 {@code <sep>}，
     * {@link TcbCommandMask} 立刻接管，命令段改为<b>每步只放行语法允许的 token 并贪心取最大</b>。
     * 这样 {@code <cmd>} 之后不可能出现越界意图、错字（{@code SUPPON}）或把
     * {@code <sep>} 漏进槽位值 —— 这些在纯采样下是高频失败模式。
     * <p>
     * 注意：回复段参数建议比无约束时更窄（实测 {@code topK=24, temp=0.45} 既保住多样性，
     * 又明显减少「答非所问」的跑题）。
     *
     * @param prefix    已编码的完整前缀
     * @param reuse     已缓存的前缀长度
     * @param maxNew    最多生成多少 token
     * @param greedy    回复段是否也贪心
     * @param topK      回复段 top-k
     * @param temp      回复段温度
     * @param stopAtSep {@code true} 遇 {@code <sep>} 即停（会截断命令段，通常传 {@code false}）
     * @param mask      命令段约束器；{@code null} 表示不加约束
     * @return 生成结果
     */
    public Result generate(int[] prefix, int reuse, int maxNew, boolean greedy, int topK, float temp,
                           boolean stopAtSep, TcbCommandMask mask) {
        if (mask != null) {
            mask.reset();
        }
        int from = Math.max(0, Math.min(reuse, prefix.length));
        if (from == 0) {
            model.reset();
        } else {
            model.rewind(from);
        }
        float[] logits = null;
        for (int i = from; i < prefix.length; i++) {
            logits = model.forward(prefix[i]);
        }
        if (logits == null) {
            return new Result(out, 0, false);
        }
        int n = Math.min(maxNew, out.length);
        int count = 0;
        boolean eos = false;
        // 位置上限：forward 在 kvLen >= maxPos 时会抛 IllegalStateException。
        // 前缀被调用方夹到 maxPos-1 之后，生成阶段仍可能顶满，这里直接收口，
        // 与 C 侧 http.c 里 model_forward 返回 NULL 时 break 的行为一致。
        final int maxPos = model.config().maxPositionEmbeddings();
        for (int step = 0; step < n; step++) {
            // 命令段一旦开始，就切到「合法集合内贪心」：约束后的分布只剩语法允许的
            // 几个 token，再按 top-k/温度采样毫无意义（而且温度会把 -inf 之外的两项
            // 重新拉平，反而随机）。
            // 命令段切到「受限 argmax」：只在语法允许的 token 里挑 logit 最大的，
            // 不改写 logits —— 改写会把候选打平，argmax 退化成取最小 id（见 TcbCommandMask#pick）。
            int picked = mask == null ? -1 : mask.pick(logits);
            int next = picked >= 0 ? picked : (greedy ? argmax(logits) : sample(logits, topK, temp));
            out[count++] = next;
            if (mask != null) {
                mask.advance(next);
            }
            if (next == tk.eosId || (stopAtSep && next == tk.sepId)) {
                eos = true;
                break;
            }
            if (model.position() >= maxPos) {
                break;
            }
            logits = model.forward(next);
        }
        return new Result(out, count, eos);
    }

    private static int argmax(float[] v) {
        int best = 0;
        float bv = v[0];
        for (int i = 1; i < v.length; i++) {
            if (v[i] > bv) {
                bv = v[i];
                best = i;
            }
        }
        return best;
    }

    private int sample(float[] v, int topK, float temp) {
        int n = v.length;
        // 单趟找出 top-k 阈值（k 很小，用插入排序维护前 k 大）
        int k = Math.max(1, Math.min(topK, n));
        float[] best = new float[k];
        int[] bestIdx = new int[k];
        int filled = 0;
        for (int i = 0; i < n; i++) {
            float x = v[i];
            if (filled < k) {
                int j = filled++;
                while (j > 0 && best[j - 1] < x) {
                    best[j] = best[j - 1];
                    bestIdx[j] = bestIdx[j - 1];
                    j--;
                }
                best[j] = x;
                bestIdx[j] = i;
            } else if (x > best[k - 1]) {
                int j = k - 1;
                while (j > 0 && best[j - 1] < x) {
                    best[j] = best[j - 1];
                    bestIdx[j] = bestIdx[j - 1];
                    j--;
                }
                best[j] = x;
                bestIdx[j] = i;
            }
        }
        float max = best[0];
        double sum = 0.0;
        for (int i = 0; i < filled; i++) {
            sum += Math.exp((best[i] - max) / Math.max(temp, 1e-5f));
        }
        double r = rnd.nextDouble() * sum;
        double acc = 0.0;
        for (int i = 0; i < filled; i++) {
            acc += Math.exp((best[i] - max) / Math.max(temp, 1e-5f));
            if (r <= acc) {
                return bestIdx[i];
            }
        }
        return bestIdx[0];
    }
}
