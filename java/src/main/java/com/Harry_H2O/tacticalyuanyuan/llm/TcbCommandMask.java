package com.Harry_H2O.tacticalyuanyuan.llm;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * 命令段的解码约束（严格版）。
 * <p>
 * 训练格式是 {@code <assistant>回复<sep><cmd>意图 槽位…<eos>}。自然语言部分要自由发挥，
 * 但 {@code <cmd>} 之后是一个<b>封闭语法</b>：24 个意图名 + 六类槽位 + 血/弹数值。
 * 让模型自由生成这一段，实测会漏 {@code <sep>} 到槽位值里、把意图名切坏（{@code SUPPON}）、
 * 甚至编出词表外的槽位 —— 这些都是纯格式错误，玩家看到的却是「Bot 听不懂」。
 * <p>
 * 本类用一个<b>字符级前缀 Trie</b> 在每一步把不合法的 token 的 logit 置为
 * {@code -inf}，让模型只能在合法集合里选。分词实测：意图名与槽位前缀全部逐字符展开
 * （{@code SUPPRESS} → {@code S U P P R E S S}，{@code 数量} 是整词但 {@code 数量两} 是
 * {@code 数量} + {@code 两}），所以约束必须做到字符级，按词做不了。
 * <p>
 * 状态机：
 * <pre>
 * REPLY ──&lt;sep&gt;──▶ CMD_TAG ──&lt;cmd&gt;──▶ INTENT ──&lt;space&gt;──▶ SLOT
 *                                              │                 │
 *                                              └─&lt;sep&gt;/&lt;eos&gt;──────┴──▶ END
 * </pre>
 * 回复段完全不干预；{@link #active()} 为 {@code false} 时调用方应照常采样。
 *
 * @author Harry_H2O
 */
public final class TcbCommandMask {

    /** 回复段：不做任何约束。 */
    private static final int PHASE_REPLY = 0;
    /** 刚过 {@code <sep>}，正在写 {@code <cmd>} 这五个字符。 */
    private static final int PHASE_CMD_TAG = 1;
    /** 正在写意图名。 */
    private static final int PHASE_INTENT = 2;
    /** 正在写槽位（或刚写完一个，等空格 / 结束符）。 */
    private static final int PHASE_SLOT = 3;
    /** 已结束，只允许 {@code <eos>}。 */
    private static final int PHASE_END = 4;

    /** 血的上限（与 {@link TcbCommandParser} 一致）。 */
    private static final int MAX_HP = 99;
    /** 弹的上限。 */
    private static final int MAX_AMMO = 30;

    /** 前缀树节点。 */
    private static final class Node {
        Map<Character, Node> next;
        /** 是否某个合法串的结尾。 */
        boolean terminal;
        /**
         * 从本节点出发能走通的 token id（预计算）。
         * <p>
         * 预计算是必须的：每步都遍历 8302 个词表去试路径，单 token 就要几十微秒，
         * 生成 20 token 的命令段直接多出 1ms 以上 —— 把毫秒级预算吃光。
         */
        int[] allowed;

        Node child(char c) {
            if (next == null) {
                next = new HashMap<>(4);
            }
            Node n = next.get(c);
            if (n == null) {
                n = new Node();
                next.put(c, n);
            }
            return n;
        }

        Node get(char c) {
            return next == null ? null : next.get(c);
        }
    }

    private final Node cmdTagRoot;
    private final Node intentRoot;
    private final Node slotRoot;
    private final TcbTokenizer tk;

    /** 当前段内已生成的逻辑文本（空格已归一成 {@code ' '}）。 */
    private final StringBuilder cur = new StringBuilder(32);
    /** 回复段的尾部缓冲，只用来检测模型是否跳过了 {@code <sep>} 直接吐 {@code <cmd>}。 */
    private final StringBuilder tail = new StringBuilder(16);

    private int phase = PHASE_REPLY;

    /**
     * 构建约束器（每个引擎建一次，内部预计算所有节点的允许 token 集合）。
     *
     * @param tk 词表
     */
    public TcbCommandMask(TcbTokenizer tk) {
        this.tk = tk;
        this.cmdTagRoot = new Node();
        this.intentRoot = new Node();
        this.slotRoot = new Node();

        insert(cmdTagRoot, "<cmd>");
        for (String s : TcbCommandParser.INTENTS) {
            insert(intentRoot, s);
        }
        for (String s : TcbCommandParser.LANDMARKS) {
            insert(slotRoot, "地点" + s);
        }
        for (String s : TcbCommandParser.DIRECTIONS) {
            insert(slotRoot, "方位" + s);
        }
        for (String s : TcbCommandParser.COUNTS) {
            insert(slotRoot, "数量" + s);
        }
        for (String s : TcbCommandParser.DISTANCES) {
            insert(slotRoot, "距离" + s);
        }
        for (String s : TcbCommandParser.TARGETS) {
            insert(slotRoot, "目标" + s);
        }
        for (String s : TcbCommandParser.WEAPONS) {
            insert(slotRoot, "武器" + s);
        }
        for (int v = 0; v <= MAX_HP; v++) {
            insert(slotRoot, "血" + v);
        }
        for (int v = 0; v <= MAX_AMMO; v++) {
            insert(slotRoot, "弹" + v);
        }
        for (String s : TcbCommandParser.CLARIFY_OBJECTS) {
            insert(slotRoot, s);
        }

        precompute(cmdTagRoot);
        precompute(intentRoot);
        precompute(slotRoot);
    }

    private static void insert(Node root, String s) {
        Node n = root;
        for (int i = 0; i < s.length(); i++) {
            n = n.child(s.charAt(i));
        }
        n.terminal = true;
    }

    /**
     * 为每棵 Trie 的每个节点预计算「从该节点出发能走通的 token」。
     * <p>
     * 判定标准：token 的字符串逐字符沿 Trie 走，中途不能断。<b>不</b>要求走到 terminal ——
     * 只要还能继续就是合法前缀（例如 {@code 血1} 是 {@code 血10}…{@code 血19} 的前缀）。
     */
    private void precompute(Node root) {
        List<Node> stack = new ArrayList<>();
        stack.add(root);
        while (!stack.isEmpty()) {
            Node n = stack.remove(stack.size() - 1);
            IntList ids = new IntList();
            for (int id = 0; id < tk.size(); id++) {
                String t = tk.token(id);
                if (t.isEmpty()) {
                    continue;
                }
                // 只跳过 <sep>/<eos>/<unk> 这类**特殊标记**；单字符的 '<' 和 '>' 是普通
                // token，<cmd> 这五个字符全靠它们拼出来。早期版本按「首字符是 '<'」过滤，
                // 把 '<' 一起排掉了，于是命令段一开局就没有合法项，直接收尾 ——
                // 所有指令都退化成 CHAT，10 轮意图命中 0/10。
                if (isSpecial(t)) {
                    continue;
                }
                Node c = n;
                boolean ok = true;
                for (int i = 0; i < t.length(); i++) {
                    c = c.get(t.charAt(i));
                    if (c == null) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    ids.add(id);
                }
            }
            n.allowed = ids.toArray();
            if (n.next != null) {
                stack.addAll(n.next.values());
            }
        }
    }

    /**
     * 是否是 {@code <sep>} 这类特殊标记。
     * <p>
     * 判据是「形如 {@code <名字>} 且长度大于 1」—— 单字符的 {@code '<'} 和 {@code '>'}
     * 是普通 token，{@code <cmd>} 要靠它们拼出来，绝不能当特殊标记跳过。
     *
     * @param t token 字符串
     * @return {@code true} 表示特殊标记
     */
    private static boolean isSpecial(String t) {
        int n = t.length();
        return n > 1 && t.charAt(0) == '<' && t.charAt(n - 1) == '>';
    }

    /** @return 当前是否处于命令段（{@code false} 表示回复段，调用方照常采样） */
    public boolean active() {
        return phase != PHASE_REPLY;
    }

    /** 重置到回复段。 */
    public void reset() {
        phase = PHASE_REPLY;
        cur.setLength(0);
        tail.setLength(0);
    }

    /**
     * 在当前状态允许的 token 里挑 logit 最大的那个。
     * <p>
     * 这里<b>不</b>改写 logits（既不 fill 也不置 -inf），只做「受限 argmax」：
     * 模型对每个候选的相对偏好被完整保留，mask 只负责把语法外的选项排除。
     * 早期版本把 logits 统一填 {@code -inf} 再把合法项设成 {@code 0}，结果所有候选打平，
     * argmax 退化成「取 token id 最小的那个」—— 而 {@code <eos>}=3 比任何字符 token 都小，
     * 于是命令段永远在意图名后立刻收尾，槽位一个都生成不出来。
     *
     * @param logits 词表 logits（只读）
     * @return 选中的 token id；回复段返回 {@code -1} 表示调用方照常采样
     */
    public int pick(float[] logits) {
        if (phase == PHASE_REPLY) {
            return -1;
        }
        if (phase == PHASE_END) {
            return tk.eosId;
        }
        Node node = walk();
        int best = -1;
        float bv = Float.NEGATIVE_INFINITY;
        if (node != null && node.allowed != null) {
            for (int id : node.allowed) {
                float v = logits[id];
                if (v > bv) {
                    bv = v;
                    best = id;
                }
            }
        }
        if (node != null && node.terminal) {
            // 串写完了：可以就此收尾（<sep>/<eos>），也可以接空格继续写槽位。
            // 走哪个由模型自己决定 —— 「CHAT」之后该结束，「REPORT_ENEMY」之后该接槽位，
            // 这个判断模型在语料里学得到，mask 不该替它做。
            best = better(logits, tk.spaceId, bv, best);
            bv = best < 0 ? bv : logits[best];
            best = better(logits, tk.sepId, bv, best);
            bv = best < 0 ? bv : logits[best];
            best = better(logits, tk.eosId, bv, best);
        }
        // 一个合法项都没有（理论上不该发生）：放行 <eos> 收口，
        // 免得返回 -1 让调用方去 argmax 整排 logits 得到 <pad>。
        return best >= 0 ? best : tk.eosId;
    }

    private static int better(float[] logits, int id, float bv, int best) {
        float v = logits[id];
        return v > bv ? id : best;
    }

    /** @return 沿 {@link #cur} 走到的节点，走不通返回 {@code null} */
    private Node walk() {
        Node n;
        if (phase == PHASE_CMD_TAG) {
            n = cmdTagRoot;
        } else if (phase == PHASE_INTENT) {
            n = intentRoot;
        } else {
            n = slotRoot;
        }
        for (int i = 0; i < cur.length(); i++) {
            n = n.get(cur.charAt(i));
            if (n == null) {
                return null;
            }
        }
        return n;
    }

    /**
     * 用刚选出的 token 推进状态。
     *
     * @param id 已生成的 token
     */
    public void advance(int id) {
        if (phase == PHASE_REPLY) {
            if (id == tk.sepId) {
                phase = PHASE_CMD_TAG;
                cur.setLength(0);
                tail.setLength(0);
                return;
            }
            // 兜底：模型没写 <sep> 直接吐 <cmd>，也要切进命令段
            tail.append(tk.token(id));
            if (tail.length() > 8) {
                tail.delete(0, tail.length() - 8);
            }
            if (tail.indexOf("<cmd>") >= 0) {
                phase = PHASE_INTENT;
                cur.setLength(0);
                tail.setLength(0);
            }
            return;
        }
        if (phase == PHASE_END) {
            return;
        }
        if (id == tk.eosId) {
            phase = PHASE_END;
            return;
        }
        if (id == tk.sepId) {
            // 语料里 assistant 段末尾 data.py 会补一个 <sep>，模型于是输出「意图 槽位<sep>」
            phase = PHASE_END;
            return;
        }
        if (id == tk.spaceId || id == tk.newlineId) {
            if (phase == PHASE_CMD_TAG) {
                // <cmd> 里不该有空格；容忍一下，当作还在写标签
                cur.setLength(0);
                return;
            }
            if (phase == PHASE_INTENT) {
                phase = PHASE_SLOT;
            }
            cur.setLength(0);
            return;
        }
        String t = tk.token(id);
        if (t.isEmpty() || isSpecial(t)) {
            return;
        }
        cur.append(t);
        Node n = walk();
        if (n == null) {
            return;
        }
        if (n.terminal) {
            if (phase == PHASE_CMD_TAG) {
                phase = PHASE_INTENT;
                cur.setLength(0);
            }
            // 意图名 / 槽位名写完整了：停在原地等 <space> 或结束符，
            // 不能立刻清 cur —— 下一个 token 可能是同名串的延伸（地点 → 地点高台）
        }
    }

    /**
     * 当前是否卡在「完整但还有延伸」的歧义上。
     * <p>
     * 用于调试与测试：{@code 地点} 既是 CLARIFY 裸词，又是 {@code 地点高台} 的前缀，
     * 这时 mask 会同时放行 {@code <space>} 和 {@code 高}/{@code 低}/… 的字符 token。
     *
     * @return 当前节点是否 terminal 且仍有子节点
     */
    public boolean ambiguous() {
        if (phase != PHASE_SLOT && phase != PHASE_INTENT) {
            return false;
        }
        Node n = walk();
        return n != null && n.terminal && n.next != null && !n.next.isEmpty();
    }

    /** 极简 int 动态数组（避免装箱）。 */
    private static final class IntList {
        private int[] a = new int[16];
        private int n;

        void add(int v) {
            if (n == a.length) {
                a = Arrays.copyOf(a, n * 2);
            }
            a[n++] = v;
        }

        int[] toArray() {
            return Arrays.copyOf(a, n);
        }
    }
}
