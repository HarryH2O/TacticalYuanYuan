package com.Harry_H2O.tacticalyuanyuan.llm;

import java.util.ArrayList;
import java.util.List;

/**
 * 把模型输出的 {@code 回复<sep><cmd>意图 槽位…<eos>} 解析成结构化指令。
 * <p>
 * 解析器是**封闭的**：意图只认 24 个枚举名，槽位只认六类前缀 + 澄清裸词 + 血/弹数值。
 * 任何越界内容整条丢弃（返回 {@code null}），绝不把自由文本塞进 FSM。
 */
public final class TcbCommandParser {

    /** 24 个封闭意图。 */
    public static final String[] INTENTS = {
            "MOVE_TO", "FOLLOW", "HOLD", "REGROUP", "RETREAT", "PUSH", "COVER_ME",
            "SUPPRESS", "FLANK", "CEASE_FIRE", "RELOAD", "SWITCH_WEAPON",
            "THROW_SMOKE", "THROW_FLASH", "THROW_FRAG", "SCOUT", "RESCUE",
            "REPORT_ENEMY", "REPORT_STATUS", "REQUEST_SUPPORT", "ACK", "REFUSE",
            "CLARIFY", "CHAT"
    };

    /** 18 个地点。 */
    public static final String[] LANDMARKS = {
            "高台", "低地", "楼梯", "门口", "房顶", "洞口", "隧道", "桥", "路口",
            "广场", "箱子", "墙后", "拐角", "通道", "开阔地", "出生点", "撤离点", "补给点"
    };

    public static final String[] DIRECTIONS = {
            "东", "西", "南", "北", "东北", "东南", "西北", "西南", "前", "后", "左", "右"
    };
    public static final String[] COUNTS = {"一", "两", "三", "多"};
    public static final String[] DISTANCES = {"近", "中", "远"};
    public static final String[] TARGETS = {"我", "队友", "全体"};
    public static final String[] WEAPONS = {"步枪", "狙", "冲锋", "手枪"};
    public static final String[] CLARIFY_OBJECTS = {"地点", "目标", "方位", "指令"};

    /** 解析结果。 */
    public static final class Command {
        /** 自然语言回复（可为空串）。 */
        public final String reply;
        /** 意图名（保证在 {@link #INTENTS} 内）。 */
        public final String intent;
        /** 槽位原文（如 {@code 地点高台}、{@code 数量两}、{@code 血30}）。 */
        public final List<String> slots;

        Command(String reply, String intent, List<String> slots) {
            this.reply = reply;
            this.intent = intent;
            this.slots = slots;
        }

        /** @param prefix 类别前缀，如 {@code 地点} @return 第一个该类别槽位的值，没有则 {@code null} */
        public String slot(String prefix) {
            for (String s : slots) {
                if (s.startsWith(prefix) && s.length() > prefix.length()) {
                    return s.substring(prefix.length());
                }
            }
            return null;
        }

        @Override
        public String toString() {
            return "Command{" + intent + " " + slots + " reply=" + reply + "}";
        }
    }

    private TcbCommandParser() {
    }

    /**
     * 解析完整生成文本。
     *
     * @param text 形如 {@code 我压着呢<sep><cmd>SUPPRESS 地点高台<eos>}
     * @return 解析成功返回指令，格式不符或意图/槽位越界返回 {@code null}
     */
    public static Command parse(String text) {
        if (text == null) {
            return null;
        }
        String t = text;
        int eos = t.indexOf("<eos>");
        if (eos >= 0) {
            t = t.substring(0, eos);
        }
        int ci = t.indexOf("<cmd>");
        String reply;
        String body;
        if (ci < 0) {
            // 只有自然语言、没有指令：当作 CHAT
            reply = clean(t);
            return reply.isEmpty() ? null : new Command(reply, "CHAT", new ArrayList<>());
        }
        reply = clean(t.substring(0, ci));
        // <sep> 必须当分隔符处理：训练时 data.py 会在 assistant 段末尾补一个 <sep>，
        // 模型于是稳定输出「回复<sep><cmd>意图 槽位<sep>」。若只按空白切词，
        // 首尾的 <sep> 会粘在意图名上（REGROUP<sep>），意图校验直接失败，
        // 整句退化成 CHAT —— 实测这让意图正确率从 90% 掉到 46.8%。
        body = t.substring(ci + 5).replace("<sep>", " ");
        String[] parts = body.trim().split("\\s+");
        if (parts.length == 0 || parts[0].isEmpty()) {
            return null;
        }
        String intent = parts[0];
        if (!isIntent(intent)) {
            return null;
        }
        List<String> slots = new ArrayList<>(parts.length - 1);
        for (int i = 1; i < parts.length; i++) {
            if (slotOk(parts[i])) {
                slots.add(parts[i]);
            }
        }
        return new Command(reply, intent, slots);
    }

    private static String clean(String s) {
        // <cmd> 也要去掉：模型偶尔会在自然语言里重复写出 <cmd> 标记
        // （如「真人<cmd>真人」），解析失败时这段文本会被当成回复直接播给玩家。
        return s.replace("<sep>", "").replace("<cmd>", "").replace("<bos>", "")
                .replace("<assistant>", "").replace("<user>", "").replace("<pad>", "").trim();
    }

    /**
     * 取出「自然语言部分」：{@code <cmd>} 之前、去掉所有特殊标记的文本。
     * <p>
     * 供解析失败时的兜底路径使用 —— 那时不能把整段生成文本直接当回复，
     * 否则 {@code <cmd>} 和意图名会漏进玩家看到的聊天栏。
     *
     * @param text 完整生成文本
     * @return 干净的自然语言片段，可能为空串
     */
    public static String replyPart(String text) {
        if (text == null) {
            return "";
        }
        int ci = text.indexOf("<cmd>");
        int eos = text.indexOf("<eos>");
        int end = text.length();
        if (ci >= 0) {
            end = Math.min(end, ci);
        }
        if (eos >= 0) {
            end = Math.min(end, eos);
        }
        return clean(text.substring(0, end));
    }

    public static boolean isIntent(String s) {
        for (String i : INTENTS) {
            if (i.equals(s)) {
                return true;
            }
        }
        return false;
    }

    /** 槽位合法性：类别名+值，或澄清裸词，或血/弹数值。 */
    public static boolean slotOk(String tok) {
        for (String c : CLARIFY_OBJECTS) {
            if (c.equals(tok)) {
                return true;
            }
        }
        if (prefixed(tok, "地点", LANDMARKS) || prefixed(tok, "方位", DIRECTIONS)
                || prefixed(tok, "数量", COUNTS) || prefixed(tok, "距离", DISTANCES)
                || prefixed(tok, "目标", TARGETS) || prefixed(tok, "武器", WEAPONS)) {
            return true;
        }
        if (tok.startsWith("血") || tok.startsWith("弹")) {
            try {
                int v = Integer.parseInt(tok.substring(1));
                return tok.startsWith("血") ? (v >= 0 && v <= 99) : (v >= 0 && v <= 30);
            } catch (NumberFormatException e) {
                return false;
            }
        }
        return false;
    }

    private static boolean prefixed(String tok, String prefix, String[] table) {
        if (!tok.startsWith(prefix) || tok.length() <= prefix.length()) {
            return false;
        }
        String v = tok.substring(prefix.length());
        for (String x : table) {
            if (x.equals(v)) {
                return true;
            }
        }
        return false;
    }
}
