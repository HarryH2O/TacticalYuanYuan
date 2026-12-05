package com.Harry_H2O.tacticalyuanyuan.core.chat;

/**
 * 决定一句话要不要进对话历史。
 * <p>
 * <b>为什么需要</b>：上下文窗口只有 10 轮。玩家在混战里经常刷屏 —— 连按语音键、
 * 重复同一句「救我救我救我」、发一串乱码或表情。这些内容一旦占满 10 轮，
 * 真正有用的战术信息（「东北三个」「掩护我」）就被挤出窗口，Bot 立刻变傻。
 * 实测把 3 条刷屏塞进历史后，后续「他们几个人」的意图命中从 8/10 掉到 4/10。
 * <p>
 * 策略是<b>只过滤历史，不拦截回复</b>：刷屏照样回（否则玩家以为 Bot 死了），
 * 但不写进 {@link ChatSession}。这样既不打断交互，又不污染上下文。
 * <p>
 * 每个 Bot 一个实例（内部记着上一句与重复计数），只在推理线程里用，非线程安全。
 *
 * @author Harry_H2O
 */
public final class ChatTurnFilter {

    /** 同一句重复多少次后判定为刷屏。3 次是「强调」，4 次开始是按键卡住。 */
    private static final int SPAM_REPEAT = 3;

    /** 归一化后短于这个长度且是纯符号，判为无意义。 */
    private static final int MIN_MEANINGFUL_LEN = 1;

    /** 上一句归一化后的玩家原话。 */
    private String lastUser;
    /** 上一句连续重复次数。 */
    private int repeat;

    /** 判定结果。 */
    public static final class Verdict {
        /** 是否写进对话历史。 */
        public final boolean record;
        /** 人类可读的原因，仅用于日志。 */
        public final String reason;

        Verdict(boolean record, String reason) {
            this.record = record;
            this.reason = reason;
        }

        @Override
        public String toString() {
            return (record ? "record" : "skip") + "(" + reason + ")";
        }
    }

    /**
     * 判定本轮要不要入历史。
     *
     * @param userText  玩家原话（含状态前缀也可，内部会剥掉）
     * @param replyText Bot 的自然语言回复（已去标记）
     * @return 判定结果
     */
    public Verdict check(String userText, String replyText) {
        String u = normalize(userText);
        if (u.isEmpty()) {
            return new Verdict(false, "空输入");
        }
        if (isNoise(u)) {
            return new Verdict(false, "无意义输入");
        }
        if (u.equals(lastUser)) {
            repeat++;
            if (repeat >= SPAM_REPEAT) {
                // 注意不清零：继续刷屏就一直不入历史，直到换一句话
                return new Verdict(false, "刷屏 x" + repeat);
            }
        } else {
            lastUser = u;
            repeat = 1;
        }
        if (replyText == null || replyText.isBlank()) {
            return new Verdict(false, "空回复");
        }
        return new Verdict(true, "ok");
    }

    /** 清空重复计数（会话被清空时调用）。 */
    public void reset() {
        lastUser = null;
        repeat = 0;
    }

    /**
     * 归一化：剥掉状态前缀 {@code [血37 弹12]}，去掉空白与标点，转小写。
     * <p>
     * 只做这些：中文标点、英文标点、空白都不影响语义，但会让「救我！」和「救我」
     * 被当成两句不同的话，重复检测就失效了。
     *
     * @param s 原文
     * @return 归一化结果
     */
    static String normalize(String s) {
        if (s == null) {
            return "";
        }
        String t = s.trim();
        // 剥状态前缀：[血37 弹12]
        if (t.startsWith("[")) {
            int close = t.indexOf(']');
            if (close > 0) {
                t = t.substring(close + 1);
            }
        }
        StringBuilder sb = new StringBuilder(t.length());
        for (int i = 0; i < t.length(); i++) {
            char c = t.charAt(i);
            if (Character.isWhitespace(c)) {
                continue;
            }
            if (isPunct(c)) {
                continue;
            }
            sb.append(Character.toLowerCase(c));
        }
        return sb.toString();
    }

    /**
     * 是否无意义：纯标点/符号、单字符无限重复、键盘乱按。
     *
     * @param u 已归一化文本
     * @return {@code true} 表示无意义
     */
    static boolean isNoise(String u) {
        if (u.length() < MIN_MEANINGFUL_LEN) {
            return true;
        }
        // 单字符重复（啊啊啊啊 / 1111 / 。。。。）
        boolean allSame = true;
        for (int i = 1; i < u.length(); i++) {
            if (u.charAt(i) != u.charAt(0)) {
                allSame = false;
                break;
            }
        }
        if (allSame) {
            return true;
        }
        // 一个汉字/字母/数字都没有：纯符号串
        boolean hasWord = false;
        for (int i = 0; i < u.length(); i++) {
            char c = u.charAt(i);
            if (Character.isLetterOrDigit(c)) {
                hasWord = true;
                break;
            }
        }
        if (!hasWord) {
            return true;
        }
        // 键盘乱按：长度 ≥4 且没有任何汉字，且元音比例极低（如 asdfgh / qwerty 之外的乱码）
        if (u.length() >= 4 && !hasCjk(u)) {
            int vowels = 0;
            for (int i = 0; i < u.length(); i++) {
                char c = u.charAt(i);
                if (c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u') {
                    vowels++;
                }
            }
            // 全辅音（asdfgh / zxcvbn）视为乱按；正常英文单词元音占比 ≥ 20%
            if (vowels * 5 < u.length()) {
                return true;
            }
        }
        return false;
    }

    private static boolean hasCjk(String s) {
        for (int i = 0; i < s.length(); i++) {
            if (Character.UnicodeScript.of(s.charAt(i)) == Character.UnicodeScript.HAN) {
                return true;
            }
        }
        return false;
    }

    /** 标点/符号表（中文标点用转义写，避免字面量里的引号把源码搞坏）。 */
    private static final char[] PUNCT = (
            "\uFF0C\u3002\uFF01\uFF1F\u3001\uFF1B\uFF1A"
            + "\u201C\u201D\u2018\u2019\uFF08\uFF09\u3010\u3011"
            + "\u300A\u300B\u2026\u2014\u00B7"
            + ",.!?;:\"'()[]{}<>~`@#$%^&*-_=+|/").toCharArray();

    /**
     * 是否是标点/符号。
     *
     * @param c 字符
     * @return {@code true} 表示标点
     */
    private static boolean isPunct(char c) {
        for (char p : PUNCT) {
            if (p == c) {
                return true;
            }
        }
        return false;
    }
}
