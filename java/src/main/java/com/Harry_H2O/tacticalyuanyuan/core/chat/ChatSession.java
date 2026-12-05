package com.Harry_H2O.tacticalyuanyuan.core.chat;

import java.util.ArrayDeque;
import java.util.Deque;

/**
 * 单个 Bot 的多轮对话历史，负责把历史拼成训练时的提示串。
 * <p>
 * <b>为什么必须带历史</b>：v3 语料有 1200 条 4–12 轮会话，模型学会了「上一句说了什么，
 * 这一句怎么接」。如果每句都从 {@code <bos>} 重新开始，玩家说「他们几个人」→ Bot 答
 * 「东北两个」，下一句玩家说「打」，模型就完全不知道在说哪儿。
 * <p>
 * <b>格式必须与训练严格一致</b>（{@code MiniYuanYuan/tools/data.py:encode_row}）：
 * <pre>
 *   &lt;bos&gt;&lt;user&gt;第1句&lt;sep&gt;&lt;assistant&gt;第1答&lt;sep&gt;&lt;user&gt;第2句&lt;sep&gt;&lt;assistant&gt;
 * </pre>
 * 注意历史里的 assistant 轮<b>不带</b> {@code <eos>} —— 只有当前待生成的这一轮才会由模型
 * 自己吐 {@code <eos>} 收口。历史里若带上 {@code <eos>}，模型会认为对话已结束，
 * 直接输出空或立刻 {@code <eos>}。
 * <p>
 * <b>长度控制</b>：{@code max_position_embeddings=1088}，单轮约 30 token。这里按
 * {@link #MAX_TURNS} 轮封顶（10 轮 ≈ 300 token），既满足「一次会话 10 条对话」的需求，
 * 又给长回复留足余量。超出的旧轮次从队首丢弃 —— 只丢整轮，不切断句子。
 * <p>
 * 非线程安全：只在 {@link BotChatEngine} 的推理线程里用。
 *
 * @author Harry_H2O
 */
public final class ChatSession {

    /** 保留的最大轮数（一问一答算一轮）。10 轮 ≈ 300 token，远低于 1088。 */
    public static final int MAX_TURNS = 10;

    /** 一轮问答。 */
    private static final class Turn {
        /** 玩家原话（已含状态前缀）。 */
        final String user;
        /**
         * Bot 的完整助手段，<b>含</b> {@code <sep><cmd>意图 槽位}，<b>不含</b>尾部 {@code <sep>}
         * 与 {@code <eos>}（这两个由 {@link #prompt} 按训练模板补）。
         */
        final String reply;

        Turn(String user, String reply) {
            this.user = user;
            this.reply = reply;
        }
    }

    private final Deque<Turn> turns = new ArrayDeque<>(MAX_TURNS + 1);

    /** 玩家原话（含状态前缀），仅用于调试回读。 */
    private String lastUser;

    /**
     * 拼出本轮推理用的提示串。
     * <p>
     * 调用顺序必须是「先 {@link #prompt} 生成，推理完再 {@link #record} 记录」——
     * 如果先记录，当前这句会在提示里出现两次。
     *
     * @param statusPrefix 状态前缀（如 {@code [血37 弹12]}），可为 {@code null}
     * @param playerText   玩家原话
     * @return 形如 {@code <bos><user>…<sep><assistant>…<sep><user>当前<sep><assistant>}
     */
    public String prompt(String statusPrefix, String playerText) {
        String body = playerText == null ? "" : playerText.trim();
        if (statusPrefix != null && !statusPrefix.isBlank()) {
            body = statusPrefix + body;
        }
        lastUser = body;

        StringBuilder sb = new StringBuilder(64 + turns.size() * 48);
        sb.append("<bos>");
        for (Turn t : turns) {
            sb.append("<user>").append(t.user).append("<sep>");
            sb.append("<assistant>").append(t.reply).append("<sep>");
        }
        sb.append("<user>").append(body).append("<sep>");
        sb.append("<assistant>");
        return sb.toString();
    }

    /**
     * 组装要写进历史的助手段。
     * <p>
     * 训练语料的助手段形状是 {@code 回复<sep><cmd>意图 槽位}（槽位可空），
     * 所以历史也必须带 {@code <cmd>} 段，否则模型会看到残缺格式。
     * 意图为 {@code CHAT} 且无槽位时仍写 {@code <cmd>CHAT} —— 训练里 CHAT 也是这么标的。
     *
     * @param reply  自然语言回复
     * @param intent 意图名（可为 {@code null}，视作 {@code CHAT}）
     * @param slots  槽位（可为 {@code null}）
     * @return 形如 {@code 我压着<sep><cmd>SUPPRESS 方位北}
     */
    public static String assistantSegment(String reply, String intent, java.util.List<String> slots) {
        String text = reply == null ? "" : reply.trim();
        String it = (intent == null || intent.isBlank()) ? "CHAT" : intent.trim();
        StringBuilder sb = new StringBuilder(text.length() + 24);
        sb.append(text).append("<sep><cmd>").append(it);
        if (slots != null) {
            for (String s : slots) {
                if (s != null && !s.isBlank()) {
                    sb.append(' ').append(s.trim());
                }
            }
        }
        return sb.toString();
    }

    /**
     * 记录一轮完整问答。
     * <p>
     * {@code reply} 必须是<b>完整助手段</b>：{@code 自然语言<sep><cmd>意图 槽位}。
     * 训练语料里助手段就是这个形状（见 {@code corpus/seed/M_multiturn.jsonl}），
     * 只存自然语言会让模型看到从未见过的残缺历史 —— 实测 10 轮会话意图命中从 9/10 掉到 5/10。
     * 尾部的 {@code <sep>} 不要带，由 {@link #prompt} 统一补。
     *
     * @param user  玩家原话（应与 {@link #prompt} 收到的 body 一致，含状态前缀）
     * @param reply 完整助手段（{@code 回复<sep><cmd>意图 槽位}）
     */
    public void record(String user, String reply) {
        if (user == null || user.isEmpty() || reply == null) {
            return;
        }
        if (turns.size() >= MAX_TURNS) {
            turns.pollFirst();
        }
        turns.addLast(new Turn(user, reply));
    }

    /** @return 当前保留的轮数 */
    public int turns() {
        return turns.size();
    }

    /** @return 最近一次 {@link #prompt} 收到的玩家原话（含状态前缀） */
    public String lastUser() {
        return lastUser;
    }

    /** 清空历史（Bot 重生、跨维度、或玩家长时间不说话时调用）。 */
    public void clear() {
        turns.clear();
        lastUser = null;
    }
}
