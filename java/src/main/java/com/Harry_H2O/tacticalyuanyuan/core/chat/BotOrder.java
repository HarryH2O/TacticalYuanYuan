package com.Harry_H2O.tacticalyuanyuan.core.chat;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.UUID;

/**
 * 一条持续战术指令：语言理解的产物，行为的落点。
 * <p>
 * 为什么不能直接用 {@code ActionIntent}：单帧意图只能表达「这一帧做什么」，
 * 而「去高台守着」「跟着我」这类指令天然跨多帧。若塞进单帧动作，
 * 下一帧自主决策就会把它覆盖掉。因此指令必须以「带过期时间的状态」存在，
 * 由每帧的 {@link BotOrderBoard} 重新钉进三层状态机。
 * <p>
 * 不可变；槽位保持原始字符串形式（如 {@code 地点高台}），由 {@link #slot(String)}
 * 按类别前缀取值，避免为 24 种意图各造一个子类。
 *
 * @author Harry_H2O
 */
public final class BotOrder {

    /** 意图名（与 {@code TcbCommandParser.INTENTS} 同一套封闭词表）。 */
    private final String intent;

    /** 槽位原始串（如 {@code 地点高台}、{@code 目标我}），保持顺序。 */
    private final List<String> slots;

    /** 下达指令的玩家；{@code null} 表示系统或无法识别。 */
    private final UUID issuer;

    /** 生成时的 tick。 */
    private final long createdTick;

    /** 失效 tick（含）；到达后指令自动作废。 */
    private final long expireTick;

    /** 模型给出的自然语言回复，供聊天回显与调试。 */
    private final String reply;

    /**
     * 构造一条指令。
     *
     * @param intent      意图名
     * @param slots       槽位原始串
     * @param issuer      下达者 UUID，可为 {@code null}
     * @param createdTick 生成时的 tick
     * @param expireTick  失效 tick（含）
     * @param reply       自然语言回复
     */
    public BotOrder(String intent, List<String> slots, UUID issuer,
                    long createdTick, long expireTick, String reply) {
        this.intent = Objects.requireNonNull(intent, "intent");
        this.slots = slots == null ? List.of() : Collections.unmodifiableList(new ArrayList<>(slots));
        this.issuer = issuer;
        this.createdTick = createdTick;
        this.expireTick = expireTick;
        this.reply = reply == null ? "" : reply;
    }

    /** @return 意图名 */
    public String intent() {
        return intent;
    }

    /** @return 槽位原始串（只读） */
    public List<String> slots() {
        return slots;
    }

    /** @return 下达者 UUID，可能为 {@code null} */
    public UUID issuer() {
        return issuer;
    }

    /** @return 生成时的 tick */
    public long createdTick() {
        return createdTick;
    }

    /** @return 失效 tick（含） */
    public long expireTick() {
        return expireTick;
    }

    /** @return 自然语言回复 */
    public String reply() {
        return reply;
    }

    /**
     * 取指定类别槽位的值。
     *
     * @param prefix 类别前缀，如 {@code 地点}、{@code 目标}
     * @return 值（已剥前缀）；无该类别返回 {@code null}
     */
    public String slot(String prefix) {
        for (String s : slots) {
            if (s.startsWith(prefix) && s.length() > prefix.length()) {
                return s.substring(prefix.length());
            }
        }
        return null;
    }

    /**
     * 是否仍然有效。
     *
     * @param tick 当前 tick
     * @return 未过期返回 {@code true}
     */
    public boolean alive(long tick) {
        return tick <= expireTick;
    }

    @Override
    public String toString() {
        return intent + (slots.isEmpty() ? "" : " " + String.join(" ", slots));
    }
}
