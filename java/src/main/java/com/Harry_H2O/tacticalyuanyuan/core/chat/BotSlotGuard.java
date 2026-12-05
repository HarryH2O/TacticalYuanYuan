package com.Harry_H2O.tacticalyuanyuan.core.chat;

import com.Harry_H2O.tacticalyuanyuan.llm.TcbCommandParser;

import java.util.ArrayList;
import java.util.List;

/**
 * 槽位依据校验：模型给出的槽位，必须在玩家原话里找得到依据，否则丢弃。
 * <p>
 * <b>为什么必须做这一步</b>：{@code 地点} 槽位直接驱动 Bot 走路（见
 * {@code BotOrderDriver} 的 MOVE_TO / HOLD / SCOUT / FLANK / RETREAT 分支）。
 * 而 20M 模型没有「玩家指的是哪」这个信息源，它只能猜。实测 v13 语料里
 * {@code 地点} 槽位无依据的比例：{@code REQUEST_SUPPORT} 259/273、
 * {@code RETREAT} 243/257、{@code SCOUT} 178/247、{@code MOVE_TO} 388/717。
 * 直接后果是玩家说「过去瞅一眼」，Bot 却收到 {@code SCOUT 地点房顶}
 * 就往房顶跑 —— 玩家没提过房顶。
 * <p>
 * 这不是「模型不够聪明」，而是<b>职责错配</b>：地点只能来自玩家的话，
 * 模型无权发明。同理 {@code 方位}：玩家没说方向时，模型填的方位是纯噪声。
 * <p>
 * <b>为什么丢弃而不是纠正</b>：纠正需要知道玩家真正指哪，而这正是缺失的信息。
 * 丢弃后 {@code BotOrderDriver} 会退回自主决策（{@code landmarkPos == null}
 * 时返回 {@code proposed}），行为回到「没听清就按自己的判断走」——这是安全的；
 * 走向一个编造的地点是危险的。
 * <p>
 * 例外：{@code REPORT_ENEMY} 的方位由 {@link BotStatusInjector} 用真实感知覆盖，
 * 这里丢弃只是让模型别抢答，最终值仍会被正确填入。
 * <p>
 * 纯函数、无状态。
 *
 * @author Harry_H2O
 */
public final class BotSlotGuard {

    private BotSlotGuard() {
    }

    /**
     * 过滤掉没有依据的槽位。
     *
     * @param playerText 玩家原话；{@code null} 或空串时<b>全部保留</b>
     *                   （没有原话就无从判断，不能凭空判罪）
     * @param slots      模型给出的槽位
     * @return 过滤后的新列表；入参为 {@code null} 时返回空列表
     */
    public static List<String> guard(String playerText, List<String> slots) {
        if (slots == null || slots.isEmpty()) {
            return new ArrayList<>();
        }
        if (playerText == null || playerText.isEmpty()) {
            return new ArrayList<>(slots);
        }
        // 状态前缀 [血37 弹12] 不是玩家说的话，但它是真实数据，不该被当成编造。
        // 只剥掉它再判断「玩家提没提这个地点/方向」。
        String text = stripStatusPrefix(playerText);

        List<String> out = new ArrayList<>(slots.size());
        for (String s : slots) {
            if (s == null || s.isEmpty()) {
                continue;
            }
            String value = valueOf(s);
            if (value == null) {
                // 血/弹/无值槽位（如 CLARIFY 的裸词 地点）不在这里管：
                // 血/弹由 BotStatusInjector 按真实状态处理，裸词本身没有可编造的值。
                out.add(s);
                continue;
            }
            if (text.contains(value)) {
                out.add(s);
            }
            // 找不到依据 -> 丢弃。
        }
        return out;
    }

    /**
     * 取出槽位的值部分。
     *
     * @param slot 形如 {@code 地点高台}、{@code 方位北}
     * @return 值（{@code 高台}）；不是可校验类别或没有值时返回 {@code null}
     */
    private static String valueOf(String slot) {
        for (String prefix : GUARDED_PREFIXES) {
            if (slot.startsWith(prefix) && slot.length() > prefix.length()) {
                return slot.substring(prefix.length());
            }
        }
        return null;
    }

    /** 需要依据校验的槽位类别。血/弹不在此列（它们由真实状态覆盖）。 */
    private static final String[] GUARDED_PREFIXES = {"地点", "方位", "数量", "距离", "武器"};

    /**
     * 剥掉 {@code [血37 弹12]} 前缀。
     *
     * @param text 玩家原话
     * @return 去掉前缀后的原话
     */
    private static String stripStatusPrefix(String text) {
        if (!text.startsWith("[")) {
            return text;
        }
        int close = text.indexOf(']');
        if (close < 0) {
            return text;
        }
        return text.substring(close + 1).trim();
    }

    /**
     * 判断一个意图的槽位是否应该接受校验。
     * <p>
     * {@code REPORT_STATUS} 的血/弹本来就不在校验范围内；
     * 其余意图一律校验，包括 {@code REPORT_ENEMY}（方位稍后由真实感知覆盖）。
     *
     * @param intent 意图名
     * @return 是否校验
     */
    static boolean shouldGuard(String intent) {
        return !"REPORT_STATUS".equals(intent);
    }

    /**
     * 按意图校验槽位（{@code REPORT_STATUS} 跳过）。
     *
     * @param playerText 玩家原话
     * @param intent     意图名
     * @param slots      模型给出的槽位
     * @return 过滤后的槽位
     */
    public static List<String> guard(String playerText, String intent, List<String> slots) {
        return shouldGuard(intent) ? guard(playerText, slots) : new ArrayList<>(slots == null ? List.of() : slots);
    }

    /** 意图名是否在封闭集合内，供调用方自检。 */
    static boolean isKnownIntent(String intent) {
        for (String s : TcbCommandParser.INTENTS) {
            if (s.equals(intent)) {
                return true;
            }
        }
        return false;
    }
}
