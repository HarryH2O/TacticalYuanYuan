package com.Harry_H2O.tacticalyuanyuan.core.chat;

import com.Harry_H2O.tacticalyuanyuan.llm.TcbCommandParser;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * 用真实战斗数据覆盖模型嘴里的数字与方位。
 * <p>
 * <b>为什么必须覆盖而不是靠训练</b>：20M 参数的模型没有「我此刻血量是多少」这个信息源，
 * 它只能从 {@code [血37 弹12]} 前缀里抄，或者凭空编。实测 v12 在
 * {@code [血12 弹3] 我血不多了} 上回复「血12弹3」但槽位一个都没吐，
 * 在 {@code [血88 弹0] 我没子弹了} 上直接答「别硬上，等我压住」——报数这件事
 * 本身就超出了「语言模型该负责的部分」。
 * <p>
 * 因此把职责切开：
 * <ul>
 *   <li><b>模型负责</b>：判断该说什么、用什么语气、选哪个意图；</li>
 *   <li><b>本类负责</b>：{@code REPORT_STATUS} 的血/弹数值、{@code REPORT_ENEMY}
 *       的方位，全部取自真实上下文，逐字替换，模型无权改写。</li>
 * </ul>
 * 附带一条纪律：<b>没有状态前缀时不许出现血/弹槽位</b>。前缀是「Bot 知道自己的状态」
 * 的唯一凭据，玩家裸说「我血不多了」是他在自述，Bot 不该反过来报自己的数。
 * <p>
 * 纯函数、无状态；不接触宿主对象，只吃字符串与 {@link com.Harry_H2O.tacticalyuanyuan.core.bridge.WorldView} 派生的值。
 *
 * @author Harry_H2O
 */
public final class BotStatusInjector {

    /** 回复正文里的血/弹数字，用于把模型写的数改成真值。 */
    private static final Pattern HP_IN_TEXT = Pattern.compile("血\\s*(\\d{1,3})");
    private static final Pattern AMMO_IN_TEXT = Pattern.compile("弹\\s*(\\d{1,3})");

    /** 槽位里的血/弹。 */
    private static final Pattern HP_SLOT = Pattern.compile("^血(\\d{1,3})$");
    private static final Pattern AMMO_SLOT = Pattern.compile("^弹(\\d{1,3})$");

    private BotStatusInjector() {
    }

    /**
     * 覆盖后的结果。
     */
    public static final class Fixed {
        /** 回复正文（数字已改真值）。 */
        public final String reply;
        /** 意图（可能被降级为 CHAT）。 */
        public final String intent;
        /** 槽位（血/弹/方位已改真值）。 */
        public final List<String> slots;

        Fixed(String reply, String intent, List<String> slots) {
            this.reply = reply;
            this.intent = intent;
            this.slots = slots;
        }
    }

    /**
     * 按真实状态修正一条解析结果。
     *
     * @param reply        模型生成的回复正文
     * @param intent       模型判定的意图
     * @param slots        模型给出的槽位
     * @param statusPrefix 真实状态前缀，如 {@code [血37 弹12]}；{@code null} 表示无状态
     * @param bearing      真实敌人方位（如 {@code 东北}），无敌人时 {@code null}
     * @return 修正后的结果；入参全空时原样返回
     */
    public static Fixed fix(String reply, String intent, List<String> slots,
                            String statusPrefix, String bearing) {
        String r = reply == null ? "" : reply;
        String it = (intent == null || intent.isBlank()) ? "CHAT" : intent;
        List<String> out = slots == null ? new ArrayList<>() : new ArrayList<>(slots);

        int hp = -1;
        int ammo = -1;
        if (statusPrefix != null) {
            Matcher m = HP_IN_TEXT.matcher(statusPrefix);
            if (m.find()) {
                hp = parseInt(m.group(1), 99);
            }
            m = AMMO_IN_TEXT.matcher(statusPrefix);
            if (m.find()) {
                ammo = parseInt(m.group(1), 30);
            }
        }

        // REPORT_STATUS：数值以真实状态为准，槽位缺失就补上。
        if ("REPORT_STATUS".equals(it) && hp >= 0) {
            r = rewriteNumbers(r, hp, ammo);
            // 接管来的 REPORT_STATUS 可能带着一句「别硬上，等我压住」——
            // 那是 RETREAT 的话，玩家问的是「我还有多少」，得先把数报出来。
            // 原本就报了数的句子（含「血88」）不重复加。
            if (!HP_IN_TEXT.matcher(r).find()) {
                r = ammo >= 0 ? "血" + hp + "，弹" + ammo + "，" + r : "血" + hp + "，" + r;
            }
            out.removeIf(s -> HP_SLOT.matcher(s).matches() || AMMO_SLOT.matcher(s).matches());
            out.add(0, "血" + hp);
            if (ammo >= 0) {
                out.add(1, "弹" + ammo);
            }
            return new Fixed(r, it, out);
        }

        // REPORT_ENEMY：方位以真实感知为准。
        if ("REPORT_ENEMY".equals(it)) {
            if (bearing != null && !bearing.isBlank()) {
                out.removeIf(s -> s.startsWith("方位"));
                out.add(0, "方位" + bearing);
            }
            return new Fixed(r, it, out);
        }

        // 其余意图：模型无权报自己的血/弹。有前缀就纠正成真值，没前缀就整个删掉。
        for (int i = out.size() - 1; i >= 0; i--) {
            String s = out.get(i);
            Matcher m = HP_SLOT.matcher(s);
            if (m.matches()) {
                out.remove(i);
                if (hp >= 0) {
                    out.add(i, "血" + hp);
                }
                continue;
            }
            m = AMMO_SLOT.matcher(s);
            if (m.matches()) {
                out.remove(i);
                if (ammo >= 0) {
                    out.add(i, "弹" + ammo);
                }
            }
        }
        // 正文里的数字同样纠正：模型常把「血12弹3」写进回复却给错槽位。
        if (hp >= 0 || ammo >= 0) {
            r = rewriteNumbers(r, hp, ammo);
        }
        // 一点状态都不知道，正文里却报了数 —— 属于凭空编造。
        // 整段删掉「血N，弹M」这种数字声明，而不是把数字换成别的词：
        // 换词会留下「血，弹，稳」这种读不通的残句，删整段才干净。
        if (hp < 0) {
            r = stripStateClaims(r);
        }
        return new Fixed(r, it, out);
    }

    /**
     * 解析一条模型输出并立即按真实状态修正。
     *
     * @param text         模型原始输出（含 {@code <sep><cmd>} 段）
     * @param statusPrefix 真实状态前缀
     * @param bearing      真实敌人方位
     * @return 修正后的结果
     */
    public static Fixed parseAndFix(String text, String statusPrefix, String bearing) {
        return parseAndFix(text, null, statusPrefix, bearing);
    }

    /**
     * 解析一条模型输出，按真实状态修正，并在玩家问状态时强制走 {@code REPORT_STATUS}。
     * <p>
     * <b>为什么状态上报要抢在模型前面</b>：这是唯一一个「答案完全由外部数据决定」的意图。
     * 模型答不答得对，取决于它有没有恰好选中 {@code REPORT_STATUS}——实测 v12 在
     * {@code [血88 弹0] 我没子弹了} 上选了 {@code RETREAT}，回「别硬上，等我压住」，
     * 数值层没编（有前缀），但玩家问的「我还有多少」压根没答。
     * 这类问题不该由 20M 模型掷骰子决定，直接由真实数据接管。
     *
     * @param text         模型原始输出
     * @param playerText   玩家原话，用于判断是否在问状态；{@code null} 表示不做意图接管
     * @param statusPrefix 真实状态前缀
     * @param bearing      真实敌人方位
     * @return 修正后的结果
     */
    public static Fixed parseAndFix(String text, String playerText,
                                    String statusPrefix, String bearing) {
        TcbCommandParser.Command cmd = TcbCommandParser.parse(text);
        Fixed f;
        if (cmd == null) {
            f = fix(TcbCommandParser.replyPart(text), "CHAT", List.of(), statusPrefix, bearing);
        } else {
            // 先剔除玩家原话里找不到依据的槽位，再交给 fix() 用真实数据覆盖。
            // 顺序不能反：fix() 会往 REPORT_ENEMY 里塞真实方位，若先 fix 后 guard，
            // 那个真实方位会因为玩家没提方向而被当成编造删掉。
            List<String> guarded = BotSlotGuard.guard(playerText, cmd.intent, cmd.slots);
            f = fix(cmd.reply, cmd.intent, guarded, statusPrefix, bearing);
        }
        if (asksStatus(playerText) && statusPrefix != null && !asksAction(playerText)) {
            // 玩家在问状态、且我们知道真实状态 —— 意图接管，数值由 fix() 填。
            return fix(f.reply, "REPORT_STATUS", f.slots, statusPrefix, bearing);
        }
        return f;
    }

    /** 玩家在问 Bot 自己的血/弹。 */
    private static final Pattern STATUS_ASK = Pattern.compile(
            "血|弹|状态|情况|多少|剩几|剩多少|还有几|还有多少|打光|用光|空了|见底");

    /**
     * 这句话里除了状态还夹带了别的动作请求。
     * <p>
     * 「我血不多了，掩护我」既是状态陈述、也是掩护请求。若一律按状态接管，
     * 战术请求会被整句吃掉——实测这句被判成 REPORT_STATUS，玩家喊的掩护没人执行。
     * 所以只在<b>整句话只谈状态</b>时接管；夹带动作时把判断权还给模型与短语表。
     * <p>
     * 词表刻意保守：宁可少接管（退化成模型自己判），也不要吞掉真实命令。
     * 「打光了」里的「打」不算动作请求——那是状态本身的一部分，故用「打他们/打过去」
     * 这类带宾语的形态。
     */
    private static final Pattern ACTION_CUE = Pattern.compile(
            "掩护|救我|救一下|压住|压制|扔|丢|撤|退|换枪|换把|装弹|换弹|跟|守|绕|冲|上|来|去|别|"
                    + "打他们|打他|打过去|看看|探|集合|包抄|架枪|拉人|带我|帮我打|给我打");

    /**
     * 这句话是不是还夹带了动作请求。
     *
     * @param playerText 玩家原话
     * @return 是否夹带动作请求
     */
    private static boolean asksAction(String playerText) {
        return playerText != null && ACTION_CUE.matcher(playerText).find();
    }


    /**
     * 玩家这句话是不是在问状态。
     * <p>
     * 只在<b>有真实状态前缀</b>时才使用：没有前缀就没有数字可报，此时强行报数
     * 又变成编造（探针 E01/E02 就是专门盯这个的）。
     *
     * @param playerText 玩家原话
     * @return 是否在问状态
     */
    private static boolean asksStatus(String playerText) {
        return playerText != null && STATUS_ASK.matcher(playerText).find();
    }

    /**
     * 把正文里的血/弹数字改成真值。
     *
     * @param text 正文
     * @param hp   真实血量；{@code <0} 表示未知，不改
     * @param ammo 真实弹药；{@code <0} 表示未知，不改
     * @return 改写后的正文
     */
    private static String rewriteNumbers(String text, int hp, int ammo) {
        if (text == null || text.isEmpty()) {
            return text == null ? "" : text;
        }
        String out = text;
        if (hp >= 0) {
            out = HP_IN_TEXT.matcher(out).replaceAll("血" + hp);
        }
        if (ammo >= 0) {
            out = AMMO_IN_TEXT.matcher(out).replaceAll("弹" + ammo);
        }
        return out;
    }

    /**
     * 解析数字并夹到上限内（词表没有三位数以外的组合，超限会被切成多个 token）。
     *
     * @param s   数字串
     * @param max 上限
     * @return 夹紧后的值；解析失败返回 {@code -1}
     */
    private static int parseInt(String s, int max) {
        try {
            return Math.max(0, Math.min(max, Integer.parseInt(s)));
        } catch (NumberFormatException e) {
            return -1;
        }
    }

    /** 带数字的状态声明，连同前面的分隔符一起匹配，删掉后不留残逗号。 */
    private static final Pattern STATE_CLAUSE =
            Pattern.compile("[，,、\\s]*(?:血|弹)\\s*\\d{1,3}");

    /**
     * 抹掉正文里的状态声明。
     * <p>
     * 只在「完全没有真实状态」时调用：模型凭空报数比不说话更糟，因为玩家会当真。
     * 删掉整段而不是把数字换成别的词 —— 换词会留下「血，弹，稳」这种读不通的残句。
     *
     * @param text 正文
     * @return 抹掉声明后的正文；可能为空串
     */
    private static String stripStateClaims(String text) {
        if (text == null || text.isEmpty()) {
            return "";
        }
        String out = STATE_CLAUSE.matcher(text).replaceAll("");
        out = out.replaceAll("^[，,、\\s]+", "");
        out = out.replaceAll("[，,、\\s]+$", "");
        out = out.replaceAll("([，,、])\\1+", "$1");
        return out.trim();
    }
}
