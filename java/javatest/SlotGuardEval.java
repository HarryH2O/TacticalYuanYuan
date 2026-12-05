import com.Harry_H2O.tacticalyuanyuan.core.chat.BotSlotGuard;
import com.Harry_H2O.tacticalyuanyuan.core.chat.BotStatusInjector;

import java.util.ArrayList;
import java.util.List;

/**
 * 槽位依据校验的定向测试。
 * <p>
 * 为什么单独一个测试而不是并进 ProbeEval：ProbeEval 的判定是「意图对不对」，
 * 而槽位编造<b>不影响意图准确率</b>——`SCOUT 地点房顶` 和 `SCOUT` 的意图都是 SCOUT。
 * 也就是说，槽位错误在一份全绿的评测报告里完全不可见，只能单独盯。
 * <p>
 * 每个用例给的是「玩家原话 + 模型输出」，断言的是修正后的槽位列表。
 */
public final class SlotGuardEval {

    private static int pass;
    private static int fail;

    /** (玩家原话, 模型输出, 期望槽位, 说明) */
    private static final String[][] CASES = {
            // ---- 地点必须来自玩家的话 ----
            {"过去瞅一眼", "我过去瞅<sep><cmd>SCOUT 地点房顶",
                    "", "玩家没提房顶，模型编的"},
            {"过去瞅一眼", "我过去瞅<sep><cmd>SCOUT",
                    "", "本来就没地点，不该凭空加"},
            {"去高台看看", "我上去<sep><cmd>SCOUT 地点高台",
                    "地点高台", "玩家说了高台，保留"},
            {"去高台看看", "我上去<sep><cmd>SCOUT 地点隧道",
                    "", "玩家说高台、模型给隧道，丢弃"},
            {"原地待着", "我蹲这<sep><cmd>HOLD 地点高台",
                    "", "原地待着不该跑去高台"},
            {"守通道", "守通道<sep><cmd>HOLD 地点通道",
                    "地点通道", "玩家说了通道"},

            // ---- 方位必须来自玩家的话 ----
            {"打他们", "压上了<sep><cmd>SUPPRESS 方位西",
                    "", "玩家没给方向"},
            {"打西边", "压上了<sep><cmd>SUPPRESS 方位西",
                    "方位西", "玩家说了西"},
            {"扔个烟", "扔了<sep><cmd>THROW_SMOKE 方位南",
                    "", "扔个烟没方向，Bot 该扔向敌人而不是随机方向"},

            // ---- 数量/距离/武器 ----
            {"前面有人", "一个在走<sep><cmd>REPORT_ENEMY 数量一",
                    "", "玩家没说几个；方位由真实感知填，数量同理不该编"},
            {"前面三个", "三个在走<sep><cmd>REPORT_ENEMY 数量三",
                    "数量三", "玩家说了三个"},
            {"换狙", "换好了<sep><cmd>SWITCH_WEAPON 武器狙",
                    "武器狙", "玩家说了狙"},
            {"换把枪", "换好了<sep><cmd>SWITCH_WEAPON 武器狙",
                    "", "玩家只说换把枪，没说是狙"},

            // ---- 状态前缀不是玩家的话，但不该被当成编造 ----
            {"[血37 弹12] 撤", "往后走<sep><cmd>RETREAT 地点低地",
                    "", "前缀里的数字不是地点依据"},
            {"[血37 弹12] 去补给点", "去了<sep><cmd>MOVE_TO 地点补给点",
                    "地点补给点", "剥掉前缀后仍能找到补给点"},

            // ---- REPORT_STATUS 跳过校验（血/弹由真实状态接管）----
            {"[血12 弹3] 自己什么情况", "血12弹3<sep><cmd>REPORT_STATUS 血12 弹3",
                    "血12,弹3", "状态类不参与依据校验"},

            // ---- 无原话：无从判断，全部保留 ----
            {"", "压上了<sep><cmd>SUPPRESS 方位西",
                    "方位西", "没有原话时不能凭空判罪"},
    };

    public static void main(String[] args) {
        System.out.println("== 槽位依据校验 ==");
        for (String[] c : CASES) {
            String user = c[0];
            String text = c[1];
            String expect = c[2];
            String note = c[3];
            // 模拟引擎里的调用顺序：parseAndFix 内部先 guard 再 fix。
            // 用例里以 `[血N 弹M]` 开头的，把这段当真实状态前缀传进去 —— 否则
            // REPORT_STATUS 的「无状态就不许报数」规则会把它整段抹掉，
            // 测出来的是那条规则而不是槽位校验。
            String prefix = null;
            if (user.startsWith("[")) {
                int close = user.indexOf(']');
                if (close > 0) {
                    prefix = user.substring(0, close + 1);
                }
            }
            BotStatusInjector.Fixed f = BotStatusInjector.parseAndFix(text, user, prefix, null);
            String got = String.join(",", f.slots);
            boolean ok = expect.equals(got);
            if (ok) {
                pass++;
                System.out.printf("  ok   %-22s %-34s -> [%s]%n", user, text, got);
            } else {
                fail++;
                System.out.printf("  FAIL %-22s %-34s -> [%s] 期望 [%s]  (%s)%n",
                        user, text, got, expect, note);
            }
        }
        System.out.println();
        System.out.printf("通过 %d ｜ 失败 %d%n", pass, fail);
        if (fail > 0) {
            System.exit(1);
        }
    }
}
