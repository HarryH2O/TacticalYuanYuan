import com.Harry_H2O.tacticalyuanyuan.core.chat.ChatTurnFilter;

/** ChatTurnFilter 的行为验证：刷屏、噪声、正常战术句各若干。 */
public final class FilterTest {
    public static void main(String[] a) {
        ChatTurnFilter f = new ChatTurnFilter();
        String[] spam = {"救我", "救我", "救我", "救我", "啊啊啊啊", "asdfgh", "。。。", "!!!", "1111", ""};
        System.out.println("== 应全部不入历史 ==");
        int bad = 0;
        for (String s : spam) {
            ChatTurnFilter.Verdict v = f.check(s, "收到");
            System.out.printf("  %-10s -> %s%n", "[" + s + "]", v);
            if (v.record) bad++;
        }
        System.out.println("== 正常战术句应入历史 ==");
        ChatTurnFilter g = new ChatTurnFilter();
        String[] ok = {"东北那边几个人", "多远", "打他们", "我血不多了，掩护我", "先退一下",
                "路口集合", "谁还有烟", "跟我上", "掩护我", "救我"};
        int miss = 0;
        for (String s : ok) {
            ChatTurnFilter.Verdict v = g.check(s, "收到");
            System.out.printf("  %-16s -> %s%n", s, v);
            if (!v.record) miss++;
        }
        // 重复 3 次以内应仍然记录
        ChatTurnFilter h = new ChatTurnFilter();
        System.out.println("== 重复 2 次仍记录，第 3 次起拒绝 ==");
        for (int i = 1; i <= 4; i++) {
            System.out.printf("  第%d次 -> %s%n", i, h.check("救我", "来了"));
        }
        System.out.println();
        System.out.println("spam 误记 " + bad + " ｜ 正常句漏记 " + miss);
    }
    private FilterTest() {}
}
