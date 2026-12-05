import com.Harry_H2O.tacticalyuanyuan.core.chat.BotChatEngine;

import java.lang.management.ManagementFactory;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;

/**
 * 严格基准：单核 + 10 轮会话（1k 上下文）+ 内存占用。
 * <p>
 * 用 {@code -XX:ActiveProcessorCount=1} 启动即为单核场景。
 */
public final class ChatBenchmark {

    /**
     * 10 轮真实战术对话，每轮都依赖上文（代词「那边」「他们」必须靠历史消解）。
     * <p>
     * 期望标签取自训练语料的实际标法，不是凭空规定：
     * {@code 跟我上 -> PUSH}（语料 11 条同形）、{@code 路口集合 -> REGROUP}、
     * {@code 先退一下 -> RETREAT}。早期版本凭直觉写了 {@code 跟我上 -> FOLLOW}、
     * {@code 路口集合 -> MOVE_TO}，把语料里根本不存在的标法当成标准答案，
     * 得到的 5/10 是假失败。
     */
    private static final String[][] SCRIPT = {
            {"东北那边几个人", "REPORT_ENEMY"},
            {"多远", "REPORT_ENEMY"},
            {"打他们", "SUPPRESS"},
            {"我血不多了，掩护我", "COVER_ME"},
            {"先退一下", "RETREAT"},
            {"退到哪", "RETREAT"},
            {"路口集合", "REGROUP"},
            {"谁还有烟", "THROW_SMOKE"},
            {"门口扔个烟", "THROW_SMOKE"},
            {"跟我上", "PUSH"},
    };

    public static void main(String[] args) throws Exception {
        Path weights = Path.of(args.length > 0 ? args[0] : "../out/sft_v16_int8.tcbw");
        Path vocab = Path.of(args.length > 1 ? args[1] : "../out/vocab.json");

        System.out.println("== 环境 ==");
        System.out.println("可用核数 " + Runtime.getRuntime().availableProcessors());
        System.out.println("最大堆 " + Runtime.getRuntime().maxMemory() / 1024 / 1024 + " MB");

        long t0 = System.nanoTime();
        BotChatEngine engine = BotChatEngine.open(weights, vocab);
        long loadMs = (System.nanoTime() - t0) / 1_000_000L;
        System.out.println("加载耗时 " + loadMs + " ms");

        // ---- 1. 10 轮会话（同一 botId，历史累积到 MAX_TURNS）----
        System.out.println();
        System.out.println("== 10 轮会话（1k 上下文）==");
        UUID bot = UUID.nameUUIDFromBytes("bench-bot".getBytes());
        List<Long> lat = new ArrayList<>();
        int intentOk = 0;
        for (int i = 0; i < SCRIPT.length; i++) {
            String p = SCRIPT[i][0];
            String expect = SCRIPT[i][1];
            CompletableFuture<BotChatEngine.Reply> f = engine.submit(bot, "[血55 弹20]", p);
            BotChatEngine.Reply r = f.get();
            lat.add(r.elapsedMs);
            boolean ok = expect.equals(r.intent);
            intentOk += ok ? 1 : 0;
            System.out.printf("第%2d轮 hist=%d %-12s -> %-12s %-16s %s (%d ms)%n",
                    i + 1, r.historyTurns, p, r.text, r.intent + r.slots,
                    ok ? "" : "期望 " + expect, r.elapsedMs);
        }
        System.out.println("会话轮数 " + engine.sessionCount() + " ｜ 意图命中 " + intentOk + "/" + SCRIPT.length);

        // ---- 2. 冷启动单轮延迟（20 条，每句都新 session）----
        System.out.println();
        System.out.println("== 冷启动单轮延迟 ==");
        String[] cold = {"去高台", "掩护我", "对面在楼梯口架着", "换个狙", "撤", "扔个雷",
                "你好", "往哪走", "守住这个口子", "跟我走", "救我", "停火"};
        long sum = 0;
        long worst = 0;
        // 逐样本打印：report.py 要画箱线图 / 百分位图，只有平均值算不出分布。
        // 前缀统一 `LAT ` 便于机器解析，人工看也不碍事。
        for (int round = 0; round < 3; round++) {
            for (String p : cold) {
                BotChatEngine.Reply r = engine.submit("[血37 弹12]", p).get();
                sum += r.elapsedMs;
                if (r.elapsedMs > worst) {
                    worst = r.elapsedMs;
                }
                System.out.printf("LAT %d %s%n", r.elapsedMs, p);
            }
        }
        int n = cold.length * 3;
        System.out.printf("样本 %d ｜ 平均 %.1f ms ｜ 最差 %d ms%n", n, sum / (double) n, worst);

        // ---- 3. 内存 ----
        System.out.println();
        System.out.println("== 内存 ==");
        Runtime rt = Runtime.getRuntime();
        System.out.printf("堆 已用 %d MB / 已提交 %d MB / 上限 %d MB%n",
                (rt.totalMemory() - rt.freeMemory()) / 1024 / 1024,
                rt.totalMemory() / 1024 / 1024,
                rt.maxMemory() / 1024 / 1024);
        com.sun.management.OperatingSystemMXBean os =
                (com.sun.management.OperatingSystemMXBean) ManagementFactory.getOperatingSystemMXBean();
        System.out.printf("进程 RSS %d MB%n", os.getCommittedVirtualMemorySize() / 1024 / 1024);

        engine.close();
    }

    private ChatBenchmark() {
    }
}
