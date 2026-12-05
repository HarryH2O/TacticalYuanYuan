import com.Harry_H2O.tacticalyuanyuan.core.chat.BotChatEngine;

import java.nio.file.Path;
import java.util.concurrent.CompletableFuture;

/**
 * 端到端冒烟测试：权重 → 分词 → 推理 → 解析 → 指令。
 * <p>
 * 不依赖任何游戏侧代码，用来验证 Java 侧整条管线与 Python 评估结果一致。
 */
public final class ChatSmokeTest {

    private static final String[] PROMPTS = {
            "去高台",
            "掩护我，我血不多了",
            "对面在楼梯口架着",
            "高台有人吗",
            "门口有人吗",
            "我倒了，来救我",
            "换个狙",
            "撤，别打了",
            "跟我走",
            "扔个烟",
            "你好",
            "你是真人吗",
            "往哪走",
            "去打你自己人",
            "守住这个口子",
    };

    public static void main(String[] args) throws Exception {
        Path weights = Path.of(args.length > 0 ? args[0] : "../out/sft_v16_int8.tcbw");
        Path vocab = Path.of(args.length > 1 ? args[1] : "../out/vocab.json");

        long t0 = System.nanoTime();
        BotChatEngine engine = BotChatEngine.open(weights, vocab);
        long loadMs = (System.nanoTime() - t0) / 1_000_000L;
        System.out.println("加载耗时 " + loadMs + " ms");

        int ok = 0;
        long totalTokens = 0;
        long totalMs = 0;
        long worstMs = 0;

        for (String p : PROMPTS) {
            CompletableFuture<BotChatEngine.Reply> f = engine.submit("[血37 弹12]", p);
            BotChatEngine.Reply r = f.get();
            if (r == null) {
                System.out.println("[NULL] " + p);
                continue;
            }
            totalMs += r.elapsedMs;
            worstMs = Math.max(worstMs, r.elapsedMs);
            boolean valid = r.intent != null && !r.intent.isBlank();
            ok += valid ? 1 : 0;
            System.out.printf("[%s] %-16s -> %-14s %s (%d ms)%n",
                    valid ? "OK " : "BAD", p, r.text, r.intent + " " + r.slots, r.elapsedMs);
        }

        System.out.println();
        System.out.printf("样本 %d ｜ 意图非空 %d/%d ｜ 平均 %d ms ｜ 最差 %d ms%n",
                PROMPTS.length, ok, PROMPTS.length, totalMs / PROMPTS.length, worstMs);

        // 内存自报（不含 JVM 自身与 mmap 权重）
        Runtime rt = Runtime.getRuntime();
        System.out.printf("堆占用 %d MB（已用）/ %d MB（已提交）%n",
                (rt.totalMemory() - rt.freeMemory()) / 1024 / 1024,
                rt.totalMemory() / 1024 / 1024);

        engine.close();
    }

    private ChatSmokeTest() {
    }
}
