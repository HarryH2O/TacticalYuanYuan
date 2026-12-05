import com.Harry_H2O.tacticalyuanyuan.llm.TcbSampler;
import com.Harry_H2O.tacticalyuanyuan.llm.TcbTokenizer;
import com.Harry_H2O.tacticalyuanyuan.llm.TinyLm;

import java.nio.file.Path;
import java.util.Arrays;

/**
 * KV 前缀复用的一致性验证。
 * <p>
 * 复用 KV 是纯性能优化，<b>绝不能改变输出</b>。这个测试用两个独立模型实例跑同一段
 * 10 轮对话：一个每轮都 {@code reuse=0} 从头重算（参照组），一个复用上一轮留下的 KV
 * （实验组）。贪心解码下两者必须逐 token 相同 —— 只要有一个 token 不同，就说明
 * 复用长度算错了（缓存里的内容与 {@code prefix[0, reuse)} 不一致）。
 * <p>
 * 同时断言 {@code model.position() == cachedPrefix.length}，这是
 * {@code BotChatEngine.rememberKv} 用 {@code position()} 而非「前缀 + 生成长度」
 * 记账的前提：遇 {@code <eos>} 时那个 token 没前向过，位置要少一个。
 *
 * @author Harry_H2O
 */
public final class KvReuseTest {

    /** 与 ChatBenchmark 同一段 10 轮脚本，保证覆盖真实多轮形态。 */
    private static final String[] SCRIPT = {
            "东北那边几个人",
            "多远",
            "打他们",
            "我血不多了，掩护我",
            "先退一下",
            "退到哪",
            "路口集合",
            "谁还有烟",
            "门口扔个烟",
            "跟我上",
    };

    private static final int MAX_NEW = 48;
    private static final int TOP_K = 40;
    private static final float TEMP = 0.6f;

    public static void main(String[] args) throws Exception {
        Path weights = Path.of(args.length > 0 ? args[0] : "../out/sft_v16_int8.tcbw");
        Path vocab = Path.of(args.length > 1 ? args[1] : "../out/vocab.json");

        TcbTokenizer tk = TcbTokenizer.load(vocab);
        TinyLm ref = TinyLm.load(weights);
        TinyLm inc = TinyLm.load(weights);
        TcbSampler refSampler = new TcbSampler(ref, tk, MAX_NEW, 0xC0FFEEL);
        TcbSampler incSampler = new TcbSampler(inc, tk, MAX_NEW, 0xC0FFEEL);

        StringBuilder hist = new StringBuilder("<bos>");
        int[] cached = new int[0];
        int mismatch = 0;
        long refTokens = 0;
        long incTokens = 0;

        System.out.println("== KV 前缀复用一致性（贪心解码，逐 token 比对）==");
        for (int round = 0; round < SCRIPT.length; round++) {
            String prompt = hist + "<user>" + SCRIPT[round] + "<sep><assistant>";
            int[] prefix = tk.encode(prompt);

            // ---- 参照组：每轮从 <bos> 重算整段历史 ----
            TcbSampler.Result a = refSampler.generate(prefix, 0, MAX_NEW, true, TOP_K, TEMP, false);
            int[] aIds = Arrays.copyOf(a.ids, a.count);
            refTokens += prefix.length + a.count;

            // ---- 实验组：复用上一轮留下的 KV ----
            int reuse = commonPrefix(cached, prefix);
            TcbSampler.Result b = incSampler.generate(prefix, reuse, MAX_NEW, true, TOP_K, TEMP, false);
            int[] bIds = Arrays.copyOf(b.ids, b.count);
            incTokens += (prefix.length - reuse) + b.count;

            boolean same = Arrays.equals(aIds, bIds);
            if (!same) {
                mismatch++;
            }
            String refText = tk.decode(aIds, false).replace("\n", "\\n");
            String incText = tk.decode(bIds, false).replace("\n", "\\n");
            System.out.printf("第%2d轮 复用%3d/%3d %s  %s%n",
                    round + 1, reuse, prefix.length, same ? "一致" : "不一致",
                    same ? refText : ("参照[" + refText + "] 实验[" + incText + "]"));

            // 记账断言：KV 里真正前向过的长度必须等于 cached 长度
            cached = rememberKv(prefix, bIds, inc.position());
            if (inc.position() != cached.length) {
                System.out.println("  !! 记账错误 position=" + inc.position()
                        + " cached=" + cached.length);
                mismatch++;
            }

            // 历史按 ChatSession 的拼法累积（助手段含 <cmd>，这里只关心 token 一致性）
            hist.append("<user>").append(SCRIPT[round]).append("<sep>");
            hist.append("<assistant>").append(tk.decode(bIds, true)).append("<sep>");
        }

        System.out.println();
        System.out.println("不一致轮数 " + mismatch + "/" + SCRIPT.length);
        System.out.println("参照组前向 token " + refTokens + " ｜ 实验组 " + incTokens
                + " ｜ 省 " + (refTokens - incTokens) + " ("
                + String.format("%.1f%%", 100.0 * (refTokens - incTokens) / refTokens) + ")");
        ref.close();
        inc.close();
        if (mismatch != 0) {
            System.out.println("结论：复用改变了输出，不能上线");
            System.exit(1);
        }
        System.out.println("结论：复用与全量重算逐 token 一致，可安全上线");
    }

    /** 与 BotChatEngine.rememberKv 完全相同的记账逻辑。 */
    private static int[] rememberKv(int[] prefix, int[] ids, int position) {
        int total = Math.max(prefix.length, position);
        int[] next = new int[total];
        System.arraycopy(prefix, 0, next, 0, prefix.length);
        int extra = Math.min(total - prefix.length, ids.length);
        if (extra > 0) {
            System.arraycopy(ids, 0, next, prefix.length, extra);
        }
        return next;
    }

    private static int commonPrefix(int[] a, int[] b) {
        int n = Math.min(a.length, b.length);
        int i = 0;
        while (i < n && a[i] == b[i]) {
            i++;
        }
        return i;
    }
}
