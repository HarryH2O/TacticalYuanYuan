import com.Harry_H2O.tacticalyuanyuan.llm.*;

import java.nio.file.Path;
import java.util.*;

/**
 * 对同一批输入重复采样 N 次，统计意图分布。
 *
 * 目的：ProbeEval 每条只采一次（temp=0.45），单次失败可能是采样噪声而非语料缺陷。
 * 若某条输入 10 次里 8 次对，说明是噪声；若 10 次里 8 次错，才是语料/权重问题。
 */
public final class ProbeRepeat {

    public static void main(String[] args) throws Exception {
        Path weights = Path.of(args[0]);
        Path vocab = Path.of(args[1]);
        int reps = args.length > 2 ? Integer.parseInt(args[2]) : 10;

        TcbTokenizer tk = TcbTokenizer.load(vocab);
        TinyLm lm = TinyLm.load(weights);
        TcbCommandMask mask = new TcbCommandMask(tk);

        String[] inputs = {
                "撤", "掩护我", "回来", "在吗", "喂", "能听见吗",
                "冲不冲", "我该换枪吗", "狙好用还是步枪好用", "别乱跑"
        };

        for (String q : inputs) {
            int[] prefix = tk.encode("<bos><user>" + q + "<sep><assistant>");
            Map<String, Integer> hist = new TreeMap<>();
            Map<String, Integer> replies = new LinkedHashMap<>();
            for (int r = 0; r < reps; r++) {
                TcbSampler s = new TcbSampler(lm, tk, 64, 0xC0FFEEL + r * 7919L);
                TcbSampler.Result res = s.generate(prefix, 0, 64, false, 24, 0.45f, false, mask);
                String text = tk.decode(Arrays.copyOf(res.ids, res.count), false);
                String intent = "CHAT";
                String reply = text;
                int sep = text.indexOf("<sep>");
                if (sep >= 0) {
                    reply = text.substring(0, sep);
                    int cmd = text.indexOf("<cmd>", sep);
                    if (cmd >= 0) {
                        String body = text.substring(cmd + 5);
                        int end = body.indexOf("<sep>");
                        if (end < 0) end = body.indexOf("<eos>");
                        if (end >= 0) body = body.substring(0, end);
                        String[] parts = body.trim().split("\\s+");
                        if (parts.length > 0 && !parts[0].isEmpty()) intent = parts[0];
                    }
                }
                hist.merge(intent, 1, Integer::sum);
                replies.merge(intent + " | " + reply, 1, Integer::sum);
            }
            System.out.printf("%n【%s】%n", q);
            hist.entrySet().stream()
                    .sorted((a, b) -> b.getValue() - a.getValue())
                    .forEach(e -> System.out.printf("   %-16s %2d/%d%n", e.getKey(), e.getValue(), reps));
            replies.entrySet().stream()
                    .sorted((a, b) -> b.getValue() - a.getValue())
                    .limit(4)
                    .forEach(e -> System.out.printf("       %2dx  %s%n", e.getValue(), e.getKey()));
        }
    }
}
