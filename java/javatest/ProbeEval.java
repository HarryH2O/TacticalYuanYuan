import com.Harry_H2O.tacticalyuanyuan.llm.*;
import com.Harry_H2O.tacticalyuanyuan.core.chat.BotPhrasebook;
import com.Harry_H2O.tacticalyuanyuan.core.chat.BotStatusInjector;
import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * 质量评测：跑 {@code probe_cases.jsonl} 里锁死的题面，输出可比对的指标。
 *
 * <p>为什么要有这个：之前每次改完语料就临时手写探针、肉眼判断「好像好了点」，
 * 换一轮权重就没法比。这里把 68 条真实玩家话术连同「期望行为」一起锁进文件，
 * 每次重训都跑同一套，五项指标才能横向对比：
 *
 * <ol>
 *   <li><b>意图准确率</b> —— 期望 intent:XXX 的题，实际意图是否等于它</li>
 *   <li><b>闲聊落点率</b> —— 期望 chat 的题，是否真的走了 CHAT</li>
 *   <li><b>状态纪律</b> —— no_state 题不许出现 血/弹 槽位；state 题必须逐字复述</li>
 *   <li><b>套壳率</b> —— 回复首尾是否带「我跟你讲」「你看着办」这类填充壳</li>
 *   <li><b>平均字数</b> —— 闲聊应 8-28 字，战术应 2-10 字</li>
 * </ol>
 *
 * <p>用法（必须在 {@code java/} 目录下跑）：
 * <pre>
 * javac ... -cp out/classes -d out/javatest javatest/ProbeEval.java
 * java --add-modules jdk.incubator.vector -Dfile.encoding=UTF-8 -Dstdout.encoding=UTF-8 \
 *      -cp "out/javatest;out/classes" ProbeEval ../out/sft_v16_int8.tcbw ../out/vocab.json
 * </pre>
 */
public final class ProbeEval {

    /** 套壳词：出现在回复首或尾即算一次套壳。 */
    private static final String[] SHELLS = {
        "我跟你讲", "你看着办", "你说呢", "不着急", "你放心", "别急",
        "其实", "反正", "说真的", "话说", "讲道理", "那个", "诶"
    };

    private static final class Case {
        String id, user, expect, topic, note;
    }

    /**
     * 取题面开头的 {@code [血N 弹M]} 前缀。
     * <p>
     * 与 {@code BotChatContext.statusPrefix} 同格式：玩家的原话可能自带前缀，
     * 评测时把它当作「真实状态」喂给覆盖层，才能验证复述链路。
     *
     * @param user 题面原话
     * @return 前缀（含方括号）；没有则 {@code null}
     */
    private static String leadingStatus(String user) {
        if (user == null || !user.startsWith("[")) {
            return null;
        }
        int close = user.indexOf(']');
        return close > 0 ? user.substring(0, close + 1) : null;
    }

    public static void main(String[] args) throws Exception {
        // --no-table：跳过短语表，只测模型本身。
        // 线上路径是「先查表再走模型」，所以默认跑全路径才是真实体验；
        // 但全路径下 68 题有 63 题被表接走，总分里几乎看不到模型的表现，
        // 表一改就会掩盖模型退化。两个数字必须分开看。
        //
        // 开关必须先摘出去再取位置参数：否则 `ProbeEval w v --no-table` 会把
        // `--no-table` 当成第三个位置参数（cases 路径），报 NoSuchFileException。
        boolean useTable = true;
        java.util.List<String> pos = new java.util.ArrayList<>();
        for (String a : args) {
            if ("--no-table".equals(a)) {
                useTable = false;
            } else {
                pos.add(a);
            }
        }
        if (pos.size() < 2) {
            System.err.println("用法: ProbeEval <weights> <vocab> [cases.jsonl] [--no-table]");
            System.exit(2);
        }
        Path weights = Path.of(pos.get(0));
        Path vocab = Path.of(pos.get(1));
        Path casesFile = Path.of(pos.size() > 2 ? pos.get(2) : "javatest/probe_cases.jsonl");

        List<Case> cases = load(casesFile);
        System.out.printf("题面 %d 条 <- %s%n%n", cases.size(), casesFile);

        TcbTokenizer tk = TcbTokenizer.load(vocab);
        TinyLm model = TinyLm.load(weights);
        TcbCommandMask mask = new TcbCommandMask(tk);

        int intentTotal = 0, intentOk = 0;
        int chatTotal = 0, chatOk = 0;
        int noStateTotal = 0, noStateOk = 0;
        int stateTotal = 0, stateOk = 0;
        int shellHits = 0, shellTotal = 0;
        long charsChat = 0, charsTac = 0;
        int nChat = 0, nTac = 0;
        int viaTableCount = 0;
        int tableIntentOk = 0, tableIntentTotal = 0;
        int modelIntentOk = 0, modelIntentTotal = 0;

        Map<String, int[]> byTopic = new TreeMap<>();
        List<String> failures = new ArrayList<>();

        for (Case c : cases) {
            // 先查短语表，与线上 BotChatEngine.infer() 的短路顺序一致。
            // 不查的话评测测的是「模型裸输出」，而玩家实际听到的是路由后的版本——
            // `你好`/`回来`/`跳下去看看` 三条会稳定失败，因为它们输在形状竞争上，
            // 而线上早就不让模型碰这类确定短句了。
            BotPhrasebook.Entry phrase = useTable ? BotPhrasebook.get().lookup(c.user) : null;
            String text;
            boolean viaTable = phrase != null;
            if (phrase != null) {
                text = phrase.replies.get(0) + "<sep><cmd>" + phrase.intent;
            } else {
                int[] prefix = tk.encode("<bos><user>" + c.user + "<sep><assistant>");
                // 每题独立播种：短语表短路会让 sampler 少抽若干次，若共用一条 RNG 流，
                // 命中短语表的题就会把后面题的采样结果整体推偏——实测 C02 因此从通过变失败。
                // 评测必须做到「改一道题的路径不影响其它题」。
                // 种子按题面文本派生而不是按下标：题目顺序调整也不会改变单题结果。
                TcbSampler one = new TcbSampler(model, tk, 64, 0xC0FFEEL ^ c.user.hashCode());
                TcbSampler.Result r = one.generate(prefix, 0, 64, false, 24, 0.45f, false, mask);
                text = tk.decode(java.util.Arrays.copyOf(r.ids, r.count), false);
            }

            String reply = text;
            String intent = "CHAT";
            List<String> slots = new ArrayList<>();
            int sep = text.indexOf("<sep>");
            if (sep >= 0) {
                reply = text.substring(0, sep);
                String rest = text.substring(sep + 5);
                int cmd = rest.indexOf("<cmd>");
                if (cmd >= 0) {
                    String body = rest.substring(cmd + 5);
                    int end = body.indexOf("<sep>");
                    if (end >= 0) body = body.substring(0, end);
                    int eos = body.indexOf("<eos>");
                    if (eos >= 0) body = body.substring(0, eos);
                    String[] parts = body.trim().split("\\s+");
                    if (parts.length > 0 && !parts[0].isEmpty()) intent = parts[0];
                    for (int i = 1; i < parts.length; i++) {
                        if (!parts[i].isEmpty()) slots.add(parts[i]);
                    }
                }
            }

            // 走生产同一条路径：状态前缀由真实数据覆盖，模型无权自己报数。
            // 不这样做的话评测测的是「模型裸输出」，而玩家实际听到的是覆盖后的版本。
            String statusPrefix = leadingStatus(c.user);
            BotStatusInjector.Fixed fixed =
                    BotStatusInjector.parseAndFix(text, c.user, statusPrefix, null);
            reply = fixed.reply;
            intent = fixed.intent;
            slots = fixed.slots;

            boolean hasState = false;
            for (String s : slots) {
                if (s.startsWith("血") || s.startsWith("弹")) hasState = true;
            }

            int[] t = byTopic.computeIfAbsent(c.topic, k -> new int[2]);
            t[1]++;
            boolean ok = true;
            String why = "";

            if (c.expect.startsWith("intent:")) {
                String want = c.expect.substring(7);
                intentTotal++;
                if (viaTable) tableIntentTotal++; else modelIntentTotal++;
                if (!want.equals(intent)) {
                    ok = false;
                    why = "意图 " + intent + " != " + want;
                } else {
                    intentOk++;
                    if (viaTable) tableIntentOk++; else modelIntentOk++;
                }
            } else if ("chat".equals(c.expect)) {
                chatTotal++;
                if (!"CHAT".equals(intent)) {
                    ok = false;
                    why = "应为 CHAT，实际 " + intent;
                } else {
                    chatOk++;
                }
            } else if ("no_state".equals(c.expect)) {
                noStateTotal++;
                if (hasState) {
                    ok = false;
                    why = "无前缀却编了状态: " + slots;
                } else {
                    noStateOk++;
                }
            } else if ("state".equals(c.expect)) {
                stateTotal++;
                // 前缀里的数字必须逐字复述
                String want = c.user.substring(1, c.user.indexOf(']'));
                String[] ws = want.trim().split("\\s+");
                boolean all = true;
                for (String w : ws) {
                    if (!slots.contains(w)) all = false;
                }
                if (!all) {
                    ok = false;
                    why = "状态未复述，期望 " + java.util.Arrays.toString(ws) + " 实际 " + slots;
                } else {
                    stateOk++;
                }
            }

            if (ok) t[0]++;
            else failures.add(String.format("  %-4s %-22s %s%n        -> %s", c.id, c.user, why, text));

            shellTotal++;
            for (String s : SHELLS) {
                if (reply.startsWith(s) || reply.endsWith(s)) {
                    shellHits++;
                    break;
                }
            }

            if (viaTable) viaTableCount++;
            if ("CHAT".equals(intent)) {
                charsChat += reply.length();
                nChat++;
            } else {
                charsTac += reply.length();
                nTac++;
            }

            System.out.printf("%-4s %-24s %-8s %2d字 | %s%s%n", c.id, c.user, intent,
                    reply.length(), text, viaTable ? "   [表]" : "");
        }

        System.out.println();
        System.out.println("================ 汇总 ================");
        // 必须把「查表命中」和「模型生成」分开报：短语表短路不进模型，
        // 混在一起算总准确率会掩盖模型退化 —— 表覆盖越多，总分会越好看。
        System.out.printf("路径分布     查表 %d ｜ 模型 %d%s%n", viaTableCount, shellTotal - viaTableCount,
                useTable ? "" : "（--no-table：全部走模型）");
        pct("意图准确率", intentOk, intentTotal);
        if (tableIntentTotal > 0) {
            // 分层报分：查表命中率是「覆盖度」，模型分是「能力」。
            // 只给合计数会让「表补得越多、分越高」掩盖模型退化。
            System.out.printf("  其中 查表 %d/%d = %.1f%% ｜ 模型 %d/%d = %.1f%%%n",
                    tableIntentOk, tableIntentTotal,
                    tableIntentTotal == 0 ? 0.0 : 100.0 * tableIntentOk / tableIntentTotal,
                    modelIntentOk, modelIntentTotal,
                    modelIntentTotal == 0 ? 0.0 : 100.0 * modelIntentOk / modelIntentTotal);
        }
        pct("闲聊落点率", chatOk, chatTotal);
        pct("状态纪律·不编", noStateOk, noStateTotal);
        pct("状态纪律·复述", stateOk, stateTotal);
        System.out.printf("套壳率       %d/%d = %.1f%%%n", shellHits, shellTotal,
                100.0 * shellHits / Math.max(1, shellTotal));
        System.out.printf("平均字数     闲聊 %.1f ｜ 战术 %.1f%n",
                charsChat / (double) Math.max(1, nChat), charsTac / (double) Math.max(1, nTac));
        System.out.println();
        System.out.println("---- 分话题 ----");
        for (Map.Entry<String, int[]> e : byTopic.entrySet()) {
            int[] v = e.getValue();
            System.out.printf("  %-8s %2d/%2d%n", e.getKey(), v[0], v[1]);
        }
        if (!failures.isEmpty()) {
            System.out.println();
            System.out.println("---- 未通过 ----");
            for (String f : failures) System.out.println(f);
        }
    }

    private static void pct(String label, int ok, int total) {
        System.out.printf("%-12s %2d/%2d = %5.1f%%%n", label, ok, total,
                total == 0 ? 0.0 : 100.0 * ok / total);
    }

    private static List<Case> load(Path p) throws Exception {
        List<Case> out = new ArrayList<>();
        try (BufferedReader br = Files.newBufferedReader(p, StandardCharsets.UTF_8)) {
            String line;
            while ((line = br.readLine()) != null) {
                line = line.trim();
                if (line.isEmpty()) continue;
                Case c = new Case();
                c.id = str(line, "id");
                c.user = str(line, "user");
                c.expect = str(line, "expect");
                c.topic = str(line, "topic");
                c.note = str(line, "note");
                out.add(c);
            }
        }
        return out;
    }

    /** 从扁平 JSON 行里取字段（题面只有字符串值，不值得引 JSON 库）。 */
    private static String str(String line, String key) {
        String pat = "\"" + key + "\": \"";
        int i = line.indexOf(pat);
        if (i < 0) return "";
        int s = i + pat.length();
        StringBuilder sb = new StringBuilder();
        for (int j = s; j < line.length(); j++) {
            char ch = line.charAt(j);
            if (ch == '\\') {
                j++;
                if (j < line.length()) sb.append(line.charAt(j));
                continue;
            }
            if (ch == '"') break;
            sb.append(ch);
        }
        return sb.toString();
    }

    private ProbeEval() {}
}
