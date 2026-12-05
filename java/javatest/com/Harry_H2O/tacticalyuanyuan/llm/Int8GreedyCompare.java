package com.Harry_H2O.tacticalyuanyuan.llm;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * 贪心解码等价性校验：Java 内核 vs PyTorch 参考实现。
 * <p>
 * 用 token 序列逐位比对替代 logits 绝对误差 —— int8 量化噪声让 logits 的绝对偏差
 * 天然在 1e-1 量级，但那不影响 top1；而 top1 序列一致就等价于「生成结果一致」。
 * <p>
 * 用法：
 * <pre>
 *   java -cp out/core_classes;out/javatest Int8GreedyCompare \\
 *        out/sft_v16_int8.tcbw out/vocab.json out/greedy_ref.json
 * </pre>
 */
public final class Int8GreedyCompare {

    private Int8GreedyCompare() {
    }

    public static void main(String[] args) throws Exception {
        Path wPath = Path.of(args[0]);
        Path vPath = Path.of(args[1]);
        Path refPath = Path.of(args[2]);

        TcbTokenizer tk = TcbTokenizer.load(vPath);
        TinyLm lm = TinyLm.load(wPath);
        TcbSampler sampler = new TcbSampler(lm, tk, 64, 1L);

        String json = Files.readString(refPath, StandardCharsets.UTF_8);
        List<String> prompts = new ArrayList<>();
        List<int[]> prefixes = new ArrayList<>();
        List<int[]> refs = new ArrayList<>();
        parse(json, prompts, prefixes, refs);

        System.out.println("样本 " + prompts.size() + "，贪心解码逐位比对：");
        int exact = 0;
        int prefixOk = 0;
        for (int i = 0; i < prompts.size(); i++) {
            int[] pre = prefixes.get(i);
            int[] ref = refs.get(i);
            TcbSampler.Result r = sampler.generate(pre, 64, true, 0, 0f, false);
            int n = Math.min(r.count, ref.length);
            int firstDiff = -1;
            for (int k = 0; k < n; k++) {
                if (r.ids[k] != ref[k]) {
                    firstDiff = k;
                    break;
                }
            }
            boolean same = firstDiff < 0 && r.count == ref.length;
            if (same) {
                exact++;
                prefixOk++;
            } else if (firstDiff < 0) {
                // 前缀完全一致、只是长度不同（一方多写了一个 token）
                prefixOk++;
            }
            String mark = same ? "OK  " : (firstDiff < 0 ? "LEN " : "DIFF");
            System.out.printf("[%s] %-14s ref=%d java=%d", mark, prompts.get(i), ref.length, r.count);
            if (firstDiff >= 0) {
                System.out.printf("  首个分歧 @%d  ref=%s(%d)  java=%s(%d)",
                        firstDiff,
                        tk.token(ref[firstDiff]), ref[firstDiff],
                        tk.token(r.ids[firstDiff]), r.ids[firstDiff]);
            }
            System.out.println();
        }
        System.out.println();
        System.out.printf("逐位一致 %d/%d (%.1f%%) ｜ 前缀一致 %d/%d (%.1f%%)%n",
                exact, prompts.size(), 100.0 * exact / prompts.size(),
                prefixOk, prompts.size(), 100.0 * prefixOk / prompts.size());
        lm.close();
    }

    /** 极简 JSON 扫描：只取 prompt / prefix / ids 三个字段。 */
    private static void parse(String json, List<String> prompts, List<int[]> prefixes, List<int[]> ids) {
        int i = 0;
        int n = json.length();
        while (true) {
            int p = json.indexOf("\"prompt\"", i);
            if (p < 0) {
                return;
            }
            int q1 = json.indexOf('"', p + 8);
            int q2 = json.indexOf('"', q1 + 1);
            prompts.add(unescape(json.substring(q1 + 1, q2)));

            int pa = json.indexOf("\"prefix\"", q2);
            int paEnd = json.indexOf(']', pa);
            prefixes.add(intArray(json.substring(json.indexOf('[', pa), paEnd + 1)));

            int ia = json.indexOf("\"ids\"", paEnd);
            int iaEnd = json.indexOf(']', ia);
            ids.add(intArray(json.substring(json.indexOf('[', ia), iaEnd + 1)));

            i = iaEnd + 1;
            if (i >= n) {
                return;
            }
        }
    }

    private static int[] intArray(String s) {
        String body = s.substring(1, s.length() - 1).trim();
        if (body.isEmpty()) {
            return new int[0];
        }
        String[] parts = body.split(",");
        int[] out = new int[parts.length];
        for (int k = 0; k < parts.length; k++) {
            out[k] = Integer.parseInt(parts[k].trim());
        }
        return out;
    }

    private static String unescape(String s) {
        StringBuilder sb = new StringBuilder(s.length());
        for (int k = 0; k < s.length(); k++) {
            char c = s.charAt(k);
            if (c == '\\' && k + 1 < s.length()) {
                char d = s.charAt(++k);
                switch (d) {
                    case 'n' -> sb.append('\n');
                    case 't' -> sb.append('\t');
                    case 'r' -> sb.append('\r');
                    case 'u' -> {
                        sb.append((char) Integer.parseInt(s.substring(k + 1, k + 5), 16));
                        k += 4;
                    }
                    default -> sb.append(d);
                }
            } else {
                sb.append(c);
            }
        }
        return sb.toString();
    }
}
