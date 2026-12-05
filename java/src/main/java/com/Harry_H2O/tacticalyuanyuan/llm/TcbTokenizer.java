package com.Harry_H2O.tacticalyuanyuan.llm;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * TCB 分词器：与 {@code MiniYuanYuan/tools/tokenizer.py} 完全同语义的确定性最长匹配。
 * <p>
 * 不引第三方 JSON 库，直接扫 {@code vocab.json} 里的 {@code "tokens":[...]} 数组。
 * <p>
 * 三条不变量（{@link #selfCheck()} 会真跑）：
 * <ol>
 *   <li>词表内每个汉字 → 恰好 1 token</li>
 *   <li>词表内每个 1-token 词 → 恰好 1 token</li>
 *   <li>decode(encode(x)) == x（x 只含词表内字符时）</li>
 * </ol>
 * 空白映射：{@code " "→<space>}、{@code "\n"→<newline>}、{@code "\t"}→{@code <space>}。
 */
public final class TcbTokenizer {

    private final String[] tokens;
    private final Map<String, Integer> stoi;
    private final int maxLen;
    /**
     * 特殊 token 的最大字符长度（{@code <assistant>} 有 11 个字符）。
     * <p>
     * 必须单独算：{@link #maxLen} 是「非特殊 token」的最长长度（通常 3–4），
     * 用它去试 {@code <bos>}（5 字符）永远试不到，特殊 token 会被拆成
     * {@code < b o s >} 五个 token —— 模型看到的提示词就全错了，输出塌成意图裸串。
     */
    private final int specialMaxLen;

    public final int padId;
    public final int unkId;
    public final int bosId;
    public final int eosId;
    public final int sepId;
    public final int userId;
    public final int assistantId;
    public final int spaceId;
    public final int newlineId;

    private TcbTokenizer(String[] tokens, Map<String, Integer> stoi, int maxLen, int specialMaxLen,
                         int padId, int unkId, int bosId, int eosId, int sepId,
                         int userId, int assistantId, int spaceId, int newlineId) {
        this.tokens = tokens;
        this.stoi = stoi;
        this.maxLen = maxLen;
        this.specialMaxLen = specialMaxLen;
        this.padId = padId;
        this.unkId = unkId;
        this.bosId = bosId;
        this.eosId = eosId;
        this.sepId = sepId;
        this.userId = userId;
        this.assistantId = assistantId;
        this.spaceId = spaceId;
        this.newlineId = newlineId;
    }

    public int size() {
        return tokens.length;
    }

    public String token(int id) {
        return (id >= 0 && id < tokens.length) ? tokens[id] : "<oob:" + id + ">";
    }

    // ------------------------------------------------------------------ 加载

    public static TcbTokenizer load(Path vocabJson) throws IOException {
        String text = new String(Files.readAllBytes(vocabJson), StandardCharsets.UTF_8);
        List<String> list = parseTokenArray(text);
        if (list.isEmpty()) {
            throw new IOException("vocab.json 里没解析到 tokens 数组：" + vocabJson);
        }
        String[] tokens = list.toArray(new String[0]);
        Map<String, Integer> stoi = new HashMap<>(tokens.length * 2);
        for (int i = 0; i < tokens.length; i++) {
            stoi.put(tokens[i], i);
        }
        // 特殊 token 不是「普通词」，不参与最长匹配的最大长度计算
        int maxLen = 1;
        int specialMaxLen = 1;
        for (String t : tokens) {
            if (t.startsWith("<")) {
                if (t.length() > specialMaxLen) {
                    specialMaxLen = t.length();
                }
            } else if (t.length() > maxLen) {
                maxLen = t.length();
            }
        }
        return new TcbTokenizer(tokens, stoi, maxLen, specialMaxLen,
                id(stoi, "<pad>"), id(stoi, "<unk>"), id(stoi, "<bos>"), id(stoi, "<eos>"),
                id(stoi, "<sep>"), id(stoi, "<user>"), id(stoi, "<assistant>"),
                id(stoi, "<space>"), id(stoi, "<newline>"));
    }

    private static int id(Map<String, Integer> stoi, String t) {
        Integer v = stoi.get(t);
        if (v == null) {
            throw new IllegalStateException("词表缺少特殊 token: " + t);
        }
        return v;
    }

    /** 从 {@code {"version":..,"tokens":["a","b",...]}} 里抠出 tokens 数组。 */
    private static List<String> parseTokenArray(String json) {
        List<String> out = new ArrayList<>(8302);
        int k = json.indexOf("\"tokens\"");
        if (k < 0) {
            return out;
        }
        int i = json.indexOf('[', k);
        if (i < 0) {
            return out;
        }
        i++;
        int n = json.length();
        while (i < n) {
            char c = json.charAt(i);
            if (c == ']') {
                break;
            }
            if (c == '"') {
                StringBuilder sb = new StringBuilder(8);
                i++;
                while (i < n) {
                    char d = json.charAt(i);
                    if (d == '\\') {
                        char e = json.charAt(i + 1);
                        switch (e) {
                            case 'n' -> sb.append('\n');
                            case 't' -> sb.append('\t');
                            case 'r' -> sb.append('\r');
                            case '"' -> sb.append('"');
                            case '\\' -> sb.append('\\');
                            case '/' -> sb.append('/');
                            case 'u' -> {
                                sb.append((char) Integer.parseInt(json.substring(i + 2, i + 6), 16));
                                i += 4;
                            }
                            default -> sb.append(e);
                        }
                        i += 2;
                        continue;
                    }
                    if (d == '"') {
                        i++;
                        break;
                    }
                    sb.append(d);
                    i++;
                }
                out.add(sb.toString());
                continue;
            }
            i++;
        }
        return out;
    }

    // ------------------------------------------------------------------ 编码

    public int[] encode(String text) {
        IntBuf buf = new IntBuf(Math.max(16, text.length() + 4));
        int n = text.length();
        int i = 0;
        while (i < n) {
            char c = text.charAt(i);
            if (c == ' ') {
                buf.add(spaceId);
                i++;
                continue;
            }
            if (c == '\n') {
                buf.add(newlineId);
                i++;
                continue;
            }
            if (c == '\t') {
                buf.add(spaceId);
                i++;
                continue;
            }
            // 特殊 token 整体匹配（<sep>/<eos>/<user>/<assistant>/<cmd> 之类不在词表的除外）
            if (c == '<') {
                int hit = -1;
                int hitLen = 0;
                for (int L = Math.min(specialMaxLen, n - i); L > 1; L--) {
                    Integer id = stoi.get(text.substring(i, i + L));
                    if (id != null) {
                        hit = id;
                        hitLen = L;
                        break;
                    }
                }
                if (hit >= 0) {
                    buf.add(hit);
                    i += hitLen;
                    continue;
                }
            }
            int found = -1;
            int foundLen = 0;
            for (int L = Math.min(maxLen, n - i); L >= 1; L--) {
                Integer id = stoi.get(text.substring(i, i + L));
                if (id != null) {
                    found = id;
                    foundLen = L;
                    break;
                }
            }
            if (found >= 0) {
                buf.add(found);
                i += foundLen;
            } else {
                buf.add(unkId);
                i++;
            }
        }
        return buf.toArray();
    }

    /** 编码并返回未登录字符（应为空）。 */
    public int[] encode(String text, List<Character> unknown) {
        int[] ids = encode(text);
        if (unknown != null) {
            for (int id : ids) {
                if (id == unkId) {
                    unknown.add('?');
                }
            }
        }
        return ids;
    }

    // ------------------------------------------------------------------ 解码

    public String decode(int[] ids, boolean skipSpecial) {
        StringBuilder sb = new StringBuilder(ids.length * 2);
        for (int id : ids) {
            if (id == sepId || id == bosId || id == eosId || id == padId) {
                if (skipSpecial) {
                    continue;
                }
            }
            if (id == userId || id == assistantId) {
                continue;
            }
            if (id == spaceId) {
                sb.append(' ');
            } else if (id == newlineId) {
                sb.append('\n');
            } else {
                sb.append(token(id));
            }
        }
        return sb.toString();
    }

    // ------------------------------------------------------------------ 自检

    /** 跑三条不变量，返回失败描述（null = 全过）。 */
    public String selfCheck() {
        for (int i = 0; i < tokens.length; i++) {
            String t = tokens[i];
            if (t.length() == 1 && !t.startsWith("<")) {
                int[] ids = encode(t);
                if (ids.length != 1 || ids[0] != i) {
                    return "不变量①失败：单字 " + t + " 编码为 " + java.util.Arrays.toString(ids);
                }
            }
        }
        String probe = "去高台，掩护我。";
        int[] ids = encode(probe);
        String back = decode(ids, false);
        if (!probe.equals(back)) {
            return "不变量③失败：decode(encode(x)) != x ｜ " + probe + " -> " + back;
        }
        return null;
    }

    /** 极简可增长 int 缓冲，避免 {@code ArrayList<Integer>} 装箱。 */
    private static final class IntBuf {
        private int[] a;
        private int n;

        IntBuf(int cap) {
            a = new int[cap];
        }

        void add(int v) {
            if (n == a.length) {
                a = java.util.Arrays.copyOf(a, a.length * 2);
            }
            a[n++] = v;
        }

        int[] toArray() {
            return java.util.Arrays.copyOf(a, n);
        }
    }
}
