package com.Harry_H2O.tacticalyuanyuan.core.chat;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * 短句 -> 确定意图的短语表，命中即跳过模型生成。
 * <p>
 * <b>为什么需要这一层</b>：20M 参数的模型判意图本质是频次竞争，同形状的输入会互相
 * 抢概率质量。实测 sft_v14 三条稳定失败全出自这个机制——
 * {@code 你好} 判成 ACK（4 条 CHAT 打不过 ACK 池 576 条）、{@code 回来} 判成 CHAT、
 * {@code 跳下去看看} 判成 SCOUT。这三条<b>语料标注本身是对的、样本也够</b>，
 * 继续补语料只是把 576 变 606，根因不动。
 * <p>
 * 而这类输入的正确答案本来就是<b>确定的</b>：{@code 你好} 永远该是 CHAT，
 * {@code 撤} 永远该是 RETREAT。既然答案确定，就不该让模型掷骰子。
 * <p>
 * <b>表怎么来的</b>：{@code tools/gen_phrasebook.py} 从语料里统计，
 * 只收「长度 2-6 字 + 意图纯度 100% + 首轮出现 >=3 次」的条目，
 * 共约 3200 条。纯度不足的（{@code 回来} 既可命令也可陈述）不进表，仍交给模型。
 * <p>
 * <b>不命中时行为完全不变</b>：表只覆盖高频确定短句，其余一律走原有生成路径。
 * 这张表是纯增益，不是替代。
 * <p>
 * 资源 {@code tcb_phrasebook.txt} 每行 {@code 短语<TAB>意图<TAB>回复1|回复2|回复3}。
 * 缺失该资源时本类退化为空表（不影响主流程）。
 *
 * @author Harry_H2O
 */
public final class BotPhrasebook {

    private static final Logger LOGGER = Logger.getLogger(BotPhrasebook.class.getName());
    private static final String RESOURCE = "/tcb_phrasebook.txt";

    /** 单例，首次访问时加载。 */
    private static volatile BotPhrasebook instance;

    /** 短语 -> 条目。 */
    private final Map<String, Entry> entries;

    /** 一条短语的确定答案。 */
    public static final class Entry {
        /** 意图名（在 {@code TcbCommandParser.INTENTS} 内）。 */
        public final String intent;
        /** 候选回复正文（模板，回放时轮转取用）。 */
        public final List<String> replies;

        Entry(String intent, List<String> replies) {
            this.intent = intent;
            this.replies = Collections.unmodifiableList(replies);
        }
    }

    private BotPhrasebook(Map<String, Entry> entries) {
        this.entries = entries;
    }

    /** 全局实例；资源缺失时返回空表。 */
    public static BotPhrasebook get() {
        BotPhrasebook b = instance;
        if (b == null) {
            synchronized (BotPhrasebook.class) {
                b = instance;
                if (b == null) {
                    b = load();
                    instance = b;
                }
            }
        }
        return b;
    }

    private static BotPhrasebook load() {
        Map<String, Entry> map = new HashMap<>(4096);
        InputStream in = BotPhrasebook.class.getResourceAsStream(RESOURCE);
        if (in == null) {
            LOGGER.warning("[tcb-llm] 未找到 " + RESOURCE + "，短语表为空");
            return new BotPhrasebook(map);
        }
        try (BufferedReader r = new BufferedReader(
                new InputStreamReader(in, StandardCharsets.UTF_8))) {
            String line;
            while ((line = r.readLine()) != null) {
                if (line.isEmpty() || line.charAt(0) == '#') {
                    continue;
                }
                // 短语<TAB>意图<TAB>回复1|回复2|回复3
                int t1 = line.indexOf('\t');
                if (t1 <= 0) {
                    continue;
                }
                int t2 = line.indexOf('\t', t1 + 1);
                if (t2 < 0) {
                    continue;
                }
                String phrase = line.substring(0, t1);
                String intent = line.substring(t1 + 1, t2);
                String rest = line.substring(t2 + 1);
                List<String> reps = new ArrayList<>(3);
                int start = 0;
                while (true) {
                    int bar = rest.indexOf('|', start);
                    String s = bar < 0 ? rest.substring(start) : rest.substring(start, bar);
                    if (!s.isEmpty()) {
                        reps.add(s);
                    }
                    if (bar < 0) {
                        break;
                    }
                    start = bar + 1;
                }
                if (!reps.isEmpty()) {
                    map.put(phrase, new Entry(intent, reps));
                }
            }
        } catch (IOException e) {
            LOGGER.log(Level.WARNING, "[tcb-llm] 短语表读取失败", e);
        }
        LOGGER.info("[tcb-llm] 短语表 " + map.size() + " 条");
        return new BotPhrasebook(map);
    }

    /** 表内条目数（测试/日志用）。 */
    public int size() {
        return entries.size();
    }

    /**
     * 精确查表。
     *
     * @param playerText 玩家原话（可含 {@code [血N 弹M]} 前缀，内部会剥掉）
     * @return 命中返回条目，否则 {@code null}
     */
    public Entry lookup(String playerText) {
        String u = normalize(playerText);
        if (u.isEmpty()) {
            return null;
        }
        Entry e = entries.get(u);
        if (e != null) {
            return e;
        }
        // 去掉句末语气词再试一次：`撤了` / `撤吧` 与 `撤` 是同一句命令。
        // 只剥一层，且剥完至少剩 2 字——否则 `好了` 会退化成 `好`，撞上别的条目。
        int n = u.length();
        if (n >= 3) {
            char last = u.charAt(n - 1);
            if (last == '了' || last == '吧' || last == '啊' || last == '呀'
                    || last == '哦' || last == '嘛') {
                Entry e2 = entries.get(u.substring(0, n - 1));
                if (e2 != null) {
                    return e2;
                }
            }
        }
        return null;
    }

    /**
     * 剥掉状态前缀与首尾空白。
     * <p>
     * {@code [血37 弹12] 撤} 与 {@code 撤} 是同一句命令——前缀是状态注入，不是玩家说的话。
     */
    static String normalize(String text) {
        if (text == null) {
            return "";
        }
        String u = text.trim();
        if (u.startsWith("[")) {
            int rb = u.indexOf(']');
            if (rb > 0) {
                u = u.substring(rb + 1).trim();
            }
        }
        return u;
    }
}
