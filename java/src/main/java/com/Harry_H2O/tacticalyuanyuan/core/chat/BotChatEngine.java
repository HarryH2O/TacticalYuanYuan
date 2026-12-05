package com.Harry_H2O.tacticalyuanyuan.core.chat;

import com.Harry_H2O.tacticalyuanyuan.llm.TcbCommandMask;
import com.Harry_H2O.tacticalyuanyuan.llm.TcbCommandParser;
import com.Harry_H2O.tacticalyuanyuan.llm.TcbSampler;
import com.Harry_H2O.tacticalyuanyuan.llm.TcbTokenizer;
import com.Harry_H2O.tacticalyuanyuan.llm.TinyLm;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.UUID;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * 微型语言模型的单线程推理服务。
 * <p>
 * 三条硬约束决定了这个类的形状：
 * <ul>
 *   <li><b>单核毫秒级</b>：{@link TinyLm} 每 token 约 1.5ms（SIMD）或 8ms（标量兜底），
 *       一句 20 token 的回复 30–160ms。绝不能放在服务端主线程上，否则掉 TPS；</li>
 *   <li><b>单线程独占</b>：{@link TinyLm} 的 KV cache 与工作缓冲全是复用数组，
 *       非线程安全。用一个工作线程串行处理，天然免锁；</li>
 *   <li><b>内存 ≤300MB</b>：权重 mmap 29MB，堆里只有 KV cache 与少量缓冲。
 *       模型常驻，不做「用时加载、用完卸载」——反复加载会让延迟抖动到秒级。</li>
 * </ul>
 * 请求排队超过 {@value #QUEUE_CAPACITY} 条直接拒绝，避免玩家刷屏把队列堆爆。
 * <p>
 * <b>多轮上下文</b>：每个 Bot 一个 {@link ChatSession}，由本引擎的 worker 线程独占读写
 * （{@link #infer} 里先拼提示再记录，同一线程内原子完成，不需要额外同步）。
 *
 * @author Harry_H2O
 */
public final class BotChatEngine implements AutoCloseable {

    private static final Logger LOGGER = Logger.getLogger(BotChatEngine.class.getName());

    /** 队列容量：够 4 个 Bot 同时被喊话，再多就是刷屏。 */
    private static final int QUEUE_CAPACITY = 32;

    /** 生成上限（token）。语料实测「回复 + &lt;cmd&gt;段」最长约 40。 */
    private static final int MAX_NEW_TOKENS = 48;

    /** 回复段的 top-k。比早先的 40 窄：口语多样性还在，跑题明显变少。 */
    private static final int REPLY_TOP_K = 24;

    /** 回复段的温度。 */
    private static final float REPLY_TEMP = 0.45f;

    /** 单条请求最长等待时间（毫秒）；超时视为引擎卡死，丢弃以免队列永久堵塞。 */
    private static final long REQUEST_TIMEOUT_MS = 5000L;

    /** 会话空闲多久后自动清空（毫秒）。5 分钟不说话就当作新对话，避免历史污染。 */
    private static final long SESSION_IDLE_MS = 5L * 60L * 1000L;

    /** 一次推理的产物。 */
    public static final class Reply {
        /** 自然语言回复（已去掉结构标记）。 */
        public final String text;
        /** 解析出的意图；无 &lt;cmd&gt; 段时为 {@code CHAT}。 */
        public final String intent;
        /** 槽位原始串；可能为空。 */
        public final List<String> slots;
        /** 生成耗时（毫秒），供调试与自适应降级。 */
        public final long elapsedMs;
        /** 本轮之前的对话轮数（0 表示这是第一句）。 */
        public final int historyTurns;

        Reply(String text, String intent, List<String> slots, long elapsedMs, int historyTurns) {
            this.text = text;
            this.intent = intent;
            this.slots = slots;
            this.elapsedMs = elapsedMs;
            this.historyTurns = historyTurns;
        }

        @Override
        public String toString() {
            return text + " [" + intent + (slots.isEmpty() ? "" : " " + String.join(" ", slots)) + "]";
        }
    }

    private final TinyLm model;
    private final TcbTokenizer tokenizer;
    private final TcbSampler sampler;
    /**
     * 命令段语法约束器。
     * <p>
     * worker 线程独占，无需同步；{@link TcbSampler#generate} 每次调用开头会
     * {@link TcbCommandMask#reset()}，所以跨轮复用同一个实例是安全的。
     */
    private final TcbCommandMask mask;

    /**
     * 短句确定意图表。命中即跳过前向——这类输入的答案本就唯一，
     * 交给 20M 模型只会和同形状样本抢概率而稳定出错。
     */
    private final BotPhrasebook phrasebook = BotPhrasebook.get();
    private final ArrayBlockingQueue<Task> queue = new ArrayBlockingQueue<>(QUEUE_CAPACITY);
    private final AtomicBoolean running = new AtomicBoolean(true);
    private final Thread worker;

    /** 每个 Bot 的对话历史。worker 线程独占访问，但用 ConcurrentHashMap 是为了主线程能安全清理。 */
    private final Map<UUID, SessionHolder> sessions = new ConcurrentHashMap<>();

    /**
     * KV cache 里当前实际缓存着的 token 序列（worker 线程独占）。
     * <p>
     * 多轮对话里本轮提示 = 上轮提示 + 上轮回复 + 新一句，前缀完全重合，
     * 所以可以把上轮 prefill 的 KV 直接留下复用。10 轮会话（约 300 token）
     * 从「每轮重算全部历史」降到「只算新增部分」，实测末轮延迟 670ms → 40ms 量级。
     * <p>
     * 只按 token 逐个比对求最长公共前缀，<b>不</b>记录「属于哪个 Bot」——
     * KV 内容与 token 序列一致就一定能复用，与是谁的会话无关；
     * 反过来不同 Bot 若恰好同前缀，复用同样是正确的。
     * 这样 {@link #clearSession} / {@link #forgetSession} 也不需要额外失效逻辑：
     * 历史一清空，提示串前缀立刻不同，最长公共前缀自然退回到很短。
     */
    private int[] cachedPrefix = new int[0];

    private BotChatEngine(TinyLm model, TcbTokenizer tokenizer) {
        this.model = model;
        this.tokenizer = tokenizer;
        this.sampler = new TcbSampler(model, tokenizer, MAX_NEW_TOKENS, 0xC0FFEEL);
        this.mask = new TcbCommandMask(tokenizer);
        this.worker = new Thread(this::loop, "tcb-llm");
        this.worker.setDaemon(true);
        this.worker.setPriority(Thread.MIN_PRIORITY);
        this.worker.start();
    }

    /**
     * 加载模型并启动工作线程。
     *
     * @param weights TCBW 权重文件
     * @param vocab   vocab.json
     * @return 引擎实例
     * @throws IOException 权重或词表读取失败
     */
    public static BotChatEngine open(Path weights, Path vocab) throws IOException {
        TcbTokenizer tk = TcbTokenizer.load(Objects.requireNonNull(vocab, "vocab"));
        TinyLm lm = TinyLm.load(Objects.requireNonNull(weights, "weights"));
        LOGGER.info(() -> "[tcb-llm] 已加载 " + weights.getFileName()
                + "，权重 " + (lm.weightBytes() / 1024 / 1024) + "MB，词表 " + tk.size());
        return new BotChatEngine(lm, tk);
    }

    /**
     * 提交一句玩家发言（带多轮上下文）。
     *
     * @param botId        Bot 的 UUID，用于隔离各自的对话历史；{@code null} 表示无状态单轮
     * @param statusPrefix 状态前缀（如 {@code [血37 弹12]}），可为 {@code null}
     * @param playerText   玩家原话
     * @return 未来结果；队列满或引擎已关时返回一个已完成 {@code null} 的 future
     */
    public CompletableFuture<Reply> submit(UUID botId, String statusPrefix, String playerText) {
        return submit(botId, statusPrefix, null, playerText);
    }

    /**
     * 提交一句玩家发言（带多轮上下文与真实方位）。
     *
     * @param botId        Bot 的 UUID，用于隔离各自的对话历史；{@code null} 表示无状态单轮
     * @param statusPrefix 状态前缀（如 {@code [血37 弹12]}），可为 {@code null}
     * @param bearing      真实敌人方位（如 {@code 东北}），无敌人时 {@code null}；
     *                     只有 {@code REPORT_ENEMY} 会用到，由 {@code BotChatContext.nearestEnemyBearing} 提供
     * @param playerText   玩家原话
     * @return 未来结果；队列满或引擎已关时返回一个已完成 {@code null} 的 future
     */
    public CompletableFuture<Reply> submit(UUID botId, String statusPrefix, String bearing,
                                           String playerText) {
        CompletableFuture<Reply> future = new CompletableFuture<>();
        if (!running.get()) {
            future.complete(null);
            return future;
        }
        Task task = new Task(botId, statusPrefix, bearing, playerText, future);
        if (!queue.offer(task)) {
            LOGGER.warning("[tcb-llm] 队列已满，丢弃请求：" + playerText);
            future.complete(null);
        }
        return future;
    }

    /**
     * 提交一句玩家发言（单轮、无历史）。
     *
     * @param statusPrefix 状态前缀
     * @param playerText   玩家原话
     * @return 未来结果
     */
    public CompletableFuture<Reply> submit(String statusPrefix, String playerText) {
        return submit(null, statusPrefix, playerText);
    }

    /**
     * 清空某个 Bot 的对话历史（Bot 重生、跨维度、死亡时调用）。
     *
     * @param botId Bot 的 UUID
     */
    public void clearSession(UUID botId) {
        if (botId == null) {
            return;
        }
        SessionHolder holder = sessions.get(botId);
        if (holder != null) {
            holder.session.clear();
        }
    }

    /**
     * 丢弃某个 Bot 的会话对象（Bot 被移除时调用，释放内存）。
     *
     * @param botId Bot 的 UUID
     */
    public void forgetSession(UUID botId) {
        if (botId != null) {
            sessions.remove(botId);
        }
    }

    private void loop() {
        while (running.get()) {
            Task task;
            try {
                task = queue.poll(200, TimeUnit.MILLISECONDS);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                return;
            }
            if (task == null) {
                continue;
            }
            long t0 = System.nanoTime();
            try {
                Reply reply = infer(task);
                long ms = (System.nanoTime() - t0) / 1_000_000L;
                task.future.complete(new Reply(reply.text, reply.intent, reply.slots, ms, reply.historyTurns));
            } catch (RuntimeException ex) {
                LOGGER.log(Level.WARNING, "[tcb-llm] 推理失败", ex);
                task.future.complete(null);
            }
        }
    }

    private Reply infer(Task task) {
        ChatSession session = null;
        SessionHolder holder = null;
        int historyTurns = 0;
        String prompt;
        if (task.botId != null) {
            holder = sessions.computeIfAbsent(task.botId, k -> new SessionHolder());
            session = holder.session;
            // 空闲太久就清空：玩家隔了半小时再喊话，接上半小时前的战斗上下文只会更差。
            long now = System.currentTimeMillis();
            if (now - holder.lastActive > SESSION_IDLE_MS) {
                session.clear();
                holder.filter.reset();
            }
            holder.lastActive = now;
            historyTurns = session.turns();
        }
        if (task.botId != null) {
            // 先 prompt 后 record —— 反过来当前句会在提示里出现两次。
            prompt = session.prompt(task.statusPrefix, task.playerText);
        } else {
            prompt = buildPrompt(task.statusPrefix, task.playerText);
        }

        // 短句先查确定意图表。命中就完全不前向：延迟从 ~41ms 降到亚毫秒，
        // 且绕开了「同形状样本互相抢概率」——`你好` 的 4 条 CHAT 永远打不过
        // ACK 池的 576 条，但表里 `你好` 只有一个答案。
        // 回复正文取表里的模板轮转，血/弹/方位照样由下面的 BotStatusInjector 覆盖。
        BotPhrasebook.Entry hit = phrasebook.lookup(task.playerText);
        if (hit != null) {
            String body = hit.replies.get(
                    Math.floorMod(task.playerText == null ? 0 : task.playerText.hashCode(),
                            hit.replies.size()));
            // 拼成与模型输出同形状的文本，往下走同一条 BotStatusInjector 路径——
            // 这样血/弹/方位的覆盖规则对两条路径完全一致，不会出现「短路路径漏注入」。
            String text = body + "<sep><cmd>" + hit.intent;
            BotStatusInjector.Fixed fixed = BotStatusInjector.parseAndFix(
                    text, task.playerText, task.statusPrefix, task.bearing);
            recordHistory(holder, session, fixed.reply, fixed.intent, fixed.slots);
            return new Reply(fixed.reply, fixed.intent, fixed.slots, 0, historyTurns);
        }

        int[] prefix = tokenizer.encode(prompt);
        // 提示必须夹在 [1, maxPos-1]：超出会让 TinyLm.forward 抛「超出最大位置」，
        // 且至少要留 1 个 token 给生成，否则 prefill 完拿不到 logits。
        // 超长时保留尾部（最近的对话更重要），与 C 侧 http.c 的 generate() 同策略。
        int maxPos = model.config().maxPositionEmbeddings();
        if (prefix.length > maxPos - 1) {
            int drop = prefix.length - (maxPos - 1);
            prefix = java.util.Arrays.copyOfRange(prefix, drop, prefix.length);
            LOGGER.warning(() -> "[tcb-llm] 提示过长，丢弃最前 " + drop + " token，保留 " + (maxPos - 1));
        }
        String text;
        // KV 前缀复用：上一轮 prefill 留下的缓存只要 token 序列对得上就能接着用，
        // 只前向本轮新增的尾巴。10 轮会话从「每轮重算 ~300 token」降到「每轮 ~30 token」。
        int reuse = commonPrefix(cachedPrefix, prefix);
        // stopAtSep=false：训练格式里 <sep> 后面还有 <cmd> 段，必须在 <sep> 处继续生成。
        // 回复段用 topK=24 / temp=0.45（比早先的 40 / 0.6 窄）：实测窄分布既保住口语多样性，
        // 又明显减少跑题；命令段由 mask 接管后与这两个参数无关。
        TcbSampler.Result r = sampler.generate(prefix, reuse, MAX_NEW_TOKENS, false,
                REPLY_TOP_K, REPLY_TEMP, false, mask);
        // ids 是复用缓冲，长度恒为 MAX_NEW_TOKENS，必须按 count 截断；
        // 否则会把上一轮的残留 token 一起解码出来。
        int[] ids = java.util.Arrays.copyOf(r.ids, r.count);
        // 记下 KV cache 里此刻真正存着的 token 序列，供下一轮求最长公共前缀。
        // 用 model.position() 而不是「prefix + count」：生成遇 <eos> 时那个 token
        // 只写进了输出缓冲、没有前向过，位置要少一个。
        rememberKv(prefix, ids);
        text = tokenizer.decode(ids, false);
        // 解析后立刻用真实数据覆盖血/弹/方位：模型没有「我此刻血量多少」的信息源，
        // 它只能从 [血N 弹M] 前缀里抄或者凭空编。实测 v12 在 [血12 弹3] 上答「血12弹3」
        // 却一个槽位都不吐，在 [血88 弹0] 上直接答「别硬上，等我压住」——
        // 报数这件事本身就超出语言模型该负责的范围，必须由真实状态逐字覆盖。
        BotStatusInjector.Fixed fixed = BotStatusInjector.parseAndFix(
                text, task.playerText, task.statusPrefix, task.bearing);
        String replyText = fixed.reply;
        String intent = fixed.intent;
        List<String> slots = fixed.slots;
        if (!recordHistory(holder, session, replyText, intent, slots)) {
            // 刷屏/无意义：照样回，但不写进历史（理由见 recordHistory）。
            return new Reply(replyText, intent, slots, 0, historyTurns);
        }
        return new Reply(replyText, intent, slots, 0, historyTurns);
    }

    /**
     * 把本轮问答写进会话历史。
     * <p>
     * 两条路径（短语表短路 / 模型生成）共用，保证历史形状一致。
     * <p>
     * <b>先过滤再记录</b>：刷屏照样回（调用方照常返回 Reply），但不写进历史。
     * 否则 10 轮窗口会被「救我救我救我」「啊啊啊」占满，真正的战术信息被挤出去，
     * 实测后续意图命中从 8/10 掉到 4/10。
     * <p>
     * <b>历史里必须存完整 assistant 段</b>，即「回复&lt;sep&gt;&lt;cmd&gt;意图 槽位」，
     * 与训练语料逐字一致。早期只存自然语言部分，模型看到的是从未见过的残缺历史，
     * 实测让 10 轮会话的意图命中从 8/10 掉到 5/10。
     *
     * @param holder 会话持有者（可为 {@code null}，表示无状态单轮，没有历史可污染）
     * @param session 会话（可为 {@code null}）
     * @param replyText 回复正文
     * @param intent 意图
     * @param slots 槽位
     * @return {@code true} 表示可以正常返回；{@code false} 表示本轮不入历史
     */
    private boolean recordHistory(SessionHolder holder, ChatSession session,
                                  String replyText, String intent, List<String> slots) {
        if (session == null || replyText == null || replyText.isEmpty()) {
            return true;
        }
        if (holder != null) {
            ChatTurnFilter.Verdict v = holder.filter.check(session.lastUser(), replyText);
            if (!v.record) {
                LOGGER.fine(() -> "[tcb-llm] 不入历史 " + v.reason);
                return false;
            }
        }
        session.record(session.lastUser(), ChatSession.assistantSegment(replyText, intent, slots));
        return true;
    }

    /**
     * 记录 KV cache 里此刻真正前向过的 token 序列。
     * <p>
     * 用 {@link TinyLm#position()} 而不是「前缀 + 生成长度」：生成循环里遇到
     * {@code <eos>} 会先把它写进输出缓冲再 break，那个 token 并没有前向过，
     * 位置要少一个。按 position 取就天然对得上。
     *
     * @param prefix 本轮提示 token
     * @param ids    本轮生成的 token
     */
    private void rememberKv(int[] prefix, int[] ids) {
        int total = Math.max(prefix.length, model.position());
        int[] next = new int[total];
        System.arraycopy(prefix, 0, next, 0, prefix.length);
        int extra = Math.min(total - prefix.length, ids.length);
        if (extra > 0) {
            System.arraycopy(ids, 0, next, prefix.length, extra);
        }
        cachedPrefix = next;
    }

    /**
     * 求两串 token 的最长公共前缀长度。
     *
     * @param a 旧串
     * @param b 新串
     * @return 公共前缀长度，不超过两者较短者
     */
    private static int commonPrefix(int[] a, int[] b) {
        int n = Math.min(a.length, b.length);
        int i = 0;
        while (i < n && a[i] == b[i]) {
            i++;
        }
        return i;
    }

    /**
     * 拼单轮训练时的提示模板。
     * <p>
     * 必须与 {@code MiniYuanYuan/tools/data.py:88} 的 {@code encode_row} 完全一致：
     * {@code <bos><user>文本<sep><assistant>}。多一个空格、少一个 {@code <sep>}，
     * 模型输出就会塌成乱码 —— 这是 SFT 小模型最脆弱的地方。
     *
     * @param statusPrefix 状态前缀
     * @param playerText   玩家原话
     * @return 提示串
     */
    private static String buildPrompt(String statusPrefix, String playerText) {
        String body = playerText == null ? "" : playerText.trim();
        if (statusPrefix != null && !statusPrefix.isBlank()) {
            body = statusPrefix + body;
        }
        return "<bos><user>" + body + "<sep><assistant>";
    }

    /**
     * 当前是否还有积压请求。
     *
     * @return 队列长度
     */
    public int pending() {
        return queue.size();
    }

    /** @return 当前跟踪的会话数 */
    public int sessionCount() {
        return sessions.size();
    }

    @Override
    public void close() {
        running.set(false);
        worker.interrupt();
        try {
            worker.join(REQUEST_TIMEOUT_MS);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
        sessions.clear();
        model.close();
    }

    /** 会话容器：带最后活跃时间戳，用于空闲过期。 */
    private static final class SessionHolder {
        final ChatSession session = new ChatSession();
        /** 刷屏/无意义输入过滤器，与 session 同生命周期。 */
        final ChatTurnFilter filter = new ChatTurnFilter();
        volatile long lastActive = System.currentTimeMillis();
    }

    /** 队列任务。 */
    private static final class Task {
        final UUID botId;
        final String statusPrefix;
        /** 真实敌人方位（如 {@code 东北}），无敌人时为 {@code null}。 */
        final String bearing;
        final String playerText;
        final CompletableFuture<Reply> future;

        Task(UUID botId, String statusPrefix, String bearing, String playerText,
             CompletableFuture<Reply> future) {
            this.botId = botId;
            this.statusPrefix = statusPrefix;
            this.bearing = bearing;
            this.playerText = playerText;
            this.future = future;
        }
    }
}
