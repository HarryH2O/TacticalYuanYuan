package com.Harry_H2O.tacticalyuanyuan.core.chat;

import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;

/**
 * 每 Bot 一条「当前持续指令」的看板。
 * <p>
 * 语言层（异步线程）解析出 {@link BotOrder} 后投到这里，行为层（服务端主线程，
 * 每帧）取出并钉进三层状态机。两侧不共享任何可变对象，只共享这条不可变指令，
 * 因此不需要锁，也不会让推理线程碰到游戏状态。
 * <p>
 * 一条指令被取用后不会立即消失 —— 它要持续生效直到过期或被新指令替换，
 * 否则「去高台守着」只能影响一帧。
 *
 * @author Harry_H2O
 */
public final class BotOrderBoard {

    private static final BotOrderBoard INSTANCE = new BotOrderBoard();

    /** Bot UUID → 当前指令。 */
    private final Map<UUID, BotOrder> orders = new ConcurrentHashMap<>();

    private BotOrderBoard() {
    }

    /** @return 全局实例 */
    public static BotOrderBoard instance() {
        return INSTANCE;
    }

    /**
     * 投递一条指令（覆盖该 Bot 的旧指令）。
     *
     * @param botId Bot 实体 UUID
     * @param order 指令
     */
    public void post(UUID botId, BotOrder order) {
        if (botId == null || order == null) {
            return;
        }
        orders.put(botId, order);
    }

    /**
     * 读取当前指令，过期则顺手清掉。
     *
     * @param botId 当前 tick
     * @param tick  当前 tick
     * @return 有效指令；无或已过期返回 {@code null}
     */
    public BotOrder current(UUID botId, long tick) {
        BotOrder o = orders.get(botId);
        if (o == null) {
            return null;
        }
        if (!o.alive(tick)) {
            orders.remove(botId, o);
            return null;
        }
        return o;
    }

    /**
     * 清掉指定 Bot 的指令（Bot 被移除、或玩家喊停时用）。
     *
     * @param botId Bot 实体 UUID
     */
    public void clear(UUID botId) {
        if (botId != null) {
            orders.remove(botId);
        }
    }

    /** 清空全部指令（服务器关闭时用）。 */
    public void clearAll() {
        orders.clear();
    }

    /** @return 当前挂着指令的 Bot 数量（调试/状态回读用） */
    public int size() {
        return orders.size();
    }
}
