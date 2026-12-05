package com.Harry_H2O.tacticalyuanyuan.core.chat;

import com.Harry_H2O.tacticalyuanyuan.core.bridge.EntityView;
import com.Harry_H2O.tacticalyuanyuan.core.bridge.Vec3;
import com.Harry_H2O.tacticalyuanyuan.core.bridge.WorldView;

import java.util.List;

/**
 * 把当前战况压成一句「状态前缀」，供语言层拼在玩家原话前面。
 * <p>
 * 语料里有约 30% 的样本带 {@code [血N 弹M]} 前缀，模型据此学会「血少就别冲」。
 * 线上必须由这里现算，否则模型永远拿不到实时状态，只能瞎猜。
 * <p>
 * 输出格式与语料严格一致：{@code [血37 弹12]}；血值上限 99（词表没有 {@code 100}，
 * 会被切成 {@code 1 0 0} 三个 token），弹药上限 30。
 *
 * @author Harry_H2O
 */
public final class BotChatContext {

    /** 血值上限（词表无 100，见类注释）。 */
    private static final int MAX_HEALTH = 99;

    /** 弹药上限。 */
    private static final int MAX_AMMO = 30;

    /** 方位名，按 -Z 为北的约定。 */
    private static final String[] COMPASS = {"北", "东北", "东", "东南", "南", "西南", "西", "西北"};

    private BotChatContext() {
    }

    /**
     * 生成状态前缀。
     *
     * @param context 本帧上下文
     * @return 形如 {@code [血37 弹12]}；无弹药信息时省略弹段
     */
    public static String statusPrefix(WorldView context) {
        int hp = (int) Math.round(context.healthRatio() * 100.0);
        hp = Math.max(0, Math.min(MAX_HEALTH, hp));
        int ammo = context.ammoInMagazine();
        if (ammo < 0) {
            return "[血" + hp + "]";
        }
        return "[血" + hp + " 弹" + Math.min(MAX_AMMO, ammo) + "]";
    }

    /**
     * 把世界坐标方位转成 8 向中文名。
     *
     * @param from 观察点
     * @param to   目标点
     * @return 方位名（{@code 北}…{@code 西北}）
     */
    public static String bearing(Vec3 from, Vec3 to) {
        double dx = to.x() - from.x();
        double dz = to.z() - from.z();
        // atan2(dx, -dz)：-Z 为北，顺时针递增
        double deg = Math.toDegrees(Math.atan2(dx, -dz));
        int idx = (int) Math.round(deg / 45.0) & 7;
        return COMPASS[idx];
    }

    /**
     * 最近的敌人方位，用于「敌人在哪」这类汇报。
     *
     * @param context 上下文
     * @return 方位名；无敌人返回 {@code null}
     */
    public static String nearestEnemyBearing(WorldView context) {
        Vec3 self = context.self().position();
        List<EntityView> enemies = context.enemies();
        EntityView best = null;
        double bestD = Double.MAX_VALUE;
        for (EntityView e : enemies) {
            double d = e.position().distanceSquared(self);
            if (d < bestD) {
                bestD = d;
                best = e;
            }
        }
        return best == null ? null : bearing(self, best.position());
    }
}
