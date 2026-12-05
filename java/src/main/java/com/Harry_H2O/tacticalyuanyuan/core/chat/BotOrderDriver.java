package com.Harry_H2O.tacticalyuanyuan.core.chat;

import com.Harry_H2O.tacticalyuanyuan.core.bridge.ActionIntent;
import com.Harry_H2O.tacticalyuanyuan.core.bridge.BehaviorSink;
import com.Harry_H2O.tacticalyuanyuan.core.bridge.CombatMode;
import com.Harry_H2O.tacticalyuanyuan.core.bridge.EntityView;
import com.Harry_H2O.tacticalyuanyuan.core.bridge.TacticalMode;
import com.Harry_H2O.tacticalyuanyuan.core.bridge.Vec3;
import com.Harry_H2O.tacticalyuanyuan.core.bridge.WorldView;

import java.util.List;
import java.util.UUID;

/**
 * 把一条 {@link BotOrder} 翻译成这一帧的行为覆盖。
 * <p>
 * 建议挂在决策出口上：先让宿主的三层状态机照常跑完，再由本类按指令改写状态与动作。
 * 这样指令不是「绕过 AI」，而是「接管优先级」——没有指令时行为与原来完全一致，
 * 有指令时指令压过自主决策。
 * <p>
 * 无状态，纯函数式；同一帧内多次调用无副作用累积。
 *
 * @author Harry_H2O
 */
public final class BotOrderDriver {

    /** 目标点与当前位置距离小于该值视为「已到位」（格）。 */
    private static final double ARRIVE_EPS = 1.2;

    /** 后撤时沿背离敌人方向退开的距离（格）。 */
    private static final double RETREAT_STEP = 10.0;

    /** 压制/掩护时的搜索半径（格）。 */
    private static final double SUPPRESS_RADIUS = 32.0;

    private BotOrderDriver() {
    }

    /**
     * 应用指令。
     *
     * @param sink     行为出口（写回宿主状态机）
     * @param context  本帧上下文
     * @param proposed 自主决策给出的动作
     * @param order    当前指令，可为 {@code null}
     * @param resolver 地标解析器
     * @return 最终动作
     */
    public static ActionIntent apply(BehaviorSink sink, WorldView context, ActionIntent proposed,
                                     BotOrder order, LandmarkResolver resolver) {
        if (order == null || sink == null || context == null) {
            return proposed;
        }
        LandmarkResolver r = resolver == null ? LandmarkResolver.NONE : resolver;
        Vec3 self = context.self().position();
        String intent = order.intent();
        String landmark = order.slot("地点");
        Vec3 landmarkPos = landmark == null ? null : r.resolve(landmark, self);

        switch (intent) {
            case "MOVE_TO" -> {
                Vec3 goal = landmarkPos;
                if (goal != null) {
                    return moveTo(sink, self, goal, proposed);
                }
                return proposed;
            }
            case "FOLLOW" -> {
                Vec3 goal = nearestAllyPosition(context, self);
                if (goal != null) {
                    sink.changeTone(CombatMode.FOLLOW);
                    return moveTo(sink, self, goal, proposed);
                }
                return proposed;
            }
            case "HOLD" -> {
                Vec3 goal = landmarkPos == null ? self : landmarkPos;
                sink.changeTactical(TacticalMode.PATROL);
                return moveTo(sink, self, goal, proposed);
            }
            case "REGROUP" -> {
                Vec3 goal = centroid(context.allies(), self);
                if (goal != null) {
                    return moveTo(sink, self, goal, proposed);
                }
                return proposed;
            }
            case "RETREAT" -> {
                Vec3 threat = nearestEnemyPosition(context, self, SUPPRESS_RADIUS);
                sink.changeTactical(TacticalMode.RETREAT);
                if (threat != null) {
                    Vec3 away = self.sub(threat);
                    if (away.lengthSquared() < 1e-6) {
                        away = new Vec3(0, 0, 1);
                    }
                    away = away.normalize(RETREAT_STEP).add(self);
                    return moveTo(sink, self, away, proposed);
                }
                Vec3 fallback = landmarkPos;
                return fallback == null ? proposed : moveTo(sink, self, fallback, proposed);
            }
            case "PUSH" -> {
                sink.changeTactical(TacticalMode.ENGAGE);
                Vec3 goal = landmarkPos != null
                        ? landmarkPos : nearestEnemyPosition(context, self, SUPPRESS_RADIUS);
                return goal == null ? proposed : moveTo(sink, self, goal, proposed);
            }
            case "FLANK" -> {
                sink.changeTactical(TacticalMode.FLANK);
                Vec3 goal = landmarkPos;
                return goal == null ? proposed : moveTo(sink, self, goal, proposed);
            }
            case "SCOUT" -> {
                Vec3 goal = landmarkPos;
                if (goal == null) {
                    sink.changeTactical(TacticalMode.PATROL);
                    return proposed;
                }
                return moveTo(sink, self, goal, proposed);
            }
            case "RESCUE" -> {
                sink.changeTone(CombatMode.RESCUE);
                Vec3 goal = nearestAllyPosition(context, self);
                return goal == null ? proposed : moveTo(sink, self, goal, proposed);
            }
            case "COVER_ME", "SUPPRESS" -> {
                Vec3 target = nearestEnemyPosition(context, self, SUPPRESS_RADIUS);
                if (target == null) {
                    return proposed;
                }
                sink.forceAimPoint(target);
                return ActionIntent.shootAt(target);
            }
            case "CEASE_FIRE" -> {
                // 停火：明确压成 idle，不再让自主决策开火
                return ActionIntent.idle();
            }
            case "RELOAD" -> {
                sink.changeTactical(TacticalMode.RELOAD);
                return ActionIntent.reload();
            }
            case "SWITCH_WEAPON" -> {
                String weapon = order.slot("武器");
                String gunId = WeaponIds.resolve(weapon);
                return gunId == null ? proposed : ActionIntent.switchWeapon(gunId);
            }
            case "THROW_SMOKE", "THROW_FLASH", "THROW_FRAG" -> {
                Vec3 target = nearestEnemyPosition(context, self, SUPPRESS_RADIUS);
                if (target == null) {
                    target = landmarkPos;
                }
                if (target == null) {
                    return proposed;
                }
                String item = switch (intent) {
                    case "THROW_SMOKE" -> WeaponIds.SMOKE;
                    case "THROW_FLASH" -> WeaponIds.FLASH;
                    default -> WeaponIds.FRAG;
                };
                return ActionIntent.throwItem(item, target);
            }
            default -> {
                // REPORT_ENEMY / REPORT_STATUS / REQUEST_SUPPORT / ACK / REFUSE / CLARIFY / CHAT：
                // 只说话，不改变行为
                return proposed;
            }
        }
    }

    /**
     * 设置移动目标并返回移动动作；已到位则保持待命。
     *
     * @param sink     行为出口
     * @param self     自身位置
     * @param goal     目标位置
     * @param proposed 兜底动作
     * @return 动作
     */
    private static ActionIntent moveTo(BehaviorSink sink, Vec3 self, Vec3 goal, ActionIntent proposed) {
        sink.setMovementGoal(goal);
        if (self.distanceSquared(goal) < ARRIVE_EPS * ARRIVE_EPS) {
            return ActionIntent.idle();
        }
        return ActionIntent.moveTo(goal);
    }

    /**
     * 最近的队友位置（排除自己）。
     *
     * @param context 上下文
     * @param self    自身位置
     * @return 最近队友坐标；无队友返回 {@code null}
     */
    private static Vec3 nearestAllyPosition(WorldView context, Vec3 self) {
        UUID me = context.self().uuid();
        Vec3 best = null;
        double bestD = Double.MAX_VALUE;
        for (EntityView a : context.allies()) {
            if (a.uuid().equals(me)) {
                continue;
            }
            double d = a.position().distanceSquared(self);
            if (d < bestD) {
                bestD = d;
                best = a.position();
            }
        }
        return best;
    }

    /**
     * 半径内最近的敌人位置。
     *
     * @param context 上下文
     * @param self    自身位置
     * @param radius  搜索半径（格）
     * @return 最近敌人坐标；无则 {@code null}
     */
    private static Vec3 nearestEnemyPosition(WorldView context, Vec3 self, double radius) {
        double r2 = radius * radius;
        Vec3 best = null;
        double bestD = Double.MAX_VALUE;
        List<EntityView> enemies = context.enemies();
        for (EntityView e : enemies) {
            double d = e.position().distanceSquared(self);
            if (d <= r2 && d < bestD) {
                bestD = d;
                best = e.position();
            }
        }
        return best;
    }

    /**
     * 队友位置的质心（不含自己）。
     *
     * @param allies 队友视图
     * @param self   自身位置
     * @return 质心；无队友返回 {@code null}
     */
    private static Vec3 centroid(List<EntityView> allies, Vec3 self) {
        double x = 0;
        double y = 0;
        double z = 0;
        int n = 0;
        for (EntityView a : allies) {
            if (a.position().distanceSquared(self) < 1e-6) {
                continue;
            }
            x += a.position().x();
            y += a.position().y();
            z += a.position().z();
            n++;
        }
        return n == 0 ? null : new Vec3(x / n, y / n, z / n);
    }
}
