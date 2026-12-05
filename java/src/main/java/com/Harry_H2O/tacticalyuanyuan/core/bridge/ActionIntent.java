package com.Harry_H2O.tacticalyuanyuan.core.bridge;

import java.util.Objects;

/**
 * 单帧行动意图（不可变）。
 * <p>
 * 语义与「核心策略层每帧产出的意图」一致：本库不直接操控任何实体，只表达
 * 「这一帧想做什么」，由宿主翻译成移动、开火、换弹、投掷等具体操作。
 *
 * @author Harry_H2O
 */
public final class ActionIntent {

    /**
     * 意图类型。
     *
     * @author Harry_H2O
     */
    public enum Type {

        /** 原地待命/无操作。 */
        IDLE,

        /** 移动到目标点（{@link #target()}）。 */
        MOVE_TO,

        /** 瞄准目标点（{@link #aimTarget()}），不开火。 */
        AIM,

        /** 朝目标点开火（{@link #aimTarget()}）。 */
        SHOOT,

        /** 更换弹匣。 */
        RELOAD,

        /** 切换武器（{@link #optionalId()} 为武器标识）。 */
        SWITCH_WEAPON,

        /** 投掷投掷物（{@link #optionalId()} 为投掷物标识，{@link #target()} 为落点/方向）。 */
        THROW,

        /** 疾跑。 */
        SPRINT,

        /** 蹲伏。 */
        CROUCH,

        /** 跳跃。 */
        JUMP,

        /** 翻滚。 */
        ROLL,

        /** 爬墙/翻越。 */
        CLIMB
    }

    /** 意图类型。 */
    private final Type type;

    /** 目标点（移动/投掷等使用，可为 {@code null}）。 */
    private final Vec3 target;

    /** 瞄准点（瞄准/开火使用，可为 {@code null}）。 */
    private final Vec3 aimTarget;

    /** 附加标识（切换武器/投掷物等使用，可为 {@code null}）。 */
    private final String optionalId;

    private ActionIntent(Type type, Vec3 target, Vec3 aimTarget, String optionalId) {
        this.type = Objects.requireNonNull(type, "type");
        this.target = target;
        this.aimTarget = aimTarget;
        this.optionalId = optionalId;
    }

    /** @return 原地待命意图 */
    public static ActionIntent idle() {
        return new ActionIntent(Type.IDLE, null, null, null);
    }

    /**
     * @param target 移动目标点
     * @return 移动意图
     */
    public static ActionIntent moveTo(Vec3 target) {
        return new ActionIntent(Type.MOVE_TO, target, null, null);
    }

    /**
     * @param target 瞄准点
     * @return 瞄准意图
     */
    public static ActionIntent aimAt(Vec3 target) {
        return new ActionIntent(Type.AIM, null, target, null);
    }

    /**
     * @param target 开火瞄准点
     * @return 开火意图
     */
    public static ActionIntent shootAt(Vec3 target) {
        return new ActionIntent(Type.SHOOT, null, target, null);
    }

    /** @return 换弹意图 */
    public static ActionIntent reload() {
        return new ActionIntent(Type.RELOAD, null, null, null);
    }

    /**
     * @param weaponId 目标武器标识
     * @return 切枪意图
     */
    public static ActionIntent switchWeapon(String weaponId) {
        return new ActionIntent(Type.SWITCH_WEAPON, null, null, weaponId);
    }

    /**
     * @param itemId 投掷物标识
     * @param target 落点
     * @return 投掷意图
     */
    public static ActionIntent throwItem(String itemId, Vec3 target) {
        return new ActionIntent(Type.THROW, target, null, itemId);
    }

    /** @return 疾跑意图 */
    public static ActionIntent sprint() {
        return new ActionIntent(Type.SPRINT, null, null, null);
    }

    /** @return 蹲伏意图 */
    public static ActionIntent crouch() {
        return new ActionIntent(Type.CROUCH, null, null, null);
    }

    /** @return 跳跃意图 */
    public static ActionIntent jump() {
        return new ActionIntent(Type.JUMP, null, null, null);
    }

    /** @return 翻滚意图 */
    public static ActionIntent roll() {
        return new ActionIntent(Type.ROLL, null, null, null);
    }

    /** @return 爬墙/翻越意图 */
    public static ActionIntent climb() {
        return new ActionIntent(Type.CLIMB, null, null, null);
    }

    /** @return 意图类型 */
    public Type type() {
        return type;
    }

    /** @return 目标点，可能为 {@code null} */
    public Vec3 target() {
        return target;
    }

    /** @return 瞄准点，可能为 {@code null} */
    public Vec3 aimTarget() {
        return aimTarget;
    }

    /** @return 附加标识，可能为 {@code null} */
    public String optionalId() {
        return optionalId;
    }

    /** {@inheritDoc} */
    @Override
    public String toString() {
        return "ActionIntent{" + type + '}';
    }
}
