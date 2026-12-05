package com.Harry_H2O.tacticalyuanyuan.core.bridge;

/**
 * 单帧行为出口。
 * <p>
 * 宿主实现本接口，把「意图」写回自己的状态机 / 运动组件。指令层只通过这 4 个方法
 * 施加影响，因此不存在「指令层偷偷改宿主内部状态」的可能。
 *
 * @author Harry_H2O
 */
public interface BehaviorSink {

    /**
     * 切换战术层档位。
     *
     * @param mode 目标档位
     */
    void changeTactical(TacticalMode mode);

    /**
     * 切换基调层档位。
     *
     * @param mode 目标档位
     */
    void changeTone(CombatMode mode);

    /**
     * 设置移动目标点。
     *
     * @param goal 目标点；{@code null} 表示清除
     */
    void setMovementGoal(Vec3 goal);

    /**
     * 强制瞄准点（压制/掩护时覆盖自主瞄准）。
     *
     * @param point 瞄准点
     */
    void forceAimPoint(Vec3 point);
}
