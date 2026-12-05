package com.Harry_H2O.tacticalyuanyuan.core.bridge;

/**
 * 只读的实体视图（不可变）。
 * <p>
 * 宿主把「队友 / 敌人」投影成这个最小接口即可：对话层只需要身份与位置，
 * 不需要任何游戏对象类型，也不会持有引用（避免跨线程持有实体导致泄漏）。
 *
 * @author Harry_H2O
 */
public interface EntityView {

    /**
     * 实体的稳定身份。
     *
     * @return UUID；用于「排除自己」「同一目标」判断
     */
    java.util.UUID uuid();

    /**
     * 实体当前脚部坐标。
     *
     * @return 位置（不可为 {@code null}）
     */
    Vec3 position();
}
