package com.Harry_H2O.tacticalyuanyuan.core.bridge;

/**
 * 基调层档位（与宿主的基调状态机一一对应）。
 *
 * @author Harry_H2O
 */
public enum CombatMode {

    /** 待命：无明确任务。 */
    IDLE,

    /** 交火。 */
    COMBAT,

    /** 搜刮。 */
    LOOT,

    /** 撤离。 */
    EXTRACT,

    /** 跟随。 */
    FOLLOW,

    /** 支援伤员。 */
    RESCUE,

    /** 规避机动。 */
    DODGE
}
