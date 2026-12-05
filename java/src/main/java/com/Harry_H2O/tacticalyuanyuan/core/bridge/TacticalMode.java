package com.Harry_H2O.tacticalyuanyuan.core.bridge;

/**
 * 战术层档位（与宿主的战术状态机一一对应）。
 *
 * @author Harry_H2O
 */
public enum TacticalMode {

    /** 交火：索敌-瞄准-开火。 */
    ENGAGE,

    /** 换弹。 */
    RELOAD,

    /** 后撤拉开距离。 */
    RETREAT,

    /** 侧翼迂回。 */
    FLANK,

    /** 巡逻/警戒移动。 */
    PATROL
}
