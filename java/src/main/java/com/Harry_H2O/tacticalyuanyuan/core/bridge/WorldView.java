package com.Harry_H2O.tacticalyuanyuan.core.bridge;

import java.util.List;

/**
 * 只读的战场视图。
 * <p>
 * 对话层与指令层需要的全部世界信息都收敛到这里，共 5 个量：血量比例、弹匣余弹、
 * 自身、队友、敌人。宿主每帧实现一次（或复用一个可变实现），本库不缓存、不修改。
 * <p>
 * 所有返回值都不得为 {@code null}；列表可以为空。实现方若拿不到某项数据，
 * 用约定值表达缺失：{@link #ammoInMagazine()} 返回负数表示「不知道」，
 * 其余数值请返回合理兜底而不是 {@code null}。
 *
 * @author Harry_H2O
 */
public interface WorldView {

    /**
     * 血量比例。
     *
     * @return {@code 0.0}–{@code 1.0}
     */
    double healthRatio();

    /**
     * 当前弹匣余弹。
     *
     * @return 余弹数；{@code < 0} 表示无法读取（如手持非枪械）
     */
    int ammoInMagazine();

    /**
     * 自身。
     *
     * @return 自身视图（不可为 {@code null}）
     */
    EntityView self();

    /**
     * 队友列表（通常包含自身，调用方会自行排除）。
     *
     * @return 队友列表，不可为 {@code null}
     */
    List<EntityView> allies();

    /**
     * 敌人列表（按宿主可见性过滤后的结果）。
     *
     * @return 敌人列表，不可为 {@code null}
     */
    List<EntityView> enemies();
}
