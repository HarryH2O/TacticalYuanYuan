package com.Harry_H2O.tacticalyuanyuan.core.chat;

import com.Harry_H2O.tacticalyuanyuan.core.bridge.Vec3;

/**
 * 把「地点槽位」映射到世界坐标。
 * <p>
 * 语料里的 18 个地标（高台/低地/楼梯/门口/房顶/洞口/隧道/桥/路口/广场/箱子/墙后/拐角/通道/
 * 开阔地/出生点/撤离点/补给点）是**语义位置**，工程里并不存在这些点位（源码里零命中）。
 * 因此必须由宿主实现把它们落到真实坐标，否则「去高台」无法变成移动目标。
 * <p>
 * 解析顺序建议：先查手工配置的锚点，再退化为「Bot 视野内符合该语义的结构」，
 * 最后退化为相对方位（如「高台」→ 当前坐标上方 6 格）。
 *
 * @author Harry_H2O
 */
@FunctionalInterface
public interface LandmarkResolver {

    /** 无解析能力时用的空实现（永远返回 {@code null}）。 */
    LandmarkResolver NONE = (landmark, botPosition) -> null;

    /**
     * 把地标名解析成世界坐标。
     *
     * @param landmark    地标名（已剥 {@code 地点} 前缀，如 {@code 高台}）
     * @param botPosition Bot 当前脚部坐标，供相对解析使用
     * @return 目标坐标；无法解析返回 {@code null}
     */
    Vec3 resolve(String landmark, Vec3 botPosition);
}
