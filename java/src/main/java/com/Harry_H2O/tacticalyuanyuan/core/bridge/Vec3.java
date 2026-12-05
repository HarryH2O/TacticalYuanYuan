package com.Harry_H2O.tacticalyuanyuan.core.bridge;

/**
 * 只读三维向量（不可变）。
 * <p>
 * 本库不绑定任何游戏引擎或数学库：宿主只需把自己的坐标三元组转成本类型再传进来，
 * 因此同一份对话/指令逻辑可以跑在任意宿主上（游戏、无头评测、单元测试）。
 * <p>
 * 约定：{@code y} 朝上，水平面为 {@code x-z}，{@code -z} 为北（与绝大多数方块沙盒一致）。
 * 坐标单位由宿主决定（通常为「格」）。
 *
 * @author Harry_H2O
 */
public final class Vec3 {

    /** 原点。 */
    public static final Vec3 ZERO = new Vec3(0, 0, 0);

    /** X 分量。 */
    private final double x;

    /** Y 分量。 */
    private final double y;

    /** Z 分量。 */
    private final double z;

    /**
     * 构造。
     *
     * @param x X 分量
     * @param y Y 分量
     * @param z Z 分量
     */
    public Vec3(double x, double y, double z) {
        this.x = x;
        this.y = y;
        this.z = z;
    }

    /** @return X 分量 */
    public double x() {
        return x;
    }

    /** @return Y 分量 */
    public double y() {
        return y;
    }

    /** @return Z 分量 */
    public double z() {
        return z;
    }

    /**
     * 加法。
     *
     * @param other 加数
     * @return 新向量
     */
    public Vec3 add(Vec3 other) {
        return new Vec3(x + other.x, y + other.y, z + other.z);
    }

    /**
     * 减法。
     *
     * @param other 减数
     * @return 新向量
     */
    public Vec3 sub(Vec3 other) {
        return new Vec3(x - other.x, y - other.y, z - other.z);
    }

    /**
     * 数乘。
     *
     * @param scalar 标量
     * @return 新向量
     */
    public Vec3 mul(double scalar) {
        return new Vec3(x * scalar, y * scalar, z * scalar);
    }

    /**
     * 仅保留水平分量（Y 置零）。
     *
     * @return 新向量
     */
    public Vec3 horizontal() {
        return new Vec3(x, 0, z);
    }

    /** @return 长度平方 */
    public double lengthSquared() {
        return x * x + y * y + z * z;
    }

    /** @return 长度 */
    public double length() {
        return Math.sqrt(lengthSquared());
    }

    /**
     * 单位化。
     *
     * @return 单位向量；零向量返回 {@link #ZERO}
     */
    public Vec3 normalize() {
        double len = length();
        return len < 1e-9 ? ZERO : new Vec3(x / len, y / len, z / len);
    }

    /**
     * 单位化后按给定长度缩放。
     *
     * @param length 目标长度
     * @return 新向量；零向量返回 {@link #ZERO}
     */
    public Vec3 normalize(double length) {
        return normalize().mul(length);
    }

    /**
     * 到另一点的距离。
     *
     * @param other 另一点
     * @return 距离
     */
    public double distance(Vec3 other) {
        return Math.sqrt(distanceSquared(other));
    }

    /**
     * 到另一点的距离平方。
     *
     * @param other 另一点
     * @return 距离平方
     */
    public double distanceSquared(Vec3 other) {
        double dx = x - other.x;
        double dy = y - other.y;
        double dz = z - other.z;
        return dx * dx + dy * dy + dz * dz;
    }

    /** {@inheritDoc} */
    @Override
    public boolean equals(Object o) {
        if (this == o) {
            return true;
        }
        if (!(o instanceof Vec3 other)) {
            return false;
        }
        return Double.compare(x, other.x) == 0
                && Double.compare(y, other.y) == 0
                && Double.compare(z, other.z) == 0;
    }

    /** {@inheritDoc} */
    @Override
    public int hashCode() {
        long bits = Double.doubleToLongBits(x);
        bits = 31 * bits + Double.doubleToLongBits(y);
        bits = 31 * bits + Double.doubleToLongBits(z);
        return (int) (bits ^ (bits >>> 32));
    }

    /** {@inheritDoc} */
    @Override
    public String toString() {
        return "(" + x + ", " + y + ", " + z + ")";
    }
}
