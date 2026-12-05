package com.Harry_H2O.tacticalyuanyuan.llm;

import java.nio.ByteBuffer;
import java.nio.FloatBuffer;

/**
 * 一个线性层：int8 量化权重 + 逐输出通道 scale，或未量化的 fp32 权重。
 * <p>
 * 存在的意义是让 {@link TinyLm} 在推理期直接吃 int8，而不必先把 20MB 权重
 * 膨胀成 80MB 的 fp32 —— 后者不仅多吃 60MB 内存，还让每 token 的权重读取量
 * 翻四倍，实测慢 4 倍以上。
 * <p>
 * 内存布局：{@code q} 行优先 {@code rows×cols}，{@code scale} 长度 {@code rows}。
 *
 * @author Harry_H2O
 */
final class Linear {

    /** int8 权重；fp32 层为 null。 */
    private final byte[] q;

    /** fp32 权重；int8 层为 null。 */
    private final float[] f;

    /** 逐输出通道 scale；fp32 层为 null。 */
    private final float[] scale;

    private final int rows;
    private final int cols;

    private Linear(byte[] q, float[] f, float[] scale, int rows, int cols) {
        this.q = q;
        this.f = f;
        this.scale = scale;
        this.rows = rows;
        this.cols = cols;
    }

    /**
     * 从权重容器构造。int8 张量保留 int8，fp32 张量原样拷贝。
     *
     * @param t 张量视图
     * @return 线性层
     */
    static Linear of(TcbWeights.Tensor t) {
        int rows = t.rows();
        int cols = t.cols();
        if (rows <= 0 || cols <= 0) {
            throw new IllegalArgumentException("线性层权重必须是 2D: " + t.name() + " shape=" + t.shape().length);
        }
        if (!t.isInt8()) {
            FloatBuffer fb = t.floats();
            float[] arr = new float[fb.capacity()];
            fb.get(arr);
            return new Linear(null, arr, null, rows, cols);
        }
        ByteBuffer qb = t.int8();
        byte[] qarr = new byte[qb.capacity()];
        qb.get(qarr);
        FloatBuffer sb = t.scale();
        float[] sarr = new float[sb.capacity()];
        sb.get(sarr);
        return new Linear(qarr, null, sarr, rows, cols);
    }

    /** @return 输出维 */
    int rows() {
        return rows;
    }

    /** @return 输入维 */
    int cols() {
        return cols;
    }

    /**
     * {@code y = W x}。
     *
     * @param x 输入（长度 cols）
     * @param y 输出（长度 rows）
     */
    void apply(float[] x, float[] y) {
        if (q != null) {
            Kernels.matVecInt8(q, scale, x, y, rows, cols);
        } else {
            Kernels.matVecF32(f, x, y, rows, cols);
        }
    }

    /** @return 权重占用的字节数（用于内存报告） */
    long bytes() {
        return q != null ? (long) q.length + 4L * scale.length : 4L * f.length;
    }
}
