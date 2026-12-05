package com.Harry_H2O.tacticalyuanyuan.llm;

import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorShape;
import jdk.incubator.vector.VectorSpecies;

/**
 * Vector API（SIMD）版的矩阵乘向量。
 * <p>
 * <b>为什么要单独一个类</b>：{@code jdk.incubator.vector} 是 incubator 模块，
 * 只有 JVM 启动时加了 {@code --add-modules jdk.incubator.vector} 才能解析。
 * 把它隔离在这里，{@link Kernels} 就能在模块缺席时退回标量路径而不炸掉整个类。
 * <p>
 * 实测（AMD 9700X 单核，1152×384 fp32）：标量 block4 63us → SIMD 15us，
 * 约 4 倍；整个模型从 7.8ms/token 降到 2.0ms/token。
 *
 * @author Harry_H2O
 */
final class KernelsVec {

    /** 首选 float 向量（AVX-512：512 bit / 16 lane）。 */
    private static final VectorSpecies<Float> FS = FloatVector.SPECIES_PREFERRED;

    /** 首选 int 向量。 */
    private static final VectorSpecies<Integer> IS = IntVector.SPECIES_PREFERRED;

    /**
     * byte 向量，<b>lane 数与 float 向量一致</b>（16 lane = 128 bit 加载）。
     * <p>
     * 不能用 {@code ByteVector.SPECIES_PREFERRED} —— 那是 64 lane（512 bit），
     * 一次读 64 字节却只喂 16 个 float，尾部和越界都会出错。
     */
    private static final VectorSpecies<Byte> BS =
            VectorSpecies.of(byte.class, VectorShape.forBitSize(FS.length() * 8));

    private KernelsVec() {
    }

    /**
     * fp32 矩阵 × 向量，4 行一组共享 x 的向量加载。
     *
     * @param w    行优先权重
     * @param x    输入
     * @param y    输出
     * @param rows 输出维
     * @param cols 输入维
     */
    static void matVecF32(float[] w, float[] x, float[] y, int rows, int cols) {
        int lanes = FS.length();
        int cVec = cols - cols % lanes;
        int r4 = rows & ~3;
        for (int r = 0; r < r4; r += 4) {
            int b0 = r * cols;
            int b1 = b0 + cols;
            int b2 = b1 + cols;
            int b3 = b2 + cols;
            FloatVector a0 = FloatVector.zero(FS);
            FloatVector a1 = FloatVector.zero(FS);
            FloatVector a2 = FloatVector.zero(FS);
            FloatVector a3 = FloatVector.zero(FS);
            for (int c = 0; c < cVec; c += lanes) {
                FloatVector vx = FloatVector.fromArray(FS, x, c);
                a0 = a0.add(FloatVector.fromArray(FS, w, b0 + c).mul(vx));
                a1 = a1.add(FloatVector.fromArray(FS, w, b1 + c).mul(vx));
                a2 = a2.add(FloatVector.fromArray(FS, w, b2 + c).mul(vx));
                a3 = a3.add(FloatVector.fromArray(FS, w, b3 + c).mul(vx));
            }
            float s0 = a0.reduceLanes(VectorOperators.ADD);
            float s1 = a1.reduceLanes(VectorOperators.ADD);
            float s2 = a2.reduceLanes(VectorOperators.ADD);
            float s3 = a3.reduceLanes(VectorOperators.ADD);
            for (int c = cVec; c < cols; c++) {
                float xc = x[c];
                s0 += w[b0 + c] * xc;
                s1 += w[b1 + c] * xc;
                s2 += w[b2 + c] * xc;
                s3 += w[b3 + c] * xc;
            }
            y[r] = s0;
            y[r + 1] = s1;
            y[r + 2] = s2;
            y[r + 3] = s3;
        }
        for (int r = r4; r < rows; r++) {
            int base = r * cols;
            FloatVector acc = FloatVector.zero(FS);
            for (int c = 0; c < cVec; c += lanes) {
                acc = acc.add(FloatVector.fromArray(FS, w, base + c)
                        .mul(FloatVector.fromArray(FS, x, c)));
            }
            float s = acc.reduceLanes(VectorOperators.ADD);
            for (int c = cVec; c < cols; c++) {
                s += w[base + c] * x[c];
            }
            y[r] = s;
        }
    }

    /**
     * int8 权重 × fp32 向量，逐输出通道反量化。
     * <p>
     * 用 {@link ByteVector} 读 16 个 int8，再 {@code castShape} 到 int 向量、
     * {@code convert} 成 float —— 全程不落回标量数组，避免逐字节类型转换。
     *
     * @param q     行优先 int8 权重
     * @param scale 逐行 scale
     * @param x     输入
     * @param y     输出
     * @param rows  输出维
     * @param cols  输入维
     */
    static void matVecInt8(byte[] q, float[] scale, float[] x, float[] y, int rows, int cols) {
        int lanes = FS.length();
        int cVec = cols - cols % lanes;
        for (int r = 0; r < rows; r++) {
            int base = r * cols;
            FloatVector acc = FloatVector.zero(FS);
            for (int c = 0; c < cVec; c += lanes) {
                ByteVector bv = ByteVector.fromArray(BS, q, base + c);
                IntVector iv = (IntVector) bv.castShape(IS, 0);
                FloatVector vw = (FloatVector) iv.convertShape(VectorOperators.I2F, FS, 0);
                acc = acc.add(vw.mul(FloatVector.fromArray(FS, x, c)));
            }
            float s = acc.reduceLanes(VectorOperators.ADD);
            for (int c = cVec; c < cols; c++) {
                s += q[base + c] * x[c];
            }
            y[r] = s * scale[r];
        }
    }
}
