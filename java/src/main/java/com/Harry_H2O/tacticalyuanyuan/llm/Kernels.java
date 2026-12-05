package com.Harry_H2O.tacticalyuanyuan.llm;

/**
 * 推理内核的底层算子。
 * <p>
 * 全部是「单线程、原地复用缓冲、不分配临时数组」的写法：微型模型每 token 只做
 * 约 40M 次乘加，瓶颈在内存带宽与 GC 抖动，不在算力。因此这里的首要目标是
 * <b>零分配</b>，其次才是向量化。
 * <p>
 * int8 权重用「逐输出通道对称量化」，反量化时一个 int8 乘以该行的 scale 即得 fp32 值。
 * 累加一律用 float，避免 int32 溢出（384×127×127 已接近 int32 上限）。
 *
 * @author Harry_H2O
 */
final class Kernels {

    /**
     * Vector API 是否可用。
     * <p>
     * {@code jdk.incubator.vector} 是 incubator 模块，JVM 启动时没加
     * {@code --add-modules jdk.incubator.vector} 就会在<b>解析</b> {@link KernelsVec}
     * 时抛 {@link NoClassDefFoundError}。这里用 try/catch 探测一次并缓存结果，
     * 之后所有算子走标量兜底 —— 慢约 4 倍，但不会把游戏拖崩。
     */
    private static final boolean SIMD = probeSimd();

    private static boolean probeSimd() {
        try {
            Class.forName("jdk.incubator.vector.FloatVector");
            return true;
        } catch (Throwable t) {
            return false;
        }
    }

    /** @return Vector API 是否生效 */
    static boolean simd() {
        return SIMD;
    }

    private Kernels() {
    }

    /**
     * 行优先 fp32 矩阵 × 向量：{@code y[i] = sum_j W[i*cols+j] * x[j]}。
     * <p>
     * 按 4 行一组做分块：内层每次把 {@code x[c..c+3]} 读进寄存器后喂给 4 个不同
     * 的行，x 的加载量降到 1/4。实测比逐行点积快 2.3 倍（147us → 63us，
     * 1152×384，单核 AMD 9700X），因为逐行写法每行都要把 x 重读一遍，
     * 而 384 个 float = 1.5KB 已经超过 L1 的有效预取窗口。
     *
     * @param w   权重（行优先，rows×cols）
     * @param x   输入向量（长度 cols）
     * @param y   输出向量（长度 rows），写入
     * @param rows 输出维
     * @param cols 输入维
     */
    static void matVecF32(float[] w, float[] x, float[] y, int rows, int cols) {
        if (SIMD) {
            KernelsVec.matVecF32(w, x, y, rows, cols);
            return;
        }
        int r4 = rows & ~3;
        int c4 = cols & ~3;
        for (int r = 0; r < r4; r += 4) {
            int b0 = r * cols;
            int b1 = b0 + cols;
            int b2 = b1 + cols;
            int b3 = b2 + cols;
            float a0 = 0f;
            float a1 = 0f;
            float a2 = 0f;
            float a3 = 0f;
            float e0 = 0f;
            float e1 = 0f;
            float e2 = 0f;
            float e3 = 0f;
            float f0 = 0f;
            float f1 = 0f;
            float f2 = 0f;
            float f3 = 0f;
            float g0 = 0f;
            float g1 = 0f;
            float g2 = 0f;
            float g3 = 0f;
            for (int c = 0; c < c4; c += 4) {
                float x0 = x[c];
                float x1 = x[c + 1];
                float x2 = x[c + 2];
                float x3 = x[c + 3];
                a0 += w[b0 + c] * x0;
                a1 += w[b0 + c + 1] * x1;
                a2 += w[b0 + c + 2] * x2;
                a3 += w[b0 + c + 3] * x3;
                e0 += w[b1 + c] * x0;
                e1 += w[b1 + c + 1] * x1;
                e2 += w[b1 + c + 2] * x2;
                e3 += w[b1 + c + 3] * x3;
                f0 += w[b2 + c] * x0;
                f1 += w[b2 + c + 1] * x1;
                f2 += w[b2 + c + 2] * x2;
                f3 += w[b2 + c + 3] * x3;
                g0 += w[b3 + c] * x0;
                g1 += w[b3 + c + 1] * x1;
                g2 += w[b3 + c + 2] * x2;
                g3 += w[b3 + c + 3] * x3;
            }
            float s0 = (a0 + a1) + (a2 + a3);
            float s1 = (e0 + e1) + (e2 + e3);
            float s2 = (f0 + f1) + (f2 + f3);
            float s3 = (g0 + g1) + (g2 + g3);
            for (int c = c4; c < cols; c++) {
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
            float acc = 0f;
            for (int c = 0; c < cols; c++) {
                acc += w[base + c] * x[c];
            }
            y[r] = acc;
        }
    }

    /**
     * int8 权重矩阵 × fp32 向量，逐输出通道反量化。
     * <p>
     * {@code y[r] = scale[r] * sum_j q[r*cols+j] * x[j]}。
     * 内层循环刻意不用 {@code Math.fma}：HotSpot 在 C2 下会自动把乘加融合，
     * 手写 fma 反而阻止了别的优化。
     *
     * @param q     int8 权重（行优先）
     * @param scale 逐行 scale（长度 rows）
     * @param x     输入向量（长度 cols）
     * @param y     输出向量（长度 rows），写入
     * @param rows  输出维
     * @param cols  输入维
     */
    static void matVecInt8(byte[] q, float[] scale, float[] x, float[] y, int rows, int cols) {
        if (SIMD) {
            KernelsVec.matVecInt8(q, scale, x, y, rows, cols);
            return;
        }
        int r4 = rows & ~3;
        int c4 = cols & ~3;
        for (int r = 0; r < r4; r += 4) {
            int b0 = r * cols;
            int b1 = b0 + cols;
            int b2 = b1 + cols;
            int b3 = b2 + cols;
            float a0 = 0f;
            float a1 = 0f;
            float a2 = 0f;
            float a3 = 0f;
            float e0 = 0f;
            float e1 = 0f;
            float e2 = 0f;
            float e3 = 0f;
            float f0 = 0f;
            float f1 = 0f;
            float f2 = 0f;
            float f3 = 0f;
            float g0 = 0f;
            float g1 = 0f;
            float g2 = 0f;
            float g3 = 0f;
            for (int c = 0; c < c4; c += 4) {
                float x0 = x[c];
                float x1 = x[c + 1];
                float x2 = x[c + 2];
                float x3 = x[c + 3];
                a0 += q[b0 + c] * x0;
                a1 += q[b0 + c + 1] * x1;
                a2 += q[b0 + c + 2] * x2;
                a3 += q[b0 + c + 3] * x3;
                e0 += q[b1 + c] * x0;
                e1 += q[b1 + c + 1] * x1;
                e2 += q[b1 + c + 2] * x2;
                e3 += q[b1 + c + 3] * x3;
                f0 += q[b2 + c] * x0;
                f1 += q[b2 + c + 1] * x1;
                f2 += q[b2 + c + 2] * x2;
                f3 += q[b2 + c + 3] * x3;
                g0 += q[b3 + c] * x0;
                g1 += q[b3 + c + 1] * x1;
                g2 += q[b3 + c + 2] * x2;
                g3 += q[b3 + c + 3] * x3;
            }
            float s0 = (a0 + a1) + (a2 + a3);
            float s1 = (e0 + e1) + (e2 + e3);
            float s2 = (f0 + f1) + (f2 + f3);
            float s3 = (g0 + g1) + (g2 + g3);
            for (int c = c4; c < cols; c++) {
                float xc = x[c];
                s0 += q[b0 + c] * xc;
                s1 += q[b1 + c] * xc;
                s2 += q[b2 + c] * xc;
                s3 += q[b3 + c] * xc;
            }
            y[r] = s0 * scale[r];
            y[r + 1] = s1 * scale[r + 1];
            y[r + 2] = s2 * scale[r + 2];
            y[r + 3] = s3 * scale[r + 3];
        }
        for (int r = r4; r < rows; r++) {
            int base = r * cols;
            float acc = 0f;
            for (int c = 0; c < cols; c++) {
                acc += q[base + c] * x[c];
            }
            y[r] = acc * scale[r];
        }
    }

    /**
     * RMSNorm：{@code y = x / sqrt(mean(x^2)+eps) * w}。
     * <p>
     * 与 MiniYuanYuan 的 {@code F.rms_norm} 逐位等价（见 {@code ref_numpy.py}）。
     *
     * @param x   输入（原地不修改）
     * @param w   逐元素权重（长度 n）
     * @param y   输出（可与 x 同一数组）
     * @param n   长度
     * @param eps eps
     */
    static void rmsNorm(float[] x, float[] w, float[] y, int n, float eps) {
        double ss = 0.0;
        for (int i = 0; i < n; i++) {
            ss += (double) x[i] * x[i];
        }
        float inv = (float) (1.0 / Math.sqrt(ss / n + eps));
        for (int i = 0; i < n; i++) {
            y[i] = x[i] * inv * w[i];
        }
    }

    /**
     * exact GELU：{@code 0.5x(1+erf(x/sqrt2))}。
     * <p>
     * 必须用 exact 而不是 tanh 近似 —— 训练用的是 {@code F.gelu} 默认实现，
     * 近似版会让 logits 偏移到不可接受（实测 top1 会错）。
     *
     * @param x 输入
     * @return gelu(x)
     */
    static float gelu(float x) {
        return 0.5f * x * (1f + erf(x * 0.70710678f));
    }

    /**
     * SiLU / Swish：{@code x / (1+exp(-x))}。
     *
     * @param x 输入
     * @return silu(x)
     */
    static float silu(float x) {
        return (float) (x / (1.0 + Math.exp(-x)));
    }

    /**
     * 误差函数，Abramowitz-Stegun 7.1.26 近似，绝对误差 &lt; 1.5e-7。
     * <p>
     * 不用 {@code Math.erf}：Java 标准库没有它（那是 C99/Python 的），
     * 而引入 Apache Commons Math 只为一个函数不值得。
     *
     * @param x 输入
     * @return erf(x)
     */
    static float erf(float x) {
        float sign = x < 0 ? -1f : 1f;
        float a = Math.abs(x);
        float t = 1f / (1f + 0.3275911f * a);
        float y = 1f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                - 0.284496736f) * t + 0.254829592f) * t * (float) Math.exp(-a * a);
        return sign * y;
    }

    /**
     * 原地 softmax。
     *
     * @param x   输入/输出
     * @param n   长度
     */
    static void softmax(float[] x, int n) {
        float max = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < n; i++) {
            if (x[i] > max) {
                max = x[i];
            }
        }
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            float e = (float) Math.exp(x[i] - max);
            x[i] = e;
            sum += e;
        }
        float inv = (float) (1.0 / sum);
        for (int i = 0; i < n; i++) {
            x[i] *= inv;
        }
    }

    /**
     * 原地对向量做 RoPE（半维旋转）。
     * <p>
     * 与 {@code ref_numpy.py} 的 {@code apply_rope} 一致：
     * {@code out[i] = x[i]*cos[i] - x[i+half]*sin[i]}（前半），
     * {@code out[i+half] = x[i+half]*cos[i] + x[i]*sin[i]}（后半）。
     *
     * @param v    向量（长度 2*half），原地修改
     * @param cos  余弦表（长度 2*half，前后半相同）
     * @param sin  正弦表（长度 2*half，前后半相同）
     * @param half 半维
     */
    static void rope(float[] v, float[] cos, float[] sin, int half) {
        for (int i = 0; i < half; i++) {
            float x1 = v[i];
            float x2 = v[i + half];
            float c = cos[i];
            float s = sin[i];
            v[i] = x1 * c - x2 * s;
            v[i + half] = x2 * c + x1 * s;
        }
    }

    /**
     * 对 {@code buf} 中偏移 {@code off} 起的一个 head（长度 hd）原地做 RoPE。
     * <p>
     * 与 {@link #rope} 的区别只在于「从大数组里切一个 head 出来」，
     * 避免为每个 head 拷贝到临时数组。
     *
     * @param buf     head 容器
     * @param off     head 起始偏移
     * @param cos     余弦表（按位置展开，长度 maxPos*hd）
     * @param sin     正弦表（同上）
     * @param base    该位置在表中的偏移 = pos*hd
     * @param hd      head 维度
     */
    static void ropeSlice(float[] buf, int off, float[] cos, float[] sin, int base, int hd) {
        int half = hd / 2;
        for (int i = 0; i < half; i++) {
            float x1 = buf[off + i];
            float x2 = buf[off + i + half];
            float c = cos[base + i];
            float s = sin[base + i];
            buf[off + i] = x1 * c - x2 * s;
            buf[off + i + half] = x2 * c + x1 * s;
        }
    }

    /**
     * 点积。
     *
     * @param a 向量 a
     * @param b 向量 b
     * @param n 长度
     * @return sum(a[i]*b[i])
     */
    static float dot(float[] a, float[] b, int n) {
        float acc = 0f;
        for (int i = 0; i < n; i++) {
            acc += a[i] * b[i];
        }
        return acc;
    }
}
