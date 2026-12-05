package com.Harry_H2O.tacticalyuanyuan.llm;

import java.util.Random;

/**
 * 临时诊断：对比 int8 矩阵乘的 SIMD 路径与朴素标量路径。
 * <p>
 * 若两者差异远大于 fp32 舍入（&gt;1e-3 相对），说明 SIMD 内核本身有 bug，
 * 与量化误差无关；若两者一致，则 int8 的 4.5 偏差来自别处（如反量化尺度）。
 */
public final class Int8KernelCheck {

    private Int8KernelCheck() {
    }

    /** 朴素标量参考：sum(q[r,c]*x[c]) * scale[r]。 */
    private static void scalar(byte[] q, float[] scale, float[] x, float[] y, int rows, int cols) {
        for (int r = 0; r < rows; r++) {
            int base = r * cols;
            double s = 0;
            for (int c = 0; c < cols; c++) {
                s += (double) q[base + c] * (double) x[c];
            }
            y[r] = (float) (s * (double) scale[r]);
        }
    }

    public static void main(String[] args) {
        Random rnd = new Random(7);
        int[][] shapes = {{384, 384}, {64, 384}, {1152, 384}, {384, 1152}, {8302, 384}};
        System.out.println("SIMD=" + Kernels.simd());
        double worst = 0;
        for (int[] sh : shapes) {
            int rows = sh[0];
            int cols = sh[1];
            byte[] q = new byte[rows * cols];
            float[] scale = new float[rows];
            float[] x = new float[cols];
            for (int i = 0; i < q.length; i++) {
                q[i] = (byte) (rnd.nextInt(255) - 127);
            }
            for (int r = 0; r < rows; r++) {
                scale[r] = 0.001f + rnd.nextFloat() * 0.01f;
            }
            for (int c = 0; c < cols; c++) {
                x[c] = rnd.nextFloat() * 2f - 1f;
            }
            float[] ySimd = new float[rows];
            float[] yScal = new float[rows];
            Kernels.matVecInt8(q, scale, x, ySimd, rows, cols);
            scalar(q, scale, x, yScal, rows, cols);
            double maxAbs = 0;
            double maxRel = 0;
            for (int r = 0; r < rows; r++) {
                double d = Math.abs(ySimd[r] - yScal[r]);
                if (d > maxAbs) {
                    maxAbs = d;
                }
                double denom = Math.max(1e-9, Math.abs(yScal[r]));
                maxRel = Math.max(maxRel, d / denom);
            }
            worst = Math.max(worst, maxRel);
            System.out.printf("  %5dx%-5d max|Δ|=%.3e  maxRel=%.3e%n", rows, cols, maxAbs, maxRel);
        }
        System.out.printf("最差相对误差 %.3e -> %s%n", worst,
                worst < 1e-4 ? "内核一致" : "内核不一致（SIMD 有 bug）");
    }
}
