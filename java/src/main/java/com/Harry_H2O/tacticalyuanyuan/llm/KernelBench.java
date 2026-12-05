package com.Harry_H2O.tacticalyuanyuan.llm;

import java.nio.file.Path;

/**
 * 纯算子微基准：把「每 token 到底花在哪」拆开测，避免只看总时长的黑盒数字。
 * <p>
 * 用法：{@code java -cp classes ...KernelBench [权重路径]}
 *
 * @author Harry_H2O
 */
public final class KernelBench {

    private KernelBench() {
    }

    /**
     * 入口。
     *
     * @param args [权重路径]
     * @throws Exception 加载失败
     */
    public static void main(String[] args) throws Exception {
        Path w = Path.of(args.length > 0 ? args[0] : "../out/model_int8.tcbw");
        TcbWeights tw = TcbWeights.open(w);
        ModelConfig cfg = tw.config();
        int d = cfg.hiddenSize();
        int inter = cfg.intermediateSize();

        float[] x = new float[d];
        float[] y = new float[inter];
        for (int i = 0; i < d; i++) {
            x[i] = (float) Math.sin(i * 0.01);
        }

        System.out.println("== 单层耗时分解（每项跑 200 次取均值）==");

        bench("q_proj  384x384  int8", 200, () -> Linear.of(tw.tensor("model.layers.0.self_attn.q_proj.weight")).apply(x, y));
        bench("k_proj   64x384  int8", 200, () -> Linear.of(tw.tensor("model.layers.0.self_attn.k_proj.weight")).apply(x, y));
        bench("q_gate 1152x768  int8", 200, () -> Linear.of(tw.tensor("model.ffn_groups.0.gate_proj.weight")).apply(new float[2 * d], y));
        bench("up     1152x384  int8", 200, () -> Linear.of(tw.tensor("model.ffn_groups.0.up_proj.weight")).apply(x, y));
        bench("down    384x1152 int8", 200, () -> Linear.of(tw.tensor("model.ffn_groups.0.down_proj.weight")).apply(new float[inter], new float[d]));
        bench("lm_head 8302x384 int8", 200, () -> Linear.of(tw.tensor("model.embed_tokens.weight")).apply(x, new float[cfg.vocabSize()]));

        System.out.println("\n== 参考：纯 fp32 同样形状 ==");
        float[] wf = new float[384 * 384];
        for (int i = 0; i < wf.length; i++) {
            wf[i] = (float) Math.cos(i * 0.001);
        }
        float[] yf = new float[384];
        bench("fp32 384x384", 200, () -> Kernels.matVecF32(wf, x, yf, 384, 384));

        tw.close();
    }

    private static void bench(String label, int iters, Runnable r) {
        for (int i = 0; i < 2000; i++) {
            r.run();
        }
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            r.run();
        }
        double us = (System.nanoTime() - t0) / 1000.0 / iters;
        System.out.printf("  %-24s %8.1f us%n", label, us);
    }
}
