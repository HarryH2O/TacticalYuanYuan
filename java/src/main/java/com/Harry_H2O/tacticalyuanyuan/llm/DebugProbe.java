package com.Harry_H2O.tacticalyuanyuan.llm;

import java.nio.file.Path;

/** 临时诊断：打印各阶段张量是否含 NaN/Inf。 */
public final class DebugProbe {
    public static void main(String[] args) throws Exception {
        TinyLm lm = TinyLm.load(Path.of("../out/model_int8.tcbw"));
        System.out.println("cfg=" + lm.config());
        float[] lg = lm.forward(2);
        int nan = 0, inf = 0, zero = 0;
        for (float f : lg) {
            if (Float.isNaN(f)) nan++;
            else if (Float.isInfinite(f)) inf++;
            else if (f == 0f) zero++;
        }
        System.out.println("logits len=" + lg.length + " nan=" + nan + " inf=" + inf + " zero=" + zero);
        for (int i = 0; i < 8; i++) System.out.printf("  lg[%d]=%s%n", i, lg[i]);
    }
}
