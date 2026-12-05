package com.Harry_H2O.tacticalyuanyuan.llm;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;

/**
 * 数值对齐与性能自检。
 * <p>
 * 黄金基准来自 {@code dump_ref_logits.py}：它用 {@code ref_numpy.py}
 * （已与 PyTorch 对齐到 max|Δ|=2e-5）对同一串 token 前向，把每步 logits 落盘。
 * 本类用 Java 内核跑同一串 token，逐元素比对，并顺带测单线程每 token 耗时与堆占用。
 * <p>
 * 用法：
 * <pre>
 *   java -cp ../out/classes com.Harry_H2O.tacticalyuanyuan.llm.SelfTest \
 *        ../out/model_int8.tcbw ../out/ref_logits.bin ../out/ref_logits.json
 * </pre>
 *
 * @author Harry_H2O
 */
public final class SelfTest {

    /** logits 相对误差容忍度（fp32 累加顺序不同带来的抖动）。 */
    private static final double TOL_MAX_ABS = 5e-2;

    /** top1 必须完全一致。 */
    private static final int WARMUP_TOKENS = 3;

    private SelfTest() {
    }

    /**
     * 入口。
     *
     * @param args [权重, 参考logits.bin, 参考meta.json]
     * @throws IOException 文件不可读
     */
    public static void main(String[] args) throws IOException {
        Path wPath = Path.of(args.length > 0 ? args[0] : "../out/model_int8.tcbw");
        Path refBin = Path.of(args.length > 1 ? args[1] : "../out/ref_logits.bin");
        Path refJson = Path.of(args.length > 2 ? args[2] : "../out/ref_logits.json");

        String meta = Files.readString(refJson, StandardCharsets.UTF_8);
        int[] tokens = intArray(meta, "tokens");
        int vocab = num(meta, "shape", 1);

        System.out.println("== 加载模型 ==");
        long t0 = System.nanoTime();
        TinyLm lm = TinyLm.load(wPath);
        long loadMs = (System.nanoTime() - t0) / 1_000_000;
        ModelConfig cfg = lm.config();
        System.out.printf("  参数规模 d=%d L=%d nh=%d nkv=%d hd=%d inter=%d vocab=%d%n",
                cfg.hiddenSize(), cfg.numHiddenLayers(), cfg.numAttentionHeads(),
                cfg.numKeyValueHeads(), cfg.headDim(), cfg.intermediateSize(), cfg.vocabSize());
        System.out.printf("  加载耗时 %d ms%n", loadMs);
        if (cfg.vocabSize() != vocab) {
            throw new IllegalStateException("词表大小不一致: " + cfg.vocabSize() + " vs " + vocab);
        }

        System.out.println("\n== 数值对齐 ==");
        float[] ref = readFloats(refBin);
        int n = tokens.length;
        if (ref.length != (long) n * vocab) {
            throw new IllegalStateException("参考 logits 长度 " + ref.length + " != " + n + "*" + vocab);
        }

        lm.reset();
        int mismatches = 0;
        double worstAbs = 0;
        double worstRel = 0;
        int worstStep = -1;
        for (int s = 0; s < n; s++) {
            float[] got = lm.forward(tokens[s]);
            int base = s * vocab;
            int argRef = argmax(ref, base, vocab);
            int argGot = argmax(got, 0, vocab);
            double maxAbs = 0;
            double maxRel = 0;
            for (int i = 0; i < vocab; i++) {
                double d = Math.abs(got[i] - ref[base + i]);
                if (d > maxAbs) {
                    maxAbs = d;
                }
                double denom = Math.max(1e-3, Math.abs(ref[base + i]));
                double r = d / denom;
                if (r > maxRel) {
                    maxRel = r;
                }
            }
            if (maxAbs > worstAbs) {
                worstAbs = maxAbs;
                worstStep = s;
            }
            worstRel = Math.max(worstRel, maxRel);
            boolean ok = argRef == argGot;
            if (!ok) {
                mismatches++;
            }
            System.out.printf("  step %2d tok=%5d argmax ref=%5d got=%5d %s  max|Δ|=%.5f%n",
                    s, tokens[s], argRef, argGot, ok ? "OK " : "MISMATCH", maxAbs);
        }
        System.out.printf("  worst max|Δ| = %.5f (step %d), worst rel = %.4f%n", worstAbs, worstStep, worstRel);
        System.out.printf("  top1 不一致 %d / %d%n", mismatches, n);

        boolean pass = mismatches == 0 && worstAbs <= TOL_MAX_ABS;
        System.out.println(pass ? "  结论: PASS" : "  结论: FAIL");

        System.out.println("\n== 单线程性能 ==");
        lm.reset();
        for (int i = 0; i < WARMUP_TOKENS && i < n; i++) {
            lm.forward(tokens[i]);
        }
        Runtime rt = Runtime.getRuntime();
        long memBefore = usedHeap(rt);

        int rounds = 5;
        long totalNs = 0;
        int count = 0;
        for (int r = 0; r < rounds; r++) {
            lm.reset();
            for (int s = 0; s < n; s++) {
                long a = System.nanoTime();
                lm.forward(tokens[s]);
                totalNs += System.nanoTime() - a;
                count++;
            }
        }
        double perTokMs = totalNs / 1e6 / count;
        long memAfter = usedHeap(rt);
        System.out.printf("  解码 %d 次（%d 轮 × %d token）平均 %.3f ms/token%n", count, rounds, n, perTokMs);
        System.out.printf("  20 token 回复预计 %.1f ms%n", perTokMs * 20);
        System.out.printf("  堆占用 加载前 %d MB → 生成后 %d MB%n",
                memBefore / 1048576, memAfter / 1048576);

        lm.close();
        if (!pass) {
            System.exit(1);
        }
    }

    private static long usedHeap(Runtime rt) {
        return rt.totalMemory() - rt.freeMemory();
    }

    private static int argmax(float[] a, int off, int n) {
        int best = 0;
        float bv = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < n; i++) {
            if (a[off + i] > bv) {
                bv = a[off + i];
                best = i;
            }
        }
        return best;
    }

    private static float[] readFloats(Path p) throws IOException {
        try (FileChannel ch = FileChannel.open(p, StandardOpenOption.READ)) {
            long size = ch.size();
            ByteBuffer buf = ByteBuffer.allocate((int) size).order(ByteOrder.LITTLE_ENDIAN);
            while (buf.hasRemaining()) {
                if (ch.read(buf) < 0) {
                    break;
                }
            }
            buf.flip();
            float[] out = new float[(int) (size / 4)];
            buf.asFloatBuffer().get(out);
            return out;
        }
    }

    private static int[] intArray(String json, String key) {
        List<Integer> list = new ArrayList<>();
        int p = json.indexOf("\"" + key + "\"");
        if (p < 0) {
            return new int[0];
        }
        int lb = json.indexOf('[', p);
        int rb = json.indexOf(']', lb);
        for (String s : json.substring(lb + 1, rb).split(",")) {
            String t = s.trim();
            if (!t.isEmpty()) {
                list.add(Integer.parseInt(t));
            }
        }
        int[] out = new int[list.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = list.get(i);
        }
        return out;
    }

    private static int num(String json, String key, int idx) {
        int p = json.indexOf("\"" + key + "\"");
        if (p < 0) {
            return -1;
        }
        int lb = json.indexOf('[', p);
        int rb = json.indexOf(']', lb);
        String[] parts = json.substring(lb + 1, rb).split(",");
        return Integer.parseInt(parts[idx].trim());
    }
}
