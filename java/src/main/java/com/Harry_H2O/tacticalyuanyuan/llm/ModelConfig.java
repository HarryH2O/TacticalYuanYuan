package com.Harry_H2O.tacticalyuanyuan.llm;

/**
 * 微型语言模型的超参（对应 MiniYuanYuan 的 config JSON）。
 * <p>
 * 由 {@link TcbWeights} 从权重文件 header 解析得到，不可变。
 *
 * @param hiddenSize             隐藏维（d_model）
 * @param numHiddenLayers        层数
 * @param numAttentionHeads      Q 头数
 * @param numKeyValueHeads       KV 头数（GQA）
 * @param headDim                每头维度
 * @param intermediateSize       FFN 中间维
 * @param ffnShareGroup          FFN 共享组大小（每 N 层共用一个 FFN）
 * @param rmsNormEps             RMSNorm 的 eps
 * @param ropeTheta              RoPE 底数
 * @param maxPositionEmbeddings  最大位置（KV cache 上限）
 * @param vocabSize              词表大小
 * @author Harry_H2O
 */
public record ModelConfig(
        int hiddenSize,
        int numHiddenLayers,
        int numAttentionHeads,
        int numKeyValueHeads,
        int headDim,
        int intermediateSize,
        int ffnShareGroup,
        float rmsNormEps,
        float ropeTheta,
        int maxPositionEmbeddings,
        int vocabSize) {

    /** 默认的 m12l_d384 配置，用于权重 header 缺字段时兜底。 */
    public static final ModelConfig M12L_D384 = new ModelConfig(
            384, 12, 12, 2, 32, 1152, 2, 1e-6f, 1_000_000f, 1088, 8302);

    /**
     * 校验并补全：header 缺项时用 {@link #M12L_D384} 的对应值。
     *
     * @param hiddenSize 隐藏维
     * @param layers 层数
     * @param heads Q 头数
     * @param kvHeads KV 头数
     * @param headDim 头维
     * @param inter FFN 中间维
     * @param share FFN 共享组
     * @param eps RMSNorm eps
     * @param theta RoPE 底数
     * @param maxPos 最大位置
     * @param vocab 词表大小
     * @return 补全后的配置
     */
    public static ModelConfig of(int hiddenSize, int layers, int heads, int kvHeads, int headDim,
                                 int inter, int share, float eps, float theta, int maxPos, int vocab) {
        ModelConfig d = M12L_D384;
        ModelConfig c = new ModelConfig(
                hiddenSize > 0 ? hiddenSize : d.hiddenSize,
                layers > 0 ? layers : d.numHiddenLayers,
                heads > 0 ? heads : d.numAttentionHeads,
                kvHeads > 0 ? kvHeads : d.numKeyValueHeads,
                headDim > 0 ? headDim : d.headDim,
                inter > 0 ? inter : d.intermediateSize,
                share > 0 ? share : d.ffnShareGroup,
                eps > 0 ? eps : d.rmsNormEps,
                theta > 0 ? theta : d.ropeTheta,
                maxPos > 0 ? maxPos : d.maxPositionEmbeddings,
                vocab > 0 ? vocab : d.vocabSize);
        c.validate();
        return c;
    }

    /**
     * 解析权重文件 header 的 {@code config} 段。
     *
     * @param headerJson header 全文
     * @return 配置
     */
    public static ModelConfig parse(String headerJson) {
        return of(
                (int) num(headerJson, "hidden_size"),
                (int) num(headerJson, "num_hidden_layers"),
                (int) num(headerJson, "num_attention_heads"),
                (int) num(headerJson, "num_key_value_heads"),
                (int) num(headerJson, "head_dim"),
                (int) num(headerJson, "intermediate_size"),
                (int) num(headerJson, "ffn_share_group"),
                (float) numF(headerJson, "rms_norm_eps"),
                (float) numF(headerJson, "rope_theta"),
                (int) num(headerJson, "max_position_embeddings"),
                (int) num(headerJson, "vocab_size"));
    }

    private static long num(String json, String key) {
        String pat = "\"" + key + "\":";
        int p = json.indexOf(pat);
        if (p < 0) {
            return -1L;
        }
        int s = p + pat.length();
        int e = s;
        while (e < json.length()) {
            char c = json.charAt(e);
            if (c == ',' || c == '}' || c == ' ') {
                break;
            }
            e++;
        }
        try {
            return Long.parseLong(json.substring(s, e).trim());
        } catch (NumberFormatException ex) {
            return -1L;
        }
    }

    private static double numF(String json, String key) {
        String pat = "\"" + key + "\":";
        int p = json.indexOf(pat);
        if (p < 0) {
            return -1.0;
        }
        int s = p + pat.length();
        int e = s;
        while (e < json.length()) {
            char c = json.charAt(e);
            if (c == ',' || c == '}' || c == ' ') {
                break;
            }
            e++;
        }
        try {
            return Double.parseDouble(json.substring(s, e).trim());
        } catch (NumberFormatException ex) {
            return -1.0;
        }
    }

    /**
     * 校验配置自洽。
     *
     * @throws IllegalStateException 配置非法
     */
    public void validate() {
        if (numAttentionHeads % numKeyValueHeads != 0) {
            throw new IllegalStateException(
                    "Q 头数 " + numAttentionHeads + " 不能被 KV 头数 " + numKeyValueHeads + " 整除");
        }
        if (headDim * numAttentionHeads != hiddenSize) {
            throw new IllegalStateException(
                    "headDim*heads=" + (headDim * numAttentionHeads) + " != hiddenSize=" + hiddenSize);
        }
        if (ffnShareGroup <= 0 || numHiddenLayers % ffnShareGroup != 0) {
            throw new IllegalStateException(
                    "ffnShareGroup=" + ffnShareGroup + " 不能整除层数 " + numHiddenLayers);
        }
    }

    /** @return 每个 KV 头要重复几次才能对齐 Q 头数 */
    public int kvRepeat() {
        return numAttentionHeads / numKeyValueHeads;
    }

    /** @return FFN 组数 */
    public int ffnGroups() {
        return numHiddenLayers / ffnShareGroup;
    }
}
