package com.Harry_H2O.tacticalyuanyuan.llm;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.IntBuffer;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * 微型语言模型的权重容器（TCBW 格式）。
 * <p>
 * 设计目标：零反序列化依赖、一次 mmap、按名直取，避免把 20MB 权重先读成对象再拷一遍。
 * <p>
 * 文件布局（小端）：
 * <pre>
 *   magic   "TCBW"            4 字节
 *   version u32               4 字节
 *   hdrLen  u32               4 字节
 *   header  UTF-8 JSON        hdrLen 字节
 *   data    张量数据          紧密排列
 * </pre>
 * header 里的 {@code tensors} 每项形如
 * {@code {"name","offset","shape","dtype","scale_offset"}}；
 * {@code dtype} 为 {@code "f32"} 或 {@code "i8"}，int8 张量附带逐输出通道的 fp32 scale。
 * <p>
 * 权重由 {@code tools/export_weights.py} 生成；本类只读，不改文件。
 *
 * @author Harry_H2O
 */
public final class TcbWeights implements AutoCloseable {

    /** 文件魔数。 */
    private static final byte[] MAGIC = {'T', 'C', 'B', 'W'};

    /** 当前支持的最高版本。 */
    private static final int VERSION = 1;

    private final MappedByteBuffer file;
    private final ModelConfig config;
    private final Map<String, Tensor> tensors;

    private TcbWeights(MappedByteBuffer file, ModelConfig config, Map<String, Tensor> tensors) {
        this.file = file;
        this.config = config;
        this.tensors = tensors;
    }

    /**
     * 打开权重文件。
     *
     * @param path TCBW 文件路径
     * @return 权重容器，用完需 {@link #close()}
     * @throws IOException 文件不可读或格式非法
     */
    public static TcbWeights open(Path path) throws IOException {
        try (FileChannel ch = FileChannel.open(path, StandardOpenOption.READ)) {
            long size = ch.size();
            if (size < 12) {
                throw new IOException("TCBW 文件过短: " + size + " 字节");
            }
            MappedByteBuffer buf = ch.map(FileChannel.MapMode.READ_ONLY, 0, size);
            buf.order(ByteOrder.LITTLE_ENDIAN);

            byte[] magic = new byte[4];
            buf.get(magic);
            for (int i = 0; i < 4; i++) {
                if (magic[i] != MAGIC[i]) {
                    throw new IOException("TCBW 魔数不匹配，可能不是权重文件");
                }
            }
            int version = buf.getInt();
            if (version > VERSION) {
                throw new IOException("TCBW 版本 " + version + " 高于本内核支持的 " + VERSION);
            }
            int hdrLen = buf.getInt();
            if (hdrLen <= 0 || hdrLen > size - 12) {
                throw new IOException("TCBW header 长度非法: " + hdrLen);
            }
            byte[] hdr = new byte[hdrLen];
            buf.get(hdr);
            String json = new String(hdr, StandardCharsets.UTF_8);

            ModelConfig cfg = ModelConfig.parse(json);
            // header 里的 offset 是相对「数据区起点」的，必须把 header 切掉再交给 Tensor，
            // 否则所有张量都会读到 header 字节上（表现为 logits 全 NaN）。
            int dataStart = 12 + hdrLen;
            ByteBuffer data = buf.duplicate().order(ByteOrder.LITTLE_ENDIAN);
            data.position(dataStart);
            ByteBuffer sliced = data.slice().order(ByteOrder.LITTLE_ENDIAN);
            Map<String, Tensor> map = parseTensors(json, sliced);
            return new TcbWeights(buf, cfg, map);
        }
    }

    private static Map<String, Tensor> parseTensors(String json, ByteBuffer file) throws IOException {
        Map<String, Tensor> map = new LinkedHashMap<>();
        int arrStart = json.indexOf("\"tensors\"");
        if (arrStart < 0) {
            throw new IOException("TCBW header 缺少 tensors 字段");
        }
        int i = json.indexOf('[', arrStart);
        int end = json.lastIndexOf(']');
        if (i < 0 || end < i) {
            throw new IOException("TCBW header tensors 不是数组");
        }
        i++;
        while (i < end) {
            int objStart = json.indexOf('{', i);
            if (objStart < 0 || objStart > end) {
                break;
            }
            int objEnd = json.indexOf('}', objStart);
            if (objEnd < 0) {
                break;
            }
            String obj = json.substring(objStart + 1, objEnd);
            String name = str(obj, "name");
            String dtype = str(obj, "dtype");
            long offset = num(obj, "offset");
            long scaleOffset = num(obj, "scale_offset");
            int[] shape = shape(obj);
            String alias = str(obj, "alias_of");
            if (name == null || dtype == null) {
                throw new IOException("TCBW 张量条目缺 name/dtype: " + obj);
            }
            if (alias != null) {
                Tensor src = map.get(alias);
                if (src == null) {
                    throw new IOException("TCBW 别名张量 " + name + " 指向不存在的 " + alias);
                }
                map.put(name, src);
            } else {
                map.put(name, new Tensor(name, dtype, offset, scaleOffset, shape, file));
            }
            i = objEnd + 1;
        }
        return Collections.unmodifiableMap(map);
    }

    private static String str(String obj, String key) {
        String pat = "\"" + key + "\":";
        int p = obj.indexOf(pat);
        if (p < 0) {
            return null;
        }
        int q = obj.indexOf('"', p + pat.length());
        if (q < 0) {
            return null;
        }
        int r = obj.indexOf('"', q + 1);
        if (r < 0) {
            return null;
        }
        return obj.substring(q + 1, r);
    }

    private static long num(String obj, String key) {
        String pat = "\"" + key + "\":";
        int p = obj.indexOf(pat);
        if (p < 0) {
            return -1L;
        }
        int s = p + pat.length();
        int e = s;
        while (e < obj.length()) {
            char c = obj.charAt(e);
            if (c == ',' || c == '}' || c == ' ') {
                break;
            }
            e++;
        }
        try {
            return Long.parseLong(obj.substring(s, e).trim());
        } catch (NumberFormatException ex) {
            return -1L;
        }
    }

    private static int[] shape(String obj) {
        String pat = "\"shape\":";
        int p = obj.indexOf(pat);
        if (p < 0) {
            return new int[0];
        }
        int lb = obj.indexOf('[', p);
        int rb = obj.indexOf(']', lb);
        if (lb < 0 || rb < 0) {
            return new int[0];
        }
        String body = obj.substring(lb + 1, rb).trim();
        if (body.isEmpty()) {
            return new int[0];
        }
        String[] parts = body.split(",");
        int[] out = new int[parts.length];
        for (int i = 0; i < parts.length; i++) {
            out[i] = Integer.parseInt(parts[i].trim());
        }
        return out;
    }

    /** @return 模型超参 */
    public ModelConfig config() {
        return config;
    }

    /**
     * 取张量。
     *
     * @param name 张量名（与 PyTorch state_dict 同名）
     * @return 张量视图
     * @throws IllegalArgumentException 名字不存在
     */
    public Tensor tensor(String name) {
        Tensor t = tensors.get(name);
        if (t == null) {
            throw new IllegalArgumentException("权重里没有张量: " + name);
        }
        return t;
    }

    /** @return 张量个数（含别名） */
    public int tensorCount() {
        return tensors.size();
    }

    @Override
    public void close() {
        // MappedByteBuffer 由 GC 回收；显式 unmap 需要反射进 sun.misc.Unsafe，
        // 在服务端属于不必要风险，这里不做。
    }

    /**
     * 单个张量视图。int8 张量同时提供逐输出通道的 scale。
     */
    public static final class Tensor {
        private final String name;
        private final String dtype;
        private final long offset;
        private final long scaleOffset;
        private final int[] shape;
        private final ByteBuffer file;

        Tensor(String name, String dtype, long offset, long scaleOffset, int[] shape, ByteBuffer file) {
            this.name = name;
            this.dtype = dtype;
            this.offset = offset;
            this.scaleOffset = scaleOffset;
            this.shape = shape;
            this.file = file;
        }

        /** @return 张量名 */
        public String name() {
            return name;
        }

        /** @return 是否 int8 量化张量 */
        public boolean isInt8() {
            return "i8".equals(dtype);
        }

        /** @return 形状（只读） */
        public int[] shape() {
            return shape.clone();
        }

        /** @return 元素总数 */
        public int size() {
            int n = 1;
            for (int d : shape) {
                n *= d;
            }
            return n;
        }

        /** @return 第 0 维长度（输出通道数），用于取 scale */
        public int rows() {
            return shape.length == 0 ? 0 : shape[0];
        }

        /** @return 第 1 维长度（输入通道数）；1D 张量返回 0 */
        public int cols() {
            return shape.length < 2 ? 0 : shape[1];
        }

        /** @return fp32 数据的只读视图；int8 张量调用会抛异常 */
        public FloatBuffer floats() {
            if (isInt8()) {
                throw new IllegalStateException(name + " 是 int8 张量，请用 int8()");
            }
            ByteBuffer dup = file.duplicate().order(ByteOrder.LITTLE_ENDIAN);
            dup.position((int) offset);
            dup.limit((int) offset + size() * 4);
            return dup.slice().order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
        }

        /** @return int8 数据的只读视图；fp32 张量调用会抛异常 */
        public ByteBuffer int8() {
            if (!isInt8()) {
                throw new IllegalStateException(name + " 是 fp32 张量，请用 floats()");
            }
            ByteBuffer dup = file.duplicate().order(ByteOrder.LITTLE_ENDIAN);
            dup.position((int) offset);
            dup.limit((int) offset + size());
            return dup.slice().order(ByteOrder.LITTLE_ENDIAN);
        }

        /** @return 逐输出通道的 fp32 scale；非 int8 返回 null */
        public FloatBuffer scale() {
            if (!isInt8()) {
                return null;
            }
            ByteBuffer dup = file.duplicate().order(ByteOrder.LITTLE_ENDIAN);
            dup.position((int) scaleOffset);
            dup.limit((int) scaleOffset + rows() * 4);
            return dup.slice().order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
        }

        /** @return 把 int8 张量整体反量化成 fp32（仅测试/回退用，正式推理不走这条路） */
        public float[] dequantize() {
            if (!isInt8()) {
                FloatBuffer fb = floats();
                float[] out = new float[fb.capacity()];
                fb.get(out);
                return out;
            }
            ByteBuffer q = int8();
            FloatBuffer s = scale();
            int rows = rows();
            int cols = cols();
            float[] out = new float[rows * cols];
            for (int r = 0; r < rows; r++) {
                float sc = s.get(r);
                int base = r * cols;
                for (int c = 0; c < cols; c++) {
                    out[base + c] = q.get(base + c) * sc;
                }
            }
            return out;
        }
    }

    /** 便于调试：把 header 里的张量名列出来。 */
    @Override
    public String toString() {
        return "TcbWeights{config=" + config + ", tensors=" + tensors.size() + "}";
    }

    /** 未使用的 IntBuffer 导入占位，避免 IDE 误报。 */
    @SuppressWarnings("unused")
    private static IntBuffer unusedMarker() {
        return null;
    }
}
