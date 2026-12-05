import com.Harry_H2O.tacticalyuanyuan.llm.*;
import java.nio.file.Path;

/** 逐句探针：看当前权重对闲聊/战术的原始输出。 */
public final class Probe {
    public static void main(String[] a) throws Exception {
        TcbTokenizer tk = TcbTokenizer.load(Path.of("../out/vocab.json"));
        TinyLm m = TinyLm.load(Path.of("../out/sft_v16_int8.tcbw"));
        TcbSampler s = new TcbSampler(m, tk, 64, 0xC0FFEEL);
        TcbCommandMask mask = new TcbCommandMask(tk);
        String[] qs = {"你好", "你是谁", "在吗", "今天打得不错", "谢了", "你叫啥",
                       "累了", "这局赢了", "别怕", "我打得好不好", "你会啥", "几点了"};
        for (String q : qs) {
            int[] p = tk.encode("<bos><user>" + q + "<sep><assistant>");
            TcbSampler.Result r = s.generate(p, 0, 64, false, 24, 0.45f, false, mask);
            int[] ids = java.util.Arrays.copyOf(r.ids, r.count);
            System.out.printf("%-14s -> %s%n", q, tk.decode(ids, false));
        }
    }
    private Probe() {}
}
