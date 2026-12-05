import com.Harry_H2O.tacticalyuanyuan.llm.*;
import java.nio.file.Path;

/** 广谱探针：40 条真实玩家话术，统计长度/填充词/复读。 */
public final class Probe2 {
    static final String[] QS = {
        "你好","早","晚上好","在吗","你是谁","你叫啥","你能干啥","你会说话吗",
        "谢了","多谢","不好意思","别怕","跟着我","你打得不错","这局稳了","我死了",
        "我血不多了","没子弹了","敌人在哪","前面有人","小心点","掩护我","冲不冲",
        "往哪走","你累吗","你饿吗","你会疼吗","你怕死吗","你怎么不说话","说句话",
        "这图你熟吗","刚才那波怎么样","我该换枪吗","狙好用还是步枪好用","等我一下",
        "我掉线了","我卡了","别乱跑","回来","你站住"
    };
    public static void main(String[] a) throws Exception {
        TcbTokenizer tk = TcbTokenizer.load(Path.of("../out/vocab.json"));
        TinyLm m = TinyLm.load(Path.of("../out/sft_v16_int8.tcbw"));
        TcbSampler s = new TcbSampler(m, tk, 64, 0xC0FFEEL);
        TcbCommandMask mask = new TcbCommandMask(tk);
        int tot = 0; int fill = 0;
        String[] F = {"我跟你讲","你看着办","其实","反正","说真的","话说","讲道理","那个","诶","你说呢","不着急","你放心","别急"};
        for (String q : QS) {
            int[] p = tk.encode("<bos><user>" + q + "<sep><assistant>");
            TcbSampler.Result r = s.generate(p, 0, 64, false, 24, 0.45f, false, mask);
            String t = tk.decode(java.util.Arrays.copyOf(r.ids, r.count), false);
            String rep = t.split("<sep>")[0];
            tot += rep.length();
            int f = 0;
            for (String x : F) if (rep.contains(x)) f++;
            fill += f;
            System.out.printf("%-12s | %2d字 f=%d | %s%n", q, rep.length(), f, t);
        }
        System.out.printf("%n平均 %.1f 字，平均填充词 %.2f 个%n", tot / (double) QS.length, fill / (double) QS.length);
    }
    private Probe2() {}
}
