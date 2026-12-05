import com.Harry_H2O.tacticalyuanyuan.llm.*;
import java.nio.file.Path;

public class Dbg {
    public static void main(String[] a) throws Exception {
        TcbTokenizer tk = TcbTokenizer.load(Path.of("../out/vocab.json"));
        TinyLm m = TinyLm.load(Path.of("../out/sft_v16_int8.tcbw"));
        TcbSampler s = new TcbSampler(m, tk, 48, 0xC0FFEEL);
        TcbCommandMask mask = new TcbCommandMask(tk);
        String[] qs = {"东北那边几个人","多远","打他们","我血不多了，掩护我","先退一下","谁还有烟"};
        // warmup
        for (int i=0;i<5;i++) s.generate(tk.encode("<bos><user>去高台<sep><assistant>"), 0, 48, false, 24, 0.45f, false, mask);
        long tMask=0, tPlain=0; int nMask=0, nPlain=0;
        for (int r=0;r<5;r++) for (String q : qs) {
            int[] p = tk.encode("<bos><user>"+q+"<sep><assistant>");
            long t0=System.nanoTime();
            TcbSampler.Result r1 = s.generate(p, 0, 48, false, 24, 0.45f, false, mask);
            tMask += System.nanoTime()-t0; nMask += r1.count;
            long t1=System.nanoTime();
            TcbSampler.Result r2 = s.generate(p, 0, 48, false, 24, 0.45f, false, null);
            tPlain += System.nanoTime()-t1; nPlain += r2.count;
        }
        int samples = 5*qs.length;
        System.out.printf("mask:  %.1f ms/sample, %.2f tok/sample, %.3f ms/tok%n", tMask/1e6/samples, nMask/(double)samples, tMask/1e6/nMask);
        System.out.printf("plain: %.1f ms/sample, %.2f tok/sample, %.3f ms/tok%n", tPlain/1e6/samples, nPlain/(double)samples, tPlain/1e6/nPlain);
    }
}
