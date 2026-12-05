import com.Harry_H2O.tacticalyuanyuan.llm.TcbSampler;
import com.Harry_H2O.tacticalyuanyuan.llm.TcbTokenizer;
import com.Harry_H2O.tacticalyuanyuan.llm.TinyLm;

import java.nio.file.Path;

/** 打印分词与原始生成，定位「回复为空」的原因。 */
public final class ChatDebug {

    public static void main(String[] args) throws Exception {
        Path weights = Path.of(args[0]);
        Path vocab = Path.of(args[1]);
        TcbTokenizer tk = TcbTokenizer.load(vocab);
        TinyLm lm = TinyLm.load(weights);
        TcbSampler sampler = new TcbSampler(lm, tk, 48, 0xC0FFEEL);

        System.out.println("eos=" + tk.eosId + " sep=" + tk.sepId + " bos=" + tk.bosId
                + " user=" + tk.userId + " assistant=" + tk.assistantId
                + " space=" + tk.spaceId + " unk=" + tk.unkId);

        for (String p : new String[]{"去高台", "你好", "高台有人吗"}) {
            String prompt = "<bos><user>" + p + "<sep><assistant>";
            int[] ids = tk.encode(prompt);
            StringBuilder sb = new StringBuilder();
            for (int id : ids) {
                sb.append(tk.token(id)).append('|');
            }
            System.out.println("PROMPT " + p);
            System.out.println("  ids=" + sb);

            TcbSampler.Result r = sampler.generate(ids, 48, false, 40, 0.6f, false);
            StringBuilder raw = new StringBuilder();
            for (int i = 0; i < r.count; i++) {
                raw.append(tk.token(r.ids[i])).append('|');
            }
            System.out.println("  raw=" + raw);
            System.out.println("  dec=" + tk.decode(r.ids, false));
        }
        lm.close();
    }

    private ChatDebug() {
    }
}
