# B 组 · 交火协同（约 1200 条）

先读 `teacher/SPEC.md`。本文件只讲 B 组配比。

## 意图配比

| intent          | 目标条数 | 说明                          |
|-----------------|------|-----------------------------|
| `COVER_ME`      | 220  | 掩护我，槽位 `["目标我"]`，多数带低血/少弹前缀 |
| `SUPPRESS`      | 180  | 压住某方向，槽位 `["方位X"]`          |
| `THROW_SMOKE`   | 140  | 扔烟，方位或地点                    |
| `THROW_FLASH`   | 100  | 扔闪                          |
| `THROW_FRAG`    | 130  | 扔雷                          |
| `RESCUE`        | 130  | 救人，槽位 `["目标队友"]`            |
| `RELOAD`        | 110  | 换弹                          |
| `SWITCH_WEAPON` | 90   | 换枪，槽位 `["武器X"]`             |
| `CEASE_FIRE`    | 60   | 停火                          |
| `REFUSE`        | 120  | 没雷/没烟/没那把枪/血低不敢救            |
| `CLARIFY`       | 120  | 方位不明（`往那边扔烟`），槽位 `["方位"]`   |

## B 组重点：交火时说话最短

枪战打起来，玩家打字极短。COVER_ME 的 user 侧大量是 2–5 个字：

```
掩护我
掩护
挡一下
帮我压着
给我挡
救我掩护
```

不要写成 `请为我提供掩护`。reply 侧同样短：`躲我后面` `我压着` `我给你挡着`。

## 投掷物的现实约束（负样本要贴这个）

- 没烟/没闪/没雷 → `REFUSE`，reply 用 `没烟了` `扔完了` `身上没雷`
- 方位不明（`往那边扔个烟`）→ `CLARIFY` + `["方位"]`，reply `哪边` `说个方向`
- 换枪但没那把枪 → `REFUSE`，reply `没狙` `没带` `枪不对`

## 输出

`corpus/raw/B_part01.jsonl` 到 `corpus/raw/B_part12.jsonl`，每份 100 行。

写完跑 `python tools/assemble_corpus.py --batch` 和 `python tools/audit_corpus.py -v corpus/seed/B_firefight.jsonl`。
去重后独立句式占比要 > 92%。
