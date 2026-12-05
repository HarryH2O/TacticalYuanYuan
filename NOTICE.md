# NOTICE · 署名与许可

本仓库（战术沅沅 / TacticalYuanYuan）是一个**面向游戏 Bot 的微型对话模型**项目：
包含语料、训练脚本、评测工具、量化权重与纯 Java 推理内核。

## 1. 本项目许可

本仓库中的**全部内容** —— 包括源代码、训练脚本、合成语料、模型权重、文档与图表 ——
均采用 **CC BY-NC-SA 4.0**（署名-非商业性使用-相同方式共享 4.0 国际）授权发布。

- 许可全文：[`LICENSE`](LICENSE)
- 在线版本：https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode
- 摘要（非法律文本）：https://creativecommons.org/licenses/by-nc-sa/4.0/

Copyright (c) 2026 Harry_H2O

**你可以**：自由复制、分发、修改，用于个人学习、研究与非商业用途。
**你必须**：① 署名；② 标明是否做了修改；③ 保留许可声明与免责声明；
④ 不得用于商业目的；⑤ 若分发衍生作品，须用**同样的 CC BY-NC-SA 4.0** 授权。

## 2. 基座模型署名

本项目的模型权重是 **MiniYuanYuan** 的衍生作品（SFT 微调 + int8 量化），
在此保留基座的署名与许可声明：

| 项目     | 内容                                             |
|--------|------------------------------------------------|
| 基座名称   | MiniYuanYuan                                   |
| 作者     | **Deng**                                       |
| 原仓库    | https://github.com/deng-cn/MiniYuanYuan        |
| 基座许可   | **CC BY-NC 4.0**（署名-非商业性使用 4.0 国际）             |
| 使用的权重  | `MiniYuanYuan/weights/m12l_d384_ep2_fp16.pt`   |
| 修改说明   | 见第 3 节                                         |

基座许可（CC BY-NC 4.0）**不包含 ShareAlike 条款**；本项目在它的基础上
**采用更严格的 CC BY-NC-SA 4.0**，因此本仓库整体按 BY-NC-SA 4.0 分发。
这不改变基座本身的许可，也不代表基座作者认可本项目。

## 3. 对基座做了什么修改

本项目对 MiniYuanYuan 的修改是**实质性的**，按 CC BY-NC 4.0 第 3(a)(1)(B) 条如实声明：

1. **监督微调（SFT）**：以 `m12l_d384_ep2_fp16.pt` 为初始化权重（`--init-weights`），
   在本项目自建的战术对话语料上训练 8 个 epoch。权重已从基座状态显著改变。
2. **量化**：把 fp16/fp32 权重逐行对称量化为 **int8**，导出为自定义格式
   `out/sft_v16_int8.tcbw`（28.1 MB，123 个张量：int8 72 / f32 51）。
3. **词表**：沿用基座的 `vocab_v2.json`（8302 词），**未改动**。
4. **架构**：沿用基座的 `m12l_d384_stdgqa_kv2_bicrossgate1152_share2_w1088`
   配置（d=384 / 12 层 / 12 头 / 2 KV / i=1152 / 19,713,408 参数），**未改动结构**。
5. **新增**：纯 Java 手写的推理内核（`java/src/main/java/.../llm/`）、
   对话层（`.../core/chat/`）、语料与全部工具链。这些是原创代码，不属于基座。

## 4. 合成语料声明

`corpus/` 下的战术对话语料由**大语言模型批量生成**（教师模型提示词见 `teacher/`），
再经本项目的人工规则校验与冲突裁决（`tools/resolve_conflicts.py`）组装而成。
语料不含任何真实玩家的聊天记录，也不含任何第三方版权文本。

## 5. 与宿主程序的关系

本仓库只提供纯 Java 的 AI 层 API（`llm/` 推理内核 + `core/chat/` 对话层 +
`core/bridge/` 适配接口），**不含任何宿主接线代码**（无事件注册、无聊天钩子、
无配置文件读取）。宿主程序通过实现 `WorldView` / `BehaviorSink` / `LandmarkResolver`
三个接口接入，两边在编译期**零耦合**，宿主自身的许可与本仓库无关。

## 6. 第三方组件

| 组件                 | 许可                               | 用途                   |
|--------------------|----------------------------------|----------------------|
| MiniYuanYuan       | CC BY-NC 4.0                     | 基座权重与训练框架            |
| PyTorch            | BSD-3-Clause                     | 训练与评测（仅开发期依赖，不随仓库分发） |
| NumPy / Matplotlib | BSD-3-Clause / PSF               | 数据打包与图表（仅开发期依赖）      |
| OpenJDK 17         | GPL-2.0 with Classpath Exception | 运行推理内核（不随仓库分发）       |

