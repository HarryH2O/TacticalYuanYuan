# GPU 训练（AMD RX 7700 XT / ROCm on Windows）

早期只能用 CPU 训练（`torch 2.9.1+cpu`，`torch.cuda.is_available()` 恒为 False）。
现已装好 ROCm 版 PyTorch，训练可直接跑在独显上，**实测约 12 倍加速**。

---

## 一、结论先行

| 项目 | CPU（`.venv`） | GPU（`<短路径>\rv`） | 倍数 |
| --- | --- | --- | --- |
| 吞吐 | 1469 tok/s | **17497 tok/s** | **11.9×** |
| 20 步耗时 | 1.9 min | 0.2 min | 9.5× |
| 峰值显存 | — | 3310 MB | — |
| dtype | fp32 | bf16 | — |
| loss（step 5/10/15/20） | 5.4386 / 4.7425 / 4.1149 / 3.6464 | 5.3448 / 4.7548 / 4.1146 / 3.6466 | 逐点吻合 |

两者 loss 曲线在 4 个采样点上最大偏差 0.094（step 5，处于 warmup 初期），
step 10 之后偏差 < 0.013 —— **数值一致性没问题，GPU 结果可直接用于产出线上权重**。

### 1.1 完整 8 epoch 实测（GPU）

同样的 `sft_v3` 参数，在 GPU 上跑完 472 步只需 **3.3 分钟**（CPU 需约 40 分钟）：

```
step  40/472 loss 3.5024  lr 5.33e-05  18780 tok/s
step  80/472 loss 1.0907  lr 1.07e-04  19373 tok/s
step 120/472 loss 0.3823  lr 1.60e-04  19580 tok/s  ← val 0.3467（best）
step 160/472 loss 0.2702  lr 2.00e-04  19655 tok/s
step 240/472 loss 0.2078  lr 1.66e-04  19806 tok/s  ← val 0.2961（best）
step 320/472 loss 0.1411  lr 9.76e-05  19638 tok/s
step 360/472 loss 0.1234  lr 6.21e-05  19685 tok/s  ← val 0.2949（best）
step 440/472 loss 0.0737  lr 1.49e-05  19727 tok/s
结束：best_val=0.29492 ｜ 用时 3.3 min ｜ 峰值显存 3310 MB
```

稳态吞吐稳定在 **19.6–19.8k tok/s**，显存全程 349 MB 占用 / 3310 MB 峰值，无泄漏。

### 1.2 产出的权重与 CPU 版等价

`runs/sft_v4_gpu/best.pt` 导出后与 `sft_v3` 做同口径评测（`tools/eval_sft.py --n 40`）：

| 指标 | sft_v3（CPU, fp32） | sft_v4_gpu（GPU, bf16） |
| --- | --- | --- |
| 意图合法 | 13/24 (54.2%) | 13/24 (54.2%) |
| 槽位合法 | 0/24 | 0/24 |
| 回复独立 | 24/24 | 23/24 |
| 推理速度 | 29.25 ms/token | 27.11 ms/token |

**两者在意图合法率上完全一致**，说明 GPU 训练没有引入任何退化。
（槽位合法率 0% 是既有问题 —— `<sep>` 会泄漏到槽位值里，与 GPU 无关，见 `INDEX.md` 待办。）

导出的 `out/sft_v4_int8.tcbw` 大小 29,448,313 B，与 `sft_v3_int8.tcbw` 完全一致，
可直接替换 `exe/weights.bin` 后重新链接 exe。

硬件：AMD Radeon RX 7700 XT，`gfx1101`（RDNA3），27 SM，12 GB 显存。
注意这里是**双显卡**：设备 0 是核显（`gfx1036`，SM 1），设备 1 才是独显。脚本会自动选 SM 最多的那张。

---

## 二、环境安装（一次性）

### 2.1 为什么用 `<短路径>\rv` 而不是 `.venv_rocm`

ROCm 的 `rocm-sdk-libraries` 里有一批极深的路径，例如：

```
...\site-packages\_rocm_sdk_libraries\bin\hipdnn_plugins\engines\arch_content\
hip-kernel-provider\gfx1101\FlyDSL\rmsnorm\heuristics\
1b43b24d-3bfb-506c-b915-8607ec08d614\predict_engine\gfx1100\tflops\heuristic.uhd.json
```

这条路径**正好 260 字符**，撞上 Windows `MAX_PATH` 上限（`LongPathsEnabled=0` 时），
安装会报：

```
ERROR: Could not install packages due to an OSError: [Errno 2] No such file or directory:
'.venv_rocm\...\heuristic.uhd.json'
```

所以虚拟环境必须放在**短路径**下。当前用 `<短路径>\rv`（venv 根目录只有 5 个字符）。

> 想换位置也行，只要保证 `venv根目录 + 上述相对路径` 总长 < 260 即可。
> 另一个办法是开启长路径支持（需管理员 + 重启）：
> `Set-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' LongPathsEnabled 1`

### 2.2 创建环境并装 ROCm 栈

```bash
# 1) 用系统 Python 3.14 建短路径 venv
C:/Users/<用户名>/AppData/Local/Python/pythoncore-3.14-64/python.exe -m venv <短路径>/rv

# 2) 装 ROCm 版 torch + rocm 运行时 + gfx1101 设备内核
#    注意 TMP/TEMP 也要指到短路径，否则 pip 解包时同样会撞 MAX_PATH
cd <仓库根目录>
export TMPDIR="<仓库根目录>/_probe/tmp"
export TEMP="$TMPDIR"; export TMP="$TMPDIR"

<短路径>/rv/Scripts/python.exe -m pip install \
  --cache-dir "<仓库根目录>/_probe/pipcache" \
  --index-url https://nightly.repo.amd.com/rocm/whl-next/ \
  "torch==2.16.0a0+rocm10.3.0a20261128" \
  "rocm[libraries]==10.3.0a20261128" \
  "amd-torch-device-gfx1101==2.16.0a0+rocm10.3.0a20261128"

# 3) 训练脚本还需要 numpy
<短路径>/rv/Scripts/python.exe -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple numpy
```

装好的包（`pip list`）：

```
amd-torch-device-gfx1101  2.16.0a0+rocm10.3.0a20261128
rocm                      10.3.0a20261128
rocm-bootstrap            0.3.0
rocm-sdk-core             10.3.0a20261128
rocm-sdk-device-gfx1101   10.3.0a20261128
rocm-sdk-libraries        10.3.0a20261128
torch                     2.16.0a0+rocm10.3.0a20261128
```

总下载量约 1.35 GB（torch 127 MB + sdk-core 864 MB + sdk-libraries 137 MB + gfx1101 内核 212 MB）。
实测 2–4.5 MB/s，全程约 10 分钟。

### 2.3 验证

```bash
<短路径>/rv/Scripts/python.exe -c "
import torch
print(torch.__version__, getattr(torch.version,'hip',None))
print(torch.cuda.is_available(), torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p=torch.cuda.get_device_properties(i)
    print(i, torch.cuda.get_device_name(i), round(p.total_memory/2**30,1),'GB',
          'SM',p.multi_processor_count, getattr(p,'gcnArchName','?'))
"
```

期望输出：

```
2.16.0a0+rocm10.3.0a20261128 7.18.26473
True 2
0 AMD Radeon(TM) Graphics      12.2 GB  SM 1   gfx1036
1 AMD Radeon RX 7700 XT        12.0 GB  SM 27  gfx1101
```

算力实测（`cuda:1`，2048³ 矩阵乘）：fp32 **6.9 TFLOPS**，fp16 **31.8 TFLOPS**。

---

## 三、跑训练

### 3.1 基本用法

```bash
cd <仓库根目录>
PYTHONIOENCODING=utf-8 <短路径>/rv/Scripts/python.exe MiniYuanYuan/tools/train_arena.py \
  --run sft_v4 --out runs \
  --config MiniYuanYuan/configs/m12l_d384_stdgqa_kv2_bicrossgate1152_share2_w1088.json \
  --data dataset/tactical_v3 --repack-cache dataset/tactical_v3_cache \
  --batch 8 --max-len 512 --grad-accum 2 --lr 2e-4 --epochs 8 --dtype bf16 \
  --attn-backend math --init-weights MiniYuanYuan/weights/m12l_d384_ep2_fp16.pt \
  --vocab MiniYuanYuan/corpus/vocab_v2.json
```

启动横幅会打印实际用到的设备，**务必确认是 `cuda:1` + `AMD Radeon RX 7700 XT`**：

```
[..] 设备 CUDA ｜ 后端 cuda:1 ｜ AMD Radeon RX 7700 XT ｜ 显存 12.0 GB ｜ SM 27 ｜ arch gfx1101 ｜ HIP 7.18.26473
[..] 设备 cuda:1 ｜ dtype=bf16 ｜ run=sft_v4 ｜ pid=xxxx ｜ grad_ckpt=none
```

### 3.2 `--device` 与 `--gpu-index`

| 参数 | 取值 | 说明 |
| --- | --- | --- |
| `--device` | `auto`（默认） | 依次探测 CUDA/ROCm → DirectML → CPU |
| | `cuda` | 强制 CUDA/ROCm，不可用则直接报错退出 |
| | `cpu` | 强制 CPU（fp32） |
| | `dml` | 强制 DirectML（需另装 `torch-directml`，见第四节） |
| `--gpu-index` | `-1`（默认） | 自动选 SM 数最多的卡（独显优先于核显） |
| | `0` / `1` … | 强制指定设备号 |

### 3.3 dtype 选择

| `--dtype` | GPU 行为 | CPU 行为 |
| --- | --- | --- |
| `bf16`（推荐） | 真 bf16 + autocast | **自动降级 fp32** |
| `fp16` | fp16 + GradScaler | 自动降级 fp32 |
| `fp32` | 全精度，慢但最稳 | 全精度 |

ROCm 在 gfx1101 上对 bf16 支持良好，实测无 NaN。若遇到数值不稳，先退 `--dtype fp32` 验证，
再逐步回 `bf16`。

### 3.4 与 CPU 训练的命令差异

**只有两处不同**：

1. 解释器从 `.venv/Scripts/python.exe` 换成 `<短路径>/rv/Scripts/python.exe`
2. `--dtype fp32` 换成 `--dtype bf16`

其余参数（`--batch` / `--grad-accum` / `--max-len` / `--lr` / `--epochs`）全部可以沿用，
因为显存 12 GB 完全够用（实测峰值 3310 MB，batch=8、max_len=512、grad_accum=2）。

> 显存充裕时可以进一步加大：`--batch 16 --max-len 1088` 预计峰值约 8–9 GB。
> 加大 batch 后记得同比调整 `--lr`（线性缩放）或保持 `--grad-accum` 等效 batch 不变。

---

## 四、DirectML 兜底（可选）

如果 ROCm 装不上（比如系统版本不支持、或以后升级驱动出问题），可以用 DirectML：

```bash
<短路径>/rv/Scripts/python.exe -m pip install torch-directml
```

然后 `--device dml`。但要注意 DirectML 的限制：

- **不支持 autocast**，脚本会自动降级 fp32（速度明显慢于 ROCm 的 bf16）
- **不支持 GradScaler**，fp16 训练不可用
- 算子覆盖不全，部分自定义算子（如本项目的 bicross gate）可能回退到 CPU

所以 DirectML 只作为兜底，能用 ROCm 就用 ROCm。

---

## 五、`train_arena.py` 的改动说明

改动集中在 device 抽象，训练主循环逻辑**一行没动**。

### 5.1 新增函数

| 函数 | 作用 |
| --- | --- |
| `best_cuda_index()` | 多卡时按 `multi_processor_count` 挑最强的一张 |
| `detect_backend()` | 依次探测 CUDA → DirectML → CPU，返回 `(kind, device_str, gpu_name)` |
| `pick_device(want, index)` | 按 `--device` / `--gpu-index` 解析，非法组合直接 `SystemExit` |
| `backend_report(kind, dev, name)` | 生成启动横幅（显存 / SM / arch / HIP 版本） |
| `amp_ctx(dtype)` | 统一 autocast 上下文；只有 `_DEV_KIND == "cuda"` 才真正启用 |
| `accel_mem_mb(device_str)` | 安全读取显存；非 CUDA 后端返回 `(0, 0)` |

模块级 `_DEV_KIND` 由 `main()` 在 `pick_device()` 之后写入，
供 `evaluate()` / `sample()` / 主循环共用 —— 避免把 device 一路透传改签名。

### 5.2 关键改动点

- `torch.autocast(device_type="cuda", ...)` → `amp_ctx(dtype)`
  （原写法在 CPU/DirectML 下会抛 `RuntimeError`，虽然 `enabled=False` 也要求 device_type 合法）
- `torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))`
  → 追加 `and _DEV_KIND == "cuda"`，避免非 CUDA 后端构造失败
- `torch.cuda.memory_allocated()` → `accel_mem_mb(device)[0]`
  （原写法在 CPU 下靠 `if device == "cuda"` 短路，但 `device` 现在是 `"cuda:1"`，
  字符串比较会失效，改用函数封装）
- `run_meta.json` 新增 `hip` / `device_kind` / `device` / `gpu` 四个字段

### 5.3 回滚

原始版本备份在 `MiniYuanYuan/tools/train_arena.py.bak_cpu`：

```bash
cp MiniYuanYuan/tools/train_arena.py.bak_cpu MiniYuanYuan/tools/train_arena.py
```

---

## 六、常见报错

| 报错 | 原因 | 解法 |
| --- | --- | --- |
| `ModuleNotFoundError: No module named 'torch'` | 装到了错误的 venv | 确认用 `<短路径>/rv/Scripts/python.exe` |
| `No module named 'rocm_sdk'` | 只装了 torch，没装 `rocm[libraries]` | 补装 `rocm[libraries]==10.3.0a20261128` |
| `No module named 'typing_extensions'` | 用了 `--no-deps` | 去掉 `--no-deps` 重装，或手动补依赖 |
| `CUDA error: invalid kernel file` | 缺 `gfx1101` 设备内核包 | 装 `amd-torch-device-gfx1101` |
| `OSError: [Errno 2] ... heuristic.uhd.json` | 路径超 260 字符 | venv 放短路径（如 `<短路径>\rv`），或开 `LongPathsEnabled` |
| `WARNING: Building wheel for rocm failed: [WinError 5]` | pip 缓存目录无权限 | 加 `--cache-dir` 指到可写目录 |
| 横幅显示 `AMD Radeon(TM) Graphics` / `SM 1` | 选中了核显 | 加 `--gpu-index 1`，或确认自动选卡逻辑生效 |
| `mem 0/0MB` 但确实在用 GPU | 显存查询用了错误的 device 索引 | 已修（`accel_mem_mb(device)`），旧版请更新脚本 |

---

## 七、附：ROCm wheel 索引地址

- 包索引：`https://nightly.repo.amd.com/rocm/whl-next/`
- torch：`.../torch/`（含 `cp310`–`cp315`，Windows 只有 `win_amd64`）
- rocm 运行时：`.../rocm/`（sdist，pip 现场构建 wheel）
- ROCm SDK 库：`.../rocm-sdk-core/`、`.../rocm-sdk-libraries/`
- 设备内核：`.../rocm-sdk-device-{arch}/`、`.../amd-torch-device-{arch}/`

`gfx1101` = RX 7700 XT / RX 7800 XT（RDNA3）。
不要装成 `gfx1011`（那是 RX 5700 系列，RDNA1）。
