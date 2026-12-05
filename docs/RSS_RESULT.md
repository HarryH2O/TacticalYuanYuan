# 推理内核内存与延迟实测（外部 Working Set 采样）

采样方式：`bench/bench_rss.py`，用 `psapi.GetProcessMemoryInfo` 从外部读进程
Working Set。**必须指向真实 JDK 的 `java.exe`**（如 `<JDK 安装目录>\bin\java.exe`），
PATH 上的 `java` 可能只是转发 shim，采样它只能读到约 7 MB。

## 结果（AMD Ryzen 7 9700X，单线程，int8 权重 + Vector API）

| JVM 参数 | 峰值 RSS | 延迟 | 数值校验 |
|---|---|---|---|
| 默认堆（无 `-Xmx`） | **320 MB** | 1.62 ms/token | PASS |
| `-Xmx96m` | **185 MB** | 1.51 ms/token | PASS |
| `-Xmx64m` | **159 MB** | 1.54 ms/token | PASS |
| `-Xmx96m`，标量兜底（不加 `--add-modules jdk.incubator.vector`） | 148 MB | 8.90 ms/token | PASS |

## 结论

1. **默认堆会超 300 MB 红线**（320 MB），因为 JVM 默认最大堆是物理内存的 1/4（32 GB 物理内存 → 8 GB 堆），
   G1 在启动和加载 29.45 MB 权重时会先把堆撑起来。
2. **必须显式设 `-Xmx`**。`-Xmx96m` 时峰值 185 MB，对 300 MB 红线有 **1.6 倍余量**；
   `-Xmx64m` 时 159 MB，仍能跑（权重是 mmap 的，不在堆里）。
3. 标量兜底比 SIMD 慢 5.9 倍（8.90 vs 1.51 ms/token），但内存少 37 MB。
   **游戏内默认应加 `--add-modules jdk.incubator.vector`**，仅当玩家的 JDK 不带该模块时才退回标量。
4. 生成一句 20 token 的回复：SIMD 约 30 ms，标量约 178 ms。意图解析走同一内核，
   但只需跑到 `<cmd>` 段结束（约 12–18 token），约 18–27 ms，满足「毫秒级反应」口径。

## 建议的启动参数

```
-Xmx96m -XX:+UseSerialGC --add-modules jdk.incubator.vector
```

`UseSerialGC` 在 96 MB 堆上比 G1 少一层卡表内存和后台线程。
