# V100 Inference Lab · 混合立方体 NVLink 推理实测

**4 × Tesla V100 SXM2 32 GB · DeepSeek V4.1 Flash 1214 · MiniCPM-o 5.5 · Agnes 3.1 Flash**

[调优方法](docs/tuning.md) · [数据字典与测量边界](docs/measurements.md) · [量化分项表](data/bits.csv) · [公开代码](#代码在哪里) · [Apache-2.0](LICENSE)

A reproducible analysis kit for inference measurements from four V100s. It includes numerical records, test cases and a C++ race reproducer. The Agnes section also provides a CPU quantizer and an optional CUDA selector benchmark. No weights, user content or private service logs are distributed.

## Agnes 3.1 Flash 与 Qwen4 的逐层对照

[实测和复算](agnes/README.md) · [CPU 量化器](agnes/mse/convert_mse.py) · [逐张量证据](agnes/measured.csv) · [双卡 QSA 配对数据](agnes/selector.csv)

Agnes 的第 16–19 层连续出现三次，192 对重复张量逐位相同。保留 48 层计算，只共享重复的路由专家，每个实例节省 3.375 GiB。整模平均 6.438 bit。700 MHz 上限下，1CatRT TP4 在固定短请求中达到 204.62 tok/s。另一次 NInfer TP2 对照中，32,644 token 输入的 MTP3 预填中位数从 58.460 秒降至 10.626 秒。两项测试条件不同。

## 最值得先看什么

| 问题 | 本机实测 | 复算入口 |
| --- | --- | --- |
| DeepSeek 普通解码时间花在哪 | Maya-S 短组 573 步，主干 27.212 ms/步。四卡平均每步归约核 5.433 ms、路由专家 GPU 工作 2.666 ms、DSA 打分 0.341 ms | [时间线](data/segments.csv) · [核时](data/kernels.csv) |
| 为什么开投机有用 | 相同六个短请求从 36.16 到 50.68 tok/s。六对输出摘要均有差异 | [逐请求数据](data/decode.csv) · [提案](data/proposals.csv) |
| 单行专家快两成，整模会快多少 | 早期 FITQ 实现的 6 次交叉启动中，热轮吞吐的配对几何平均增幅为 3.88% | [服务交叉对照](data/hybrid.csv) |
| 量化能否只看包名 | GSQ 的路由专家是 1.4375 bit，保留原生 Engram 后文本平均 3.2769 bit | [组件索引](data/bits.csv) · [存储估算](tools/storage.py) |
| 音画输出按时是否就够 | 早期固定回放有 480 包全部在一秒内。另一批长对话盲测严格联合判对 0/120 | [流式结果](data/streaming.csv) · [模型侧报告](https://github.com/yayamiao-lab/MiniCPM-o-V100/blob/main/docs/mixed-nvlink.md) |

本表对应历史配置。服务、带探针窗口和独立算子各用自己的分母。核时可以有重叠，不能把各行相加，也不能把一次短测推广成所有版本的吞吐。最新移植与回归结果分别记录在两个 fork 的报告中。

## 五分钟内离线复算

只需 Python 3.10+ 标准库。下列命令从仓库根目录运行，最后一条可以直接供其他程序读取。

```sh
git clone https://github.com/yayamiao-lab/V100-Inference-Lab.git
cd V100-Inference-Lab
python -B -m unittest discover -s tests -v
python -B tools/analyze.py decode
python -B tools/analyze.py stages
python -B tools/analyze.py communication
python -B tools/analyze.py ablation
python -B tools/storage.py
python -B tools/analyze.py all --json
```

数据包括 228 条去除预热后的解码请求、4,710 个主干窗口的分组汇总、五种量化的组件统计和多组交叉对照。工具复算这些记录，不会发起推理请求。只看计时请用 `stages`。比较位宽、答题和部署用 `quant`。假设计算单独放在 `synthetic`。

## DeepSeek 1214 分项位宽

下表单位为每个逻辑参数的存储位数。前五行从索引字节数计算。最后两行只替换原生包中的路由专家，属于容量估算。Engram 表列包含尺度。文本列含表，完整列再含草稿和视觉。精确分母、门控投影 W1、下投影 W2 和上投影 W3 见 [bits.csv](data/bits.csv)。

| 格式 | 路由器 | 共享专家 | 路由专家 | Engram 表 | 无表主干 | 含表文本 | 完整平均 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原生 MXFP4 | 16.0062 | 16.0000 | 4.2500 | 8.2500 | 4.4278 | 5.4318 | 5.3819 |
| Maya-S | 32.0000 | 8.5000 | 2.0625 | 8.2500 | 2.1644 | 3.7629 | 3.7452 |
| Maya-M | 32.0000 | 8.5000 | 2.3958 | 8.2500 | 2.4927 | 4.0050 | 3.9826 |
| GSQ | 16.0062 | 5.5000 | 1.4375 | 8.2500 | 1.5052 | 3.2769 | 3.2685 |
| FITQ | 16.0062 | 8.0049 | 2.9422 | 8.2500 | 3.0393 | 4.4080 | 4.9232 |
| NVFP4 块存储估算 | 16.0062 | 16.0000 | 4.5000 | 8.2500 | 4.6741 | 5.6134 | 5.5599 |
| 展开为 FP16 并仅保留展开值 | 16.0062 | 16.0000 | 16.0000 | 8.2500 | 16.0011 | 13.9651 | 13.7506 |

标准一维 NVFP4 每 16 个值共享一个 8 位尺度，另有张量级 FP32 尺度。估算省略全局尺度与对齐填充。[NVIDIA 格式说明](https://developer.nvidia.com/nvfp4) · [复算脚本](tools/storage.py)

按块反量化到 FP16 时，只需再计算同时存活的临时块。完整保留量化与展开两份时，路由专家约占 20.5 bit/参数。表内 BPW 不能直接换成 HBM 峰值。以保留原生 FP8 表的这批配置为例，仅 Engram 表就有 202.758 GB，超过四卡合计显存，必须单独规划主存或分层读取。

## 代码在哪里

- [Agnes 转换、复算和可选 CUDA 基准](agnes/README.md) 对应 [Firefly](https://github.com/yayamiao-lab/firefly-HybridCube-NVLink) 与 [1CatRT](https://github.com/yayamiao-lab/1CatRT-HybridCube-NVLink)。
- [project-maya-HybridCube-NVLink](https://github.com/yayamiao-lab/project-maya-HybridCube-NVLink) 是 [mw00/project-maya](https://github.com/mw00/project-maya) 的 fork。默认分支包含 FITQ 装载、旋转与槽位修复，AVX2、Volta 单行专家和短序列全选路径。[调优报告](https://github.com/yayamiao-lab/project-maya-HybridCube-NVLink/blob/main/docs/mixed-nvlink.md)
- [MiniCPM-o-V100](https://github.com/yayamiao-lab/MiniCPM-o-V100) 是 [OpenBMB/MiniCPM-o](https://github.com/OpenBMB/MiniCPM-o) 的 fork。默认分支包含十步语音缓存和分组注意力的独立示例及测试。[调优报告](https://github.com/yayamiao-lab/MiniCPM-o-V100/blob/main/docs/mixed-nvlink.md)

本仓是独立分析工具和报告。各 fork 保留上游许可。模型、第三方代码和模型使用条件分别以对应发布者说明为准。
