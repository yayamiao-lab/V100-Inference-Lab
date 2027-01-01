# Agnes 3.1 Flash 在混合立方体 NVLink 上的实测

[返回实验仓](../README.md) · [逐层数据](layers.csv) · [张量指纹](measured.csv) · [位宽](bits.json) · [逐请求用量](full-requests.csv) · [QSA 对照](selector.csv)

从本仓根目录运行 `python3 -IB agnes/verify.py` 即可复算。Python 3.10 以上，仅标准库。这一步核对已发布的记录，不会下载权重，也不会重新计算权重摘要。

大整数计数以千分位字符串保存，解析时移除逗号。逐张量统计量和逐请求耗时的长小数按七位有效数字展示，张量摘要保持原值。

## 重复层如何处理

权重为 [Agnes 3.1 Flash](https://huggingface.co/Agnes-AI/Agnes-3.1-Flash/tree/1dee682a8f3fd044fe6fc58c4306cb39124db1e5) 和 [Qwen4 35B A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)。层号从零开始。

| Agnes | Qwen4 对齐位置 | 证据 |
|---|---|---|
| 0–15 | 0–15 | 顺序对应 |
| 16–19、20–23、24–27 | 16–19 | Agnes 内部以第一组为基准，后两组 192/192 张量 SHA-256 一致，共 6,799,051,392 个 BF16 元素 |
| 28–47 | 20–39 | 同层号硬对齐的 A20–39 与 Q20–39 对照为 0/480 |

相邻块负对照为 0/192。按上述关系跨模型比较，1,658 个张量里 658 个完全相同，路由专家为 0/96。文件可以证明重复存储，不能确定训练时是否绑定了参数。实际保持 48 层前向和各层独立状态，核验内容后仅复用路由专家。节约约 3.375 GiB，每张卡 TP2 约 1,728 MiB、TP4 约 864 MiB。不能据此省掉八次层计算。

## 从 BF16 生成混合 NVFP4

Linux x86-64，AVX2、OpenMP、G++ 和 Python 3.11。先取得上面的固定 Agnes 快照，使用单独的输出目录。只测试转换器时无需模型。

```bash
bash agnes/mse/build.sh --test
python3 -IB agnes/mse/check.py
python3 -IB agnes/mse/convert_mse.py --src "$AGNES_BF16" --out "$AGNES_NVFP4" --threads 6
```

[转换器](quant/convert.py)核对配置与权重索引，按分片写入结果。中断续跑需要保留输出目录中的 .rtn 状态。不同量化方案必须用不同目录。输入权重、模型许可与使用条件由原发布方提供。生成的是通用分片，两个推理引擎仍要分别打包。

[误差选择器](mse/mse.cpp)在 K16 块上比较参考及邻近 E4M3 尺度，FP32 重建后用 FP64 比较平方误差。未做激活校准。每项位宽按含尺度的张量净字节数 × 8 ÷ 原始元素数计算。

| 部分 | bit/元素 | 存储 |
|---|---:|---|
| 主干路由专家 | 4.500061 | E2M1 + 块尺度与标量 |
| 路由器、共享专家、共享门控 | 16 | BF16 |
| PLE n-gram 表 | 8.000000 | E4M3 + 一个 FP32 乘数 |
| QSA 索引器、其余注意力、MTP、视觉 | 16 | BF16 |
| 85 片完整检查点 | 6.437782 | 47.682 GiB 净载荷，含整数缓冲区 |

## 速度、等待时间与失败样例

四张 V100 SXM2 32 GB，单路，150 W/卡，700 MHz 上限，负载实测 697 MHz，MTP3、INT8 KV、CUDA Graph。双卡使用 NV2 对。[短请求](clocks.csv)每组 12 条，32,768 上下文、关闭思考和前缀复用。首正文为独立的 12 题 xhigh 采样中位数。最长预填取单条 917,376 token 合成检索。三列使用不同工作负载。

| 引擎 | 短请求解码 tok/s | 首正文 s | 最长预填 s | 三种长度检索合计 |
|---|---:|---:|---:|---:|
| 1CatRT TP2 | 144.24 | 39.315 | 451.08 | 6/9 |
| 1CatRT TP4 | 204.62 | 28.445 | 182.04 | 6/9 |
| NInfer TP2 | 73.50 | 98.083 | 1,503.67 | 7/9 |
| NInfer TP4 | 133.64 | 46.094 | 1,049.03 | 9/9 |

完整请求使用 1,048,576 位置，输出上限 131,072，其中思考至多 65,536。预留全部输出时输入最多 917,504。采样为温度 1、top-p 0.95、top-k 20、种子 2027。开关思考各 12 题 × 四种配置，采样自然完成 93/96，贪心 87/96。部分输出陷入重复或触及上限，保留在统计里。完成率不代表正确率。检索每档只有一张表、三个目标，无法据此断言引擎的普遍准确率。

## 为什么双卡预填慢

独立的较早实验在约 1,245 MHz 进行。固定相同打分、KV 和注意力，仅在全驻留 TP2 宽预填中改用带页表的精确选组。32,644 token、MTP3 的三次中位数从 58.460 秒降到 10.626 秒。逐索引审计覆盖 586,848 行，每行 2,051 个整数，全部相同。另有 152 对无审计请求的可见结果、长度及结束方式匹配。该结论只覆盖 Agnes 实验版本，不能推断短解码、其他模型或新版上游也有 5.50 倍收益。

## 在当前上游独立复现选组耗时

[算子程序](selector_bench.cpp) · [126 组配对记录](selector_bench.csv) · [Firefly 固定版本](https://github.com/tuxKOH/firefly/tree/64ae6b844a1819c8d297253f327f19af0e543f34)

单张 V100，700 MHz 上限，CUDA 12.9.86，GCC 13.3，使用上述版本的 grouped_sparse_index.cu。单独链接已有 7900d6c 的核心运行库。设置 FIRE 指向上游源目录、CORE 指向 libninfer_core.a、CUDA 指向 CUDA 工具链。在本目录执行以下命令，GPU 需空闲。程序只用合成输入。

```bash
"$CUDA/bin/nvcc" -std=c++20 -ccbin g++-13 -O3 -arch=sm_70 -DNINFER_VOLTA_BUILD=1 -I"$FIRE/include" -I"$FIRE/src" -I"$FIRE/third_party" --expt-relaxed-constexpr -c "$FIRE/src/ops/launcher/grouped_sparse_index.cu" -o grouped.o
g++-13 -std=gnu++20 -O2 -I"$FIRE/include" -I"$FIRE/src" -isystem "$CUDA/include" selector_bench.cpp grouped.o "$CORE" -L"$CUDA/lib64" -Wl,-rpath,"$CUDA/lib64" -lcudart -lcuda -o bench
CUDA_VISIBLE_DEVICES=0 ./bench > local-results.csv
```

每种形状先分别预热，再交替顺序测六对。每对使用相同的 FP32 分数、连续位置和逆序完整页表，逐元素比较两种选择器。总共核对 100,613,856 个索引，含重复运行。每次处理 1,024 行时，2,048 组为 0.321 → 0.326 ms，2,049 组为 37.064 → 1.560 ms，8,161 组为 205.266 → 1.628 ms。CUDA 事件时间不含打分、注意力与端到端生成。低于切换阈值没有收益。

引擎对应 [Firefly fork](https://github.com/yayamiao-lab/firefly-HybridCube-NVLink) 和 [1CatRT fork](https://github.com/yayamiao-lab/1CatRT-HybridCube-NVLink)。各自遵循上游许可。本目录不包含引擎源码、模型分片、服务日志或用户对话。
