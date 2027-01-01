# 四张 V100 的推理解码测量

这套数据支持从公开的数值记录复算统计量。它不包含权重、请求正文、音视频、逐核活动流或生成结果。离线复算可以检验分组、计数、时间和比值，无法恢复原请求、重新判题或复现 GPU 调度。

在仓库根目录运行，使用 Python 3.10 或更高版本的标准库。

```sh
python -B "tools/analyze.py" decode
python -B "tools/analyze.py" stages
python -B "tools/analyze.py" communication
python -B "tools/analyze.py" ablation
python -B "tools/analyze.py" synthetic
python -B "tools/analyze.py" quant
python -B "tools/analyze.py" controls
python -B "tools/analyze.py" all --json
python -B -m unittest discover -s "tests" -p "test_analyze.py" -v
```

## 先看服务，再看主干

DeepSeek V4.1 Flash 1214 的解码实验使用 Maya 1.2.45，四张 Tesla V100 SXM2 32 GB，单请求 TP4，每卡限功率 150 W，温度 0，关闭思考。S 和 GSQ 使用相同的 P2P 归约策略以及原生 FP8 Engram 表。GSQ 的主干路由专家全驻显存，S 有部分专家走主机路径。两个包的位宽和内核也不同。下文所有结果都属于这批历史配置，未在新版本上复测。

**原版短组**中，开启默认提案后 S 从 36.16 升至 50.68 tok/s，增幅 40.16%，每个输出的生成时间下降 28.65%。六对同位置回答均有变化。这个量级说明值得检查提案策略，无法据此推断同一 token 轨迹或相同质量下的收益。

**实际 32,000 输入**时，S 关闭提案的原版两次合计 38.47 tok/s。没有同批开启提案的原版长输入记录。不要拿带探针的结果补齐这个对照。在有活动跟踪的 S 普通步中，短组到 32,000 输入，每卡打分约增加 0.001 ms，筛选增加 1.510 ms，稀疏注意力增加 1.692 ms。与此同时归约核时下降约 2.386 ms。整步变化会掩盖局部开销，长度、内容、顺序和驻留状态在这组数据中无法独立控制。

### 请求和计时

- [decode.csv](../data/decode.csv) 收录 26 个实验臂的 228 条非预热请求。各臂先预热三条。已排除一个存在不完整跟踪窗口的早期试采。主键为 `case, bucket, sample`。短组按中、代码、英各两轮，输入依次为 33、32、32。数字档按实际输入分组，包含合成长上下文和三个筛选边界附近的短序列。长度以 `fresh + cached` 复核。每档两次，第二次可能复用前缀。CLI 的 fresh 和 cached 均为组内总数。context 是容量。
- case 依次标明包、提案开关、批次和探针。off 保留草稿权重并关闭两种提案，on 使用 DSpark 和后缀提案。short、sweep、probe、contrast、tune 分别代表短测、长度阶梯、专项计时、受控对照和置信门槛试验。threshold75、55、52 的单候选和累计门槛分别为 0.7/0.5、0.5/0.5、0.5/0.2。调参组缺少独立质量检验。
- stock 是原版，phase 为主机分段，cuda 采集 CUPTI 活动，marks 抽取 CUDA 事件，spin 用设备时间戳，lane 记录 CPU 专家，laneprobe 还采集 GPU 活动。traced 指这一条请求有 GPU 活动跟踪。探针会影响执行。比较服务时优先限定同批 stock，不应把不同批次的均值差当成探针成本。
- 解码吞吐为 1000 × 总输出数 / 总 decode_ms。每输出耗时为总毫秒 / 总输出数。两者的相对变化均以原基准为分母。引擎生成时间包括首采样，预填充 prefill_ms 单列。客户端 wall_ms 包含预填充和交互，不含引擎启动。接受率为总 accepted / 总 offered，无提案时显示 n/a 或 JSON null。

### 主机与验证

[host.csv](../data/host.csv) 的每条记录与 decode 同键，stock 没有分段。step、verify、draft 加上 lookup、extend、sample、other 合计为主机计时。各项以 ms 保存，CLI 按全部输出分摊。主机和引擎读钟边界及取整不同，本批逐条最大差约 0.122 ms。测试使用 0.15 ms 容差，只适用于此快照。

[widths.csv](../data/widths.csv) 按实验臂、实际长度档和主干行数汇总，宽度 1 为普通步，其余为验证。每请求首个输出直接采样，余下 191 个由主干窗口交付。本批满足 emitted = windows + accepted。main_ms 是主干总时长，total_ms 含当轮起草和控制。主干每轮耗时除以 windows，每交付耗时除以 emitted。事件探针中还有一个 16 行窗口，只交付两个 token，不能把宽度当作实际输出数。

[proposals.csv](../data/proposals.csv) 只覆盖有分支记录的批次。zero_step 是起草后无候选，cooldown 是暂停起草，lookup 用后缀，limit_step 为余量不足，positive 为有候选的分支。短组 S 主机计时版接受 413/458 个提案，但 482 次起草中有 248 次没有送出候选。高接受率只描述进入验证的候选。另见 [cpu.csv](../data/cpu.csv)，hits 按送到 CPU 的逻辑专家槽位计，compute_ms 在服务线程的 service_ms 内，可能与 GPU 活动重叠。

## 时间线与通信

[segments.csv](../data/segments.csv) 覆盖 30 个分组、4,710 个主干窗口。短测和长度阶梯只取 traced 子集，每臂短组三条，每个长档一条。按每卡两道 All-Reduce 结束点将每层分为注意力和 FFN 两段，分别累计 40 层，另记录 front 和 tail。每行 wall_ms 是四卡平均后该段跨窗口的总毫秒。每组四段之和等于 main_ms。main_ms、windows 和 emitted 在组内重复，取一次即可。to_post_ms 是改用后处理终点的替代切法。gap 到 overlap 互斥且加总为 wall_ms，其中 ar_ms 只计仅有归约活动的部分。

[kernels.csv](../data/kernels.csv) 按每卡每窗口计，类别时长以原始活动累加后除以卡数和窗口数。busy_ms 取同卡活动并集。打分、筛选、路由专家、归约和复制可能重叠。核时已在主干之内，验证也会执行这些核。不要把原始核时或四卡时间再次加到主干上。

- [tails.csv](../data/tails.csv) 来自短组普通步复核摘要。按四卡同序号归约的平均核时 ≥ 100 µs 计慢归约。S 有 3,715 / 45,840 道达到阈值，约占次数 8.10%、核时 55%。核时比例用慢归约每步核时除以 kernels 的 allreduce_ms。摘要时长只保留到 0.001 ms，比例是近似值。simultaneous_idle_ms 是四卡同时没有已记录活动的每步均值，受时钟对齐误差影响。
- [ranks.csv](../data/ranks.csv) 记录关闭提案的长度阶梯各逻辑卡累计核时。按窗口数归一后可比较领卡与其余卡的路由、独立等待和归约。另一次 [barriers.csv](../data/barriers.csv) 在同一线程块内计时，单位 µs/CTA，按实际 ctas 加权。peer_barrier 包含到达时间差、轮询及屏障。它占核心段的比例不能解释为纯传输占比。
- [layers.csv](../data/layers.csv) 只含长度阶梯的短组及 32,000 档。先按整层均时选该组最慢层，再按是否在任一卡与同卡至少 1 MiB 主机复制相交分组。层号从零起，各时间为四卡均值跨窗口累计。ar_raw 含重叠，big_union 为大复制并集，ar_and_big 为交集。没有命中的组只保留实际出现的行。S 普通短组第 6 层命中 265 步、未命中 308 步，均值约 2.107 和 0.513 ms。长区间更可能相交，复制可能来自别层，差值不代表停迁移的收益。

## 三项索引消融

GSQ、TP4、容量 8,192、关闭图和提案。五次独立启动依次为原链 idxbase、idxall、idxselect、idxscore、恢复原链 restore。三种干预为累积变更，CLI 分别与首次基准比较。

1. idxscore 跳过打分与块最大值。
2. idxselect 进一步用顺序下标替代全选分支。
3. idxall 再略去打分专用查询与投影，保留压缩 KV、索引键更新和注意力。

[pairs.csv](../data/pairs.csv) 仅保存同一短组位置的输出是否一致。索引各臂均与首次基准比，stock 开启臂与关闭臂比。各索引臂均为六条请求、每条 191 步，先按位置求主干每步时间差，再取均值和极值。idxall 平均节省 0.873 ms/步，恢复基准比首次慢约 0.016 ms/步。仅观测过一组顺序，极值不是置信区间。全选条件为键数不超过 512 且全保留。未检验需要排名的长序列、逐位 logits 一致性或固定轨迹迁移。

### 三组算术对照

`synthetic` 保持实测主机轨迹、交付量和其余工作不变，只把 verify_ms 置零。对 S 开启提案的 short 和 sweep 两批主机短组分别计算，再单独取第一批中两条代码请求（位置 2 和 5）。剩余时间分别为 13.183、10.718、6.813 ms/输出。第三组嵌套在第一组内。这里的 hypothetical_tok_s 是固定轨迹算术结果。没有实际关闭验证，也没有测量这样做对答案、后续提案和路由的影响。

## 五包与独立对照

[bits.csv](../data/bits.csv) 来自五份实际索引。native 为 MXFP4，s、m 为 Maya-S、Maya-M，gsq 为 GSQ，fitq 为修复 W3 的 FITQ。parameters_m 和 bytes_m 以百万为单位，BPW = 8 × bytes_m / parameters_m，十进制 GB = bytes_m / 1000。w1、w3、w2 分别是路由专家的门控、上投影和下投影，包含在 routed 中。FITQ 会共享符号位，分项相加可能重复计数。总量使用各自索引范围的并集。core_no_table 不含两张表，text_with_table 含表，all_indexed 还含草稿和视觉。五包均保留原生 FP8 表及尺度。FITQ 索引的草稿附件与其它包不同，实际服务可另配草稿。索引大小不能换算成常驻显存。没有对未测格式补值。

- 五包服务均为四卡、两个 TP2 组、单并发、容量 32,768。[first_pass.csv](../data/first_pass.csv) 的前三条是首轮短生成，第四条是 1,533 新读检索，CLI 只合并前三条。[exam.csv](../data/exam.csv) 为同一批 80 题的直答和高思考，每次上限 1,024 个输出。不同输出长度、不同运行时及专家放置都会影响吞吐。不要与 TP4 热测拼表求平均。
- [deployment.csv](../data/deployment.csv) 的四卡电量按首题到末题的连续窗口积分，包含题间间隔，排除启动和 CPU。匿名内存为进程组采样峰值。视觉和工具为独立合成任务。[distribution.csv](../data/distribution.csv) 使用固定前文、TP2、关闭草稿及专家缓存。校准和独立集分别有 1,135、2,945 个标签。KL 方向为原生到目标包，单位 nat/token，agreement 为首选一致率。原生包本身也经过量化。
- [hybrid.csv](../data/hybrid.csv) 为独立 FITQ TP4、8K、无草稿及视觉、CPU AVX2 的六次启动。A 为控制程序，B 和 C 在同一程序中切换原 GPU 路径和单行优化。按 A1、B1、C1、C2、B2、A2 顺序测量。对两次 C/B 比值取几何平均。热轮三条各 192 输出，TTFT 为三条中位数，单列检索预填充。session 覆盖 21 请求，warm_wh 只含热轮三条。回答有变化。
- [dispatch.csv](../data/dispatch.csv) 和 [cpu_dispatch.csv](../data/cpu_dispatch.csv) 使用四个固定提示 token 和八步强制解码。前表对比 GPU 模式 0、3 的分组，limit 为自动归约阈值。后表按 CPU 分支列单行、多行和每份参考的整数核验数。分组相同不能证明激活和输出相同。这两表不提供速度。
- [streaming.csv](../data/streaming.csv) 是 MiniCPM-o 5.5 的单独合成盲测，四卡各跑一个 GPTQ 实例。dense 每秒一帧并调整布局，sparse 每四秒一帧使用原布局。off、once、tail 对应原生、等一次、持续等。首声从最后含问题语音的包发出起按播放队列估算，late_answers 超过两秒。24 场重复刺激，严格联合通过 0/120，超期包 44/1,728。仅流式通过不能替代联合判分。

以上均为描述性统计。重复题目、顺序效应、跟踪开销和样本量都限制外推。各 CSV 小数最多六位，摘要精度较低时沿用原精度。复算末位可能有舍入差异。
