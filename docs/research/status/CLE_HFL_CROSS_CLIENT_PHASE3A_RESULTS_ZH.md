# CLE-HFL Phase 3A · Seed 1 三臂训练验收与内部 Dev 评价中止报告

2026-12-12（北京时间） · `exp/tf-saci` · [前瞻协议](CLE_HFL_CROSS_CLIENT_PHASE3A_PROTOCOL_ZH.md) · [冻结配置](../../../experiments/tf_saci/cross_client_phase3a_protocol.json)

**训练验收 PASS，整体判定 TECHNICAL_HOLD。** M0、M1、M2 均完成 40 轮，36 份权重通过严格加载。本地正式评价在 M0 C0 的 Grid 视图触发 GPU 温度保护后退出。12 个模型中完成全部视图的数量为 0。没有可用于比较的 Seed 1 三臂结果，尚不能判断 M2 能否复现 Seed 0 收益。保留全部训练资产，无须重训。

## 1. 三臂训练与配对证据

冻结源码 `22c502d2292bafed78b67510bec8e4ab3577ccd9`。Moderate CLE-v2 Map2，训练种子 1，分区种子 0，绑定种子 2，γ=.9、α=1、ρ=.5。C0–C3 分别使用 ResNet10、ResNet12、ShuffleNet 和 MobileNetV2。原 AsymHFL-val、Adam、每端每轮私有 64×64、公共每轮 4×128。M0 用 ERM，M1 用对齐单端 SSA，M2 用跨端均值残差与图投影。M1/M2 使用八份冻结缓存和 λ=.5 的 PoE。

| 账号及臂 | 入口到打包前 GPU 小时 | 恢复包 SHA-256 |
| --- | ---: | --- |
| yundan · M0 | 2.0320 | `20001f393139c0af031d254cb942707572edad83eea3ba0d6f226adafdebf251` |
| suying · M1 | 3.8703 | `afa70f2b171a241baace7344f91c68ffd57631e209f7300059f0129577d49526` |
| chujiu · M2 | 3.9041 | `c54233e13db0df8c657d6ecdff81a21cc441191554b28b1134ff1aa07af07f5f` |

三份成功回执合计 **9.8064 GPU 小时**，高于预估的 6–7 小时，记录内各臂低于 6 小时且合计低于 18 小时。该计时不含打包上传、此前中断尝试及其他平台开销，不能据此核定完整账单。三臂均为 Tesla V100S-PCIE-32GB、Ubuntu 22.04、驱动 570.124.06、Python 3.10.13、PyTorch 2.1.0+cu118、torchvision 0.16.0+cu118、CUDA 11.8、cuDNN 8700。除 GPU UUID 外所有回传环境字段一致，包括 Python 包清单摘要。

- 三份恢复包 SHA-256 与外部 STATUS 一致。内部完成回执、实际计算记录、逐字段运行配置、输入包、初始化、偏置及源码锁与预检或对应冻结构造一致。各臂日志连续覆盖 000–039，metrics 各 40 行且 avg_acc 栏为空。未读取封存数据。
- 每臂 20/30/40 轮各四份权重，逐份核对哈希、浮点 FP32 有限性、模型结构并在 CPU 严格加载。20、30 轮仅验收，未做推理。
- 三臂的九组配对文件摘要逐项相同。加载后四端初始化、160 条私有首批图像与标签轨迹、全部私有采样行序摘要、首批行及源图标签摘要、前四个公共批次和各端首个 audit 批次均另与 CPU 预检核对。三臂之间比较了全部 160 条公共批次及各端 240 条 audit 批次。首批图像指纹不能证明每个后续增广像素逐一相同。未强制教师资格或模型输出相同。
- 每臂 160 条曝光记录各 4,096 次，合计 655,360 次，每端 163,840 次。每臂反向回执为 160×64=10,240 次，每端 2,560 次。实际私有、公共、路由和其他主模型前向依次为 10,240、1,280、960、0。

## 2. 本机保护退出与断点

沿用 RTX 3050 Laptop 4 GiB、PyTorch 2.8.0+cu126、CUDA 12.6、cuDNN 91002、FP32、关闭 TF32、确定性计算和 batch 64。原 Dev 清单与文件校验通过，1,000 张源图，每类 100 张，15 个算子，Grid 严重度 3。串行加载第 40 轮模型，用 inference_mode 和 eval 按批处理，分视图落盘。CPU 统计必须在 GPU 进程退出且完整推理回执通过后单独运行。

| 本次采样 | 观测 |
| --- | --- |
| 物理内存 | 初查 75.4%，发起前 71.3%，进程护栏基线 74.5%，峰值 78.8%，最少可用 3,413.5 MiB |
| Python RSS 与系统提交 | RSS 峰值 1,218.8 MiB，提交峰值 16,953.3 / 26,874.6 MiB |
| GPU | 专用显存占用采样峰值约 1,242 MiB，PyTorch 预留峰值 432 MiB，温度采样 50→82→87°C |
| 监控覆盖 | 32 条记录，护栏计时约 20.1 秒。共享显存及 CPU 温度无读数 |

M1 四端各在三种视图的前两个批次做有限性与稳定性检查，均返回。测试结束时物理内存已达 78.2%，超过 75% 目标，低于 80% 暂停线。测试耗时约 5.8 秒，短于 8 秒设备重新采样间隔，不能凭测试期间的 50°C 认定持续推理热稳定。

10:08:08 记录到 87°C，达到 [资源保护器](../../../fedprime/utils/eval_resume.py) 的 ≥83°C 暂停条件。最后四条记录在约三秒内复用同一温度采样，10:08:11 保护器抛出 `MemoryError: Evaluation resource limit at m0 C0 grid`。物理内存、可用量、提交内存和显存余量均未触发各自阈值。异常类型为通用资源保护异常，本次没有内存耗尽证据。退出后单次查询 GPU 回落至 59°C。未由此推断历史黑屏原因，也未重启推理或修改保护条件。

- **已验证 2/36 个模型视图**。M0 C0 的 Clean 1,000 项、Balanced Corrupted 15,000 项已核对回执、文件哈希、模型及数据指纹、形状和布尔类型。仅保留断点，不用作科学结论。
- M0 C0 Grid 留有预分配数组，缺完成回执，不计入完成量。小规模测试没有写入正式预测。未生成 `INFERENCE_RUN.json`。保留原文件，后续同环境恢复时重验身份，只复用通过验收的视图。
- CPU 统计未启动，共享源图 Bootstrap 完成 **0/2,000**。M2−M0 的 Gate A、M2−M1 的 Gate B 双路径和逐端保护、Gate C 的 WCCA/CFG、局部 DSA 与两类 Mixed 红旗全部**未判定**。C0/C3、frost、shot_noise、snow、恢复类别与碰撞分层同样缺完整输入。不可解释成 STOP 或无红旗。

## 3. 联合评审用历史参照

以下只引自 [Phase 2B](CLE_HFL_CROSS_CLIENT_PHASE2B_RESULTS_ZH.md) 和 [Stage 5A](CLE_HFL_RECONSTRUCTION_STAGE5A_RESULTS_ZH.md) 内部 Dev。DSA 以原值表示，其余为百分数。历史 A0 不替代本轮严格 M0。

| 训练种子 | 历史方法 | DSA | Clean | Corrupted | Mixed | Grid | WCCA | CFG |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | M1 | .122963 | 50.050 | 39.008 | 44.529 | 39.350 | 13.750 | 27.300 |
| 0 | M2 | .116156 | 52.050 | 40.963 | 46.507 | 41.138 | 10.000 | 35.450 |
| 0 | A6 | .111415 | 49.725 | 39.293 | 44.509 | 39.835 | 10.500 | 29.950 |
| 0 | A8 | .078596 | 49.550 | 39.670 | 44.610 | 40.198 | 6.000 | 31.425 |
| 0 | PEW+BER | .092757 | 45.600 | 37.458 | 41.529 | 37.795 | 3.250 | 30.000 |
| 1 | A6 | .100327 | 51.200 | 40.828 | 46.014 | 41.138 | 7.250 | 28.075 |
| 1 | A8 | .082368 | 50.400 | 40.272 | 45.336 | 40.558 | 8.250 | 26.875 |
| 1 | PEW+BER | .093045 | 44.375 | 36.463 | 40.419 | 36.607 | 8.000 | 31.000 |

Seed 0 的 M2 相对 M1，DSA −.006807，Clean +2.000 pp，Mixed +1.978 pp，同时 WCCA −3.750 pp、CFG +8.150 pp。与同种子的 A6、A8、PEW+BER 相比，M2 的 Clean 和 Mixed 更高，DSA 也更高。**Seed 1 M2 尚无可比结果**，效用优势、去偏差距与尾部代价能否跨种子重现仍未知。保留 Phase 2B SCREENING_PASS、A6/A8 STOP、Phase 1 HOLD、所有历史判定及 PEW+BER、A8 保底身份。维持 HOLD_DEV_PROVENANCE。

## 4. 待授权的统一评价迁移方案

建议先由作者与联合评审决定是否批准 **OpenI 仅推理**。本轮未上传、未创建任务，也未授权额外算力。

1. 经授权后，仅准备私有的冻结内部 Dev、12 份终点权重、验收指纹及评价所需映射。保持源图、算子、严重度、顺序、归一化、FP32、TF32 关闭和 batch 64。隔离训练入口和封存数据。先确认云端驱动与 PyTorch/CUDA 兼容并记录版本。
2. 先做桥接。用本地已验收的 M0 C0 两个视图逐项比对正确性。二者缺少 Grid 概率，单靠这一步不能确认 DSA 等价。若另获授权，可用历史 Seed 0 同架构的已存终点权重与完整预测作桥接，逐项比较概率、类别、DSA、各指标及判定。不得无授权追加历史推理。无法建立可比性或差异可能影响判定时维持技术 HOLD。
3. 桥接通过后在同一环境统一计算三臂全部视图，不混拼不同设备预测。回传预测与回执后，独立 CPU 进程按原源图随机流（seed 20261201）和 64 次一块完成 2,000 次配对 Bootstrap。按未舍入值执行冻结 Gate A/B/C 与红旗，区间只解释固定权重下的评价源图不确定性。

## 5. 本地复核索引

主工作区为 `C:/Users/asus/Desktop/FedPRIME-D2C/`。相对该目录保存以下制品。

- 原件在 `outputs/openi_downloads/tf_saci_cross_client_phase3a_20261211/{m0,m1,m2}/`，各有 `tf_saci_phase3a_{arm}_s1_` 开头的 recovery_outputs.tar.gz、STATUS.json、TRAIN.log。
- 证据目录为 `local_runs/tf_saci_cross_client_phase3a_20261211/`。预检为 `PHASE3A_CPU_PREFLIGHT.json`，训练验收为 `PHASE3A_TRAINING_ACCEPTANCE.json`，后者 SHA-256 为 `1393bac8436e3daf8738bd0456d3cb32099f885277f04e9f709ca263d5571652`，含全部 36 份权重指纹、环境、配对哈希及配置。
- `internal_dev/GPU_TELEMETRY.jsonl` 本次停止时 SHA-256 为 `d0e4350996617b6bbc909ddaa5ea0618a18703357b816160349ace2a900e8536`。断点在 `internal_dev/views/m0/client_0/`。补核脚本 `verify_hold_20261212.py` 和 `PHASE3A_DEV_HOLD_20261212.json` 保存中止时点的完整性检查，后者 SHA-256 为 `f6a016d1707b7593acf52b6a11aae4d353986e6428a9a2d7fa41e0ea9ca51779`。
- 执行环境为 `D:/anaconda3/envs/pytorch/python.exe`，单线程，工作树 `local_runs/tf_saci_worktree`。使用 [回收入口](../../../experiments/tf_saci/cross_client_phase3a_recovery.py) 和 [评价入口](../../../experiments/tf_saci/cross_client_phase3a_evaluate.py)。下列为本次参数记录，`$p` 为证据目录，`$dl` 为原件父目录，`$root` 为主工作区。当前停在保护退出，勿直接重跑。

```powershell
& $py -B -m experiments.tf_saci.cross_client_phase3a_recovery --downloads $dl --preflight "$p\PHASE3A_CPU_PREFLIGHT.json" --output "$p\PHASE3A_TRAINING_ACCEPTANCE.json"
& $py -B -u -m experiments.tf_saci.cross_client_phase3a_evaluate --workspace $root --acceptance "$p\PHASE3A_TRAINING_ACCEPTANCE.json" --output "$p\internal_dev"
```
