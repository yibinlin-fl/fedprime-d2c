# CLE-HFL Phase 2B · OpenI 两臂启动卡

状态（2026-12-11）为**本地检查通过，OpenI 代码待送达**。作者自行登录并提交。实查远端 `exp/tf-saci` 为 `752278c6b9b17011b8261198562608ae501f5286`，缺少本次入口。项目代码选择器必须能看到包含下列入口且匹配源码锁的版本，届时再填写卡片。当前授权保留本地提交，未推送。

## 1. 数据集与制品

| 用途 | OpenI 数据集显示名与资源 ID | 本地制品 | 字节数 |
| --- | --- | --- | ---: |
| 原训练、公共数据及原初始化 | 搜索并复用 **suying / SSA试验训练数据**，`suying/CLE_TF_SACI_Gate1_Pilot_Map2_S0_20261125` | `C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_gate1_pilot_20261125/tf_saci_gate1_pilot_training_input.tar.gz` | 376,349,019 |
| 两臂共用八份已冻结偏置和源码锁 | 拟登记私有 **CLE-HFL Phase2B 冻结偏置**，英文名 `cle-hfl-phase2b-frozen-bias`。实际资源 ID 由上传账号登记，尚未创建 | `C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_cross_client_phase2b_20261211/tf_saci_phase2b_frozen_bias.tar.gz` | 4,946,715 |

两张卡挂载同一个原训练数据集和同一个偏置侧车。若使用不同账号，第二个账号须能看到并挂载相同两个资源。初始模型在原训练包内，网页“模型”一栏留空。

## 2. 网页填写

| 字段 | M1 | M2 |
| --- | --- | --- |
| 任务类型 | 训练任务 | 训练任务 |
| 任务名称 | `tf-saci-phase2b-m1-s0` | `tf-saci-phase2b-m2-s0` |
| 任务描述 | Phase 2B M1 对齐单端 SSA + PoE，Map2 Seed 0，40轮 | Phase 2B M2 跨端均值残差、图投影 + PoE，Map2 Seed 0，40轮 |
| 账号与项目 | 两张卡可在 `suying/fedprime-d2c` 提交，前提是项目可见冻结源码及两个私有数据资源 | 同 M1 |
| 代码分支 | `exp/tf-saci` 的 Phase 2B 冻结源码 | 同 M1 |
| 启动文件 | `scripts/openi_tf_saci_phase2b_entry.py` | 同 M1 |
| 资源规格 | 1×V100S 32 GB，CPU 8 核、内存 50 GB | 同型号 |
| 镜像 | `ubuntu22.04-cuda11.8.0-py310-torch2.1.0-tf2.14.0` | 同 M1 |
| 时限 | 单卡最多 6 小时 | 单卡最多 6 小时 |
| 可视化 | 关闭 | 关闭 |
| 数据集 | 选择第 1 节两份资源 | 选择同样两份资源 |

填写参数名时使用下列原名，网页会传给启动文件。两张卡仅 `arm` 不同。

| 参数名 | M1 值 | M2 值 |
| --- | --- | --- |
| `arm` | `m1` | `m2` |
| `confirm_full` | `true` | `true` |
| `input_sha256` | `226946dd70d5c0d71a6d1a135fe3b8c0267cab8e4775b2e77f6e80313b905351` | 同 M1 |
| `bias_sha256` | `623db43c828012d3608493422a028c2819bfcc302b1511edc4f322ac2a2a1bb2` | 同 M1 |
| `source_lock_sha256` | `77585986fa58ab7d15e2bd9549470c9319804a9fcb0a4bdb44980270be4e7394` | 同 M1 |

沿用镜像库，无需额外安装。入口检查 V100S、显存、Ubuntu 22.04、Python 3.10、Torch 2.1.0+cu118 和 torchvision 0.16.0+cu118，并记录驱动、GPU UUID 和库清单摘要。沿用历史相似任务估计每臂 4–5 小时。预算合计最多 12 GPU 小时。如平台无法提供同型号或预算，不提交。

## 3. 正式回收与评价

任务成功需同时看平台状态和回执。启动后应出现 `[phase2b] verified <arm>, V100S, input and source hashes before any training`，四端初始化加载和第 000 轮。第 20、30 轮有独立里程碑包，最终恢复包包含 20、30、40 三个时点各四份权重。每臂下载三份，单轮权重包可留在平台作备份。

| 臂 | 下载文件（`{prefix}` 为左侧给出的实际前缀） | 已创建的本机目录 |
| --- | --- | --- |
| `tf_saci_phase2b_m1_s0` | `{prefix}_recovery_outputs.tar.gz`、`{prefix}_STATUS.json`、`{prefix}_TRAIN.log` | `C:/Users/asus/Desktop/FedPRIME-D2C/outputs/openi_downloads/tf_saci_cross_client_phase2b_20261211/m1/` |
| `tf_saci_phase2b_m2_s0` | `{prefix}_recovery_outputs.tar.gz`、`{prefix}_STATUS.json`、`{prefix}_TRAIN.log` | `C:/Users/asus/Desktop/FedPRIME-D2C/outputs/openi_downloads/tf_saci_cross_client_phase2b_20261211/m2/` |

失败时保留 log、STATUS 和可见的 partial/milestone 包。完成回收后按第 40 轮进行 1,000 张冻结内部 Dev、2,000 次共享源图配对 Bootstrap。唯一严格主比较为 M2−M1，M0 只作历史探索性参考。科学双路径、历史 Gate A、逐端保护、局部红旗和停止规则以冻结配置为准。 [正式协议](../../../experiments/tf_saci/cross_client_phase2b_protocol.json) · [状态总览](../../../RESEARCH_CURRENT_STATE.md)

## 4. 本机验收范围

- 旧训练包、manifest、原初始化文件及八份 NPZ 的哈希通过。逐端缓存身份、任务标签、支持列、纯 CE 行及尺度合同通过。同一标准化与随机流机制下，四端本机首批行、源、图像标签哈希相同。
- 源码锁覆盖 343 份运行相关文件。侧车打包和再解包逐项核验。Phase 2A 哈希读取改用 Python 3.10 支持的流式 SHA-256，同一输入哈希保持一致。
- 13 项 Phase 2A 完成验收与 Phase 2B 判定测试通过。冻结 40 轮配置、20/30 轮里程碑和人工预测下的碰撞分层 DSA 复算通过。CPU 检查不执行正式训练或开发集推理。
- 云端镜像实际资源、全轮轨迹和第 40 轮指标待本轮实际回传。只在正式回收验收成功后运行评价。

```powershell
$w = 'C:/Users/asus/Desktop/FedPRIME-D2C'
$a = "$w/local_runs/tf_saci_cross_client_phase2b_20261211"
$d = "$w/outputs/openi_downloads/tf_saci_cross_client_phase2b_20261211"
& D:/anaconda3/envs/pytorch/python.exe -B -m experiments.tf_saci.cross_client_phase2b_recovery --workspace $w --downloads $d --preflight "$a/PHASE2B_PREFLIGHT.json" --output "$a/PHASE2B_TRAINING_ACCEPTANCE.json"
& D:/anaconda3/envs/pytorch/python.exe -B -m experiments.tf_saci.cross_client_phase2b_evaluate --workspace $w --acceptance "$a/PHASE2B_TRAINING_ACCEPTANCE.json" --output "$a/internal_dev" --batch-size 64
```
