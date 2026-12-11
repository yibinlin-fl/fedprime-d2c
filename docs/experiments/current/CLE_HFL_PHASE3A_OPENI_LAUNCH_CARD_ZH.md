# CLE-HFL Phase 3A · Seed 1 三臂 OpenI 参数

2026-12-11（北京时间）。仅 M0 ERM、M1 对齐单端 SSA+PoE 和 M2 跨端残差＋图投影+PoE 三条 40 轮训练。作者自行登录与提交。三个项目入口均使用 GitHub `exp/tf-saci` 的 Phase 3A 发布提交，源码锁见下表。每臂预计约 2–2.3 小时至打包前，具体以平台为准。单卡硬上限 6 小时，合计预算 ≤18 GPU 小时。 [冻结协议](../../../experiments/tf_saci/cross_client_phase3a_protocol.json)

## 1. 两账号的三个既有输入资源

每张任务挂载下方一份原训练数据、一份 Seed 1 初始化、一份本账号 Phase 2B 偏置侧车。卡上模型一栏留空。原训练包内 Seed 0 权重保留，训练会使用指定的 Seed 1 侧车。

| 资源 | 显示名和资源 ID | 本机原文件 | 字节数 |
| --- | --- | --- | ---: |
| 训练数据 | **suying / SSA试验训练数据**，`suying/CLE_TF_SACI_Gate1_Pilot_Map2_S0_20261125` | `C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_gate1_pilot_20261125/tf_saci_gate1_pilot_training_input.tar.gz` | 376,349,019 |
| Seed 1 初始化 | **suying / CLE-HFL-Stage5A-Seed1初始化**，英文名按历史卡 `cle-hfl-stage5a-seed1-init`，实际资源 ID 以详情页为准 | `C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_stage5a_20261208/tf_saci_stage5a_seed1_initialization.tar.gz` | 89,897,296 |
| 偏置侧车 | **suying / CLE-HFL-Phase2B-冻结偏置** 或 **chujiu / CLE-HFL-Phase2B-冻结偏置**，英文名 `cle-hfl-phase2b-frozen-bias`，各自详情页核对所有者及 ID | `C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_cross_client_phase2b_20261211/tf_saci_phase2b_frozen_bias.tar.gz` | 4,946,715 |

在「所有／我协作的」搜索原训练与初始化，确认 `suying` 所有者。若无法挂载已有 Seed 1 初始化条目，可在实际提交账号下建立私有副本，英文名 `cle-hfl-stage5a-seed1-init)，中文名 `CLE-HFL-Stage5A-Seed1初始化`，分类计算机视觉、研究方向图像分类、许可留空，上传表中同一原压缩包，参数哈希保持相同。上传与创建仍由作者本人操作。每卡只挂一个同名包，避免运行入口检测到重复。

## 2. 网页设置

| 字段 | M0 | M1 | M2 |
| --- | --- | --- | --- |
| 登录账号 | `suying` | `suying` | `chujiu` |
| 项目 | `suying/fedprime-d2c` | `suying/fedprime-d2c` | `chujiu/fedprime-d2c` |
| 任务名称 | `tf-saci-phase3a-m0-s1` | `tf-saci-phase3a-m1-s1` | `tf-saci-phase3a-m2-s1` |
| 任务描述 | Phase 3A M0 AsymHFL-val ERM，Map2 Seed 1，40轮 | Phase 3A M1 对齐单端 SSA+PoE，Map2 Seed 1，40轮 | Phase 3A M2 跨端残差＋图投影+PoE，Map2 Seed 1，40轮 |
| 数据集 | suying 原训练＋suying Seed 1 初始化＋suying 偏置 | suying 原训练＋suying Seed 1 初始化＋suying 偏置 | suying 原训练＋可访问的历史 Seed 1 初始化＋chujiu 偏置 |

三张卡共用以下设置。

| 字段 | 填写内容 |
| --- | --- |
| 任务类型／集群 | 训练任务／启智混合智算集群的英伟达 GPU 资源 |
| 资源 | 1×V100S 32 GB，CPU 8 核、内存 50 GB，1 节点 |
| 时限 | 每卡最多 6 小时 |
| Internet、TensorBoard | 是、留空 |
| 镜像 | `ubuntu22.04-cuda11.8.0-py310-torch2.1.0-tf2.14.0` |
| 分支 | `exp/tf-saci` |
| 启动文件 | `scripts/openi_tf_saci_phase3a_entry.py` |
| 模型 | 留空 |

若复制 Phase 2B 卡，保持训练和偏置两项，新增 Seed 1 初始化数据集，换入口和任务名。将 `source_lock_sha256` 更新成下值，新增 `initialization_sha256`，其余以表格为准。参数名不带 `--`。

| 参数 | M0 | M1 | M2 |
| --- | --- | --- | --- |
| `arm` | `m0` | `m1` | `m2` |
| `confirm_full` | `true` | `true` | `true` |
| `input_sha256` | `226946dd70d5c0d71a6d1a135fe3b8c0267cab8e4775b2e77f6e80313b905351` | 同值 | 同值 |
| `bias_sha256` | `623db43c828012d3608493422a028c2819bfcc302b1511edc4f322ac2a2a1bb2` | 同值 | 同值 |
| `initialization_sha256` | `644bad748fa439af6c32c5b1d3c1e80b25f1fa87e7b20c76079441cd923c3535` | 同值 | 同值 |
| `source_lock_sha256` | `d13d625c140ce45ba6b610c6421e98ec0f8c2701fa7e1bfe681eefd5d88fdd7d` | 同值 | 同值 |

## 3. 首轮与回收

日志需出现 `[phase3a] verified <arm>, V100S, Seed 1 initialization, inputs and source hashes`，随后四端初始化加载及 `round 000 start`。平台资源栏若仅显示 V100 32 GB，核对实际型号；入口会拒绝不符的环境。CPU 和正式验证分开记账。

| 任务 | 文件名前缀 | 本机已创建接收目录 |
| --- | --- | --- |
| M0 | `tf_saci_phase3a_m0_s1` | `C:/Users/asus/Desktop/FedPRIME-D2C/outputs/openi_downloads/tf_saci_cross_client_phase3a_20261211/m0` |
| M1 | `tf_saci_phase3a_m1_s1` | `C:/Users/asus/Desktop/FedPRIME-D2C/outputs/openi_downloads/tf_saci_cross_client_phase3a_20261211/m1` |
| M2 | `tf_saci_phase3a_m2_s1` | `C:/Users/asus/Desktop/FedPRIME-D2C/outputs/openi_downloads/tf_saci_cross_client_phase3a_20261211/m2` |

每臂下载 `<前缀>_recovery_outputs.tar.gz`、`<前缀>_STATUS.json`、`<前缀>_TRAIN.log`。恢复包包含 20/30/40 轮权重，单轮包留作平台备份。若失败，下载可见的 `partial_outputs`、STATUS 和日志。

正式验收逐臂检查指纹、初始化、40 轮、实际算力计数和九组轨迹，要求三臂同环境。仅评价第 40 轮，保留 `HOLD_DEV_PROVENANCE`。CPU 启动验收回执位于主工作区 `local_runs/tf_saci_cross_client_phase3a_20261211/PHASE3A_CPU_PREFLIGHT.json`。
