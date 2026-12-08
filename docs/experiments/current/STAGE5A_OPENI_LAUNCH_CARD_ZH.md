# CLE-HFL Stage 5A · OpenI 四臂启动卡

2026-12-08（北京时间）。**HOLD_LAUNCH_FOR_REVIEW。** Seed 0 回放和 Seed 1 四臂 CPU 预检已通过。本卡供 GPT、Gemini 与作者完成最终启动审查。训练源码在本机 `exp/tf-saci`。冻结提交见本卡版本记录。作者批准后才能同步两个 OpenI 项目并创建正式任务。账号登录、云端资源可见性与挂载实测均待核验。

## 网页数据集名称与文件

| 挂载范围 | 网页显示名称及资源 ID | 上传文件 |
| --- | --- | --- |
| 四臂 | 已有 **`suying / SSA试验训练数据`** · `suying/CLE_TF_SACI_Gate1_Pilot_Map2_S0_20261125` | 复用 `tf_saci_gate1_pilot_training_input.tar.gz`，376,349,019 字节 |
| 四臂 | 建议用 **`suying / CLE-HFL-Stage5A-Seed1初始化`** · 拟用 `suying/cle-hfl-stage5a-seed1-init` | `tf_saci_stage5a_seed1_initialization.tar.gz`，89,897,296 字节 |
| 仅 A1 | 建议用 **`suying / CLE-HFL-Stage5A-A1冻结PEW`** · 拟用 `suying/cle-hfl-stage5a-a1-frozen-pew` | `tf_saci_stage5a_a1_frozen_learned_pew.tar.gz`，4,921,071 字节 |

授权后再创建两个私有侧车条目，给计划使用侧车的账号授予协作读取权限。建议的显示名称与资源 ID 需要在创建后登记实值。若账号间无法协作，仍需作者批准对原字节建立私有副本，并在两端核对 SHA-256。两个侧车均已在本机生成。

- 原 Gate 1 包路径为 `C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_gate1_pilot_20261125/tf_saci_gate1_pilot_training_input.tar.gz`。从 `chujiu` 登录时在「所有」中核对所有者 **suying**。同名 `chujiu / SSA试验训练数据` 有失败记录，`CLE-HFL第二阶段训练数据` 是旧 Stage 2 包。 [历史跨账号记录](STAGE4B_OPENI_LAUNCH_CARD_ZH.md)
- Seed 1 初始化包路径为 `C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_stage5a_20261208/tf_saci_stage5a_seed1_initialization.tar.gz`。四臂都覆盖入口的初始化来源选择，原 Gate 1 包内的 Seed 0 文件保留原样。
- A1 learned PEW 包路径为 `C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_stage5a_20261208/tf_saci_stage5a_a1_frozen_learned_pew.tar.gz`。四份 NPZ 与原清单字节完全一致。云端仅 A1 挂载，入口会校验且对缺失或错哈希中止。

## 四张任务卡

| 字段 | A0 ERM | A1 PEW+BER | A6 Naive | A8 Static-Prop |
| --- | --- | --- | --- | --- |
| 任务名称 | `tf-saci-stage5a-erm-s1` | `tf-saci-stage5a-pew-ber-s1` | `tf-saci-stage5a-naive-s1` | `tf-saci-stage5a-static-prop-s1` |
| 建议账号 / 项目 | `suying/fedprime-d2c` | `chujiu` 的 `fedprime-d2c` 镜像 | `suying/fedprime-d2c` | `chujiu` 的 `fedprime-d2c` 镜像 |
| 数据集 | 原 Gate 1 + Seed 1 初始化 | 原 Gate 1 + Seed 1 初始化 + A1 冻结 PEW | 原 Gate 1 + Seed 1 初始化 | 原 Gate 1 + Seed 1 初始化 |
| 运行参数 `arm` | `erm` | `pew_ber` | `naive` | `static_prop` |
| 运行参数 `pew_sha256` | 省略 | `1ffec55ed44fb699121884b02f1a8f53463335d7564fa8083505f4f986124557` | 省略 | 省略 |

共用网页字段和参数如下。参数名直接填表格中所写名称。

| 网页字段或参数名 | 四臂共用值 |
| --- | --- |
| 类型 | GPU 训练任务 |
| 代码分支 | `exp/tf-saci`，使用版本记录中的同一源码和冻结指纹 |
| 启动文件 | `scripts/openi_tf_saci_stage5a_entry.py` |
| 镜像 | `ubuntu22.04-cuda11.8.0-py310-torch2.1.0-tf2.14.0` |
| 单任务资源 | 1 张 Tesla V100S-PCIE-32GB、8 CPU、50 GB 内存 |
| 模型 / 互联网 / 可视化 | 模型留空 / 启用 / 无 |
| `confirm_full` | 获得作者另行批准后填 `true` |
| `skip_install` | `false` |
| `input_sha256` | `226946dd70d5c0d71a6d1a135fe3b8c0267cab8e4775b2e77f6e80313b905351` |
| `manifest_sha256` | `f3661a5f339158ed8a575471be56ef1e4b5e1e07cf50ca409d2fa79ff2321ae1` |
| `initialization_sha256` | `644bad748fa439af6c32c5b1d3c1e80b25f1fa87e7b20c76079441cd923c3535` |
| `lock_sha256` | `536bd8ef97d91969ca853a6edd3571f322454c502b928b14b7ba8f7add5d25ce`，源码文本统一 LF 后的 SHA-256 |
| 计算时限 | 建议每臂至少 6 小时，另计排队、数据挂载和上传 |

网页无需另填 λ、种子或轮数。A6 四端 λ 均为 0.5。A8 依 C0–C3 为 0.598582610170157、0.8700505676132441、0.844892950150699、0.6972501347120801。阶段合同为 Moderate Map2、训练 Seed 1、Partition Seed 0、Binding Seed 2、每臂 40 轮、每端每轮最多 64 个私有批次且每批 64 个样本。原 A8/A9 在同型号 V100S 的训练耗时约 4 小时，Stage 3 约 4 小时 46 分。本轮各臂实际用时待正式运行。 [历史计时记录](../../research/status/CLE_HFL_RECONSTRUCTION_STAGE4B_RESULTS_ZH.md#6-计算成本复算与产物)

## 上传后核验及回传

启动后核对两个项目的版本、实际 V100S 型号、全部挂载包哈希、四份初始化、`[stage5a]` 臂和 λ、首轮 routing/public/local 日志。训练入口只加载训练数据和 audit 路由数据。任务 ID、状态和首轮日志在正式启动后登记。

| 臂 | 产物文件名前缀 | 本机接收目录 |
| --- | --- | --- |
| A0 | `tf_saci_stage5a_seed1_erm` | `C:/Users/asus/Desktop/FedPRIME-D2C/outputs/openi_downloads/tf_saci_stage5a_seed1/erm` |
| A1 | `tf_saci_stage5a_seed1_pew_ber` | `C:/Users/asus/Desktop/FedPRIME-D2C/outputs/openi_downloads/tf_saci_stage5a_seed1/pew_ber` |
| A6 | `tf_saci_stage5a_seed1_naive` | `C:/Users/asus/Desktop/FedPRIME-D2C/outputs/openi_downloads/tf_saci_stage5a_seed1/naive` |
| A8 | `tf_saci_stage5a_seed1_static_prop` | `C:/Users/asus/Desktop/FedPRIME-D2C/outputs/openi_downloads/tf_saci_stage5a_seed1/static_prop` |

成功时下载各前缀对应的 `_recovery_outputs.tar.gz`、`_STATUS.json`、`_TRAIN.log`。完整恢复包包含第 20、30、40 轮各四份权重、回执、resolved 配置与轨迹。第 20、30 轮也提前上传 `_round_020_weights.tar.gz` 与 `_round_030_weights.tar.gz`。云端失败时先保留状态、日志与可用的 `_partial_outputs.tar.gz`。

回传四臂后先验收 48 份权重、每臂 160 条首批指纹、全私有曝光与两候选实际 MixStyle 轨迹、公共流和前向预算。正式每臂训练曝光为 655,360 次。private/public/routing/other 前向分别为 10,240 / 1,280 / 960 / 0。验收后才可按冻结的内部 Dev 评价 DSA、Clean、Balanced Corrupted、Mixed、Grid、WCCA、CFG 及配对区间，执行 A/C/G、A8 对 A1 的严格 DSA 上界与 WCCA 工程保护。F 留给经另行批准且技术匹配的 A9。内部 Dev 保留历史暴露的证据边界。 [冻结预注册](../../research/status/CLE_HFL_RECONSTRUCTION_STAGE5A_LAUNCH_PREP_ZH.md)

## 版本记录

本机训练冻结提交为 `9d15794b12c92065750b370f966fc5646b464b96`。两个远端项目须选到此提交，或选择与同一份工程锁完全一致的后续文档提交。当前提交保存在本机。 [工程锁](../../../experiments/tf_saci/STAGE5A_ENGINEERING_LOCK.json)
