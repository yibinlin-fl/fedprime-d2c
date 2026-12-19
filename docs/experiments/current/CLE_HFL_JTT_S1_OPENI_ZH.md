# JTT 批内加权适配 Seed 1｜OpenI 三部分启动卡（仅准备，禁止提交）

基线 0155497e0ff26faf446afbd79d81fa12be63a72e。准备提交在 D:/ResearchProjects/FedPRIME-D2C/cle_v012_external_s1_20261219/PREP_VERSION.json 登记。分支仅本地更新，未推送。候选协议 experiments/tf_saci/jtt_s1.json 的 LF SHA-256 为 4bb0967f6a4a0a22a59968f0eb22d82d70fe63ac58bb61907bf1664bcb6c592f。

独立锁 experiments/tf_saci/JTT_S1_LOCK.json 为 false。当前准备锁 LF SHA-256 为 5964147fb019908e270bfdc77d544a64fb463a79cee055f58bdbf910ab27efb1，**不可启动**。待审议识错轮次、20 倍加权适配与比较规则。作者另行授权后才可登记完整执行提交、远端核验和新锁，网页项目须同步至对应提交。不可复用另一臂锁。

## 1. 输入数据集

登录 suying，优先搜索、收藏有权使用的已有资源。下表三份仅挂载，保留原权限与简介，不建副本。网页逐项核对所属账号、ID、版本、文件、权限和有效期，待平台确认。无权或文件不符则暂停。另需一份下列私有掩码，共四份。

| 用途 | 所属账号及中文名 | 英文名 | 包内核查 |
|---|---|---|---|
| 训练 | suying / SSA试验训练数据 | CLE_TF_SACI_Gate1_Pilot_Map2_S0_20261125 | TRAINING_INPUT.json、private、public、splits |
| 初始权重 | chujiu / CLE-HFL-Stage5A-Seed1初始化 | cle-hfl-stage5a-seed1-init | manifest.json、client_0.pt 至 client_3.pt |
| 仅终点评价 | suying / CLE-HFL-内部Dev1000 | cle-hfl-internal-dev1000 | internal_dev/manifest.json |

训练包 S0 是分区，独立初始化包为训练 Seed 1。SSA 历史公开，其他资源沿用授权。不挂载 Phase2B、Phase3B 偏置、PEW、历史 Recovery 或其他无关资产。入口从 c2net dataset_path 按文件名唯一定位。以下仅供字节核对。

| 本地原件 | 字节 | SHA-256 |
|---|---:|---|
| C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_gate1_pilot_20261125/tf_saci_gate1_pilot_training_input.tar.gz | 376349019 | 226946dd70d5c0d71a6d1a135fe3b8c0267cab8e4775b2e77f6e80313b905351 |
| C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_stage5a_20261208/tf_saci_stage5a_seed1_initialization.tar.gz | 89897296 | 644bad748fa439af6c32c5b1d3c1e80b25f1fa87e7b20c76079441cd923c3535 |
| D:/ResearchProjects/FedPRIME-D2C/phase3a_cloud_eval_20261212/inputs/phase3a_internal_dev.tar.gz | 80937382 | f7c5f47c00c53c9a0347fe2a31edf91eaa8641e2c4d32a92b3cfc9731c64aebb |

### 仅 JTT 新增的固定掩码

如无同指纹资源，获准后在「创建数据集」按下表填写。

| 网页栏位 | 填写内容 |
|---|---|
| 拥有者 / 权限 | suying / 私有 |
| 英文名称 | cle-jtt-s1-m0-r20-mask |
| 中文名称 | CLE-HFL-JTT识错S1 |
| 分类 / 研究方向 | 计算机视觉 / 图像分类 |
| 授权许可 | 留空 |
| 介绍 | Moderate Map2 分区0，M0 Seed1 第20轮，四端 fit 有序错分标记，仅用于 JTT 第二阶段 |
| 唯一上传文件 | D:/ResearchProjects/FedPRIME-D2C/cle_v012_external_s1_20261219/inputs/cle_jtt_s1_m0_r20_mask.tar.gz |
| 大小 | 4,674 字节 |
| SHA-256 | 22fbab661113138b587c2711987c6855ed8df8aeab009268d5cda4824ea87cf7 |
| 根成员 | client_0.u8 至 client_3.u8。保持原包，不解压重打，不上传旧掩码、回执或 M0 权重 |

## 2. 本臂正式任务（待授权）

| 网页栏位 | 填写内容 |
|---|---|
| 账号 / 项目 | suying / fedprime-d2c |
| 类型 / 智算中心 | 训练任务，启智混合智算集群，CPU/GPU，英伟达 GPU |
| Internet / 可视化 | 否，不在线安装。TensorBoard 不勾选 |
| 资源规格 | 1 节点，1×V100 32GB，CPU 8，内存 50GB。实际必须为 Tesla V100S-PCIE-32GB，按 Phase 3A 逐项核验环境 |
| 任务名 | tf-saci-jtt-s1 |
| 任务描述 | CLE-HFL Map2 Seed 1，固定M0第20轮fit错例20倍批内加权，40轮，先保存Recovery再做四端第40轮Internal Dev推理 |
| 镜像 | ubuntu22.04-cuda11.8.0-py310-torch2.1.0-tf2.14.0 |
| 数据集 | SSA试验训练数据、CLE-HFL-Stage5A-Seed1初始化、CLE-HFL-内部Dev1000、CLE-HFL-JTT识错S1 |
| 模型 | 留空 |
| 代码分支 | exp/tf-saci，完整执行提交待授权后核验 |
| 启动文件 | scripts/openi_external_s1.py |
| 时限 | 整任务最多 6 GPU 小时，按历史每小时 6 积分预留 36，提交前核实计费及时限 |
| 声明 | 本人阅读平台声明并确认，获授权后只提交一次 |

仅以下三项参数，名称不加前导短横，去掉旧任务参数。

| 参数名 | 值 |
|---|---|
| arm | jtt_s1 |
| source_lock_sha256 | 授权后签发的 64 位 LF SHA-256，当前无可执行值 |
| confirm_full | true（仅授权后） |

以 M0 的 2.03 h 与 M2 的 3.90 h 打包前耗时为参照。只训练第二阶段，识错已在本地完成。含恢复包、推理和两次上传预计 2.5–5 GPU 小时，非实测保证。入口按 5 h 10 min 训练截止，5 h 50 min 正常截止，5 h 59 min 异常保护。平台准备及阻塞 I/O 有额外风险，核实整任务 6 h 上限。禁止自动拆分与重提。

核对 `[jtt_s1] verified inputs, Seed 1 and V100S`，四端加载后出现 round 000–039，随后 `[jtt_s1] Recovery upload call returned; starting isolated Dev`、四端 round40 complete 和 `[jtt_s1] predictions pending CPU verification`。若缺件、超时或 HOLD，保留平台日志和现有输出，包括可用的 cle_jtt_s1_HOLD.json、cle_jtt_s1_partial.tar.gz。

## 3. Recovery 云端归档与回收

先查同一任务版本及指纹的归档，有则复用。缺失时按下表创建空的私有归档数据集。任务结果页从 /tmp/output 对应结果选择「导出结果至数据集」。优先保留原文件，不重新打包。若平台整目录导出，按文件名分辨归档与预测。归档字段如下。

| 网页栏位 | 拟填内容 |
|---|---|
| 所属账号 / 权限 | suying / 私有 |
| 中文名 | CLE-HFL-JTT归档S1 |
| 英文名 | cle-jtt-s1-export |
| 分类 / 研究方向 | 计算机视觉 / 图像分类 |
| 授权许可 | 留空，不新增对外授权 |
| 简介 | tf-saci-jtt-s1 的四端第20、30、40轮检查点、训练状态、配对与算量证据，仅用于授权复核 |
| 来源任务 | tf-saci-jtt-s1，任务 ID 待创建后登记，授权提交见本卡版本记录 |
| 文件 | cle_jtt_s1_recovery_outputs.tar.gz |
| 复用 | 限授权账号搜索 cle-jtt-s1-export，收藏并选择核验过的版本，按原包 SHA-256 验挂载 |

核实结果页及导出后数据集文件页。记录两处的有效期、时间、ID、链接、权限、文件名、大小及可核 SHA-256，分别对照 STATUS 中的 recovery_bytes 与 recovery_sha256。平台不提供校验值时标记未独立验收。导出成功提示不等于完整性证明，不默认下载模型。

本地只下载以下四件到已备好的 `D:/ResearchProjects/FedPRIME-D2C/cle_v012_external_s1_20261219/jtt_s1/returns/`。

- cle_jtt_s1_STATUS.json
- cle_jtt_s1_TRAIN.log
- cle_jtt_s1_INFER.json
- cle_jtt_s1_predictions.tar.gz

只在严格验收缺少模型证据时按例外规则补取 Recovery。CPU 统计复用 Phase 3A 预测及 2,000 次共享源图抽样，验收 124,000 张次。主比较 M2−JTT 批内加权适配，辅助比较 JTT 批内加权适配−M0。并列 DSA、绑定错类 Top-1 净增、Clean、Balanced Corrupted、Mixed，附转移、逐端与成本。仅 Seed 1 内部 Dev，[比较规则待审议](../../research/status/CLE_HFL_V012_EXTERNAL_S1_PREP_ZH.md)。
