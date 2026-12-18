# CR-BTD Seed 1｜OpenI 三部分启动卡（准备版，禁止提交）

基线 3be8bba80d0d019ad950e393e52263420e3fd76d。准备提交见 D:/ResearchProjects/FedPRIME-D2C/cr_btd_s1_20261218/PREP_VERSION.json。仅本地，未推送。机器协议 LF SHA-256 为 5db91d2b4c1bc591cd0ee8d19327cf5e0dbdc438f59cc54a96884c690570770c。

锁文件 experiments/tf_saci/CR_BTD_S1_LOCK.json 现为 false，准备哈希 3f04ed4ff519ec0855af4b2dba90b40f59b60d268d5b7c82832c31bb9e36b848 不可用于启动。先确认严重效用参照 M0。获作者明确执行授权后，单独登记授权提交全长、远端核验结果和新锁哈希，网页项目需同步至该提交。禁止复用旧执行锁或仅凭分支名提交。

## 1. 输入数据集

建议登录 chujiu，在允许跨账号使用时搜索、收藏下列已有资源。只读挂载，**新增上传 0 份**。不新建副本，不改变公开性、分类、许可或介绍。平台 ID、实际版本、权限和有效期需在网页核对。只选含下述文件的版本，按数据集文件页和字节身份核实，不凭名称或简介判断。没有权限或字节不符即暂停。

| 用途 | 所属账号及中文名 | 英文名 | 包内核查 |
|---|---|---|---|
| 训练 | suying / SSA试验训练数据 | CLE_TF_SACI_Gate1_Pilot_Map2_S0_20261125 | TRAINING_INPUT.json、private、public、splits |
| 初始权重 | chujiu / CLE-HFL-Stage5A-Seed1初始化 | cle-hfl-stage5a-seed1-init | manifest.json、client_0.pt 至 client_3.pt |
| M2 偏置 | chujiu / CLE-HFL-Phase2B-冻结偏置 | cle-hfl-phase2b-frozen-bias | Phase 2A 回执、四端 M2 缓存，原包保持完整 |
| 仅终点评价 | suying / CLE-HFL-内部Dev1000 | cle-hfl-internal-dev1000 | internal_dev/manifest.json |

训练包 S0 是分区，独立初始化包为训练 Seed 1。SSA 历史公开，其他资源沿用授权。必须挂载 Phase2B 偏置，不能改挂 Phase3B 置换偏置、PEW 或模型 Recovery。入口从 c2net dataset_path 按文件名唯一定位。以下仅供字节核对。

| 本地原件 | 字节 | SHA-256 |
|---|---:|---|
| C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_gate1_pilot_20261125/tf_saci_gate1_pilot_training_input.tar.gz | 376349019 | 226946dd70d5c0d71a6d1a135fe3b8c0267cab8e4775b2e77f6e80313b905351 |
| C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_stage5a_20261208/tf_saci_stage5a_seed1_initialization.tar.gz | 89897296 | 644bad748fa439af6c32c5b1d3c1e80b25f1fa87e7b20c76079441cd923c3535 |
| C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_cross_client_phase2b_20261211/tf_saci_phase2b_frozen_bias.tar.gz | 4946715 | 623db43c828012d3608493422a028c2819bfcc302b1511edc4f322ac2a2a1bb2 |
| D:/ResearchProjects/FedPRIME-D2C/phase3a_cloud_eval_20261212/inputs/phase3a_internal_dev.tar.gz | 80937382 | f7c5f47c00c53c9a0347fe2a31edf91eaa8641e2c4d32a92b3cfc9731c64aebb |

## 2. 唯一正式任务（待授权）

| 网页栏位 | 填写内容 |
|---|---|
| 账号 / 项目 | chujiu / fedprime-d2c |
| 类型 / 智算中心 | 训练任务，启智混合智算集群，CPU/GPU，英伟达 GPU |
| Internet / 可视化 | 否，不在线安装。TensorBoard 不勾选 |
| 资源规格 | 1 节点，1×V100 32GB，CPU 8，内存 50GB。实际必须为 Tesla V100S-PCIE-32GB，按 Phase 3A 逐项核验环境 |
| 任务名 | tf-saci-cr-btd-s1 |
| 任务描述 | CLE-HFL Map2 Seed 1，M2 PoE 加类内上尾降权，40轮，先保存Recovery再做四端第40轮Internal Dev推理 |
| 镜像 | ubuntu22.04-cuda11.8.0-py310-torch2.1.0-tf2.14.0 |
| 数据集 | SSA试验训练数据、CLE-HFL-Stage5A-Seed1初始化、CLE-HFL-Phase2B-冻结偏置、CLE-HFL-内部Dev1000 |
| 模型 | 留空 |
| 代码分支 | exp/tf-saci，完整执行提交待授权后核验 |
| 启动文件 | scripts/openi_cr_btd_s1.py |
| 时限 | 整任务最多 6 GPU 小时，按历史每小时 6 积分预留 36，提交前核实计费及时限 |
| 声明 | 本人阅读平台声明并确认，获授权后只提交一次 |

仅以下两项参数，名称不加前导短横，去掉旧任务参数。

| 参数名 | 值 |
|---|---|
| source_lock_sha256 | 授权后签发的 64 位 LF SHA-256，当前无可执行值 |
| confirm_full | true（仅授权后） |

M2 Seed 1 打包前约 3.90 h，B3 训练约 2.15 h，预算臂四端推理约 23 s。考虑排程以外的容器准备、权重检查、两次上传及运行波动，预估整任务约 4–5 h。此估计不保证完成时间。自 main 起训练验收截止 5 h 10 min，至 5 h 50 min 的正常路径预留约 40 min，异常回传保护至 5 h 59 min。原生调用可能延迟响应，程序计时不覆盖进入 main 前的平台耗时，无法保证平台 6 h 上限时不提交。

启动核对 `[cr-btd] verified inputs, Seed 1 and V100S; M2 PoE + Q4 half`、四端加载、round 000–039。随后核对 `[cr-btd] Recovery upload call returned; starting isolated Dev`、四端 round40 complete 和 `[cr-btd] predictions pending CPU verification`。发生 HOLD、超时或缺件，保存现有输出、平台日志及可用的 cle_cr_btd_s1_HOLD.json、cle_cr_btd_s1_partial.tar.gz，禁止自动重提。

## 3. Recovery 云端归档与回收

先查同一任务版本及指纹的归档，有则复用。缺失时按下表创建空的私有归档数据集。任务结果页从 /tmp/output 对应结果选择「导出结果至数据集」。优先保留原文件，不重新打包。若平台整目录导出，按文件名分辨归档与预测。归档字段如下。

| 网页栏位 | 拟填内容 |
|---|---|
| 所属账号 / 权限 | chujiu / 私有 |
| 中文名 | CLE-HFL-尾部降权S1 |
| 英文名 | cle-cr-btd-s1-export |
| 分类 / 研究方向 | 计算机视觉 / 图像分类 |
| 授权许可 | 留空，不新增对外授权 |
| 简介 | tf-saci-cr-btd-s1 的四端第20、30、40轮检查点、训练状态、配对与算量证据，仅用于授权复核 |
| 来源任务 | tf-saci-cr-btd-s1，任务 ID 待创建后登记，授权提交见本卡版本记录 |
| 文件 | cle_cr_btd_s1_recovery_outputs.tar.gz |
| 复用 | 限授权账号搜索 cle-cr-btd-s1-export，收藏并选择核验过的版本，按原包 SHA-256 验挂载 |

核实结果页及导出后数据集文件页。记录两处的有效期、时间、ID、链接、权限、文件名、大小及可核 SHA-256，分别对照 STATUS 中的 recovery_bytes 与 recovery_sha256。平台不提供校验值时标记未独立验收。导出成功提示不等于完整性证明，不默认下载模型。

本地只下载以下四件到已备好的 `D:/ResearchProjects/FedPRIME-D2C/cr_btd_s1_20261218/returns/`。

- cle_cr_btd_s1_STATUS.json
- cle_cr_btd_s1_TRAIN.log
- cle_cr_btd_s1_INFER.json
- cle_cr_btd_s1_predictions.tar.gz

只在严格验收缺少模型证据时按例外规则补取 Recovery。CPU 统计复用 Phase 3A 预测及 2,000 次共享源图抽样，验收 124,000 张次。主比较 CR-BTD−M2 的 DSA、绑定错误类 Top-1 净增和 Mixed，另核对严格 M0 严重效用防线。见[报告与判据](../../research/status/CLE_HFL_CR_BTD_PREP_ZH.md)。仅单种子内部筛查。
