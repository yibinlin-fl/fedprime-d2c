# RAHFL-Budget-S1｜OpenI 三部分候选卡

**仅供审议，禁止提交。** 本地准备代码 `24c4a65dff5541407966200c8de9e9f64a8c2055` 未推送。当前 `launch_authorized=false`。联合审议判据、作者另行批准并生成授权提交后，须用唯一执行提交和新锁 LF SHA-256 更新本卡，核对 GitHub 与 OpenI 项目分支快照。当前没有正式执行版本。

## 1. 输入数据集

建议登录 chujiu，在允许跨账号使用时搜索、收藏下列已有资源。只读挂载，**新增上传 0 份**。不新建副本，不改变公开性、分类、许可或介绍。平台 ID、实际版本、权限和有效期需在网页核对。只选含下述文件的版本，按数据集文件页和字节身份核实，不凭名称或简介判断。没有权限或字节不符即暂停。

| 用途 | 所属账号及中文名 | 英文名 | 包内核查 |
|---|---|---|---|
| 训练 | suying / SSA试验训练数据 | CLE_TF_SACI_Gate1_Pilot_Map2_S0_20261125 | TRAINING_INPUT.json、private、public、splits |
| 初始权重 | chujiu / CLE-HFL-Stage5A-Seed1初始化 | cle-hfl-stage5a-seed1-init | manifest.json、client_0.pt 至 client_3.pt |
| 仅终点评价 | suying / CLE-HFL-内部Dev1000 | cle-hfl-internal-dev1000 | internal_dev/manifest.json |

原包路径仅供核验。入口从 c2net 的 dataset_path 按文件名唯一定位，不手填挂载目录。勿挂载 Seed 0 末轮、其他 Recovery、冻结偏置或 PEW 侧车。训练包名称 S0 对应数据分区，本次训练采用独立 Seed 1 初始化。

| 已核原包绝对路径 | 字节 | SHA-256 |
|---|---:|---|
| C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_gate1_pilot_20261125/tf_saci_gate1_pilot_training_input.tar.gz | 376349019 | 226946dd70d5c0d71a6d1a135fe3b8c0267cab8e4775b2e77f6e80313b905351 |
| C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_stage5a_20261208/tf_saci_stage5a_seed1_initialization.tar.gz | 89897296 | 644bad748fa439af6c32c5b1d3c1e80b25f1fa87e7b20c76079441cd923c3535 |
| D:/ResearchProjects/FedPRIME-D2C/phase3a_cloud_eval_20261212/inputs/phase3a_internal_dev.tar.gz | 80937382 | f7c5f47c00c53c9a0347fe2a31edf91eaa8641e2c4d32a92b3cfc9731c64aebb |

## 2. 唯一候选任务

| 网页栏位 | 拟填内容 |
|---|---|
| 登录账号 / 项目 | chujiu / fedprime-d2c |
| 类型 / 智算中心 | 训练任务，启智混合智算集群，CPU/GPU，英伟达 GPU |
| 访问 Internet / 可视化 | 否，无在线安装。TensorBoard 不勾选 |
| 规格 | 1 节点，1×V100 32GB，CPU 8，内存 50GB。运行时必须为 Tesla V100S-PCIE-32GB，软件与 3A 一致 |
| 时限 | 整任务最多 6 小时。预计 4.6–5.2 小时，慢情景可能超时。按历史每小时 6 积分预留 36，核对实际余额和计费。平台总上限无法落实则暂停 |
| 任务名称 | tf-saci-rahfl-budget-s1 |
| 任务描述 | CLE-HFL Map2 Seed 1，RAHFL-fidelity 40轮日程的前8轮，先保存Recovery再做四端Internal Dev推理 |
| 镜像 | ubuntu22.04-cuda11.8.0-py310-torch2.1.0-tf2.14.0 |
| 数据集 | SSA试验训练数据、CLE-HFL-Stage5A-Seed1初始化、CLE-HFL-内部Dev1000 |
| 模型 | 留空 |
| 代码分支 | exp/tf-saci，另核对授权版本完整提交 |
| 启动文件 | scripts/openi_rahfl_budget_s1.py |
| 运行参数一 | source_lock_sha256 ｜ 待授权后填新锁 64 位 LF SHA-256 |
| 运行参数二 | confirm_full ｜ true （仅正式授权后） |
| 声明与提交 | 作者阅读并确认平台声明，批准后本人仅提交一次 |

参数名不带 --，清空旧参数。此处 full 指完成唯一预算前缀与同任务评价。当前锁 `experiments/tf_saci/RAHFL_BUDGET_LOCK.json` 的 LF SHA-256 为 `8d63c78c72ce3de422d584d6b8b03a3d42e528c47cc32129f55aa85ff68662eb`，**不可用作正式参数**。

成功路径依次出现 `[budget] verified inputs, Seed 1 and V100S; prefix 8`、四端加载、round 000 至 007、`[budget] Recovery upload call returned; starting isolated Dev`、四端 round8 complete、`[budget] predictions pending CPU verification`。回传函数返回后仍须核实云端文件。若有 HOLD、超时或缺件，保留日志、已有输出及可用的 `_HOLD.json`、`_partial.tar.gz`，不重提、不拆段。

## 3. Recovery 云端归档与回收

任务结果页从 /tmp/output 对应结果选择「导出结果至数据集」。优先保留原文件，不重新打包。若平台整目录导出，按文件名分辨归档与预测。归档字段如下。

| 网页栏位 | 拟填内容 |
|---|---|
| 所属账号 / 权限 | chujiu / 私有 |
| 中文名 | CLE-HFL-预算RAHFL-S1 |
| 英文名 | cle-rahfl-budget-s1-export |
| 分类 / 研究方向 | 计算机视觉 / 图像分类 |
| 授权许可 | 留空，不新增对外授权 |
| 简介 | tf-saci-rahfl-budget-s1 的四端第8轮终点、训练状态、配对与算量证据，仅用于授权复核 |
| 文件 | cle_rahfl_budget_s1_recovery_outputs.tar.gz |

核实结果页及导出后数据集文件页。记录两处的有效期、时间、ID、链接、权限、文件名、大小及可核 SHA-256，分别对照 STATUS 中的 recovery_bytes 与 recovery_sha256。平台不提供校验值时标记未独立验收。导出成功提示不等于完整性证明，不默认下载模型。

本地只下载以下四件到已备好的 `D:/ResearchProjects/FedPRIME-D2C/rahfl_budget_s1_20261216/returns/`。

- cle_rahfl_budget_s1_STATUS.json
- cle_rahfl_budget_s1_TRAIN.log
- cle_rahfl_budget_s1_INFER.json
- cle_rahfl_budget_s1_predictions.tar.gz

未来由 CPU 验收新臂 124,000 张次，用原 Phase 3A 矩阵完成 2,000 次共享源图统计。仅比较 M2 S1−预算臂的 DSA、Clean、Balanced Corrupted、Mixed、Grid、WCCA、CFG 和局部风险。M0/M1 仅作历史参照。[报告与待议门槛](../../research/status/CLE_HFL_RAHFL_BUDGET_S1_PREP_ZH.md)不赋予自动晋级或新增任务权限。
