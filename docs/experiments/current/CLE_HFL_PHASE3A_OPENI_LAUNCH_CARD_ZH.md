# CLE-HFL Phase 3A · 三账号 Seed 1 OpenI 启动卡

2026-12-12（北京时间）。一账号一条 40 轮任务，由作者登录提交。GitHub `exp/tf-saci` 已核验为 `22c502d2292bafed78b67510bec8e4ab3577ccd9`。每臂最多 6 小时，合计预算上限 18 GPU 小时。三臂保留原数据、初始化及偏置字节，按冻结 Gate A/B/C 复验。 [冻结协议](../../../experiments/tf_saci/cross_client_phase3a_protocol.json)

## 原训练数据已确认可用

2026-12-12 的网页截图确认原公开条目 **suying / SSA试验训练数据**（`suying/CLE_TF_SACI_Gate1_Pilot_Map2_S0_20261125`）仍在。「数据集文件」列出原始训练包 `tf_saci_gate1_pilot_training_input.tar.gz`（358.91 MiB）。「数据集介绍」为空只表示未填写介绍。继续复用原条目。作者确认其他账号可以先收藏它，再在任务卡「选择数据集 → 我收藏的」勾选原资源。网页证据确认文件名及显示大小，启动时仍按原 SHA-256 核验挂载文件。

## yundan 项目准备和数据集核验

已查项目文档、Git 历史及本机 OpenI 回收索引，未发现此前的 `yundan` 项目、数据集或挂载记录。账号由作者确认拥有。项目存在性、资源访问权限和实际 ID 待作者网页验证。

1. 用 `yundan` 登录，在「项目／我的工作区」查找 `fedprime-d2c`。若已有从 GitHub 导入的项目，用项目页提供的同步功能（如可用）。若没有项目，用外部仓库导入 `https://github.com/yibinlin-fl/fedprime-d2c.git`，项目命名 `fedprime-d2c`。若项目页没有导入或同步入口，可创建空项目，从该项目页复制实际 Git 克隆地址，再用普通 Git 推送同步冻结分支。 [OpenI 官方 Git 指南](https://openi.pcl.ac.cn/guide/index.html)
2. 确认 OpenI 项目代码页的 `exp/tf-saci` 指向 `22c502d2292bafed78b67510bec8e4ab3577ccd9`，可看到 `scripts/openi_tf_saci_phase3a_entry.py`。Git 回退方案仅推该精确提交至 `refs/heads/exp/tf-saci`，不使用强推。若普通推送被拒绝，保留远端现状。
3. 在计算任务的「选择数据集 → 所有／我协作的」分别查询 `suying` 的 **SSA试验训练数据**、**CLE-HFL-Stage5A-Seed1初始化**、**CLE-HFL-Phase2B-冻结偏置**。原训练资源 ID 为 `suying/CLE_TF_SACI_Gate1_Pilot_Map2_S0_20261125`。两份侧车的实际资源 ID 从详情页核对。在列表查不到或无法勾选的条目才用下面的私有原包副本。每种文件只挂一份。对原训练数据可先在详情页点「收藏」，填卡时从「我收藏的」勾选。

### yundan 私有副本填写

登录 `yundan`，在「数据集 → 创建数据集」按下表建立缺少的资源。每项拥有者 `yundan`、可见性「私有」、分类「计算机视觉」、研究方向「图像分类」、授权许可留空。只上传对应的一份原始压缩包，保留文件名和全部字节。新资源 ID 以创建后的详情页为准。

| 中文名 | 英文名 | 简介 |
| --- | --- | --- |
| SSA试验训练数据 | CLE_TF_SACI_Gate1_Pilot_Map2_S0_20261125 | CLE-HFL Phase 3A 冻结的 Map2 原训练数据 |
| CLE-HFL-Stage5A-Seed1初始化 | cle-hfl-stage5a-seed1-init | CLE-HFL Phase 3A 冻结的四端 Seed 1 初始化 |
| CLE-HFL-Phase2B-冻结偏置 | cle-hfl-phase2b-frozen-bias | CLE-HFL Phase 3A 复用的八份冻结偏置 |

| 上传原文件绝对路径 | 字节数 | SHA-256 |
| --- | --- | --- |
| `C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_gate1_pilot_20261125/tf_saci_gate1_pilot_training_input.tar.gz` | 376,349,019 | `226946dd70d5c0d71a6d1a135fe3b8c0267cab8e4775b2e77f6e80313b905351` |
| `C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_stage5a_20261208/tf_saci_stage5a_seed1_initialization.tar.gz` | 89,897,296 | `644bad748fa439af6c32c5b1d3c1e80b25f1fa87e7b20c76079441cd923c3535` |
| `C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_cross_client_phase2b_20261211/tf_saci_phase2b_frozen_bias.tar.gz` | 4,946,715 | `623db43c828012d3608493422a028c2819bfcc302b1511edc4f322ac2a2a1bb2` |

## yundan · M0

| 字段 | 填写值 |
| --- | --- |
| 登录账号与项目 | `yundan`，`yundan/fedprime-d2c`（待作者网页核验或创建） |
| 任务名 | `tf-saci-phase3a-m0-s1` |
| 描述 | `Phase 3A M0 AsymHFL-val ERM，Map2 Training Seed 1，40轮` |
| 任务类型／智算中心 | 训练任务／启智混合智算集群（英伟达 GPU） |
| 资源 | 1×V100S 32 GB、8 核 CPU、50 GB 内存、1 节点 |
| 镜像 | `ubuntu22.04-cuda11.8.0-py310-torch2.1.0-tf2.14.0` |
| 时限 | 6 小时硬上限 |
| Internet | 是 |
| 可视化 | TensorBoard 不勾选 |
| 模型 | 留空 |
| 数据集 1 | `suying / SSA试验训练数据`，英文 `CLE_TF_SACI_Gate1_Pilot_Map2_S0_20261125`，无权限时选 `yundan` 私有副本 |
| 数据集 2 | `suying / CLE-HFL-Stage5A-Seed1初始化`，历史登记英文名 `cle-hfl-stage5a-seed1-init`，无权限时选按下文创建的 `yundan` 私有副本 |
| 数据集 3 | `suying / CLE-HFL-Phase2B-冻结偏置`，英文 `cle-hfl-phase2b-frozen-bias`，无权限时选 `yundan` 私有副本 |
| 代码分支 | `exp/tf-saci`，提交 `22c502d` |
| 启动文件 | `scripts/openi_tf_saci_phase3a_entry.py` |

| 运行参数名 | 完整值 |
| --- | --- |
| `arm` | `m0` |
| `confirm_full` | `true` |
| `input_sha256` | `226946dd70d5c0d71a6d1a135fe3b8c0267cab8e4775b2e77f6e80313b905351` |
| `bias_sha256` | `623db43c828012d3608493422a028c2819bfcc302b1511edc4f322ac2a2a1bb2` |
| `initialization_sha256` | `644bad748fa439af6c32c5b1d3c1e80b25f1fa87e7b20c76079441cd923c3535` |
| `source_lock_sha256` | `d13d625c140ce45ba6b610c6421e98ec0f8c2701fa7e1bfe681eefd5d88fdd7d` |

成功启动应出现 `[phase3a] verified m0, V100S, Seed 1 initialization, inputs and source hashes`，随后出现四端初始化加载和 `round 000 start`。

回收目录 `C:/Users/asus/Desktop/FedPRIME-D2C/outputs/openi_downloads/tf_saci_cross_client_phase3a_20261211/m0/`

- `tf_saci_phase3a_m0_s1_recovery_outputs.tar.gz`
- `tf_saci_phase3a_m0_s1_STATUS.json`
- `tf_saci_phase3a_m0_s1_TRAIN.log`

## suying · M1

| 字段 | 填写值 |
| --- | --- |
| 登录账号与项目 | `suying`，`suying/fedprime-d2c` |
| 任务名 | `tf-saci-phase3a-m1-s1` |
| 描述 | `Phase 3A M1 对齐单端 SSA+PoE，Map2 Training Seed 1，40轮` |
| 任务类型／智算中心 | 训练任务／启智混合智算集群（英伟达 GPU） |
| 资源 | 1×V100S 32 GB、8 核 CPU、50 GB 内存、1 节点 |
| 镜像 | `ubuntu22.04-cuda11.8.0-py310-torch2.1.0-tf2.14.0` |
| 时限 | 6 小时硬上限 |
| Internet | 是 |
| 可视化 | TensorBoard 不勾选 |
| 模型 | 留空 |
| 数据集 1 | `suying / SSA试验训练数据`，英文 `CLE_TF_SACI_Gate1_Pilot_Map2_S0_20261125` |
| 数据集 2 | `suying / CLE-HFL-Stage5A-Seed1初始化`，历史登记英文名 `cle-hfl-stage5a-seed1-init` |
| 数据集 3 | `suying / CLE-HFL-Phase2B-冻结偏置`，英文 `cle-hfl-phase2b-frozen-bias` |
| 代码分支 | `exp/tf-saci`，提交 `22c502d` |
| 启动文件 | `scripts/openi_tf_saci_phase3a_entry.py` |

| 运行参数名 | 完整值 |
| --- | --- |
| `arm` | `m1` |
| `confirm_full` | `true` |
| `input_sha256` | `226946dd70d5c0d71a6d1a135fe3b8c0267cab8e4775b2e77f6e80313b905351` |
| `bias_sha256` | `623db43c828012d3608493422a028c2819bfcc302b1511edc4f322ac2a2a1bb2` |
| `initialization_sha256` | `644bad748fa439af6c32c5b1d3c1e80b25f1fa87e7b20c76079441cd923c3535` |
| `source_lock_sha256` | `d13d625c140ce45ba6b610c6421e98ec0f8c2701fa7e1bfe681eefd5d88fdd7d` |

成功启动应出现 `[phase3a] verified m1, V100S, Seed 1 initialization, inputs and source hashes`，随后出现四端初始化加载和 `round 000 start`。

回收目录 `C:/Users/asus/Desktop/FedPRIME-D2C/outputs/openi_downloads/tf_saci_cross_client_phase3a_20261211/m1/`

- `tf_saci_phase3a_m1_s1_recovery_outputs.tar.gz`
- `tf_saci_phase3a_m1_s1_STATUS.json`
- `tf_saci_phase3a_m1_s1_TRAIN.log`

## chujiu · M2

| 字段 | 填写值 |
| --- | --- |
| 登录账号与项目 | `chujiu`，`chujiu/fedprime-d2c` |
| 任务名 | `tf-saci-phase3a-m2-s1` |
| 描述 | `Phase 3A M2 跨端残差＋图投影+PoE，Map2 Training Seed 1，40轮` |
| 任务类型／智算中心 | 训练任务／启智混合智算集群（英伟达 GPU） |
| 资源 | 1×V100S 32 GB、8 核 CPU、50 GB 内存、1 节点 |
| 镜像 | `ubuntu22.04-cuda11.8.0-py310-torch2.1.0-tf2.14.0` |
| 时限 | 6 小时硬上限 |
| Internet | 是 |
| 可视化 | TensorBoard 不勾选 |
| 模型 | 留空 |
| 数据集 1 | `suying / SSA试验训练数据`，英文 `CLE_TF_SACI_Gate1_Pilot_Map2_S0_20261125` |
| 数据集 2 | `suying / CLE-HFL-Stage5A-Seed1初始化`，历史登记英文名 `cle-hfl-stage5a-seed1-init`，若已有同哈希的 `chujiu` 副本可选该副本 |
| 数据集 3 | `chujiu / CLE-HFL-Phase2B-冻结偏置`，英文 `cle-hfl-phase2b-frozen-bias` |
| 代码分支 | `exp/tf-saci`，提交 `22c502d` |
| 启动文件 | `scripts/openi_tf_saci_phase3a_entry.py` |

| 运行参数名 | 完整值 |
| --- | --- |
| `arm` | `m2` |
| `confirm_full` | `true` |
| `input_sha256` | `226946dd70d5c0d71a6d1a135fe3b8c0267cab8e4775b2e77f6e80313b905351` |
| `bias_sha256` | `623db43c828012d3608493422a028c2819bfcc302b1511edc4f322ac2a2a1bb2` |
| `initialization_sha256` | `644bad748fa439af6c32c5b1d3c1e80b25f1fa87e7b20c76079441cd923c3535` |
| `source_lock_sha256` | `d13d625c140ce45ba6b610c6421e98ec0f8c2701fa7e1bfe681eefd5d88fdd7d` |

成功启动应出现 `[phase3a] verified m2, V100S, Seed 1 initialization, inputs and source hashes`，随后出现四端初始化加载和 `round 000 start`。

回收目录 `C:/Users/asus/Desktop/FedPRIME-D2C/outputs/openi_downloads/tf_saci_cross_client_phase3a_20261211/m2/`

- `tf_saci_phase3a_m2_s1_recovery_outputs.tar.gz`
- `tf_saci_phase3a_m2_s1_STATUS.json`
- `tf_saci_phase3a_m2_s1_TRAIN.log`

三条任务合计最多 18 GPU 小时。恢复包包含 20/30/40 轮权重。若任务在完整回收前失败，下载可见的 partial 包、STATUS 和日志。验收逐臂核对环境、实际训练轨迹与三期权重。正式评价只读取终点及冻结内部 Dev，保留 `HOLD_DEV_PROVENANCE`。CPU 验收回执位于主工作区 `local_runs/tf_saci_cross_client_phase3a_20261211/PHASE3A_CPU_PREFLIGHT.json`。
