# CLE-HFL 第三章 V1.1｜Seed 0 强基线统一评价准备报告与 OpenI 启动卡

2026-12-16 · 本地准备已完成，**未授权执行，暂勿提交**。本卡适用于一项历史固定权重评价。原分支 exp/tf-saci，V1.0 依据 `80dd84999a8bdf44d9ba9571425f6b64454a8c53`。评价代码提交 `901d9d9a30cf7ce6e296ec9f79a4d220d5f510f9`，本地未推送。文档提交与代码分开，最终准备 HEAD 见 `D:/ResearchProjects/FedPRIME-D2C/m2_convergence_v11_20261216/DELIVERY.json`。本轮无正式推理结果。

## 结论与边界

- RAHFL-fidelity 和 M2 的 Seed 0 末轮各四份均核过原 Recovery、成员 SHA-256、CPU strict load 和浮点张量有限性。架构依次 ResNet10、ResNet12、ShuffleNetG2、MobileNetV2。未做模型前向。原始训练输入 18 件一致，历史完整随机轨迹和实机环境证据仍不齐。
- RAHFL 记录保存 20/30/40。现有恢复包只有四个末轮模型和 round_state.pt，未发现独立第 8–10 轮权重。AugHFL 本机正式轻量包不含权重，原日志有第 40 轮进度包上传记录。云端留存和跨账号授权未获独立核实。若作者能直接找回原任务的 `cle_v2_moderate_aughfl_fidelity_formal_progress_round_040_outputs.tar.gz`，可另核身份并考虑同环境追加四模型。本卡固定八模型，不能直接多挂一个数据集自动扩臂。
- 既有统一推理、共享统计和附带桥接路径可用。仅 CPU 检查，包括两个精简包的八个端点、完整 Dev 指纹及顺序、RTX 缓存和抽样矩阵、两次合成抽样及模拟打包回读、错误轮次/顺序/TF32 拒绝。未实测本轮云端驱动、c2net、挂载、费用或跨设备差异。执行前仍需作者授权、正常同步代码、核验平台账号与资源。无须重训。
- [机器凭证](../../../deliverables/cle_hfl_m2_s0_dev_20261216/V11_EVIDENCE.json) · [端点及输入锁](../../../experiments/tf_saci/m2_s0_dev_inputs.json) · [推理](../../../scripts/openi_m2_s0_dev.py) · [统计与桥接](../../../experiments/tf_saci/m2_s0_dev_stats.py) · [科研原则](../../research/status/CLE_HFL_M2_RESEARCH_POSITIONING_AND_FUTURE_VALIDATION_ZH.md)。更多原件在 `D:/ResearchProjects/FedPRIME-D2C/m2_convergence_v11_20261216/analysis/`。

### 评价与设备桥接合同

Map2，Training Seed 0。只使用同一 Internal Dev 及第 40 轮。每模型 1,000 Clean、15,000 Balanced Corrupted、15,000 Grid，严重度及顺序依原清单，Grid 严重度 3。合计 248,000 张次。沿用 Phase 3A 的核验、图像读取、归一化和推理，核对 1,000 源图身份、行到源图与算子格的顺序、标签、绑定及覆盖。八模型同次任务串行，FP32、TF32 禁用、确定性、batch 64、eval 与 inference_mode，原始 logits 后 softmax，不加偏置。Dev 不参与训练、路由或选轮。

本地只用两份**本次云端**预测，经 CPU 复用 score/compare，输出 M2−RAHFL 的 DSA、Clean、Balanced Corrupted、Mixed、Grid、WCCA、CFG 及逐端区间、最差格迁移和零格变化。种子 20261201，一份共享 2,000×1,000 源图重数矩阵，按 64 次分块。每次按同源图在两臂、四端、所有视图上重算，WCCA 重新取 150 格最小值。保存逐次点值和差值，取 2.5/97.5 分位。重数矩阵 little-endian uint16 SHA-256 为 `9c3745b6885c526e08473ce618f4d500519bde60f88d5b979ce72bbe8e049904`，已与 Phase 2B 逐项比对。仅度量固定权重的源图抽样不确定性。

桥接核对 2B 训练验收、四份 M2 末轮、历史 Dev 清单、推理回执、缓存和原结果 SHA。2B 结果版 4d3f6df 至本轮的 stage5a_dev_inference.py 和模型 factory 无差异，核过归一化常量。旧端 RTX 3050 Laptop、Torch 2.8.0+cu126 对新端 V100S、Torch 2.1.0+cu118，设备与库共同变化。历史按相同源图格存储，无逐批时间顺序证明。对 Grid 全概率按端报告平均、P99、最大绝对误差及 argmax 一致率。另两视图仅有正确性布尔值，只报逐图命中翻转数。对照旧结果给出七项汇总与逐端云减本地差值。单设备对诊断不设事后等价线，不外推，不混用预测。身份异常先停查，保留原件。

## 一、输入数据集卡

**授权后每臂先查同字节原归档。** RAHFL 查历史日志文件名线索 cle-rahfl-recovt160583832，原任务账号与平台 ID 待核。M2 查 chujiu 的 tf-saci-phase2b-m2-s0。原输出仍在时可直接导出指定 Recovery 到下表私有目标。已有归档用实际所有者、名称和版本，在「数据集文件」核对后直接挂载。如无可访问原包，才把该臂的 compact 文件原样上传到拟建目标。两臂可以各选不同来源，每臂只能选一个版本、一个匹配包。Dev 直接复用。两个精简包均需上传时总计 182,111,094 B（173.67 MiB），两原包可挂则新增 0 B。

| 挂载 | 所有者 / 中文名 / 英文名 | 页面填写与简介 |
|---|---|---|
| RAHFL S0 | 拟建 chujiu / CLE-HFL-S0-RAHFL末轮 / cle-hfl-s0-rahfl-r40 | 私有，计算机视觉，图像分类，授权许可留空。简介填 CLE-HFL历史RAHFL-fidelity Seed0第40轮四端权重，仅用于内部Dev同评。 |
| M2 S0 | 拟建 chujiu / CLE-HFL-S0-M2末轮 / cle-hfl-s0-m2-r40 | 私有，计算机视觉，图像分类，授权许可留空。简介填 CLE-HFL Phase2B M2 Seed0第40轮四端权重，仅用于内部Dev同评。 |
| 固定 Dev | suying / CLE-HFL-内部Dev1000 / cle-hfl-internal-dev1000 | 搜索 suying/cle-hfl-internal-dev1000，授权访问后收藏，选「我收藏的」。保留原权限、分类、许可及说明。Phase 3A 已同账号核过文件，本轮仍须确认。 |

拟建条目仅在无可复用目标时使用。实际资源 ID、链接、版本、保留期与授权状态以平台为准，尚未确认。私有资源跨账号须先获授权，收藏不授予权限。chujiu 自有条目从「我拥有的」选择。不要挂 Seed 1 复验 M2、SSA 训练数据、初始化、冻结偏置或旧 Axis II 评价集。

| 身份 | 本机原件绝对路径，末段即远端文件名 | 字节 | SHA-256 |
|---|---|---:|---|
| rahfl recovery | `C:/Users/asus/Desktop/FedPRIME-D2C/outputs/openi_downloads/main_axis2_rahfl_formal_s0_20261104/cle_v2_moderate_rahfl_fidelity_formal_recovery_outputs.tar.gz` | 277,205,826 | `820bfdb53343781528cd67a81b98b1924e9a541bb580eaec2701731ff0dc7c17` |
| rahfl compact | `D:/ResearchProjects/FedPRIME-D2C/m2_convergence_v11_20261216/inputs/cle_s0_rahfl_round40.tar.gz` | 91,038,970 | `4d5e85537a3dbe2bd0637d4c5523b238247b3ffe031f9e0c74e02df3652abad9` |
| m2 recovery | `C:/Users/asus/Desktop/FedPRIME-D2C/outputs/openi_downloads/tf_saci_cross_client_phase2b_20261211/m2/tf_saci_phase2b_m2_s0_recovery_outputs.tar.gz` | 272,446,583 | `17c571e875d0a151373e12fec853c16629bf5f1d54710b205511c6290bad3cdb` |
| m2 compact | `D:/ResearchProjects/FedPRIME-D2C/m2_convergence_v11_20261216/inputs/cle_s0_m2_round40.tar.gz` | 91,072,124 | `600be44caf715114ad5a206c111859ce0b462f8242854eef9af9b883fde4e301` |
| Dev | `D:/ResearchProjects/FedPRIME-D2C/phase3a_cloud_eval_20261212/inputs/phase3a_internal_dev.tar.gz` | 80,937,382 | `f7c5f47c00c53c9a0347fe2a31edf91eaa8641e2c4d32a92b3cfc9731c64aebb` |

入口在 c2net 的 dataset_path（常见 /tmp/dataset）按文件名递归唯一匹配，不填本机路径。精简包无内置 manifest，使用代码内输入清单 `experiments/tf_saci/m2_s0_dev_inputs.json`。两种包只读取 `outputs/cle_v2_moderate_rahfl_fidelity_trainseed0/checkpoints/client_0.pt` 与 `outputs/m2/checkpoints/client_0.pt` 各自同级 C0–C3 原件。Dev 解出 internal_dev/manifest.json，SHA-256 `2e96b59bef4c85e3226a4bd9c8700e908ee3b95487c9312ea9c578d7c1c0b0ec`，源 ID 文件 SHA-256 `a9bcf1818d541a03001bc18bcc3ff96ac33a89ab8e1ee937646162be9bc4cc6e`。

## 二、正式任务卡（等待授权）

| 网页字段 | 填写值 |
|---|---|
| 登录账号 / 项目 | chujiu / fedprime-d2c |
| 类型 | 计算任务 → 训练任务，仅使用其 c2net 批处理环境，入口只推理 |
| 智算中心 | 启智混合智算集群 |
| 计算资源 | CPU/GPU，英伟达 GPU，单节点 |
| 访问 Internet | 否，沿用 3A 推理镜像，不安装包 |
| 可视化 | 不勾选 TensorBoard |
| 资源规格 | 1×V100（32GB），8 CPU，内存 50GB，入口强制实际单 V100S 32GB |
| 任务时限 | 建议上限 1 小时，网页无此项则作者看护。入口未设硬时限 |
| 任务名称 | `tf-saci-s0-rahfl-m2-dev` |
| 任务描述 | CLE-HFL Seed 0 RAHFL 与 M2 第40轮八模型 Internal Dev 统一推理，无训练 |
| 镜像 | `ubuntu22.04-cuda11.8.0-py310-torch2.1.0-tf2.14.0`，TorchVision 0.16.0+cu118 |
| 数据集 | RAHFL S0 末轮、M2 S0 末轮、suying 内部Dev1000 各一份 |
| 模型 | 留空 |
| 代码分支 | exp/tf-saci，授权同步后核对上述完整代码提交，或经核实仅附加文档的准备版本。当前本地 origin 快照 3efc991，不代表实时远端 |
| 启动文件 | `scripts/openi_m2_s0_dev.py` |
| 声明 | 作者阅读并勾选平台声明 |

**旧卡运行参数全部清空，只加以下两行，参数名不带短横线。**

| 参数名 | 网页值 |
|---|---|
| mode | `screen_s0` |
| code_sha256 | `1bf6682c3eea9abea58b3e743e715cf85095214826588779b66e67e19126192a` |

成本根据同镜像 Phase 3A 十二模型至打包前 71.217 秒作量级估计。本轮八模型含输入核验预计分钟级，建议预留 10–20 分钟含挂载、打包与上传，排队另计。旧页面 6 积分/时对应约 1–2 积分，按 1 小时预留 6 积分。当前费率、余额、挂载耗时及平台最小计费单位待查。无训练开销。

启动后核对 `[s0] verified V100S, Dev order and 8 terminal hashes`，两组 C0–C3 共八条 `round40 complete`，最后 `[s0] predictions complete; CPU acceptance pending`。原包和 compact 重复、文件缺失、指纹或设备不符均应停。失败只回收实际状态和日志，保留原件，不自动重试。

## 三、必要输出归档卡

本轮没有训练和新权重，不建训练 Recovery 数据集。默认只回收三个轻量原件。云端保存期、实际 ID、版本、链接及访问权限待网页确认。需要长期云端副本时另经作者确认后再按下表建空目标并从结果页导出，核对真实文件、SHA、版本与有效期。

| 字段 | 建议值 |
|---|---|
| 所属账号 | chujiu |
| 中文名称 | CLE-HFL-S0-强基线同评预测 |
| 英文名称 | cle-hfl-s0-strong-dev-predictions |
| 权限 / 分类 / 应用 / 许可 | 私有 / 计算机视觉 / 图像分类 / 留空 |
| 简介 | Seed0 RAHFL与M2八份末轮模型内部Dev预测、环境及验收回执，无训练权重 |
| 来源任务 | tf-saci-s0-rahfl-m2-dev |
| 结果下载或导出 | `cle_m2_s0_dev_predictions.tar.gz`、`cle_m2_s0_dev_STATUS.json`、`cle_m2_s0_dev_INFER.log` |
| 本机接收目录（已建） | `D:/ResearchProjects/FedPRIME-D2C/m2_convergence_v11_20261216/returns/` |
| 后续复用 | 仅给获准账号，搜索英文名，收藏并按版本挂载，逐件复核哈希 |

结果包含 INFERENCE_RUN.json 与八份 NPZ。status 应为 predictions_pending_cpu。回传成功不等于科学验收。仅在作者另行授权并收齐三件后，由 Codex 从本工作树按下列命令用 CPU 验收与统计。输出目录要求全新。

```powershell
& 'D:/anaconda3/envs/pytorch/python.exe' -B -m experiments.tf_saci.m2_s0_dev_stats --workspace 'C:/Users/asus/Desktop/FedPRIME-D2C' --returns 'D:/ResearchProjects/FedPRIME-D2C/m2_convergence_v11_20261216/returns' --output 'D:/ResearchProjects/FedPRIME-D2C/m2_convergence_v11_20261216/analysis/cloud_s0'
```

核对 S0_RESULTS.json、PAIRED_DRAWS.npz、CPU.jsonl 和归档回执。仅作固定权重统一评价筛查。保留 HOLD_DEV_PROVENANCE，不推断严格训练配对、独立泛化或多种子稳定性。无自动晋级。
