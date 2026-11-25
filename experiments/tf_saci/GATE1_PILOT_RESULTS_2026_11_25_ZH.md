# TF-SACI Gate 1-Pilot 回传验收

截至 2026-11-25，SSA-PoE 已通过本机验收，状态为 `training_complete_joint_evaluation_pending`。OpenI 任务 `suyin202611251488575` 显示 `SUCCEEDED`。CE-anchor 的本机接收目录为空，平台状态待确认。联合 sealed 评价尚未开始。

## SSA-PoE 训练验收

- OpenI 训练版本为 `6daf5dc`，回传的五项实际训练源码指纹均匹配。入口为 `scripts/openi_tf_saci_pilot_entry.py`，参数为 `arm=ssa_poe`、`confirm_pilot=true`、`skip_install=false`、`data_source` 留空，以及下列输入包 SHA-256。
- 核验输入包 SHA-256 `226946dd70d5c0d71a6d1a135fe3b8c0267cab8e4775b2e77f6e80313b905351`，输入清单 SHA-256 `f3661a5f339158ed8a575471be56ef1e4b5e1e07cf50ca409d2fa79ff2321ae1`，以及清单中每项训练输入。实际配置匹配 AsymHFL-val、map2、partition/training seed 0、alpha=1.0、rho=0.5、gamma=0.9、`phi_tex`、lambda=0.5、eta=1.0、零预训练、40 轮和 64×64 私有批次预算，公共批次为每轮 4×128。
- 外置状态与包内完成记录一致。日志和 CSV 各覆盖 40 轮，训练损失有限，逐轮记录的 held-out 指标为空。160 条私有首 batch 的增广后图像与标签哈希分别与冻结 AsymHFL–ERM、AsymHFL+PEW+BER 完全匹配。160 条首 batch 的加权损失复算一致。完整预算的回传保留首 batch 轨迹，公开与 audit batch 的逐批哈希来自先前配对 smoke。
- 第 20、30、40 轮各含四客户端权重。12 份权重均带本机 SHA-256，张量值有限，且通过对应架构的严格加载。第 40 轮四份哈希与完成记录一致。第 20/30 轮哈希来自最终恢复包里的快照。

| 回传文件 | 字节数 | SHA-256 |
| --- | ---: | --- |
| `tf_saci_ssa_poe_recovery_outputs.tar.gz` | 272419010 | `6559580588624dd6cd6ac21d41c18413bc49c1e8f003080f0dc2b677066aaccd` |
| `tf_saci_ssa_poe_STATUS.json` | 2262 | `a877d3afd6aaa46d6f3c24e476156b0ddae1883bb3d8a49ba0e5887d3ae3ece6` |
| `tf_saci_ssa_poe_TRAIN.log` | 18872 | `13f314ec8f0af116abb1b3a71e3169dd9e745ea81ed6e9edda411769f07ce96d` |

| 第 40 轮权重 | SHA-256 |
| --- | --- |
| `client_0.pt` | `21833ff315bfa5c327bf38f90fb8fce4db5a295f1ce17f9da534107f6969647d` |
| `client_1.pt` | `1cda93e9824ba75b8dce64153bca71acbffa1c07e8f8bf8eea55ff92fb3ed657` |
| `client_2.pt` | `0c659e1e5fc03c11ad5d34904b06d08e05e960d8634b5f270c07f0d63bb06bce` |
| `client_3.pt` | `7b70354c273719c1c1d4f0669704a1da90ab1107baf61c84a061a352790474b7` |

训练用 Tesla V100S-PCIE-32GB、PyTorch 2.1.0+cu118、torchvision 0.16.0+cu118、CUDA 11.8。训练段耗时 6,982.79 秒（1 小时 56 分 23 秒），40 个逐轮计时合计 6,960.70 秒，单轮 165.60–185.20 秒，峰值 CUDA 张量分配 3,774.86 MiB。固定 SSA 输入核验及描述符提取合计 5.88 CPU 秒，探针拟合 2.95 CPU 秒。旧两基线训练计时包含逐轮正式评价，计时差暂不能归因为 SSA 的速度收益。

## 冻结对照与统一评价

`gate0.json` 历史 PEW+BER 归档摘要漏写一位。两份对照恢复包的字节数和完整 SHA-256 已与 2026-10-25 的 [原始产物清单](../../deliverables/cle_v2_moderate_axis2_dose_formal_seed0_20261025/ARTIFACT_MANIFEST.csv)核验，四端权重均可严格加载。`pilot_evaluate.py` 改用该产物清单校验归档的臂名、文件名、字节数和完整哈希。历史 Gate 0 配置文件继续作为原探针缓存的身份记录。

本机验收记录和解包目录为 `C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_gate1_pilot_20261125/recovery_verified_ssa_poe_655958058862/`。`RECOVERY_AUDIT.json` 保存全部 12 份权重摘要与逐轮成本摘要。CE-anchor 到齐后，用同目录上一级的 `verify_return_20261125.py ssa_poe_ce_anchor` 验包。主评价包清单和两份对照恢复包已验明。

等 CE-anchor 第 40 轮权重验收通过，运行 `python -m experiments.tf_saci.pilot_evaluate`，先落盘四臂 `JOINT_FREEZE.json`，再读取 sealed 数据。统一报告 DSA、Clean、Corrupted、Mixed、Operator-grid、WCCA、CFG、逐客户端结果、源图配对 DSA 区间及计算成本。预定目标为 DSA ≤ 0.090024、Clean ≥ 48.700%、Mixed ≥ 42.354%，目前均待评价。

Pilot 的结论限于 map2、training seed 0 的固定参数探索。原 Gate 1 的开发集状态仍为 `HOLD_DEV_PROVENANCE`，独立确认需另立协议。方法重构讨论留待两臂评价和归档完成。
