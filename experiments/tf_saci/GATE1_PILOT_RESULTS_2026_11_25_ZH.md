# TF-SACI Gate 1-Pilot 回传验收与统一评价

2026-11-29，两条 OpenI 训练臂验收通过，四臂统一 sealed 评价完成。**两条 SSA 臂均通过 Clean 和 Mixed 目标，均未达到 DSA 目标。** 相对 AsymHFL–ERM，两条 SSA 臂的四个客户端 DSA 均下降，汇总 Clean、Corrupted、Mixed 均上升。相对 PEW+BER，两条 SSA 臂的四个客户端 DSA 均更高，汇总 Clean、Corrupted、Mixed 也更高。结论范围为固定 map2、训练 seed 0 的探索性 Pilot。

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

## CE-anchor 训练验收

OpenI 任务 `tf-saci-pilot-anchor-s0`（`945493`）显示 `SUCCEEDED`。回传配置匹配 `6daf5dc` 的冻结训练合同，`phi_tex`、lambda=0.5、eta=0.5。两臂输入清单、运行时、GPU 型号、源码指纹一致，160 条首批次轨迹逐字节相同，SHA-256 为 `5aeb50e9d1bbfc3f7f6c3081218f16aa10140148579ef4d0fc420cae19a53db7`。CE-anchor 的 40 轮日志与 CSV、160 条首 batch 分类损失复算、20/30/40 轮的 12 份权重哈希与严格加载均通过。两臂共 24 份权重，第 40 轮的 8 份均与各自完成记录一致。

| 回传文件 | 字节数 | SHA-256 |
| --- | ---: | --- |
| `tf_saci_ssa_poe_ce_anchor_recovery_outputs.tar.gz` | 272428408 | `8de6c88776d2c5c53faa5de7bf964e58192bb410212224e884a77fc97e89b20c` |
| `tf_saci_ssa_poe_ce_anchor_STATUS.json` | 2272 | `16bdd108be24e1ac9caefd825ccbf67361216568c287659eeda146d1a01159c4` |
| `tf_saci_ssa_poe_ce_anchor_TRAIN.log` | 19032 | `165b0c13039a1456929a8cc8e99c2aac1001eccbdb59e4dfd99d7a8d8538a5a9` |

| 第 40 轮权重 | SHA-256 |
| --- | --- |
| `client_0.pt` | `f213b17bc6a624b3c76bea94974161ce5882a0b82f293bc4e1dc6e4238e43a79` |
| `client_1.pt` | `822568421f49f3b58e641adeec4eaff1f01976e51cdd5c64eaad8bc5c5651e12` |
| `client_2.pt` | `cec71e7f774bb06a3f7a62aea74258e448f9af7da41b602ce56a0dac54eb9f61` |
| `client_3.pt` | `4900728be796710d73224c00308f9bb1d44cfcdb7d2080248f40407739a493d4` |

## 冻结对照与评价口径

`gate0.json` 历史 PEW+BER 归档摘要漏写一位。两份对照恢复包的字节数和完整 SHA-256 已与 2026-10-25 的 [原始产物清单](../../deliverables/cle_v2_moderate_axis2_dose_formal_seed0_20261025/ARTIFACT_MANIFEST.csv)核验，四端权重均可严格加载。`pilot_evaluate.py` 改用该产物清单校验归档的臂名、文件名、字节数和完整哈希。历史 Gate 0 配置文件继续作为原探针缓存的身份记录。

使用 `5ef20d4` 的 `python -m experiments.tf_saci.pilot_evaluate` 在本机 RTX 3050 Laptop GPU 上评价。运行时为 PyTorch 2.8.0+cu126、torchvision 0.23.0+cu126、CUDA 12.6。先落盘四臂 16 份第 40 轮权重哈希的 `JOINT_FREEZE.json`，再读取 sealed 数据。评价后复核 16 份权重哈希与冻结记录一致。主评价归档与 10 月历史发布的 SHA-256 相符，归档与本机解包的评价清单及 15 项评价数组逐字节一致。

每客户端 1,000 张 Clean 图和 15,000 张 Balanced Corrupted 图。Operator-grid 为 1,000 个配对源图 × 15 个算子，固定 severity 3。Mixed 为 Clean 与 Corrupted 各占一半。汇总 WCCA 用四端合并计数后的 150 个类别×算子组求最小准确率。CFG 在每类计算算子准确率极差，再按类别平均。逐端 WCCA/CFG 在每个客户端内用相同规则计算。DSA 为原始量纲，其余表内准确率和准确率极差以百分比表示。

按概率缓存独立复算 DSA、Operator-grid 和源图配对区间，按分组计数复算 Corrupted、WCCA、CFG，并校验 Mixed 和目标判定。相对 10 月发布，重评两基线的 DSA 最大绝对差约 0.00000342，汇总准确率最大差 0.025 pp（ERM Clean）。对照差统一使用本次重评结果，冻结目标沿用原值 0.090024、48.700%、42.354%。[10 月发布表](../../deliverables/cle_v2_moderate_axis2_dose_formal_seed0_20261025/PAPER_TABLE.csv)

## 四臂汇总与冻结目标

| 方法 | DSA ↓ | Clean ↑ | Corrupted ↑ | Mixed ↑ | Operator-grid ↑ | WCCA ↑ | CFG ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AsymHFL–ERM | 0.184511 | 49.675 | 37.008 | 43.342 | 37.198 | 2.250 | 35.200 |
| AsymHFL+PEW+BER | 0.090026 | 45.350 | 37.777 | 41.563 | 38.162 | 2.500 | 28.575 |
| SSA-PoE | 0.132736 | 49.850 | 38.368 | 44.109 | 38.522 | 7.500 | 30.225 |
| SSA-PoE + CE-anchor | 0.150941 | 50.950 | 38.663 | 44.807 | 38.760 | 10.250 | 33.125 |

| Pilot 臂 | DSA ≤ 0.090024 | Clean ≥ 48.700% | Mixed ≥ 42.354% | 三项均达标 |
| --- | --- | --- | --- | --- |
| SSA-PoE | 未过，高 0.042712 | 通过，高 1.150 pp | 通过，高 1.755 pp | 否 |
| SSA-PoE + CE-anchor | 未过，高 0.060917 | 通过，高 2.250 pp | 通过，高 2.453 pp | 否 |

下表均为前者减后者。DSA 区间用同一批源图、2,000 次配对重采样构造，只反映这批冻结模型在评价源图上的不确定性。其余差值单位为百分点。

| 比较 | ΔDSA ［95% 区间］ | ΔClean | ΔCorrupted | ΔMixed | ΔGrid | ΔWCCA | ΔCFG |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PoE − ERM | −0.051775 ［−0.053657, −0.049896］ | +0.1750 | +1.3600 | +0.7675 | +1.3233 | +5.2500 | −4.9750 |
| PoE − PEW+BER | +0.042710 ［+0.040438, +0.045046］ | +4.5000 | +0.5917 | +2.5458 | +0.3600 | +5.0000 | +1.6500 |
| CE-anchor − ERM | −0.033570 ［−0.035391, −0.031838］ | +1.2750 | +1.6550 | +1.4650 | +1.5617 | +8.0000 | −2.0750 |
| CE-anchor − PEW+BER | +0.060915 ［+0.058422, +0.063450］ | +5.6000 | +0.8867 | +3.2433 | +0.5983 | +7.7500 | +4.5500 |
| CE-anchor − PoE | +0.018205 ［+0.016483, +0.020017］ | +1.1000 | +0.2950 | +0.6975 | +0.2383 | +2.7500 | +2.9000 |

两臂在本次配对中均改善了相对 ERM 的 DSA 和汇总效用。PoE 的 DSA 降幅更大，CE-anchor 的 Clean 四端均提升，Mixed 三端提升，且汇总 WCCA 更高。代价是 CE-anchor 有三端 DSA 高于 PoE，汇总 CFG 也增加 2.900 pp。相对 PEW+BER，两臂在汇总效用和 WCCA 上获益，但 DSA 和 CFG 更高，未实现预定的联合目标。汇总 WCCA 的改善在逐端最差组上没有体现，四种方法的四个客户端各自都存在零准确率组。

## 逐客户端结果

| 方法 | 客户端 | DSA ↓ | Clean ↑ | Corrupted ↑ | Mixed ↑ | Operator-grid ↑ | WCCA ↑ | CFG ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AsymHFL–ERM | 0 | 0.089341 | 51.500 | 40.753 | 46.127 | 40.747 | 0.000 | 43.700 |
| AsymHFL–ERM | 1 | 0.174535 | 40.100 | 32.247 | 36.173 | 32.607 | 0.000 | 46.400 |
| AsymHFL–ERM | 2 | 0.224499 | 51.200 | 39.107 | 45.153 | 39.887 | 0.000 | 67.700 |
| AsymHFL–ERM | 3 | 0.249668 | 55.900 | 35.927 | 45.913 | 35.553 | 0.000 | 67.000 |
| AsymHFL+PEW+BER | 0 | 0.054393 | 45.200 | 39.907 | 42.553 | 40.313 | 0.000 | 35.600 |
| AsymHFL+PEW+BER | 1 | 0.088103 | 39.500 | 33.900 | 36.700 | 34.113 | 0.000 | 42.600 |
| AsymHFL+PEW+BER | 2 | 0.111353 | 51.900 | 41.420 | 46.660 | 42.040 | 0.000 | 54.100 |
| AsymHFL+PEW+BER | 3 | 0.106254 | 44.800 | 35.880 | 40.340 | 36.180 | 0.000 | 47.300 |
| SSA-PoE | 0 | 0.073954 | 49.300 | 40.260 | 44.780 | 40.860 | 0.000 | 41.500 |
| SSA-PoE | 1 | 0.154214 | 40.900 | 32.427 | 36.663 | 33.053 | 0.000 | 42.700 |
| SSA-PoE | 2 | 0.135670 | 49.800 | 40.333 | 45.067 | 40.527 | 0.000 | 53.100 |
| SSA-PoE | 3 | 0.167104 | 59.400 | 40.453 | 49.927 | 39.647 | 0.000 | 61.600 |
| SSA-PoE + CE-anchor | 0 | 0.085602 | 52.000 | 40.220 | 46.110 | 40.613 | 0.000 | 42.600 |
| SSA-PoE + CE-anchor | 1 | 0.144996 | 41.600 | 33.140 | 37.370 | 33.353 | 0.000 | 43.600 |
| SSA-PoE + CE-anchor | 2 | 0.183195 | 50.100 | 39.880 | 44.990 | 40.387 | 0.000 | 58.600 |
| SSA-PoE + CE-anchor | 3 | 0.189970 | 60.100 | 41.413 | 50.757 | 40.687 | 0.000 | 63.500 |

## 计算成本与产物

| 方法 | 训练段（秒） | 40 轮计时合计（秒） | 单轮范围（秒） | 训练峰值 CUDA 张量分配（MiB） | 本机统一评价（秒） |
| --- | ---: | ---: | ---: | ---: | ---: |
| AsymHFL–ERM | 38628.94 | 38604.13 | 411.45–1053.78 | 3775.86 | 32.00 |
| AsymHFL+PEW+BER | 37596.79 | 37559.44 | 193.97–1036.11 | 3776.80 | 32.21 |
| SSA-PoE | 6982.79 | 6960.70 | 165.60–185.20 | 3774.86 | 40.91 |
| SSA-PoE + CE-anchor | 9828.57 | 9805.63 | 225.69–330.50 | 3776.30 | 30.83 |

两条 SSA 共用同一份预计算探针缓存。缓存的输入核验与描述符计算为 5.88 CPU 秒，拟合为 2.95 CPU 秒。统一评价四臂计时合计约 135.94 秒，计时覆盖逐臂推理及指标计算。历史两基线训练轮内含正式逐轮评价，表内训练时间仅用于记录各次任务的实际成本。两条 SSA 的单次 OpenI 运行时间之差也未经同机重复测量，新增损失计算的独立开销仍无可靠估计。

本机根目录为 `C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_gate1_pilot_20261125/`。两份 `RECOVERY_AUDIT.json` 分别在 `recovery_verified_ssa_poe_655958058862/` 与 `recovery_verified_ssa_poe_ce_anchor_8de6c88776d2/`，包含各 12 份权重摘要。`joint_evaluation_20261129/` 保存四臂概率缓存、逐端及汇总类×算子计数、下列评价记录。各臂完整逐轮时间保留于恢复包的 `metrics.csv`。

| 评价记录 | SHA-256 |
| --- | --- |
| `JOINT_FREEZE.json` | `f2315e5350beb06a1414889423189fb575ec74a78eacf4bb19c2f6fd3d7c266b` |
| `RESULTS.json` | `b2cb0aadf31aae391547862179e7fb6e908b65b89359cd407989e445aabb4df0` |
| `SEALED_INPUT_AUDIT.json` | `6d81c93444315ee81d102e230deaff7088f8674b8bf9bd969a347f98d5061c66` |
| `RECOMPUTE_AUDIT.json` | `4e78569a6af2a48ed40403c9705d0897ef0ad8a3493c5e6a2da6e2e1e210e71d` |

原 Gate 1 开发集状态仍为 `HOLD_DEV_PROVENANCE`。本轮使用预先固定的参数，结论限于单训练种子探索。CE-anchor 的效用与 DSA 权衡可以用于解释当前设计，独立确认与后续方法设计需另立协议。
