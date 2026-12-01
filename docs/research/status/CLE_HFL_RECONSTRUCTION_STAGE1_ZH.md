# CLE-HFL 重构 Stage 1 · CC-Mix 验证准备与统一开发协议

日期 2026-12-01（Asia/Shanghai）。**Stage 1 本机准备通过，Stage 2 计划新增两条 40 轮 GPU 任务，当前等待批准。** 旧 ERM、PEW+BER、SSA-PoE 与 SSA-PoE+CE-anchor 四组第 40 轮权重可复用于本次统一内部 Dev。该资格依据实际配置、数据和权重身份，实验数据带历史暴露。

## 1. 工作区与冻结资产

执行目录为 `C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_worktree`，分支 `exp/tf-saci`。初始 HEAD `27db5da543caa69f1af14771f8e1ab8702afd9dd`，本地 `main` `81d7a7854d7b92ed18bc6c25ba8fd4b0a5b93e87`，本地 `origin/exp/tf-saci` 跟踪引用 `6daf5dcf7c50fc27cc7defff0fd5817b5a8995f7`（未刷新）。初始暂存区为空，唯一已有未跟踪文件是上一阶段审计报告。原文件保留，SHA-256 为 `9796328e556472b141705cdddd1cbdf6e7a472db5da90554d6d0078739ed73ca`。

前置依据包括 Gate 0 实际代码和报告、Gate 1 来源审计、原 TF-SACI 分支设计说明与本次给出的完整新协议。原提案 ZIP 的历史摘要保存在 `gate0.json`，本机所查位置未找到 ZIP 本体。此前 SSA Pilot 两臂相对 ERM 改善 DSA 和效用，原联合重构门槛仍未通过。两臂继续作为固定对照。新阶段并列测试特征空间干预，PS-PID 暂缓。CLE 定义、配对 DSA、local-first 的归因边界和原 PEW+BER 研究资产继续作为比较依据。

原输入/结果位于主工作区的 `local_runs/cle_v2_moderate_alpha10_rho05/`、`outputs/openi_downloads/moderate_asymhfl_{erm,pew_ber}_formal_s0_20261025/`、`outputs/openi_downloads/tf_saci_gate1_pilot_20261125/` 与 `local_runs/tf_saci_gate1_pilot_20261125/`。此次用独立目录 `C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_cc_mix_stage1_20261201`（下文称 Stage 1 本机目录）。原历史 sealed 数组及预测缓存未读取用于选择。现有运行入口的共享变更只增加默认关闭的单视图回调。复验旧 SSA 历史程序时应以当时 `6daf5dc` 的源码指纹为准。

[前置审计](CLE_HFL_RECONSTRUCTION_PRE_AUDIT_ZH.md) · [TF-SACI 原分支说明](../../../experiments/tf_saci/README.md) · [Gate 0](../../../experiments/tf_saci/RESULTS_2026_11_23_ZH.md) · [Gate 1 来源审计](../../../experiments/tf_saci/GATE1_DEV_AUDIT_2026_11_24_ZH.md) · [原 Pilot 验收](../../../experiments/tf_saci/GATE1_PILOT_RESULTS_2026_11_25_ZH.md)

## 2. 冻结训练与六臂配置

Moderate CLE-v2，Map2（binding seed 2）、partition/training seed 0、alpha=1.0、rho=0.5、gamma=0.9。私有 CIFAR-10，公开 CIFAR-100 固定 5,000。四端 strict AsymHFL-val、原标准单视图增广、原 fit/audit 及采样顺序、原 seed-0 初始化、零预训练。40 轮，1 local epoch，每端每轮至多 64×64 私有样本批次，公共每轮 4×128。Adam lr=0.001、weight decay=0、clip=5。四端实际顺序 ResNet10、ResNet12、ShuffleNet、MobileNetV2，fit/audit 分别为 8501/1499、8500/1500、8496/1504、8498/1502。`training_config` 先加载并核对完整预算，再对 CPU smoke 明确降为 2 轮、每端每轮 2 批及 640 张公共池，公共批大小和每轮批次数保留。

| 臂 | 实际私有干预 | 执行方案与复用资格 |
| --- | --- | --- |
| A0 · `asymhfl_erm` | 单视图 mean CE | 恢复包按原产物清单校验，合同与 resolved 一致，4/4 终点张量严格加载，复用 |
| A1 · `asymhfl_pew_ber` | 冻结 hard PEW，hard BER CE。仅该干预分支用 PEW | 恢复包、配置、四端权重和公开 PEW 权重/载体链核验通过，复用 |
| A2 · `ssa_poe` | 冻结 `phi_tex` OOF，lambda=0.5、eta=1.0 | 完成记录与原四臂锁一致，缓存逐端对齐当前 fit 行、source ID 与标签，复用 |
| A3 · `ssa_poe_ce_anchor` | 同一 OOF，lambda=0.5、eta=0.5 | 相同校验，四端权重与配置冻结，复用 |
| A4 · `mixstyle_vanilla` | post-stem MixStyle，批内随机置换选供体，普通 mean CE | 已通过 CPU smoke，待批准新增 1 条 40 轮训练 |
| A5 · `cc_mix` | 同层级，同概率和 Beta，只将供体改为先均匀选当前批次可用类别，再均匀选类内样本 | 已通过 CPU smoke，待批准新增 1 条 40 轮训练 |

归档 A0–A3 的全部 16 份最终权重重新核验并严格加载。四份 resolved 核对时只排除绝对路径、任务名、保存轮次和已有方法干预键。A1 的外层 `method_name=fedease` 也先验明，随后与 `rahfl` 对齐比较其余字段。四组的 160 条私有首 batch JSONL 完全一致，SHA-256 `5aeb50e9d1bbfc3f7f6c3081218f16aa10140148579ef4d0fc420cae19a53db7`。共同训练输入与 SSA 白名单共同字段（fit/audit、四端图像/标签/source ID、公开端与初始化）逐文件 SHA-256 一致。历史 loader/运行时的全量公共和每一步私有轨迹缺失，复用资格限于这个内部固定预算比较。A0/A1 原训练有逐轮报告。A2–A5 使用白名单隔离评价，并继承对旧顺序 evaluator CPU RNG 消耗的补偿。路由模型状态可随干预变化。

本机目录的 `STAGE2_MATRIX.json` 包含四臂复用记录和两臂经解析的完整训练配置，A4/A5 的 resolved 预览为 `verified_launch_configs/{mixstyle_vanilla,cc_mix}.json`。`reuse_audit_verified/REUSE_LOCK.json` 绑定四个可复用终点和训练输入身份，SHA-256 `f9e205fd1672f35e4a7c801e6317a3751b03150a82e593084ae958bd9aede1bf`。两新臂都固定保存 20/30/40 轮（四端共 12 份/臂），主评价只用 40 轮。训练端完整资格需在回传验收时重新核验源指纹、轮数和首批轨迹。

## 3. 内部 Dev 及历史暴露

实际选择原 CIFAR-10 train 的 10,000 张差集来源，采用内部开发口径。源图 ID 与当前 fit（33,995）/audit（6,005）的交集均为 0。核验当前仓库的源 ID 与原 tar 标签一致。整个 10,000 候选池与当前 40,000 张私有源图、完整 50,000 张 CIFAR-100 train 载体均无逐像素重复，池内无逐像素重复。原 PEW 的初始训练、经 map2 复用、moderate 再复用的权重摘要逐段一致，原训练载体 tar 与当前 CIFAR-100 tar 一致，PEW 从该载体取 5,000 并分公共验证。没有发现候选进入 PEW 载体或其公验。SSA OOF 每端严格等于当前 fit 样本集合，主模型随机初始化且没有预训练。A4/A5 的白名单只允许当前训练资产，不读取 PEW、SSA 缓存、真实损坏标签、绑定表或 Dev 数据。核验仅覆盖现存训练链、源 ID 与精确内容，跨库近重复未认证。

候选类 0–9 支持数为 `[922,987,796,840,955,953,1314,1057,1170,1006]`。用独立 NumPy RNG seed `20261201` 在各类无放回采样 100，排序后输出 1,000 个共享源，所有臂和客户端共用。若不足，固定用 `min(100, 十类最小支持)`，支持低于 2 停止。选择过程不使用历史使用标记或任何模型表现。Clean 每端 1,000 张。Balanced Corrupted 每端 15,000 张，保留原 seen/unseen 拼接与随机 severity 1–5 的冻结规则。配对 DSA grid 也是 1,000×15，但固定 severity 3。两个数据视图均沿用旧损坏 RNG `20260909`、算子和 map2 绑定定义。Mixed 仍为前两项各 50%。所有视图用本地 source 位置及 `dev_source_ids.npy` 映射回同一个原始 train ID。

| 用途 | 10,000 池已知重合 | 1,000 Dev 已知重合 |
| --- | ---: | ---: |
| 当前 fit / audit | 0 / 0 | 0 / 0 |
| Phase-A1a fit / audit | 6,826 / 1,138 | 705 / 102 |
| 历史 Axis I fit / audit | 6,826 / 1,138 | 705 / 102 |
| Kaggle 历史 fit / route / eval | 1,606 / 203 / 206 | 160 / 15 / 26 |
| 已核实暴露并集 | 8,363 | 844 |
| 有无额外历史暴露仍未查明 | 1,637 | 156 |

原 `HOLD_DEV_PROVENANCE` 继续约束严格独立开发/确认。新协议只允许在明确历史暴露且与当前六臂训练隔离的同域内部 Dev 上比较。CINIC-10 纯 ImageNet 子集、CIFAR-10.1 v6、重新划分 CIFAR-10 fit/dev 为按顺序的备选，当前无须切换。若新证据使本方案失效，先核验子集、许可和去重。最后一种会破坏原四臂严格匹配资格，需重训匹配对照。后续固定方法再做已有标准基准、Map3/新划分与多 seed、外部泛化以及 CIFAR-100-C 第二任务。更换 map 和种子不会消除历史测试源图暴露。

| Stage 1 本机产物 | SHA-256 |
| --- | --- |
| `internal_dev/manifest.json`（绑定、配对、逐文件校验） | `2e96b59bef4c85e3226a4bd9c8700e908ee3b95487c9312ea9c578d7c1c0b0ec` |
| `internal_dev/SOURCE_ROLES.json` | `80ef77619c79d1227ed30ad0c9d84616b4fa509d3a898ac1ffcf3eea547697f5` |
| `internal_dev/dev_source_ids.npy` | `a9bcf1818d541a03001bc18bcc3ff96ac33a89ab8e1ee937646162be9bc4cc6e` |
| `internal_dev/candidate_source_ids.npy` | `d88decc33268b35464c441e48ed3e8c559123ad84ffa05e9d150953f8a068a6b` |
| `STAGE2_MATRIX.json` | `689a8104a6e1e11590b35ae543ad8fe250e2814bb39b55b1bb0adbbc19477df4` |

数据准备入口为 `python -m experiments.tf_saci.cc_mix_data train|dev`。输入包严格白名单，索引与评价分别落盘，`internal_dev` 只留本机。复建的 Dev 清单逐字节一致，包含所有数组的摘要。源码和参数已在任何科学性 Dev 结果之前冻结。六臂评价仅运行了 20 个源的工程 smoke，未生成正式预算的候选 Dev 结果。[数据准备](../../../experiments/tf_saci/cc_mix_data.py) · [冻结参数、门槛](../../../experiments/tf_saci/cc_mix_stage1.json)


## 4. 实现、隔离和工程验收

A4 使用随机置换，等价于每个接收者的边际供体在样本间均匀，批内供体有置换的对应约束。A5 从批内出现的类别中有放回均匀采样，再在该类样本中均匀采样。两臂允许同类、自身，并且选择公式都不按接收者类别筛选。A5 的类均衡关于给定批次可用类。随批次组成变化的类别条件分布仍可能不同。

四种模型插入在 CIFAR stem 的 Conv→BatchNorm→ReLU 后、首个主块前（`model.backbone[2]`，同时验证三个模块类型）。被干预的特征为 ResNet10/12 的 64×32×32、ShuffleNet 的 24×32×32 和 MobileNetV2 的 32×32×32。每样本每通道计算空间均值和总体方差，标准差为 `sqrt(var+1e−6)`，统计量与梯度图分离。激活概率以 batch 为单位取 0.5，每样本独立取 Beta(0.1,0.1) 作为保留自身风格的 \(\lambda\)。均值和标准差分别线性插值，再对归一化的原特征仿射还原。原任务标签、分类 CE 和每样本的等权归约保留。首批固定值取自 MixStyle 原工作，用统一、无 Dev 选参的通用对照校准。在四个 stem 只插入一次。两臂用由 `(stage seed=20261201,client,round)` 派生的独立 NumPy 激活/系数流和供体流。候选供体改变不改变激活条件及 Beta 流。单样本批直接原路径，单类批从该类选，缺失类不进入候选类集。[MixStyle 原始论文](https://openreview.net/forum?id=6xHJ37MVxxp) · [供体和统计实现](../../../experiments/tf_saci/cc_mix.py)

训练在普通 CE 单视图函数中调用回调。Hook 仅存在于一次私有前向，异常也即时清理，权重/参数形状不变。公共 KD、通信 audit、普通推理均走无 hook 原路径。首批两臂每 batch 一次任务前向。开启时增加两项空间统计、批量索引、插值与 NCHW 元素变换，CPU 专用 RNG 和短标签传输。以 B=64、FP32 计，一个额外同大小 NCHW tensor 的大小依客户端为 16、16、6、8 MiB，实际多个临时张量的峰值及 GPU 延迟留待运行测量。无需额外原视图、JSD/DCL、SSA、频域、队列或额外训练损失。

AugHFL/RAHFL 多视图路径现有回调 guard 会拒绝该用法。未来需要明确同源视图是否共享供体/混合系数、哪些视图参与一致性，以及 DCL backbone 的二次前向是否做同步干预。各视图独立混合可把不同风格强行对齐，污染一致性归因。共享风格虽能维持同源可比性，也可能同时改变语义。当前单视图对照不能说明比 AugMix 更轻量。[私有回调](../../../fedprime/methods/local_rahfl.py) · [训练入口](../../../experiments/tf_saci/cc_mix_train.py)

| 验证 | 本机结果 |
| --- | --- |
| 聚焦单测和 SSA 回归 | 29 项通过，含 4 架构实际前向/有限梯度、形状、关闭恒等路径、hook 异常清理、两种 RNG、单类和单样本、配置、Dev fallback、梯度对照、门槛与白名单回收 |
| 训练包真实解包 | 与包 SHA、清单 SHA、19 个文件（18 个训练文件及清单）一致 |
| 两臂 CPU AsymHFL smoke | 真实冻结初始化与四架构，2 轮×2 私有批/端。8 条首私有批（与原正式前 8 条也一致）、8 条公共批、4×12 条 audit 批逐字节相同。每臂 16 条混合记录，9 次激活和各批 Beta 完全一致，激活的 9 个供体序列均不同。四端均保存权重、逐轮 loss 有限。CPU 训练段约 105.31 s / 96.41 s，属于工程计时 |
| 六臂 Dev 工程 smoke | 20 个固定 Dev 源 × 15 算子，四个冻结参照及两个 CPU smoke 权重通过加载、先锁后读、统一输出各组和各端指标。该入口在 smoke 下跳过科学门槛和正式配对区间。短程指标未用于比较或选参 |

## 5. 固定 fit 的 BER 四目标离线诊断

使用锁定的四端 ERM 40 轮状态。每端预固定两批 ×64 个互异 fit 样本，存盘视图同一前向、同一 logits。模型为 eval，调用 `torch.autograd.grad`，未执行参数更新，运行中复核 BN 等全部 buffer 和参数 `.grad` 未变化。主对照覆盖所有已观察组（共同 min=1），额外按官方 min=2 对四目标统一遮罩。经验类质量在有效组上按支持保持，类均衡在有效类上等权。每目标全 fit 质量总和为 1，统一以 `N_fit/B` 将样本质量乘入 CE。以下为两批均值，clip 次数是假定使用既有阈值 5 的范数模拟。逐样本倍率、每批和 min=2 全量在 `FIT_PROBES.json`。

| Client | 目标 | Fit ESS | 批倍率和 | Loss | Logit 梯度 L2 | 参数 L2 | 与同支持 ERM cosine | 模拟 clip 后 L2 | 触发/2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | erm | 8501.0000 | 64.0000 | 0.3800 | 0.0549 | 4.2595 | 1.0000 | 4.0402 | 1 |
| 0 | class_balanced_ce | 255.1681 | 40.5672 | 0.2881 | 0.0468 | 3.3131 | 0.9066 | 3.3131 | 0 |
| 0 | environment_only_ber | 2321.0943 | 55.6068 | 0.2866 | 0.0703 | 4.1482 | 0.7785 | 3.8969 | 1 |
| 0 | full_ber | 227.4731 | 38.5423 | 0.2233 | 0.0640 | 3.6762 | 0.6525 | 3.6762 | 0 |
| 1 | erm | 8500.0000 | 64.0000 | 0.3706 | 0.0573 | 7.7121 | 1.0000 | 5.0000 | 2 |
| 1 | class_balanced_ce | 4596.4000 | 66.2454 | 0.7184 | 0.1312 | 14.0606 | 0.9330 | 5.0000 | 2 |
| 1 | environment_only_ber | 1760.2266 | 51.8482 | 0.3750 | 0.0913 | 7.9693 | 0.8865 | 3.8962 | 1 |
| 1 | full_ber | 1750.7939 | 53.9094 | 0.6289 | 0.1589 | 14.5240 | 0.8130 | 5.0000 | 2 |
| 2 | erm | 8496.0000 | 64.0000 | 0.4920 | 0.0575 | 5.8294 | 1.0000 | 4.8947 | 1 |
| 2 | class_balanced_ce | 975.4694 | 98.8238 | 3.2861 | 0.6760 | 29.6656 | 0.4783 | 5.0000 | 2 |
| 2 | environment_only_ber | 1698.1615 | 53.2235 | 0.4489 | 0.0993 | 8.1810 | 0.6040 | 4.8626 | 1 |
| 2 | full_ber | 700.8295 | 82.8891 | 2.8306 | 0.5790 | 25.2410 | 0.4570 | 5.0000 | 2 |
| 3 | erm | 8498.0000 | 64.0000 | 0.6851 | 0.0710 | 6.8637 | 1.0000 | 5.0000 | 2 |
| 3 | class_balanced_ce | 2316.6860 | 51.2802 | 0.5571 | 0.0604 | 5.6231 | 0.9725 | 4.6737 | 1 |
| 3 | environment_only_ber | 2180.8014 | 79.6824 | 0.7041 | 0.1556 | 11.4035 | 0.7605 | 5.0000 | 2 |
| 3 | full_ber | 1427.2415 | 62.0702 | 0.5586 | 0.1203 | 8.5202 | 0.7039 | 5.0000 | 2 |

C1/C2/C3 的完整 BER 在这两批的平均参数范数高于 ERM，C0 较低。梯度方向也有变化。C2 的两层干预联合后参数范数和方向变化较大。min=2 的最大敏感性在 C2，四目标和两批内最大 loss/参数范数变化约 0.9695/8.8081。C0/C3 的最大参数范数变化小于 0.011，C1 无变化。本诊断给出了同 logits 的即时证据，历史训练的梯度分布、裁剪频率、Adam 状态及效用因果机制仍待验证。[诊断入口](../../../experiments/tf_saci/cc_mix_probe.py)

## 6. 固定 fit 无训练特征探针

同一四端冻结 ERM 权重。每端取固定四个自然 fit 批×64 做扰动，另在每个有支持类别最多取 24 个源做五折线性探针，输入 post-stem 通道均值和标准差。该 fit 内探针衡量从训练过的模型可读出的类别信息。对两供体策略，每批额外取 64 次供体向量用于分布核验。扰动测试固定自身统计保留量 \(0.2/0.5/0.8\) 分析强度，Stage 2 使用已冻结的 Beta 参数。

| Client | 五折平衡准确率 / 折内先验基线 | Stratified n | 固定批原准确率 | Vanilla 三强度准确率 | CC-Mix 三强度准确率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 35.00 / 8.33 | 219 | 83.98 | 67.97 / 76.17 / 82.03 | 63.28 / 76.17 / 82.42 |
| 1 | 48.81 / 11.90 | 168 | 85.55 | 76.95 / 82.03 / 84.77 | 71.88 / 78.52 / 83.98 |
| 2 | 41.25 / 8.33 | 228 | 84.38 | 67.58 / 76.56 / 81.64 | 65.63 / 75.39 / 82.42 |
| 3 | 37.50 / 8.33 | 240 | 77.34 | 67.19 / 73.83 / 77.73 | 67.97 / 74.22 / 78.91 |

在保留量 0.5 时，两种策略的均值/标准差变化、预测一致性及正确类 margin 变化如下。

| Client | Vanilla mean/SD 变化 | Vanilla 一致率 / margin Δ | CC-Mix mean/SD 变化 | CC-Mix 一致率 / margin Δ |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.103 / 0.114 | 85.55% / −0.465 | 0.106 / 0.119 | 86.72% / −0.610 |
| 1 | 0.099 / 0.108 | 87.50% / −0.810 | 0.106 / 0.116 | 87.89% / −0.809 |
| 2 | 0.160 / 0.115 | 81.25% / −0.811 | 0.159 / 0.111 | 79.30% / −0.885 |
| 3 | 0.135 / 0.111 | 85.94% / −0.358 | 0.138 / 0.110 | 85.16% / −0.351 |

CC-Mix 在 0.5 时，C0 飞机（n=63）准确率 95.24%→88.89%，船（n=59）88.14%→83.05%。C1 青蛙（n=41）87.80%→68.29%。C2 青蛙（n=43）97.67%→79.07%，船（n=49）维持 97.96%。C3 飞机（n=25）维持 88.00%，该端青蛙和船仅 2、4 张。三个关注类各端的两策略、各强度 margin、变化和支持数全部保留在本机 JSON。颜色是否起语义作用仍未识别，冻结模型的强干预可发现风险，训练效果留待验证。

每个客户端、每臂的供体统计共有 16,384 项。以 C1 为例，Vanilla 供体中类 5 为 4,864，CC-Mix 为 2,471。四批均缺失的类 7/8/9 均为 0。接收类×供体类联合经验分布与给定 batch 构成的理论期望 TV，Vanilla 四端为 `0.0161/0.0161/0.0225/0.0273`，CC-Mix 为 `0.0200/0.0150/0.0221/0.0285`。给定批次的期望本身随可用类改变，混合统计还保留原样本成分。以上抽样检查不构成严格独立或去偏的证据。

本机 `FIT_PROBES.json` 含诊断样本 ID、逐样本有效权重、四目标/两遮罩、实际供体列联表、所有强度和逐类指标，SHA-256 `fd3dd02594e658f1c9794ef9ed9ef36e74133ba242af99627ab7f9f823a6387c`。

## 7. Stage 2 分级 Go/No-Go 与回收

门槛写入固定 `cc_mix_stage1.json`（SHA-256 `d0731ffeea39537f253f981e1442ba1dd3306f52671dc89e2cb27aa5ae470895`）。实际意义的 DSA 幅度预设为 A 的 0.010（方向性概率质量约 1 pp）及 B 的 0.005，避免把极小变化自动当作机制效应。所有阈值使用本轮同 Dev 相对差值。评估先校验/冻结四组既有和两组回传 checkpoint，再验 Dev 哈希并读取，统一输出 DSA、Clean、Balanced Corrupted、Mixed、Grid、WCCA、CFG、逐端/逐类/逐算子数据、源图配对区间和成本。

| Gate | 预登记通过条件 | 失败含义 |
| --- | --- | --- |
| A 基础有效性 | 相对 ERM 的 DSA 差 ≤ −0.010、源图配对 95% 区间上界 <0。汇总 Clean 和 Mixed 分别 ≥ ERM −1.0pp，四端两项分别 ≥ 对应 ERM −3.0pp | 本固定干预未同时保住效用与去偏 |
| B CC-Mix 特异性 | A5 先过 A，相对 A4 的 DSA 差 ≤ −0.005、区间上界 <0，汇总 Clean、Mixed 均不低于 A4 超过 0.5pp。A4 此门不适用 | 两者相近或条件失败，当前证据无法确认类别均衡供体的增益 |
| C 替代潜力 | 先过 A。相对 PEW+BER 的 DSA 差 95% 上界 ≤0。Clean、Mixed 均不低于 PEW+BER，且至少一项 ≥ 对应值+0.5pp | 暂无完整替代信号，保留单独模块和互补性的设计空间 |

2,000 次重采样（种子 20261201）以源图为单位，所有算子和客户端共享索引。这描述固定模型上的源图不确定性。单训练 seed 无法证明训练随机性稳定。缺权重、预算或固定轨迹不一致为 `HOLD`。SSA 两臂按同 Dev 评价但保留历史判定。SSA 和 CC-Mix 均有效且互有优势时才讨论四臂互补性，并先核对 SSA 偏置与新特征视图匹配。RAHFL/AugHFL 的旧 Axis II 仍是竞争基准，后续还需匹配 RAHFL 插件、不同 gamma（含无绑定安全性）、新 map、种子和第二任务。

## 8. 可执行启动与评价命令

工作目录为本报告第 1 节的 worktree。Windows 本机入口可复现已通过的 A4/A5 CPU smoke，输出须为新路径。

```powershell
$run = 'C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_cc_mix_stage1_20261201'
$py = 'D:/anaconda3/envs/pytorch/python.exe'
$arm = 'mixstyle_vanilla'  # 另一臂用 cc_mix
& $py -m experiments.tf_saci.cc_mix_train --input "$run/training_input" `
  --output "$run/cpu_smoke_replay/$arm" --arm $arm --mode smoke --device cpu
```

有同版源码、已解包的白名单训练输入和已批准的 V100 CUDA 资源时，独立进程命令如下。`TRAINING_INPUT_DIR` 为已验证目录，`OUTPUT_ROOT` 为新的输出父目录。

```bash
python -m experiments.tf_saci.cc_mix_train --input "$TRAINING_INPUT_DIR" \
  --output "$OUTPUT_ROOT/$ARM" --arm "$ARM" --mode full --device cuda --confirm-full
```

OpenI 远端使用 `scripts/openi_tf_saci_cc_mix_entry.py`，每臂一个任务。入口先检查 c2net 回传能力，核验训练包及清单后解包。20/30 轮提前回传四端快照。第 40 轮首批轨迹必须匹配冻结值再标记训练完成，之后上传 final recovery。正常回传名为 `tf_saci_stage2_{arm}_recovery_outputs.tar.gz`、`tf_saci_stage2_{arm}_STATUS.json`、`tf_saci_stage2_{arm}_TRAIN.log`。快照保存模型权重。资源建议每条 1×V100 32GB，沿用 SSA Pilot 的 CUDA 11.8/PyTorch 2.1 镜像。参考历史 SSA 1h56m–2h44m 的实测段，仅为排程估算，单臂至少预留 4 小时与传输余量。实际 GPU 成本及云端输入挂载待两条正式任务测量。

训练包 `C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_cc_mix_stage1_20261201/tf_saci_cc_mix_stage2_training_only.tar.gz`，371156355 bytes，SHA-256 `f1463059886bb2add1fc7c9d192cf1342f047099acb025c746d6822b3b4e4df8`。包内 `CC_MIX_TRAINING_INPUT.json` 的 SHA-256 为 `e36b0672e76a3b5f3b9b412f9e34b4c82c3c22b7b6bbb080b654cc67fda4e3f2`。OpenI 使用新的私有训练数据集 `CLE_TF_SACI_CC_Mix_Stage2_Map2_S0_20261201`，dataset repo_id 待平台创建。OpenI 参数 `arm=mixstyle_vanilla` 或 `cc_mix`，`confirm_full=true`，`input_sha256` 和 `manifest_sha256` 取上面的哈希，`data_source` 留空，`skip_install=false`。须等用户批准正式运行及相关云端操作，代码远端可见后才可创建任务。

预建接收目录为 `C:/Users/asus/Desktop/FedPRIME-D2C/outputs/openi_downloads/tf_saci_cc_mix_stage2_20261201/mixstyle_vanilla` 和 `C:/Users/asus/Desktop/FedPRIME-D2C/outputs/openi_downloads/tf_saci_cc_mix_stage2_20261201/cc_mix`。两个 recovery 到齐后执行以下本机评价。入口从给定归档提取明确白名单，核验合同与锁后读取 Dev。

```powershell
$run = 'C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_cc_mix_stage1_20261201'
$dl = 'C:/Users/asus/Desktop/FedPRIME-D2C/outputs/openi_downloads/tf_saci_cc_mix_stage2_20261201'
& 'D:/anaconda3/envs/pytorch/python.exe' -m experiments.tf_saci.cc_mix_evaluate evaluate `
  --dev "$run/internal_dev" --dev-manifest-sha256 '2e96b59bef4c85e3226a4bd9c8700e908ee3b95487c9312ea9c578d7c1c0b0ec' `
  --reference-lock "$run/reuse_audit_verified/REUSE_LOCK.json" `
  --mixstyle-run "$dl/mixstyle_vanilla/tf_saci_stage2_mixstyle_vanilla_recovery_outputs.tar.gz" `
  --cc-mix-run "$dl/cc_mix/tf_saci_stage2_cc_mix_recovery_outputs.tar.gz" `
  --output "$run/stage2_internal_dev" --mode full --device cuda
```

[OpenI 入口](../../../scripts/openi_tf_saci_cc_mix_entry.py) · [复用与统一 Dev 入口](../../../experiments/tf_saci/cc_mix_evaluate.py) · [聚焦测试](../../../tests/test_tf_saci_cc_mix.py)
