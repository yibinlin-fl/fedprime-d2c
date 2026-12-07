# CLE-HFL Stage 4B · 静态比例自适应与平均强度匹配

2026-12-07（北京时间）。**READY_TO_LAUNCH（本机验收通过，待推送和云端运行授权）。** 本轮只安排两条 40 轮探索性训练。A8 Static-Prop 对照 A9 Mean-Match，用于检验给各端分配不同 λ 是否在平均系数相同的条件下带来净收益。保留 A6 Naive 为首选替代候选、PEW+BER 为当前论文方法。 [Stage 3 冻结](CLE_HFL_RECONSTRUCTION_STAGE3_LAUNCH_ZH.md) · [Stage 3 结果](CLE_HFL_RECONSTRUCTION_STAGE3_RESULTS_ZH.md) · [Stage 4A 诊断](CLE_HFL_RECONSTRUCTION_STAGE4A_DIAGNOSIS_ZH.md) · [Stage 4A-R 复核](CLE_HFL_RECONSTRUCTION_STAGE4A_REPLICATION_ZH.md)

## 1. 训练配置和数据

初始实验分支 `exp/tf-saci` HEAD `15861b6`、工作区干净，`main` 在 `81d7a7854d7b92ed18bc6c25ba8fd4b0a5b93e87`。训练提交 `8405308e01d0e80e7bcb884fb336cd451db61cf9`。冻结配置 SHA-256 `5d7d2c8a29c43db796e83ea16bd2571e2b951fe2d04ed3bf7b7a9ac5d5949291`，22 份训练及启动源码的规范 LF 指纹与该 Git 提交一致。 [冻结配置](../../../experiments/tf_saci/STAGE4B_FREEZE.json) · [OpenI 启动卡](../../experiments/current/STAGE4B_OPENI_LAUNCH_CARD_ZH.md)

沿用 A6 的 Moderate CLE-v2、Map2/binding seed 2、partition/training seed 0、α=1.0、ρ=0.5、γ=0.9，私有 CIFAR-10 与公共 CIFAR-100 5,000 张、原 ResNet10/ResNet12/ShuffleNet/MobileNetV2、原 fit/audit 与初始化。用 strict AsymHFL-val 跑 40 轮，每轮本地 1 epoch，私有 64 样本/批且最多 64 批、公共 4×128。沿用 Adam lr=.001、weight decay=0、梯度裁剪 5 以及原路由、公共 KD、预处理和协作顺序。

默认复用 `suying / SSA试验训练数据` 挂载的 Gate 1 training-only 文件。已复验本机归档 `tf_saci_gate1_pilot_training_input.tar.gz` 的 376,349,019 字节、归档指纹 `226946dd70d5c0d71a6d1a135fe3b8c0267cab8e4775b2e77f6e80313b905351`、包内清单 `f3661a5f339158ed8a575471be56ef1e4b5e1e07cf50ca409d2fa79ff2321ae1`，以及全部 23 个常规文件的白名单和哈希。Stage 4A-R 原始诊断和数据清单仅用于本机验收来源，云端入口只读冻结系数与原 training-only 数据。数据包无损坏 ID、绑定表、gamma 诊断切片、Dev、PEW 训练条目、历史终点权重、sealed 或 CINIC-10 样本。

## 2. 系数和损失

`S=(NLL_prior−NLL_OOF)/(NLL_prior+1e−12)`。整份混合 fit 的五折 OOF 在每折用四个训练折计算经验类先验，按 `softmax(raw+log π_fold)` 得出持出 NLL。逐端独立复算，并与 Stage 4A-R 原分区全样本统计、行索引、任务标签、源 ID、折和缓存指纹匹配。S 是低层探针预测增益。该统计无法直接量化模型捷径依赖或最优 λ。

唯一候选 `λ_k = clip(2.5 × S_k, 0.25, 1.25)`。冻结后持续 40 轮。A9 的统一 λ 用研究者离线汇总各端预注册曝光权重计算。在原 `drop_last=True` 和 1 epoch 合同下，四端可用的完整批数均大于 64，每端预定实际训练曝光为 163,840。表内仅为显示舍入，配置保留原始完整精度。

| 客户端 | fit / audit | prior NLL | OOF NLL | S | A8 λ | A9 λ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C0 | 8501 / 1499 | 1.8406685159 | 1.3999516500 | 0.2394330441 | 0.5985826102 | 0.7526940657 |
| C1 | 8500 / 1500 | 1.7081789543 | 1.1136981268 | 0.3480202270 | 0.8700505676 | 0.7526940657 |
| C2 | 8496 / 1504 | 1.9078086879 | 1.2630510436 | 0.3379571801 | 0.8448929502 | 0.7526940657 |
| C3 | 8498 / 1502 | 2.1048958442 | 1.5178402799 | 0.2789000539 | 0.6972501347 | 0.7526940657 |

四端无回退。只有原 PoE 偏置缓存有效、但无法可靠计算 S 时才诊断性地给出回退 λ=.5，并在正式入口停止待审。缺失、错位或哈希无效的偏置缓存直接终止。A8 的 λ 由本端统计决定。入口检查两条候选的预注册一致性，A9 配对值使用跨端标量。实际训练损失不新增跨端通信。

共享原 A6 的 post-stem MixStyle、p=.5、Beta(.1,.1)、批内置换、统计 detach、ε=1e−6 和随机协议。无论 MixStyle 是否激活，私有分类均使用接收者任务标签和原样本偏置 `mean CE(z_mix + λ_k × stopgrad(b_i), y_i)`，η=1。仅训练本地分类路径消费 λ，公共 KD、路由和推理保持主模型路径。训练状态自然引发的教师或模型输出变化保留。正式配对覆盖实际私有样本、MixStyle 轨迹、偏置和实际计算预算。

训练按轮记录各客户端的样本行、曝光、累计 λ 和累计 `λ × ||b_centered||₂`。按完整 fit 估算每曝光样本偏置范数加权强度为 A8 2.229156、A9 2.226065。这些数值只做预检，实际累计值从回传轨迹复算。平均 λ 控制的是系数，偏置向量、梯度或有效更新幅度仍有差异。

## 3. 本机测试与正式回收

- 46 项聚焦测试通过，包含原 Stage 3 回归、λ=.5 损失与梯度逐位一致、四架构实际前反向、MixStyle 激活和非激活、训练折先验、数值回退以及 F/G 分支边界。模拟 OpenI 验证 20/30 轮权重先回传、最终 recovery/STATUS/TRAIN.log、训练失败标记与部分包。
- 两臂 CPU smoke 分别完成 2 轮×每端 2 批，实际 256 样本曝光/端。私有首批、供体/混合系数、原偏置、公共批次与路由载入哈希均匹配历史 A6 的同预算 CPU smoke。每臂 private/public/routing/other 为 `16 / 64 / 48 / 0`。本机没有检验正式 40 轮轨迹。
- 内部 Dev 工程 smoke 用 20 张源、15 算子，八臂缓存与两条短跑端点均通过，未写科学指标。八个历史臂缓存的七指标、逐端及分组切片在原全量内部 Dev 上从现有缓存复算，最大绝对差为 0。历史 32 份第 40 轮 checkpoint 均按冻结哈希严格加载并检查有限性。
- 正式回传要求两臂各 40 轮，第 20/30/40 轮共 24 份权重，状态、日志、源码、resolved config 和原训练包一致。每臂重新复算全部曝光行的加权强度，核验 160 条首批、MixStyle 与原始偏置记录。预期每端 163,840 次曝光，private/public/routing/other 为 `10240 / 1280 / 960 / 0`。实际偏离保留供复查，禁止事后调整训练系数。

机器证据根目录 `C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_stage4b_20261207/`。

| 文件 | SHA-256 或用途 |
| --- | --- |
| `STAGE4B_TRAINING_ASSETS.json` | `071b7c0a1da17ed0ad492be7c5b9d0115b634988682144dcd35913e510f5e9a6` |
| `STAGE4B_RUN_MANIFEST.json` | `3bd2913807f835c9415e5382ba6b90c315976eb2e8060201345f2e68602638a2`，含源码指纹、输入、配对 smoke 与文件哈希 |
| `TEST_STAGE4B.log` | 46 项测试日志 |
| `dev_smoke/ENGINEERING_EVAL.json` | 工程通过凭证 |
| `smoke/<arm>/` | 两臂 CPU 短跑配置、权重和实测轨迹 |

## 4. 内部 Dev 与预注册门槛

两条正式回传均验收后，在原 1,000 源、每类 100 张、15 算子的内部 Dev 上评价 40 轮端点。复用 Clean、Balanced Corrupted、Mixed、Operator-grid、DSA、WCCA、CFG 和共享源图 bootstrap 2,000 次、seed 20261201。锁定八臂第 40 轮权重，历史概率及正确性缓存先校验来自同一 Dev 与权重，缺失或哈希不符时从原权重重推。新两臂同一入口推理。内部 Dev 有已知历史暴露，`HOLD_DEV_PROVENANCE` 保持，源图区间只量化评价样本变动。

原 Stage 3 Gate 定义原样引用并由同一函数计算，候选在 D 的含义限于相对旧 SSA-PoE 的历史对照：

| 门槛 | 冻结条件 |
| --- | --- |
| A 基础 | 相比 A0，DSA 至少下降 0.010 且 95% 区间上界 <0，Clean/Mixed 各自的汇总下降不超过 1.0 pp、逐端下降不超过 3.0 pp |
| D 互补性 | A6/A7 各自先过 A，相比 A2 的 DSA 至少下降 0.005 且区间上界 <0，Mixed 至少提高 0.5 pp，Clean 下降不超过 0.5 pp，同时完整报告相对 A4 的差异 |
| C 替代潜力 | 先过 A，相比 A1 的 DSA 区间上界 ≤0，Clean/Mixed 均保持，两项至少一项提升 0.5 pp |

A8/A9 各自按相同 D 依赖关系比较 A2。所有评价差异保留源图配对区间，Gate C 单种子通过也只支持替代潜力。

| 门槛 | 对照与共同前提 | 分支 1 去偏主导 | 分支 2 效用主导 |
| --- | --- | --- | --- |
| F 自适应分配净价值 | A8−A9；A8 过 A，逐端 Clean/Mixed 各损失≤3.0 pp | ΔDSA≤−0.005，区间上界<0，汇总 Clean/Mixed 各损失≤0.5 pp | ΔDSA 区间上界≤+0.002，Clean 与 Mixed 各增≥0.8 pp，Mixed 区间下界>0 |
| G 相对固定配方升级 | A8−A6 和 A9−A6 单算；候选过 A，逐端 Clean/Mixed 各损失≤3.0 pp | 与 F1 同阈值 | 与 F2 同阈值 |

每个分支的条件和布尔判定都输出。F2/G2 是容忍边界下的非劣与效用优势。统一报告 A8−A9、两臂各自相对 A6/A0/A1/A2/A4 的七指标、逐端、逐类、逐算子及完整类别×算子切片。另核对 C0 零格和类 5/6/7 等变化、C3 相对 PEW+BER 的 DSA 剩余差距。正式评价后再给出 `CLE_HFL_RECONSTRUCTION_STAGE4B_RESULTS_ZH.md` 与复算凭证。

## 5. 决策与止损

- A8 同过 F 与 G，锁定本轮配方。跨训练种子确认须保留 A9 或相应的曝光均值匹配对照。
- A8 未同时过 F/G、A9 过 G，停止继续调整 S 驱动分配，固定 A9 进入待确认候选。
- 两臂均未过 G，保留 A6 并结束 λ 探索。
- A8 过 G、未过 F 且 A9 未过 G，保留结果供决策，当前证据缺少相对平均强度对照的收益。

以上为后续决策规则。本轮只完成本地准备，正式训练未执行。推送和 OpenI 运行等待明确授权。后续多种子、外部确认与第四章实验均未启动。V0.11、正式开题材料和答辩 PPT 保留原稿。
