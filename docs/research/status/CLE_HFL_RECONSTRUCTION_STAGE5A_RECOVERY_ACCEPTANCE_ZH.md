# CLE-HFL Stage 5A · 原权重补充工程验收

2026-12-09（北京时间）。**补充验收通过，解除本次训练技术 HOLD。** 依据作者转达的 GPT 与 Gemini 联合评审 CONDITIONAL GO，四臂原第 40 轮权重准入冻结内部 Dev 评价。原始 OpenI 双任务 `Failed` 和原始 MixStyle 文本哈希失败均保留。证据边界仍为固定 Moderate Map2 的 `HOLD_DEV_PROVENANCE`。

## MixStyle 有效精度

冻结的 `PrivateMixStyle` 先按固定概率决定激活，再按批次大小从独立生成器取 Beta 系数和置换。系数在 `mix_features` 中直接转为特征张量 dtype，再参加两次 `torch.lerp`。调用链没有先以 Float64 计算补数的分支。A6/A8 的 `aligned=False`，SSA 损失使用原始接收者偏置。原始 Float64 值的剩余用途是记录日志，激活、取样次数、供体与损失分支均不依赖其末位。冻结路径没有 autocast，回传浮点张量为 Float32。 [MixStyle 插值](../../../experiments/tf_saci/cc_mix.py#L26) · [候选损失及日志](../../../experiments/tf_saci/ssa_mixstyle_train.py#L72) · [Naive 调用配置](../../../experiments/tf_saci/stage4b_train.py#L25)

| 检查 | 结果 |
| --- | --- |
| 冻结 CPU 计划与两候选云端轨迹的批次键、激活、供体 | 10,240 条全部精确匹配 |
| CPU 与云端实际 dtype 下的 `t` | 326,400 个 Float32 系数位级一致 |
| 从实际 dtype 的 `t` 复算 `1−t` | 326,400 个 Float32 补数位级一致 |
| A6 与 A8 云端完整 Float64 轨迹 | 统一换行后逐字节一致 |
| A6 与 A8 的样本身份、原 SSA 偏置与实际偏置轨迹 | 10,240 批逐字节一致，每批实际偏置均等于原值 |
| 原始文本哈希校验 | 失败。CPU `b0fc33459d8887aced6bf58236031db7b382d64347cad7f99ca446d4a45428ab`，云端 `cb00a0243fc8ec24f3d6eaa89268ce7e781dacdc9223afb4828fe2e8d45e73b3` |

231 个 Float64 值的末位有差异，最大观测值为 2 ULP（绝对差 2.220446049250313e−16）。验收采用实际计算精度下的位级一致，2 ULP 仅为差异描述。若未来获准追加 A9，其完整云端 Float64 轨迹也必须与 A6/A8 精确匹配。

## 四臂终点证据

| 臂 | 原始单臂结果 | 第 20 / 30 / 40 轮权重 | 末轮、曝光及前向 |
| --- | --- | --- | --- |
| A0 ERM | 成功，有原完成回执 | 各 4 份，原回执 SHA-256 匹配 | 40 轮，655,360 次，10,240 / 1,280 / 960 / 0 |
| A1 PEW+BER | 成功，有原完成回执 | 各 4 份，原回执 SHA-256 匹配 | 40 轮，655,360 次，10,240 / 1,280 / 960 / 0 |
| A6 Naive | 原始文本哈希失败 | 各 4 份，逐件重算并匹配首次回收指纹 | 40 轮，655,360 次，10,240 / 1,280 / 960 / 0 |
| A8 Static-Prop | 原始文本哈希失败 | 各 4 份，逐件重算并匹配首次回收指纹 | 40 轮，655,360 次，10,240 / 1,280 / 960 / 0 |

表中前向数依次为 private/public/routing/other。A0/A1 取原完成回执的实际 hook 计数。A6/A8 的原始 traceback 命中冻结训练脚本第 373 行。该路径必须先从 `experiment.run()` 正常返回，且通过第 357 行对实际 backbone hook 计数和实际曝光的等值断言。补充检查另外确认每臂 160 条曝光记录、160 批公共样本、四端各 240 批 audit 样本，并核对跨臂指纹。四臂最后一轮私有训练在 `skip_nonfinite=false` 的源代码路径完成，日志中第 39 号轮的损失记录在末轮四端模型保存之前。恢复包没有优化器状态，最后一次更新凭训练控制流和保存时序验收。 [冻结末轮验收顺序](../../../experiments/tf_saci/stage5a_train.py#L345) · [实际前向 hook](../../../experiments/tf_saci/ssa_mixstyle_train.py#L129) · [最终保存](../../../fedprime/methods/rahfl_asymhfl.py#L856)

- 38 个冻结源码指纹、训练输入文件指纹、四端实际加载的 Seed 1 张量指纹、四臂完整 resolved config 全部通过。只规范化验证过的环境路径和随输出目录派生的名称。四臂实际环境为 Tesla V100S-PCIE-32GB、PyTorch 2.1.0+cu118。
- A1 的四份原 learned PEW 指纹匹配，冻结 sidecar 的读取和验证为强制步骤。四臂中只有 A1 持有该缓存。A1 的 40 轮记录均显示原 hard BER，平均有效组数 50.25，分类损失与 BER 损失一致。 [强制读取](../../../experiments/tf_saci/stage5a_train.py#L81)
- A6 的四端 λ 为 0.5。A8 的四端 λ 为 0.598582610170157、0.8700505676132441、0.844892950150699、0.6972501347120801。各轮各端的实际曝光与系数记录均已核验。

## 机器凭证

`local_runs/tf_saci_stage5a_20261208/stage5a_recovery_dev_20261209/STAGE5A_RECOVERY_SUPPLEMENTAL_ACCEPTANCE.json` 的 SHA-256 为 `76316425550f3f06ce311c8c61a4a9eccaef6a9ddb5de4a9d76b78fc39455bd7`。回执收录四个原始归档及全部 48 份权重的完整 SHA-256、各项证据来源、原始失败和本次单独签发的准入判定。原恢复包、原日志和原完成回执保存在各自的位置。 [复算入口](../../../experiments/tf_saci/stage5a_recovery.py)
