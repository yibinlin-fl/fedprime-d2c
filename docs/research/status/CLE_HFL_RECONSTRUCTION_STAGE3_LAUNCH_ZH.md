# CLE-HFL 重构 Stage 3 · Style-Aligned PoE 实现与启动验收

日期 2026-12-03（北京时间）。A6 Naive 和 A7 Aligned 已实现并通过本机验证。两条任务具备冻结参数、可用训练包、共同 OpenI 入口和八臂回收评价入口。正式云端训练待作者批准。

## 1. 版本与现有资产

工作目录 `C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_worktree`。初始 `exp/tf-saci` HEAD `ff8c30e472153e6c064d47d843cd210a4251d814`，工作区和暂存区均为空，`main` 位于 `81d7a7854d7b92ed18bc6c25ba8fd4b0a5b93e87`。Stage 3 实现提交 `c9edf53cfd01c126cb6d022ad00a0c8fefb95865`。启动前仍需获得推送授权并核对两个 OpenI 项目可见的同一源码版本。本次未启动 GPU 训练、上传数据或清理磁盘。

Stage 2 的 DEV_FREEZE SHA-256 `cb69d4df2b95ac0f35f6a2f7bf424644fbda128aab82bc4bdd9333059a28b513`，DEV_RESULTS SHA-256 `b436697600eea4b377090179f57786f088777cb8a686ba817c6284e01107ed77`，均已核对。六臂共 24 份第 40 轮权重再次逐个核对哈希并严格加载。Stage 2 的原包、日志、配置、权重与预测缓存留存。若后续经授权清理 Stage 2 的解包副本，评价入口可从两份原包恢复 A4/A5 并按原冻结哈希检查最终权重。

研究依据为 [重构前置审计](CLE_HFL_RECONSTRUCTION_PRE_AUDIT_ZH.md)、[Stage 1 协议](CLE_HFL_RECONSTRUCTION_STAGE1_ZH.md)、[Stage 2 结果](CLE_HFL_RECONSTRUCTION_STAGE2_RESULTS_2026_12_02_ZH.md)、[原 TF-SACI 设计](../../../experiments/tf_saci/README.md)、[Gate 0 探针](../../../experiments/tf_saci/RESULTS_2026_11_23_ZH.md) 与 [Gate 1 Pilot](../../../experiments/tf_saci/GATE1_PILOT_RESULTS_2026_11_25_ZH.md)。CC-Mix 的长尾供体放大可作机制假设。现有四个客户端固定耦合架构和数据，同时两供体策略有置换与有放回之别，因果归因未确立。

## 2. 训练协议和八臂矩阵

Moderate CLE-v2 Map2（binding seed 2），partition/training seed 0，α=1.0、ρ=0.5、γ=0.9。四端分别为 ResNet10、ResNet12、ShuffleNet、MobileNetV2，fit/audit 分别为 8501/1499、8500/1500、8496/1504、8498/1502。私有 CIFAR-10、公共 CIFAR-100 5,000 张，原冻结初始化，无预训练。严格 AsymHFL-val，40 轮，每端每轮 1 个本地 epoch、64 样本/批、最多 64 批，公共预算 4×128。原单视图增广、审计路由和公共协作顺序保留，Adam lr=0.001、weight decay=0、梯度范数裁剪 5。

| Arm | 私有分类干预 | 数据和执行 |
| --- | --- | --- |
| A0 AsymHFL–ERM | 普通单视图 mean CE | 复用 40 轮端点 |
| A1 AsymHFL+PEW+BER | frozen learned PEW 和 hard BER CE | 复用 40 轮端点 |
| A2 SSA-PoE | 原 `phi_tex` OOF，λ=0.5、η=1.0 | 复用 40 轮端点 |
| A3 SSA-PoE+CE-anchor | 同一 OOF，λ=0.5、η=0.5 | 复用 40 轮端点 |
| A4 Vanilla MixStyle | post-stem，随机置换供体，普通 CE | 复用 40 轮端点 |
| A5 CC-Mix | post-stem，当前批可用类别均匀抽供体，普通 CE | 复用 40 轮端点 |
| A6 `ssa_mixstyle_naive` | 原 SSA，加 A4 的风格混合，偏置仍为 bᵢ | 新增 40 轮；共用 training-only |
| A7 `ssa_mixstyle_aligned` | A6 的实际供体 j 与 tᵢ，用 tᵢ bᵢ+(1−tᵢ)bⱼ | 新增 40 轮；共用 training-only |

## 3. 两臂实现与计算

复用 `PrivateMixStyle` 和 `ssa_loss`，以及 Pilot 的索引样本加载与 strict AsymHFL 训练循环。两臂都用原 post-stem 统计、批内随机置换、p=0.5、Beta(0.1,0.1)、ε=1e−6 和种子派生。`JointPrivateBatch` 的每批前向接收原 MixStyle 回调已经实际生成的激活、供体和系数，随后任务损失消费本轮本端同一批的记录。位置错配、缺失或残留立即报错，前向异常清理捕获状态，MixStyle 原挂钩清理逻辑保持。官方公共 KD、路由和普通推理仍经过原前向。

A6 始终计算 `mean CE(z + 0.5·stopgrad(b_i), y_i)`。A7 仅在激活时按当前批行顺序用 `b_batch[perm]` 和实际 `t` 的 `(B,1)` 广播插值，未激活时走同一 SSA 损失。两臂均使用接收者原标签和 η=1.0。`b_batch` 为 `(B,10)`，按 logits 的 device/dtype 构造并 detach。A7 额外计算为固定十维偏置的索引和插值，没有额外模型前向。每次运行按实际模型调用记录 public、routing、private、other，训练回执保存干预参数、源码、输入与 resolved 配置身份。完整预算要求每臂 10,240 次私有 backbone 前向，验收同时比较两臂的实际各阶段计数。

同步插值是与实际风格混合同步的偏置代理。对于未归约单样本 CE，正确类 logit 梯度为 `p_joint_y−1`。插值可以改变该梯度和方向，变化取决于两样本的冻结偏置和模型输出。图像描述符与 CNN 浅层统计的表征差异、SSA 的类别信息以及学习后的泛化仍需用训练与评价检验。

## 4. OOF、训练输入与信息隔离

沿用 Gate 0 `gamma09` 四端的五折 OOF `phi_tex`，原 fit manifest SHA-256 `decd0ce68878e7ba9cdce01a0e1dcd05675920f4beeff57806406cad01fa0f4d`。用四端 fit 行、源 ID 和任务标签逐项核对缓存，fit OOF 源和 audit 路由无交集。折内按固定任务索引 0–9 放置有效类别，复算训练先验对应的参与类别、原 logits 在有效列上的逐行中心化和固定 ±3 截断，缓存逐端一致。未重新拟合或校准。所有 fold 的支持数在 `TRAINING_ASSETS.json`。

本次核验并直接复用原 Gate 1 training-only 归档，避免新增一个同内容的大文件。23 个 tar 成员全部验证规范路径、常规文件和成员 SHA-256。原始 18 个训练资产与 Stage 2 逐字节一致，其余为 4 个 OOF 缓存和清单。缓存字段白名单已核对。输入归档不含内部 Dev、历史 sealed、真实损坏 ID 或绑定表、PEW 条目和结果衍生训练信号。

| 实物 | 标识 |
| --- | --- |
| 上传原包 | `C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_gate1_pilot_20261125/tf_saci_gate1_pilot_training_input.tar.gz` |
| 包大小 / SHA-256 | `376349019` 字节 / `226946dd70d5c0d71a6d1a135fe3b8c0267cab8e4775b2e77f6e80313b905351` |
| 包内 `TRAINING_INPUT.json` | `f3661a5f339158ed8a575471be56ef1e4b5e1e07cf50ca409d2fa79ff2321ae1` |
| Stage 3 冻结 JSON | `4312a91123a991440bb6b8007e829e1b67955370a9472e8232ec811d1fb510e6` |

## 5. 本机工程验收及梯度诊断

- 41 项聚焦测试通过，覆盖 MixStyle 关闭、λ=0、未激活损失和梯度逐位一致、t 两端、同偏置、自身及同类供体、解析梯度两种变化方向、四架构前反向、挂钩异常清理、原权重形状/签名、源图 bootstrap、门槛以及模拟 OpenI 两臂的中途与最终回传。
- 真实四架构配对 CPU smoke 使用原冻结初始化，每臂 2 轮×每端 2 批。8 条私有首批轨迹及 16 条逐批混合轨迹彼此匹配，并与 Stage 2 Vanilla 同预算 smoke 匹配。8 条公有批和每端 12 条路由批匹配。16 条源 ID、实际供体及用到的偏置从缓存独立复算，9 个激活批中 A7 一共改变 519 行偏置。每臂实际 private/public/routing/other backbone 前向为 `16 / 64 / 48 / 0`。
- 八臂评价入口使用 20 张相同开发源做工程 smoke，核对前向、指标序列化、锁定、逐客户端以及算子切片。A6/A7 的 40 轮指标和门槛等待正式任务。完整门槛和配对分布逻辑另有单元测试覆盖。

梯度探针使用冻结的 A0 第 40 轮模型。四端各固定两批 fit，每批 64 样本。一份原样前向、一份条件激活的原 Vanilla hook 产生真实供体和 t，同一输入视图的 CE、Naive、Aligned 共享同一 logits。在分层前固定 `t≤0.1`、`0.1<t<0.9`、`t≥0.9`。无 optimizer.step，模型状态哈希和参数梯度槽未变化。Autograd 所得未归约样本梯度与 `softmax−one_hot` 一致。

| 分层 | n | 正确类概率 Naive → Aligned | 正确类梯度均值差 A7−A6 | 梯度范数均值 Naive → Aligned | A7/A6 梯度余弦 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 未激活 | 512 | .74484 → .74484 | .00000 | .32312 → .32312 | 1.00000 |
| 条件激活 | 512 | .66201 → .63579 | −.02622 | .42853 → .46046 | .99103 |
| t≤0.1 | 223 | .59202 → .53752 | −.05450 | .51752 → .58360 | .98187 |
| 0.1<t<0.9 | 97 | .66919 → .65581 | −.01338 | .42604 → .44312 | .99433 |
| t≥0.9 | 192 | .73968 → .73981 | +.00013 | .32642 → .32620 | .99999 |
| 同类供体 | 85 | .72235 → .71233 | −.01001 | .35454 → .36801 | .99621 |
| 异类供体 | 427 | .65000 → .62055 | −.02945 | .44326 → .47886 | .99000 |

在固定探针中，正确类梯度绝对值增大的比例在强替换组为 77.1%，在保留原风格组为 34.9%。这些是同模型状态下的即时 logit 变化。逐行 bᵢ、bⱼ、b_mix、原 CE、正确类概率、梯度范数和余弦，及逐端分层均保存在 `FIT_LOGIT_PROBE.json`，SHA-256 `06a473f735b46609bd23268b68c0ee145dc4af2d91cb9363e749ddef07d639f2`。

## 6. 启动、回传和统一评价

两项正式 GPU 任务共用 `scripts/openi_tf_saci_ssa_mixstyle_entry.py`，在相同 V100S 32GB/CUDA 11.8 PyTorch 2.1 镜像运行，通过 `arm` 区分。每臂计划按 Stage 2 的 2 小时 40 分至 2 小时 45 分实测安排，保留至少 4 小时资源和另计的排队、传输。两项入口命令、参数、输入 SHA、早期回传、三件套与本机接收目录见 [OpenI 启动卡](../../experiments/current/STAGE3_OPENI_LAUNCH_CARD_ZH.md)。

采集两臂完整回传后，先核对外部状态与训练日志，再用统一评价入口锁定 20/30/40 轮权重及训练回执。完整 Stage 3 要求两臂的 160 条私有首批轨迹和同 160 条的 MixStyle 轨迹分别匹配历史冻结 fit 和 A4 Vanilla 哈希。全量私有图像、公开批和路由轨迹的字节级匹配只在本次有限 CPU smoke 观察。教师选择和模型状态可随干预自然变化。

在 `C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_worktree` 执行如下本机评价命令。

```powershell
$old = 'C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_cc_mix_stage1_20261201'
$run = 'C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_stage3_20261203'
$dl = 'C:/Users/asus/Desktop/FedPRIME-D2C/outputs/openi_downloads/tf_saci_stage3_20261203'
$oldDl = 'C:/Users/asus/Desktop/FedPRIME-D2C/outputs/openi_downloads/tf_saci_cc_mix_stage2_20261201'
& 'D:/anaconda3/envs/pytorch/python.exe' -m experiments.tf_saci.ssa_mixstyle_evaluate evaluate `
  --dev "$old/internal_dev" --stage2-freeze "$old/stage2_internal_dev/DEV_FREEZE.json" `
  --stage2-recoveries $oldDl `
  --naive-run "$dl/ssa_mixstyle_naive/tf_saci_stage3_ssa_mixstyle_naive_recovery_outputs.tar.gz" `
  --aligned-run "$dl/ssa_mixstyle_aligned/tf_saci_stage3_ssa_mixstyle_aligned_recovery_outputs.tar.gz" `
  --output "$run/stage3_internal_dev" --mode full --device cuda
```

统一使用原 1,000 源×15 算子 Dev，配对 grid severity 3，Balanced Corrupted 每端 15,000，Clean 每端 1,000，Mixed 各一半。逐客户端 WCCA 继续覆盖完整类别×算子网格。正式输出七项主指标、逐端/逐类/逐算子、训练成本和前向量。Dev manifest SHA-256 `2e96b59bef4c85e3226a4bd9c8700e908ee3b95487c9312ea9c578d7c1c0b0ec`。844 张有已知历史暴露，另外 156 张未证实独立。原 `HOLD_DEV_PROVENANCE` 保持，历史 sealed 资产未用于本次实现或选择。

## 7. 冻结决策与 2×2 对照

| 门槛 | 冻结条件 |
| --- | --- |
| A 基础 | 相比 A0，DSA 至少下降 0.010 且 95% 区间上界 <0，Clean/Mixed 各自的汇总下降不超过 1.0 pp、逐端下降不超过 3.0 pp |
| D 互补性 | A6/A7 各自先过 A，相比 A2 的 DSA 至少下降 0.005 且区间上界 <0，Mixed 至少提高 0.5 pp，Clean 下降不超过 0.5 pp，同时完整报告相对 A4 的差异 |
| E 对齐特异性 | A7 先过 A，相比 A6 DSA 至少下降 0.005、区间上界 <0，Clean/Mixed 下降各不超过 0.5 pp，完整报告逐端差异 |
| C 替代潜力 | 先过 A，相比 A1 的 DSA 区间上界 ≤0，Clean/Mixed 均保持，两项至少一项提升 0.5 pp |

A6−A2−A4+A0 是严格 2×2 交互，A7−A6 单列。七项指标分别计算点估计和源图配对区间，共享 2,000 次源图 resample，seed `20261201`。方向上，DSA 和 CFG 的负交互对应更大的低值方向改善，其余指标的正交互对应更大的高值方向改善。绝对值和方法门槛共同报告。源图重采样量化固定模型评价的不确定性，未检验多训练种子稳定性。当前 A6/A7 的联合收益、替代潜力和泛化结论仍待验证。

实现集中于 `experiments/tf_saci/ssa_mixstyle_*`、`scripts/openi_tf_saci_ssa_mixstyle_entry.py` 和 `tests/test_tf_saci_ssa_mixstyle.py`。对旧评价入口仅增加向后兼容的归档必需成员参数。机器证据位于 `C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_stage3_20261203/`，含 `TRAINING_ASSETS.json`、`TRAINING_ARCHIVE_VERIFIED.json`、`HISTORICAL_REUSE.json`、`CPU_SMOKE_BIAS_REPLAY.json`、`FIT_LOGIT_PROBE.json` 和 `dev_smoke_verified/`。
