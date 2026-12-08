# CLE-HFL Stage 5A · 跨训练种子验证启动准备与预注册草案

2026-12-08（北京时间）。**状态为 CONDITIONAL GO，待 GPT 与 Gemini 审阅及作者批准。** 本次仅完成只读资产核验和试验设计。Seed 1 核心为 A0 ERM、A1 PEW+BER、A6 Naive、A8 Static-Prop 四臂。A9 Mean-Match 只作为条件追加的平均强度对照。Stage 4B 的 Gate A/C/D/F/G 原判定完整保留。固定 A8 进入有限的跨种子复核，单种子 λ 调参已经结束。 [Stage 4B 结果与历史门槛](CLE_HFL_RECONSTRUCTION_STAGE4B_RESULTS_ZH.md)

## 1. Stage 4B 证据与本次问题

固定 Moderate Map2、Training Seed 0 的 Stage 4B 中，A8 相对 A1 的 DSA 降 0.014161，95% 源图配对区间 [−0.016423, −0.011995]，汇总 Clean/Mixed 分别增加 3.950/3.081 pp。A8 相对 A6 的 DSA 降 0.032819，汇总 Clean/Mixed 分别变化 −0.175/+0.101 pp，但 pooled WCCA 降 **4.500 pp**，区间 [−6.378, −1.807]。A8 在 C2 相对 ERM 的 Clean 下降 3.100 pp，触发历史 Gate A，C 与 G 随之未过。A9 在 C0 触发逐端保护，A8 对 A9 的 Gate F 也未过。三项必须在新种子分开判断：

1. A8 能否保住每端 Clean 和 Mixed，尤其是既往 C2 退化是否再现。保护规则对四端一视同仁。
2. A8 相对同训练种子的 PEW+BER 能否保留可解释的 DSA 优势和分类效用。
3. A8 相对同训练种子的固定 A6 能否带来升级价值，同时使 WCCA 退化落在预先允许的尺度内。源图 bootstrap 反映固定权重覆盖同一源集的不确定性，只有新的训练种子才能提供训练稳定性证据。

## 2. 只读资产审计

进入原 `exp/tf-saci` worktree，初始 HEAD `eb4cd02`，工作区干净，`main` 为 `81d7a7854d7b92ed18bc6c25ba8fd4b0a5b93e87`。只读检查相关回传、已解析配置、输入清单、训练源码及已有正式结果。历史 sealed 与 CINIC-10 的样本、预测和评价结果均未读取。

| 资产 | 实际核验 | Seed 1 处理 |
| --- | --- | --- |
| Moderate Map2 训练输入与 SSA | 原 Gate 1 训练包 SHA-256 `226946dd70d5c0d71a6d1a135fe3b8c0267cab8e4775b2e77f6e80313b905351`。解包清单 SHA-256 `f3661a5f339158ed8a575471be56ef1e4b5e1e07cf50ca409d2fa79ff2321ae1`。四端 12 份图像、标签和源 ID 与原 Moderate γ=.9 逐件复核；四份 OOF、原划分和公共归档逐件通过清单哈希 | 保留原数据内容、行序、划分及 OOF。旧训练包可作为数据来源，其初始化明确为 Seed 0 |
| A1 原冻结 learned PEW | `pew_standard/annotations/gamma09/manifest.json` 哈希 `d68f7973d528c62fbe7ad3b2e477d6a6efaac9c48cf2ba0a02988eed92e8e8ce`，阈值 0.26999998092651367。四份 NPZ 的 SHA-256、10,000 行及 `environment_ids/confidence/embedding` 字段核实。原 PEW checkpoint SHA-256 `bc9ff7523b8474774b36e02507a544febd76363772e9b865191fd3119960dcbb` 匹配 | 仅 A1 训练侧读原 γ=.9 learned annotation 及其清单。PEW checkpoint 可作离线溯源，训练走 cache 分支。保持原行索引与 fit 计数，避免回退到真实损坏 ID 或重训 PEW |
| Training Seed 0 权重与内部 Dev | A0/A1/A6/A8/A9 各 4 份第 40 轮权重，共 20 份，按 Stage 3/4B 锁逐件重算 SHA。Stage 4B 机器结果 SHA-256 `b6671a18cd6aa374c38dd0e93a9a27bdc54806250d79d9bcfec24c16278798f7` | 历史只读对照，保留判定及指标，不导入 Seed 1/2 作为初始化 |
| M1 Map2 `trainseed1` | 实际 A0/A1 resolved 配置是 `cle_hfl_v2_cross_map2_seed0_split0`、40 轮×16 私有批、独立的旧场景包；`load_dir` 指向旧场景 `initial_states` | 场景与预算不符，两臂均不抵扣 |
| M2 Local-first `trainseed1` | 从 recovery 只读检查四份 resolved config。12 轮×16 私有批，含 strict AsymHFL-val 与 local-only 各两种条件 | 预算、矩阵不符，均不抵扣 |
| 8 月 strict Seed 1/2 | 原运行说明的场景为 `alpha05_gamma09_seed0_split0`，用 AugMix/JSD/DCL，候选另含 CDep | 场景和目标不符，不抵扣 |
| Stage 4A-R 文件名带 `seed1` | 改变的是分区种子，存的是离线 OOF 缓存 | 保留作研究证据。Stage 5A 仍使用原分区 0 的缓存 |
| Seed 1/2 初始化和正式四臂记录 | 本机相关 Moderate、TF-SACI、对照及历史候选路径中未找到配置完全匹配的正式回传或 Seed 1/2 初始化。少数旧路径访问受限 | 预算暂按四个 Seed 1 新任务；正式启动前须生成并冻结每个训练种子共用的四份初始化 |

本机主项目工作区中的原输入目录为 `local_runs/tf_saci_gate1_pilot_20261125/openi_input_verified/`，PEW 在 `local_runs/cle_v2_moderate_alpha10_rho05/cle_hfl_v2_moderate_alpha10_rho05_map2_seed0_split0/pew_standard/`。M1 resolved config 位于 `outputs/openi_downloads/m1_map2_multiseed/extracted_seed1/configs/`，M2 回传位于 `outputs/openi_downloads/m2_local_first_multiseed/trainseed1/`。

数据锚点补充。fit/audit NPZ SHA-256 为 `49cbb6cf3b3359e029de0ceddee079f2de4a4db4e5e04084d093c65cb7c24537`，公共 CIFAR-100 归档 SHA-256 为 `85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7`。沿旧选择逻辑重建 Seed 0 公共源索引，取 `default_rng(0).choice(arange(50000), 5000, replace=False)` 返回的顺序，按小端 int64 数组裸字节得到 SHA-256 `f714aa338b22ebc63b653c3b2c422581518ab1bdd5339c9fe6eadff0ce1b57ed`。简单把选择函数的 seed 改为 1 会得到另一份名单。本草案拟锁定原 5,000 个公共成员，另用训练 seed 控制公共训练顺序。

| 客户端 | 原 OOF 缓存 SHA-256 | 原 A1 learned PEW 归档 SHA-256 |
| --- | --- | --- |
| C0 | `aaa12d076b9151701b2b6582d92c28dfb6a5568564da436f76b63570e49b5c07` | `047627d6b597066ac52df7e342abc97d5121116107a6be2dc656123f9154b9c5` |
| C1 | `3e485f389d746a84de46251c87114370e2a6651ec167d4e909bc32f65683b004` | `8aaba4b395c270444907ca4205d3e5a164417240e2a5798b9b68bad3a5189f24` |
| C2 | `a4025d32e9a2cb7c4746b5660c49104f292ec465e8c7dd57fa063e25c7c930eb` | `8c7816648e01be980cdd725ff47eb6bc5b4863ef69e8c019c064f76c8a071744` |
| C3 | `6d438157e383e3bd4aa5a401005ff35d3432aaec76c2f85d42a4219cd14a6856` | `e19c83d0eb5cefd75fab94cea6ec85b2647383435eab7b244b0f460329d3b902` |

## 3. Seed 1 训练矩阵与启动前条件

| 臂 | 私有训练目标 | 本轮位置 |
| --- | --- | --- |
| A0 ERM | 原单视图 mean CE | 核心基准 |
| A1 PEW+BER | 原 frozen learned PEW + hard BER CE，6 组，support gamma=.5、count cap=32、min support=2，关闭 CDep 与 DCL | 核心强基准 |
| A6 Naive | 原 Vanilla MixStyle + SSA，`λ=0.5`、η=1，保留接收者原偏置 | 首选固定配方候选 |
| A8 Static-Prop | 原 Vanilla MixStyle + SSA，`λ_k=clip(2.5 S_k,0.25,1.25)`、η=1，保留接收者原偏置 | 本轮冻结自适应候选 |
| A9 Mean-Match | 原 Vanilla MixStyle + SSA，统一 `λ=0.7526940656615451`，仅在等曝光合同成立时使用 | 第五臂，等待触发及批准 |

固定原 Moderate CLE-v2 Map2，Binding Seed 2、Partition Seed 0、α=1、ρ=.5、γ=.9。原四端 ResNet10、ResNet12、ShuffleNet、MobileNetV2，strict AsymHFL-val、40 轮、每端 1 个私有 epoch、64 样本/批且最多 64 批、公共 4×128、Adam lr=.001、weight decay=0、clip=5，无预训练。候选的 MixStyle 继续用原 post-stem、p=.5、Beta(.1,.1)、置换、detach 与 ε=1e−6；两候选的 SSA 都使用原始行的冻结 OOF 偏置和原任务标签。A8 的完整精度 λ 固定为 `[0.598582610170157, 0.8700505676132441, 0.844892950150699, 0.6972501347120801]`。S 的折内先验和全 fit 口径照 Stage 4B。任一 OOF 错位、无效或触发正式回退仍挂起，不能以 λ=.5 替代该臂。

### 随机流与隔离

- **初始化。** 拟使用原四架构的工厂和 seed 设置序列，令初始化随机种子等于 Training Seed。每个种子只生成四份 CPU 初始化，由同种子全部臂加载完全相同的字节，无预训练。实现期先用 Seed 0 张量逐项 replay，检验原构建顺序及环境；序列化格式可在文件哈希之外用张量哈希核验。完成后锁定 Seed 1、未来 Seed 2 各自的清单。旧 `prepare_initial_states` 写死 Seed 0，旧包内初始权重或历史终点不能用于新种子的正式初始化。
- **私有流。** 保留已有跨训练种子合同 `loader_seed=20260909+s`，每端采样生成器用 `loader_seed*1009+c`。训练本身用 `seed_everything(s)`，私有增广沿用每轮端 epoch 重置 `20260909 + 1000003*s + 10007*r + 101*c + e`。三类 seed 显式隔离，fit/audit NPZ 的 seed 仍为 0。公共成员固定原名单，公共加载顺序随训练 seed，所有臂共享并核验；路由决策允许因模型状态变化。
- **MixStyle 流。** 保留 Stage 3 冻结、独立的 `SeedSequence([20261201,c,r])`，同种子 A6/A8/可选 A9 的激活、供体和混合系数逐批匹配；这一辅助随机流也跨训练种子固定，以维持原配方。训练种子变化覆盖初始化、私有采样/增广和公共批次顺序，当前设计只检验这些约定下的训练种子鲁棒性。
- **旧入口的两个实现缺口。** Moderate builder 与 Stage 3/4B 入口硬编码训练 Seed 0。仅改 `cfg["seed"]` 还会改变公共 subset。旧 A0/A1 路径会构造测试及扩展测试 loader，新臂隔离钩子当前要求 `cl_module=none`，不能直接用它运行 A1。审查通过后建立共同的训练隔离路径或最小等价适配，A1 沿用原 hard BER 目标及基于 learned IDs 的 fit 全端计数。先做 Seed 0 的损失、采样与历史轨迹等价检查。信息流须对所有臂关闭测试 loader，保护原只读输入，A1 的 learned 标签只在本臂可达。
- **启动检查。** 新模板只准备训练资产白名单、原样本源、公共名单、每种子 init、原 OOF 及 A1 独立侧车。内部 Dev 单独留本机。CPU 配对预检逐端检查索引、增广后图像及标签哈希、公共批次、候选 MixStyle 轨迹、A1 BER 等价、A6/A8 损失等价、无测试读取，并锁源码、resolved 配置、初始权重、数据及轨迹协议。正式运行验收每臂 160 条首批、可复算的全私有曝光、公共预算、20/30/40 权重和全回执。正常每臂曝光为 655,360 次，每端 163,840；预期前向预算 private/public/routing/other 为 10,240/1,280/960/0。若 A1/旧基准确有不可避免的额外阶段记录，启动前解决合同差异。禁止用偏离预算的运行形成正式比较。

本次仅完成资产与方案准备，阶段状态是 **HOLD_LAUNCH_FOR_REVIEW**。Seed 1 runner、配对检查及新初始化都待审核后实现。原 Stage 4B 卡仍是历史卡，Stage 5A 入口和挂载信息应在工程验收后单独生成。

## 4. 评价与晋级规则（提请预注册）

只在固定 1,000 源内部 Dev 评价第 40 轮。844 张有已知历史暴露，其余 156 张尚未证实历史独立，原 `HOLD_DEV_PROVENANCE` 保留。统一报告 DSA、Clean、Balanced Corrupted、Mixed、Grid、WCCA、CFG、逐端、逐类和逐算子。沿用 2,000 次共享源图 bootstrap 和 seed 20261201。每个训练种子先计算同种子配对差值。跨种子时等权平均各种子的差值，用相同源图重采样索引跨臂、跨种子保持相关性。逐种子、最差种子和逐端尾部单列。WCCA 每种子先取 pooled 类×算子最差格，再对种子取平均，记录最差格身份、绝对值及迁移。逐端 WCCA 另报。报告同时给出两次或以上训练种子的观察范围，源图区间只代表固定训练权重的源图变动。

**历史 Gate 继续用原定义。** 具体使用如下：

| Gate | Stage 5A 同训练种子的用途 |
| --- | --- |
| A | A6、A8、追加时的 A9 各自相对 A0。DSA Δ≤−.010 且区间上界 <0，汇总 Clean/Mixed 各 ≥−1 pp，逐端各 ≥−3 pp |
| C | 各候选相对 A1。先过 A，DSA 上界 ≤0，汇总 Clean/Mixed 均 ≥0 且至少一项 ≥+0.5 pp |
| D | 历史对照为 A2。核心矩阵未新增同种子 A2/A4，此阶段记 N/A，既有记录原样保留 |
| F | 只在匹配 A9 验收后计算 A8−A9。沿用 Stage 4B 的 A 前置、逐端保护和 F1/F2 |
| G | A8（或合法追加后 A9）各自相对 A6，沿用 Stage 4B 共同要求及 G1/G2。A6 自身的 G 记 N/A |

原 F/G 均要求候选先过 A，并使四端 Clean 和 Mixed 各 ≥−3.0 pp。分支 1 要求 ΔDSA≤−.005 且区间上界 <0，汇总 Clean/Mixed 各 ≥−.5 pp。分支 2 要求 ΔDSA 区间上界 ≤+.002，汇总 Clean/Mixed 各 ≥+.8 pp，并且 Mixed 区间下界 >0。通过任一分支即可，两个分支分别输出。F2/G2 的 DSA 比较采用预设非劣容差。

以下三个条件是 **Stage 5A 的额外晋级条件**，历史 A/C/D/F/G 和 Seed 0 判定保持独立：

1. **A8 逐端保护。** 相对同种子 A0、A1、A6 的每一端 Clean 和 Mixed 点差均应 ≥−3.000 pp。A0 还需通过历史 A 的汇总效用要求。任何单端单项越界即触发保护。−3.000 pp 正好达标；相同源数的准确率点差用正确数及分母作精确比较，显示舍入不参与判定。Seed 0 C2 的 −3.100 pp 仍记录为失败。
2. **A8 对 A1 的实质去偏优势。** 要求原 C 成立，且 ΔDSA≤−0.005、95% 区间上界 <0。0.005 取自原 D/F/G 的实际改善量级，新增在此作为换代候选的更高证据要求。历史 C 的上界等于 0 时可过该子条件，新增优势仍要求上界严格为负。
3. **A8 对 A6 的 WCCA 尾部保护。** 拟以 −2.0 pp 为非劣界，约为最差 pooled 格每 400 个样本中的 8 个正确数。Seed 0 的 −4.5 pp 继续作为历史风险。Seed 1 点差与区间下界均 ≥−2.0 pp 为 PASS；点差 ≥−2.0、下界 <−2.0 为 HOLD；Seed 1 点差严格 <−2.0 表示与 Seed 0 同向复现超界退化，按保守止损 STOP，区间宽度仍完整报告。等于 −2.0 的点差或下界按含等号处理。缺失格、分母不一致或无法复算先回到技术 HOLD。−2.0 pp 为待审的工程保护尺度，阈值须在看 Seed 1 结果前锁定。

### 判定顺序

1. **技术 HOLD 优先。** 四臂中任何正式 endpoint、完整回执、对齐配对、有限指标或协议不成立，都暂停这轮晋级、追加及跨种子合并。可报告已验收的臂和缺失原因，科学门槛只用于完整有效对比。可修复原因仅按相同 seed 和合同提交后续审批，不能通过替换轮次、移动训练 seed 或更换 Dev 解决。
2. **A6 单独作候选判定。** Seed 1 Gate A 过则允许提请进入 Seed 2 验证。若历史 A 的任一效用保护越界，或相对 A0 的 DSA 区间下界严格大于 −.010、区间已排除预设幅度，则对 A6 晋级 STOP。其余 Gate A 未过的情形记 HOLD。C 独立报告，未过 C 的 A6 仍可作为在研方案或同种子控制。
3. **A8 STOP。** 在有效比较中，任一新增逐端保护失守、历史 A 的汇总效用越界、WCCA 达到上面的重复退化 STOP、相对 A1 的 DSA 区间下界 >0，或相对 A0 的 DSA 区间下界 >−.010，即停止推进 A8 本轮分支。该判断保留所有原结果。多个条件同时出现时完整列出。
4. **A8 ADVANCE。** 仅当 Seed 1 的历史 A、C、G(A8−A6) 及三项新增条件全部通过，才进入 A9 追加评审。A6 的同种子数据须有效，A6 自身无需已通过候选晋级。
5. **A8 HOLD。** 其他未晋级情形，例如优势幅度接近门槛、WCCA 区间跨过非劣界、G 未过但无硬 STOP，均记 HOLD。缺少精度、点估计并列、对照法本身表现漂移等情形都给出具体受阻条件。HOLD 不触发 A9、λ 搜索或新的自动训练。

历史门槛的严格/非严格不等式逐项保留。置信区间边界与覆盖等级用未舍入的原 bootstrap 输出，DSA/Accuracy/WCCA 分开使用各自单位。若比较点在界上但区间跨过界，按对应门槛的区间条件处理。技术错误与科学 STOP 均独立写入结果表。

## 5. A9 追加与后续 Seed 2 矩阵

**A9 的唯一正常追加触发为完整合规的 Seed 1 四臂中 A8 达到 ADVANCE，并获得作者单独批准。** A9 必须使用同一 Seed 1 初始化、同一原始私有/公共来源、随机流、MixStyle 轨迹及 40×64 训练预算。等曝光预冻结值仍对应统一 λ=0.7526940656615451，实际曝光若不一致则记匹配技术 HOLD，按实际差异披露。仅复用历史 A9 放在 Seed 0 层。Seed 1 的 A8 不能和它拼成 F。

追加后先按原 F 报告 F1、F2 和逐端保护。若 F 不通过，另给出控制证据的可判定性。任一逐端保护越界属于明确伤害。否则，两个分支同时被有效区间排除才记明确缺乏分配收益：F1 的 ΔDSA 下界 >−.005 或任一汇总效用上界 <−.5；并且 F2 的 ΔDSA 下界 >+.002，或任一汇总效用上界 <+.8。其余 F 失败列为分配证据 HOLD。缺失 A9 或匹配失败一律列为技术 HOLD，A8 的核心配方比较仍独立存档。

| Seed 1 完成后的状态 | 拟议 Seed 2 正式矩阵 | 可提出的结论范围 |
| --- | --- | --- |
| A8 ADVANCE，匹配 A9 有效且 F 通过 | A0 / A1 / A6 / A8 / A9，五臂 | 同时复核固定 A8 配方与分配贡献 |
| A8 ADVANCE，匹配 A9 已验收且 F 未过 | 等 GPT/Gemini 和作者复核。若批准继续验证配方，仅 A0 / A1 / A6 / A8，四臂 | 仅复核 A8 配方相对两基准和 A6 的表现。分配收益保持未证实；F 明确失败时停止追投分配线 |
| A8 ADVANCE，A9 尚未启动、回传不完整或匹配失败 | A8 正式晋级 HOLD，优先补齐 Seed 1 的同种子 A9；没有自动启动 Seed 2 的分支 | 已完成的四臂只能判断 A8 配方，无法完成平均强度归因 |
| A8 STOP / 科学 HOLD，而 A6 达到 A | A0 / A1 / A6，三臂，待审后才启动 | 仅复核固定 A6，不为 A8 或 A9 新开任务 |
| 四臂技术数据不全，或 A8 和 A6 都未达到晋级条件 | HOLD，无新增 Seed 2 任务 | 补齐、纠正或停止，按有效的已有证据报告 |

Seed 2 沿用本稿同一基础、优势及尾部规则，不调整阈值。A8 的配方若要晋级到独立确认的提案，两个前瞻种子须分别通过，Seed 0 的历史失败单列。若要同时主张分配贡献，两个前瞻种子还都须有本种子平均强度对照并通过 F，Seed 0 的 F 失败原样报告。A6 则依据新种子逐一 Gate A、原 C 和逐端报告判断潜力。任一新种子触发保护或结果矛盾时，与已有证据一起留在 STOP/HOLD 结论；不做第三套阈值或补跑并挑选种子。A9 本阶段只作机制对照，其优于 A8 时如实报告，不自动改列替代候选。

## 6. 送审范围

拟请 GPT 与 Gemini 分别审阅以下四项。可直接向两方提供本稿及引用的 Stage 4B 结果报告，源图、模型、逐样本预测与历史封存数据留本机。

1. 公共样本成员固定、原 loader seed 派生保留、MixStyle 辅助流跨种子固定的约定，是否满足“只改变 Training Seed”的研究问题。
2. A8 对 A0/A1/A6 的统一逐端保护，以及对 A1 的 0.005 实质 DSA 改善要求，是否给出恰当的晋级证据。
3. WCCA 的 −2.0 pp 非劣界及重复超界退化规则。特别检查点差在界上、区间跨界和 pooled 最差格转移这些情形。
4. A9 的条件追加、F 的证据边界与 Seed 2 三/四/五臂决策，是否在配方验证和分配归因之间保留了必要对照。

本阶段完成后等待两方反馈及作者批准。历史 Gate、V0.11、主分支及正式材料保留，CINIC-10 和历史 sealed 继续封存。没有创建训练任务、实现新方法或更改冻结超参数。

相关实现入口与历史合同。 [Moderate 配置](../../../scripts/run_cle_v2_moderate.py) · [原 seed 派生](../../../scripts/run_cle_v2_factorial.py) · [公共数据加载](../../../fedprime/data/loaders.py) · [FedEASE 冻结注释](../../../fedprime/methods/fedease.py) · [既有隔离训练](../../../fedprime/methods/rahfl_asymhfl.py) · [Stage 4B 冻结配置](../../../experiments/tf_saci/STAGE4B_FREEZE.json)
