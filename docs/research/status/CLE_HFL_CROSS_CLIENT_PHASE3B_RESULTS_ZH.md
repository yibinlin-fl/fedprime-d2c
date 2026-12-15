# CLE-HFL Phase 3B｜B3-Graph Seed 1 正式回收与技术判定

2026-12-15 · exp/tf-saci · 唯一判定 **TECHNICAL_HOLD** · HOLD_DEV_PROVENANCE

**训练完成，机制归因仍待补证。** chujiu 的唯一任务 `tf-saci-phase3b-b3-graph-s1` 留有连续 40 轮记录。云端训练计数和九项指纹符合合同。推理子进程返回成功，主进程写出 pending_cpu。回传目录四份文件中只有三份属于预期轻量输出。第 4 份与输入偏置包逐字节同哈希，不能用于指标计算。缺预测原包和全部权重验收凭证，本轮未调用统计程序。不能把这个状态解读为 B3 或 M2 的科学阴性结果。

## 1. 回传清点与恢复条件

根目录 `D:/ResearchProjects/FedPRIME-D2C/phase3b_20261214/`，回收目录 `returns/`。下表前三行文件名省略统一前缀 `tf_saci_phase3b_b3_graph_s1_`。

| 本地原件 | 字节 | SHA-256 |
|---|---:|---|
| TRAIN.log | 19935 | `aa130dd8a6ab02d3c59282e4ed910c0d5327965643a4fd24f2def86f3bed953f` |
| STATUS.json | 4894 | `a9eb766e3a460b9e9291260c2f8e0de9c5224a4072f3a7493b7776dbc543a6c5` |
| INFER.json | 334 | `1a09bcac7ae7d26b1602f97b28f7843d9e62d1b7c62ff9cecde2b287f5a553d0` |
| phase3b_b3_graph_bias.tar.gz（输入） | 2463127 | `5b527ee178bc2b0ddca826ac76543ba2a9997f6d812ab14ce4e117ea3a4db825` |

INFER 指向的日志与 STATUS 两项哈希均精确吻合。首批训练参数增量没有单独回执，反向计数不能证明每步参数数值变化。原件和错误放入的输入包均保留。未使用 tmp 下合成测试产物。

### 最小补证，不重跑

1. 从上述原任务结果取得 `tf_saci_phase3b_b3_graph_s1_predictions.tar.gz`，原样放入 returns。INFER 期望 SHA-256 为 `4cc9f3de2ff579f4a3f1c00b28444ca723b5258839c701a3f3daef631bf1a343`。需要核对包内 INFERENCE_RUN.json、四个 client NPZ、输出摘要、三种视图形状和概率、训练终点、环境和源图身份。不得用偏置包改名代替。
2. 启动卡第 93 行要求 20/30/40 轮各四个客户端的指纹、结构、有限性和严格加载。优先取得绑定原包及 12 项哈希的既有验收凭证。若没有，仅为补齐完整性证据，由作者从私有归档或原任务取一份 `tf_saci_phase3b_b3_graph_s1_recovery_outputs.tar.gz` 到同一 D 盘目录。STATUS 期望 SHA-256 为 `c45b0e4ad96e086caf5b6dd5d17fb8787e157f4aee1662f9d7b72ac23825c168`。按原架构逐个 CPU 严格加载和核有限性，核内外回执、配置、轨迹与终点。无需额外的单轮包、训练或推理。Recovery 在推理前生成，不能替代预测。
3. 请同时保留任务配置页的真实提交、任务 ID、时间及推理子进程四行完成日志。缺独立网页记录时，版本依据限于作者确认、执行回执及锁匹配。平台链接、归档期限和计费时间待确认，不由本地时间推算。
4. 补证后另存验收记录，不覆盖本次 HOLD。仅必要检查全部通过才能签发 `analysis/accepted/ACCEPTANCE.json`。技术回执存放在独立目录，不可作为 PASS 输入。

## 2. 已核验的工程证据

| 事项 | 实测或证据边界 |
|---|---|
| 环境 | Tesla V100S-PCIE-32GB，UUID `GPU-d4c3aeff-d720-63c9-1401-201b7757c09b`。Ubuntu 22.04，驱动 570.124.06，Python 3.10.13，Torch 2.1.0+cu118，torchvision 0.16.0+cu118，CUDA 11.8，cuDNN 8700，NumPy 1.26.1，SciPy 1.11.3，Pillow 10.1.0。除 UUID 外与协议和 3A 云端评价环境逐字段相同，含包清单摘要。 |
| 输入 | 训练包、Seed 1 初始化、B3 偏置、Dev 四份本地原件字节和指纹均与正式执行回执一致。STATUS 前三项相符，冻结入口在训练前校验 Dev。具体网页挂载 ID 未独立取得。 |
| 偏置实际读取 | 四份缓存 SHA-256 与字节和 B3_RECEIPT 一致。冻结的 B3Data 继承 Phase2Data，在准备各端时检查 SHA 并以 allow_pickle=False 读取 NPZ，核样本、源图、标签和偏置表，才可进入训练。NumPy 1.26.1 下 40 轮已完成，支持该路径实际可读。STATUS 来自侧车声明，没有逐次文件读取的独立日志。 |
| 训练 | Moderate CLE-v2 Map2，Partition 0、Binding 2、Training 1，α=1、ρ=.5、γ=.9、λ=.5，AsymHFL-val。四端初始化路径及加载后指纹匹配。000–039 逐轮启动、协同、本地与有限损失记录完整。末轮 local 0.5159、col 1.8130，随后记录保存四端模型。 |
| 实际计算 | STATUS.actual_compute 回执每端私有曝光 163,840、反向 2,560，总曝光 655,360、反向 10,240。私有 / 公共 / 路由 / 其他主模型前向为 10,240 / 1,280 / 960 / 0。来自运行计数，未从计划反推。 |
| 配对 | 逐项比对冻结协议、3A 三个训练回执与 B3 STATUS，九项全部一致。原始 JSONL 尚未从 B3 Recovery 独立重读。 |
| 权重 | 12 个不同的 SHA-256，路径集与轮次齐全。finish 仅计算摘要。第 40 轮推理路径核终点 SHA、FP32 和 strict=True，未显式扫描全部状态张量有限性。第 20、30 轮没有严格加载凭证。 |
| 推理 | 父进程要求子进程同 UUID、环境相同、四端输出齐全，并成功打包才记录 pending_cpu。约定每端 1,000 Clean + 15,000 Balanced + 15,000 Grid，合计 124,000 张次，batch 64、确定性 FP32、关闭 TF32。仅有执行路径间接证据，缺包内环境、终点及预测内容，尚未独立验收实际张次。 |
| 时间 | 启动至 finish 前 7,723.320 秒，含准备与训练。至最终上传调用前 7,765.949 秒（约 2.157 小时）。差 42.629 秒包含终检、打包、首次回传、配对、子进程推理和预测打包等。不能分离纯训练、纯推理、打包及回传耗时。已计时部分低于 6 小时，最终回传与平台总计费待核。 |

九项包括加载后初始化、160 条首批、160 条完整曝光摘要、160 条公共批次、160 条反向回执及四端各 240 条 audit 摘要。条数来自成功路径的云端检查。逐项原值见技术回执 pairing_hashes。训练和推理入口分别见 [B3 入口](../../../scripts/openi_tf_saci_phase3b_entry.py)、[训练适配](../../../experiments/tf_saci/cross_client_phase3b_train.py)、[缓存读取](../../../experiments/tf_saci/cross_client_phase2a_train.py)、[finish](../../../scripts/openi_tf_saci_phase2b_entry.py)、[推理写入](../../../scripts/openi_phase3a_dev.py)与[终点加载](../../../experiments/tf_saci/stage5a_dev_inference.py)。

**源图配对的边界。** 历史预测原包 `8dabb32b7b856c298fc09cb14a939fb3482ac57c738ab67eaf7cd83d4174c475`、解包回执、12 份历史预测及历史抽样文件 `edb807c953ce0c01dd3c666f803dd38ced1676df2029560c221269bf957e73ce` 已核哈希。冻结 Dev manifest 为 `2e96b59bef4c85e3226a4bd9c8700e908ee3b95487c9312ea9c578d7c1c0b0ec`。只读元数据验证 1,000 个唯一源图、标签映射与三视图行号到源图×算子格双射，三个顺序摘要与 3A 相符。Grid 严重度 3，Balanced 覆盖 1–5。NPZ 没有逐行 ID，尚不能把历史顺序核验扩展为 B3 四臂配对通过。

## 3. 科学结果登记

**下表数值全部来自 [Phase 3A 正式报告](CLE_HFL_CROSS_CLIENT_PHASE3A_RESULTS_ZH.md)，未经本轮四臂重算。** 准确率及 WCCA 为 %，CFG 为 pp。DSA 和 CFG 越小越好。缺项不插零。

| 方法 | DSA | Clean | Corrupted | Mixed | Grid | WCCA | CFG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M0 | 0.167600 | 53.575 | 39.860 | 46.718 | 39.782 | 3.500 | 35.975 |
| M1 | 0.127624 | 51.875 | 40.223 | 46.049 | 40.277 | 2.250 | 28.900 |
| M2 | 0.114561 | 53.725 | 41.238 | 47.482 | 41.423 | 7.500 | 30.950 |
| B3-Graph | 待验 | — | — | — | — | — | — |

Protocol v2 的六组比较中，M2−B3（主要）、B3−M1、B3−M0 的所有点差与区间均缺证。M2−M1、M2−M0、M1−M0 仅有下表历史 95% 源图配对区间，差值除 DSA 外均为 pp。没有形成四臂联合结果。

| 指标 | M2−M0 | M2−M1 | M1−M0 |
| --- | ---: | ---: | ---: |
| DSA | -0.053039 [-0.054761, -0.051209] | -0.013063 [-0.014463, -0.011540] | -0.039977 [-0.041777, -0.038146] |
| Clean | +0.150 [-1.050, 1.350] | +1.850 [0.675, 2.950] | -1.700 [-2.825, -0.525] |
| Corrupted | +1.378 [0.847, 1.893] | +1.015 [0.473, 1.525] | +0.363 [-0.162, 0.892] |
| Mixed | +0.764 [-0.031, 1.540] | +1.433 [0.663, 2.163] | -0.668 [-1.408, 0.084] |
| Grid | +1.642 [1.108, 2.175] | +1.147 [0.630, 1.632] | +0.495 [-0.043, 1.030] |
| WCCA | +4.000 [1.316, 6.500] | +5.250 [2.419, 8.239] | -1.250 [-3.481, 0.790] |
| CFG | -5.025 [-6.401, -3.389] | +2.050 [0.551, 3.668] | -7.075 [-8.734, -5.378] |

### 冻结裁决及未执行项

本轮技术条件未通过，直接停在 TECHNICAL_HOLD。以下各项均**未评**，不得将缺数编码为未触发。依据[机器协议](../../../experiments/tf_saci/cross_client_phase3b_protocol.json)和[判定实现](../../../experiments/tf_saci/cross_client_phase3b_decision.py)，保留未舍入点值及区间进行比较。

- 主比较 M2−B3。路径 A 要求 DSA ≤−.005 且区间上界 <0，Clean 与 Mixed 均 ≥−.5 pp。路径 B 要求 DSA 上界 ≤+.002，两效用均 ≥+.8 pp 且 Mixed 下界 >0。
- 弱对照红旗为 B3−M0 的 DSA ≥0，或 DSA 降幅严格小于 M1 相对 M0 降幅的一半（不作除法，等于 50% 不触发此项），或严重效用失败。后者只看 B3−M0 的 Clean / Mixed 中任一汇总差 <−2 pp 且上界 <0，或任一端上界 <−5 pp，不混入 DSA 项。
- 消极证据为主比较 DSA 下界 >+.002，或反向 B3−M2 达 A / B（反转区间为 [−上界, −下界]），或出现必要性挑战。挑战要求 B3−M1 达 A / B，且其 DSA 差 ≤ M2−M1，两项效用差各 ≥ M2−M1。
- 技术异常最先处理。正向与弱对照或消极证据冲突时为 INCONCLUSIVE_HOLD。正向且无冲突才为 ATTRIBUTION_SUPPORT。无正向且有消极证据为 ATTRIBUTION_WEAKENED，其余 INCONCLUSIVE_HOLD。不显著不代表等效。未来 Tier 1 对 M0 的规则不得改判 Phase 3A。
- 只有补证通过才可调用 `analysis/phase3b_cpu_dispatch.py`。paired_weights() 用 20261201 重建 2,000×1,000 重数，与 3A 逐元素相等后，四臂共用一次只读矩阵。逐臂 score()、stratified_dsa()、逐次重取尾部、核支持与有限性，最后 paired_results()。本轮未执行这些调用，没有生成正式 RESULTS、BOOTSTRAP_RECEIPT、SHARED_DRAWS、四臂区间或 Tier 3 数据。源图区间只反映固定权重下的评价样本波动。
- Tier 3 逐端、逐类、逐算子、类别×算子尾部、同向/反向/无碰撞等分层及支持量全部待评。B3 是否合格、是否出现汇总改善同时局部退化、WCCA 及 CFG 是否失守、真实同行对齐是否有额外训练价值均未判定。3A 的 M2 对 M1 有 DSA 和效用改善，但 C0 的 DSA +.007668、Mixed −2.027 pp，C1 狗 Mixed −12.067 pp，最差格为马×shot_noise。C1 Clean 对 M0 −3.300 pp 触发 3A STOP。这些历史风险不能外推为 B3 的结果。

## 4. 已有 fit 证据与竞争解释

来自既有 FIT_AUDIT.json 和[定位备忘录](CLE_HFL_M2_RESEARCH_POSITIONING_AND_FUTURE_VALIDATION_ZH.md)，未重抽、重算或拟合。三列能量表示 Clean / Corrupted 偏置 RMS，BA 是可靠类别上的偏置分类表现。

| 端 | M1 | M2 | B3 | M2 / B3 Clean BA | 可靠类均匀参考 |
|---|---|---|---|---|---|
| C0 | .950 / .922 | .829 / 1.030 | .969 / .902 | 6.86% / 28.01% | 11.11% |
| C1 | .864 / .946 | .760 / 1.032 | .875 / .936 | 19.85% / 35.84% | 14.29% |
| C2 | 1.040 / 1.255 | .970 / 1.313 | 1.087 / 1.212 | 9.20% / 31.07% | 11.11% |
| C3 | .944 / 1.277 | .830 / 1.351 | 1.023 / 1.216 | 5.41% / 22.09% | 10.00% |

**观测。** 相对 M1，M2 四端 Clean 能量都下降，Corrupted 都上升，B3 方向相反。M2 的 C0、C2、C3 Clean BA 低于均匀参考，C1 高于参考。20 张图覆盖 33,980/33,995 个 fit 样本，15 行回退 CE。固定正式置换相对 50 组 fit 参考，C2 Clean BA 在 P100，C3 scale 在 P98、cap_fraction 在 P90、paired_win 在 P14。分位是描述性位置，不是显著性或重抽依据。

**假说。** 若主模型 logits 为 z，缓存偏置为 b，PoE 对 z 的梯度为 softmax(z+.5b)−onehot(y)（忽略批平均）。同 RMS 的 b 在真类与竞争类上的方向可能完全不同。若过减导致真类偏置降低，一部分 Clean 图可能被加大纠错力度。低 BA 也可能来自反向语义或排序翻转，不能直接说明语义污染已消除。没有实测梯度或独立因果证据。

**识别限制。** 置换保留本端、图与同行集合，仍可改变同行列实际样本支持、绑定碰撞和方向、边差可积性与投影循环残差、缩放及限幅。即使 M2 优于 B3，也要排除置换本身破坏对照的解释。最多支持固定 Map2、Seed 1 与一次预指定置换的配方级价值。当前没有足够证据支持或削弱这一归因。Phase 2B SCREENING_PASS、Phase 1 HOLD、A6/A8 STOP、Phase 3A STOP、HOLD_DEV_PROVENANCE 均不变。M2 为候选，保留 PEW+BER 与 A8，不替换论文方法。

## 5. 追溯与交接

| 身份 | Git 版本 |
|---|---|
| 协议冻结 | `2d24379ee0c1ab6d596d3df336c7bc25ec7e89d1` |
| 实现冻结 | `c11e57f57813652b2d306724eb96dce2d72905f6` |
| 科研准备 | `0017ccc6b892e8a57a499e9ce4b530500dbf9d5e` |
| 唯一执行版本 | `3efc991b0511cca8b4a6e0f5784d923f7d4582cf` |

执行提交相对准备提交仅将 launch_authorized 从 false 改为 true，366 项锁映射与实现提交一致，入口指纹符合执行回执。授权仅覆盖已结束的这一条任务。协议 LF SHA-256 为 `4c8014d562ab386bebbceb9e9a558058b81d0a2b0dcde93ee1fa83b2c0f35d2a`，执行锁为 `e1a2ec02326aace1407cae38dbf3e18ebc1929a3259ced050de69f66a5971d44`。本次提交只归档材料，不改变执行版本。

- [机器证据索引](../../../deliverables/cle_hfl_phase3b_20261214/PHASE3B_EVIDENCE_INDEX.json)记录绝对路径、大小、SHA-256 及缺件。D 盘实验根目录下的 PHASE3B_EXECUTION_RECEIPT.json 与签发后的实际启动卡优先于仓库准备快照。
- `analysis/v2_acceptance/PHASE3B_TECHNICAL_ACCEPTANCE.json` 是缺件回执。相邻 verify_phase3b_returns.py 保存此次只读检查，需在本工作树运行并指定全新输出文件，仅用于复核当前 HOLD，不能代签技术通过。
- [四臂云端索引](../../../deliverables/cle_hfl_phase3b_20261214/OPENI_RECOVERY_REGISTRY.json)与[网页规范](../../experiments/guides/OPENI_EXPERIMENT_OPERATIONS_HANDOFF_ZH.md)。作者确认 chujiu 已私有导出 CLE-HFL-归因B3（cle-p3b-b3-graph-s1-export）。未独立复核云端副本，实际 ID、链接、版本、导出字节与哈希、时间、期限及跨账号权限待确认。未来优先从该归档复用，不默认下载。
- 本轮止于技术补证和联合评审。无新训练、GPU 推理、置换、探针或封存集访问。不得因缺证增加实验或调整门槛。
