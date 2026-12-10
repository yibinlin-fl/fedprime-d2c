# CLE-HFL Phase 2A · 跨端同行差分与图投影验收

**4.1–4.5 的核心实现与 CPU 验收已通过。Phase 2A 整体仍待完成。** 当前收到的科研指令在 4.5 最后一条“不同”处截断，M1/M2 的偏置后处理、运行时约定和 Phase 2B 正式协议待原指令补齐。Phase 1 科学 HOLD 及历史 A6/A8 STOP 保留，PEW+BER 与 A8 继续作为历史保底候选。 [Phase 1 报告](CLE_HFL_CROSS_CLIENT_SHORTCUT_IDENTIFIABILITY_PHASE1_ZH.md) · [Stage 5A 失败机制复盘](CLE_HFL_RECONSTRUCTION_STAGE5A_FAILURE_DIAGNOSIS_ZH.md)

## 1. 继承的资产与实现

核查基准为 `exp/tf-saci` 的 `d8f3c61`。Phase 1 记录、复算脚本、16 份历史 OOF 的精确重放回执、Stage 4A-R 的 `DATA_MANIFEST.json`、原 Gate 0 的 `FIT_MANIFEST.json` 与 `OOF_REPLICATION.json` 可核验。核心实测使用 Seed 0 γ=.9 的四份既有 Float64 `phi_tex` fit 特征，数据行、源 ID、任务标签和五折标记与锁定的原 SSA 缓存逐项精确匹配。运行时仅读取 Phase 1 缓存的 `features/labels/fold/sources/rows`。真实损坏、严重度、Clean/Corrupted 和绑定元数据未进入候选构造。 [冻结描述符及 SSA](../../../experiments/tf_saci/ssa.py) · [Phase 1 多项线性探针](../../../experiments/tf_saci/cross_client_p1_models.py)

每折由四端训练行各自计算样本数、特征均值、相对局部均值的平方偏差和，合并得到总体均值和总体标准差。局部探针复用 P1 的多项式线性拟合、L2 和训练折先验偏移。输出 evidence 不加先验，同行比较用相同标签对的相对分数。全部训练统计及支持计数均在外层训练部分计算。源分组核验要求同一源的任务标签、留出折均一致，并检查本分区四端 fit 源互斥。

| 原实验训练入口 | 本轮核对的可复用机制 |
| --- | --- |
| A0 ERM | Stage 5A 保留无干预 CE、共用初始化、私有 fit 与 audit 路由隔离 |
| A2 SSA-PoE | Gate 1 训练从原 SSA 缓存按行、源 ID、标签三重核对，再把偏置转换到主模型 logits dtype，使用冻结 `ssa_loss` |
| A6 Naive | 历史私有前向包括 MixStyle，接收者偏置不随供体插值 |
| A8 Static-Prop | 在 A6 路径上按客户端使用已冻结系数和曝光回执 |

四条历史路径供后续配对审计，核心实现独立于这些训练入口。 [A0 配置](../../../experiments/tf_saci/stage5a_train.py#L101) · [A2 缓存查找](../../../experiments/tf_saci/pilot_train.py#L123) · [A6 私有批次](../../../experiments/tf_saci/ssa_mixstyle_train.py#L63) · [A8 训练与曝光](../../../experiments/tf_saci/stage4b_train.py#L26)

## 2. 类别图与数学验收

节点包含所有本端外层训练支持至少 20 的类别。任一边必须有至少两个其他客户端同时满足两端点各 20 行。边按类 ID 取固定方向，关联矩阵一行在起点和终点分别为 +1、−1。同行只取真实共同支持者，等权均值。反向 margin 等于前向 margin 的相反数。图连通性由关联矩阵秩 `节点数−1` 检验，任何一折不连通即报错。

每图预计算 `L⁺ Bᵀ` 并用于所有留出样本。对真实 fit 行逐个复算，增广约束最小二乘与预计算伪逆的输出一致。经验 edge residual 衡量原始边差分与拟合边差分的距离，某些边集含有不一致的循环。间接路径只产生统一类别坐标，原图缺失的直接边仍缺少双同行支持。 [投影计算与连通性](../../../experiments/tf_saci/cross_client_phase2a.py) · [独立逐样本验收](../../../experiments/tf_saci/cross_client_phase2a_audit.py)

| 端 | 可靠类 ID | 每折节点 / 边 | 每折缺失直接边 | 留出真类在图节点内 / 全部 fit |
| --- | --- | --- | --- | --- |
| C0 | 0 1 2 3 4 6 7 8 9 | 9 / 33 | 3 | 8,498 / 8,501 |
| C1 | 0 1 2 3 4 5 6 | 7 / 20 | 1 | 8,500 / 8,500 |
| C2 | 0 1 3 4 5 6 7 8 9 | 9 / 33 | 3 | 8,484 / 8,496 |
| C3 | 0 1 2 3 4 5 6 7 8 9 | 10 / 38 | 7 | 8,498 / 8,498 |

20 张真实折图全部连通，33,995 行各被留出一次。真类在图节点内的行从 Phase 1 最大团口径的 29,468 增至 33,980，剩余 15 行为 C0 的狗、C2 的鸟。此覆盖统计指图坐标支持。15 行的训练时语义与最终偏置规则须由后续指令确定。

| 核验 | 真实 fit 最大绝对差 |
| --- | --- |
| 投影向量求和 | 1.07×10⁻¹⁴ |
| 正规方程残差 | 8.93×10⁻¹⁴ |
| 与独立增广最小二乘之差 | 9.86×10⁻¹⁴ |
| 按样本、按探针分别平移后的边差分变化 | 3.55×10⁻¹⁵ |

针对性单元与集成测试 7 项通过，覆盖不完全图、断图拒绝、循环不一致、平移与反对称、缺失类、共享一阶二阶统计、源重叠及留出行扰动隔离。真实特征验收使用单线程 CPU，约 4 秒。没有执行神经网络优化、GPU 推理或 OpenI 任务。 [测试入口](../../../tests/test_cross_client_phase2a.py)

## 3. 联邦实现边界和当前交付

当前为同机实验编排。若联邦化，每折至少交换或安全聚合 `n/均值/平方偏差和` 以建立共享坐标，以及可靠类别支持信息与该折的本地线性参数（20 维系数、截距、类坐标）。目标端能在本地图像的描述符上计算同行分数，后续训练可只读取本端冻结缓存。类别支持与探针参数本身也可能泄漏分布信息，通信协议、访问控制和隐私性质尚无实验验收。

原始工程投影按端和折保存，包含可靠节点坐标、原始有向边差分、投影和持出行标识。该格式保留缺失直接边，供数学与工程复算。正式 10 类训练缓存及 PoE 接入尚待完整规约；Phase 2B 的启动参数与判定条件也留待补齐。本轮历史资产原地保留，CINIC-10、历史 sealed 继续封存。

机器目录在主工作区 `local_runs/tf_saci_cross_client_phase2a_20261210/`。验收回执 `PHASE2A_RAW_PROJECTION_ACCEPTANCE.json` SHA-256 为 `f164d8b1ec172ae94bec668e3a611a093bedebf2927517e6fe734cb388e29315`，收录 20 份投影缓存指纹、每折计数和实际同行。用当前工作树、单线程 CPU 及新输出目录复算。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:CUDA_VISIBLE_DEVICES = '-1'
& 'D:/anaconda3/envs/pytorch/python.exe' -B -m unittest discover -s tests -p test_cross_client_phase2a.py -v
& 'D:/anaconda3/envs/pytorch/python.exe' -B -m experiments.tf_saci.cross_client_phase2a_audit --p1-output $p1Output --output $freshOutput
```
