# Phase 3A · OpenI 仅推理启动卡

2026-12-12 · **仅准备，未上传、未建任务、未运行推理。当前不能直接提交。** 训练已验收，评价 TECHNICAL_HOLD。先做一张桥接卡，回收并通过 CPU 桥接审查后由作者确认第二张。第二张一次串行推完三臂。训练卡、历史旧数据包及本地 RTX 断点均不作为本次云端预测输入。

## 1. 先核对代码和资源

- 代码在本地 `exp/tf-saci` 的 `d3f5e777b9a7e326a511512d2365521848a96d8e`。[入口](../../../scripts/openi_phase3a_dev.py) · [各包和每个终点的 SHA-256](../../../experiments/tf_saci/phase3a_cloud_inputs.json) · [冻结协议](../../research/status/CLE_HFL_CROSS_CLIENT_PHASE3A_PROTOCOL_ZH.md)。本次仅授权准备，未推送。核对时 GitHub 仍为 `22c502d`。同步评价提交后，作者再从 GitHub 同步 OpenI 项目的对应分支并确认入口存在。禁止选 `openi_tf_saci_phase3a_entry.py`，那是训练入口。
- 历史提交 `0ab080c` 的 Moderate 入口在训练后调用 `analyze_cle_v2_moderate.py` 生成预测，`e005689` 的 [Phase A0](CLE_SHORTCUT_ALIGNMENT_PHASE_A0_OPENI_ZH.md) 复用八份权重进行独立推理。旧版会使用不同网格、批量或附带分析，不能直接照搬。新入口复用 A0 安全解包、c2net、原 Phase 3A 源码校验与环境检查、Stage 5A 的 Dev 读取、严格模型加载和批次推理。没有优化器和训练调用。
- 先回到各账号成功的原任务，在「结果下载」核对文件，再用「导出结果至数据集」保存为受限资源。若可选文件，仅选对应 recovery；原样保留文件名与字节。导出不能替代验证。查看「数据集文件」并用提交账号实际确认能选择。私有条目须有合法协作权限。不要为跨账号挂载改公开。网页是否支持选文件、跨账号私有共享、同时挂载数量和实际 ID 均待核实。若只能导出为模型，当前入口不读取模型目录，先停下核实。无需下载再上传历史权重。
- [启智官方指南](https://openi.pcl.ac.cn/guide/index.html) 提醒训练结果下载文件仅保留 30 天。尽快保存并复查导出副本。该期限不证明导出副本永久有效。保留协议规定的所有轮次，记录原任务 ID、导出资源 ID、版本、权限、文件名、字节、哈希及到期提示。不要删除原件。

### 需要在网页选择的资源

下列名称均为**建议登记名**。代号只用于对照。优先复用可访问、哈希一致的已有资源。每个导出项须能在 c2net 数据集目录找到唯一同名原包，不能直接挂一层新的 ZIP、自动展开后的散文件或仅 20/30 轮包。入口在加载模型前验原包和终点哈希，仅物化第 40 轮。

| 代号 | 所有者及原任务 | 建议中文名 / 英文名 | 必须包含的文件 |
| --- | --- | --- | --- |
| D | suying，内部 Dev | CLE-HFL-内部Dev1000 / `cle-hfl-internal-dev1000` | `phase3a_internal_dev.tar.gz` |
| B1 | suying · tf-saci-phase2b-m1-s0 | CLE-HFL-桥接M1 / `cle-p2b-m1-s0-export` | `tf_saci_phase2b_m1_s0_recovery_outputs.tar.gz` |
| B2 | chujiu · tf-saci-phase2b-m2-s0 | CLE-HFL-桥接M2 / `cle-p2b-m2-s0-export` | `tf_saci_phase2b_m2_s0_recovery_outputs.tar.gz` |
| S0 | yundan · tf-saci-phase3a-m0-s1 | CLE-HFL-复验M0 / `cle-p3a-m0-s1-export` | `tf_saci_phase3a_m0_s1_recovery_outputs.tar.gz` |
| S1 | suying · tf-saci-phase3a-m1-s1 | CLE-HFL-复验M1 / `cle-p3a-m1-s1-export` | `tf_saci_phase3a_m1_s1_recovery_outputs.tar.gz` |
| S2 | chujiu · tf-saci-phase3a-m2-s1 | CLE-HFL-复验M2 / `cle-p3a-m2-s1-export` | `tf_saci_phase3a_m2_s1_recovery_outputs.tar.gz` |

新建数据集时，所有者按表、可见性**私有**、分类「计算机视觉」、研究方向「图像分类」、授权许可无适用项时留空、不另行授权。简介可填「CLE-HFL 冻结内部评价资产，仅供授权科研推理，禁止训练及外传」。中文名不带空格。

- D 包已生成。[本机原文件](D:/ResearchProjects/FedPRIME-D2C/phase3a_cloud_eval_20261212/inputs/phase3a_internal_dev.tar.gz) 共 80,937,382 字节，SHA-256 `f7c5f47c00c53c9a0347fe2a31edf91eaa8641e2c4d32a92b3cfc9731c64aebb`，根目录 `internal_dev/`。若平台无同字节资源，上传一次供两卡复用。不要上传历史训练输入、冻结偏置、PEW、CINIC-10 或历史 sealed。
- **仅在 S0/S1/S2 无法同挂时**，可改用 D + 一份本轮终点包，第二卡 `weights` 改为 `terminal`，其他参数不变。私有 `suying`，中文名 CLE-HFL-复验终点12，英文名 `cle-p3a-s1-round40`，其他登记字段同上。为减少重复占用，未预先生成。已备 D 盘生成器，使用 `D:\anaconda3\envs\pytorch\python.exe D:\ResearchProjects\FedPRIME-D2C\phase3a_cloud_eval_20261212\prepare_inputs.py terminal`，读原回收包并核验 12 个终点。输出 `D:\ResearchProjects\FedPRIME-D2C\phase3a_cloud_eval_20261212\inputs\phase3a_round40.tar.gz`，按既有压缩计数 272,298,994 字节，SHA-256 `e04b318a7f7011207378fcd3441e83e38be762165757e4c7e362c3e94cad3993`，含 `m0/`、`m1/`、`m2/` 和评价摘要。若两包均需上传，共 353,236,376 字节。B1/B2 无法同挂则先停，不能借用本轮权重作历史桥接。

## 2. 第一张 · 先做历史桥接

| 网页字段 | 填写值 |
| --- | --- |
| 登录账号、项目 | `suying / fedprime-d2c`，使用有权挂载下列全部私有资产的账号 |
| 任务类型 | 计算任务 → 训练任务（只借用批处理和回传功能，代码无训练） |
| 智算中心及规格 | 启智混合智算集群，英伟达 GPU，单节点 1×V100 32GB 档，8 CPU、50 GB 内存，入口只接受实际 V100S 32GB |
| 镜像 | `ubuntu22.04-cuda11.8.0-py310-torch2.1.0-tf2.14.0` |
| 访问 Internet、可视化、模型 | 否，不勾选 TensorBoard，模型留空。不安装或升级依赖 |
| 任务名称 | `tf-saci-p3a-dev-bridge` |
| 描述 | Phase 2B Seed0 M1 M2 八模型内部Dev设备桥接 仅推理 |
| 数据集 | D + B1 + B2，按上表选实际资源，避免同名副本 |
| 分支、提交 | `exp/tf-saci`，含 `d3f5e77` 且评价指纹匹配 |
| 启动文件 | `scripts/openi_phase3a_dev.py` |
| 时限 | 建议 1 小时，先实测桥接耗时。如页面没有时限项由作者看护，脚本没有强制时限 |

运行参数每项一行，左列不带 `--`。删除复制旧卡遗留的所有训练参数。

| 参数名 | 值 |
| --- | --- |
| `mode` | `bridge` |
| `weights` | `exports` |
| `code_sha256` | `8b726881e21986f409ab52386a9c75667939de1d99bbad28ebcc2135b76ab864` |

桥接不要添加 `bridge_env_sha256`。

启动应见 `[dev] verified bridge V100S source, Dev and terminal hashes; env=…`，随后依次打印各端 `round40 complete`，最后为 `predictions complete; CPU acceptance pending`。不应出现训练轮次。成功后仅下载以下三个文件到 [D 盘 bridge 目录](D:/ResearchProjects/FedPRIME-D2C/phase3a_cloud_eval_20261212/returns/bridge/)。

- `phase3a_dev_bridge_predictions.tar.gz`
- `phase3a_dev_bridge_STATUS.json`
- `phase3a_dev_bridge_INFER.log`


桥接下载后先停止。验外部状态、日志和归档哈希、内部 INFERENCE_RUN、8 份 npz、原接受回执、Dev 指纹和环境。以 Phase 2B 原 RTX 预测为参照。逐一比较 Grid 十类概率误差及 argmax、逐源 Clean 和 Balanced Corrupted 正确性、DSA、全部准确率、150 格、WCCA 最差格、CFG 及原抽样差值和区间。历史非 Grid 只存对错。不得虚构完整概率等价。数值差异可能影响判定或关键口径无法核实时继续技术 HOLD，不能直接复制环境哈希当作审核通过。只在本地 CPU 完成桥接审核。

## 3. 第二张 · 桥接通过且作者确认后再填

| 网页字段 | 填写值 |
| --- | --- |
| 登录账号、项目 | `suying / fedprime-d2c`，使用有权挂载下列全部私有资产的账号 |
| 任务类型 | 计算任务 → 训练任务（只借用批处理和回传功能，代码无训练） |
| 智算中心及规格 | 启智混合智算集群，英伟达 GPU，单节点 1×V100 32GB 档，8 CPU、50 GB 内存，入口只接受实际 V100S 32GB |
| 镜像 | `ubuntu22.04-cuda11.8.0-py310-torch2.1.0-tf2.14.0` |
| 访问 Internet、可视化、模型 | 否，不勾选 TensorBoard，模型留空。不安装或升级依赖 |
| 任务名称 | `tf-saci-p3a-dev-formal` |
| 描述 | Phase 3A Seed1 M0 M1 M2 十二模型内部Dev统一评价 仅推理 |
| 数据集 | D + S0 + S1 + S2，按上表选实际资源，避免同名副本 |
| 分支、提交 | `exp/tf-saci`，含 `d3f5e77` 且评价指纹匹配 |
| 启动文件 | `scripts/openi_phase3a_dev.py` |
| 时限 | 按桥接实测耗时的 1.5 倍加挂载打包余量预留，建议先核对 1 小时是否足够。如页面没有时限项由作者看护，脚本没有强制时限 |

运行参数每项一行，左列不带 `--`。删除复制旧卡遗留的所有训练参数。

| 参数名 | 值 |
| --- | --- |
| `mode` | `formal` |
| `weights` | `exports` |
| `code_sha256` | `8b726881e21986f409ab52386a9c75667939de1d99bbad28ebcc2135b76ab864` |
| `bridge_env_sha256` | 桥接验收通过后原样复制 `phase3a_dev_bridge_STATUS.json` 中的 `environment_sha256`，必须为实际 64 位值。当前未产生，不得填占位符 |

启动应见 `[dev] verified formal V100S source, Dev and terminal hashes; env=…`，随后依次打印各端 `round40 complete`，最后为 `predictions complete; CPU acceptance pending`。不应出现训练轮次。成功后仅下载以下三个文件到 [D 盘 formal 目录](D:/ResearchProjects/FedPRIME-D2C/phase3a_cloud_eval_20261212/returns/formal/)。

- `phase3a_dev_formal_predictions.tar.gz`
- `phase3a_dev_formal_STATUS.json`
- `phase3a_dev_formal_INFER.log`


三臂共 12 个第 40 轮模型，按 FP32、TF32 关闭、确定性、batch 64、冻结 1,000 源图，依次计算 Clean 1,000、Balanced Corrupted 15,000、Grid 15,000。每个 npz 只含原始 Grid 概率及另外两视图的正确性。不得拼接本机两份断点。三臂通过输入与环境验收后，用原 [CPU 统计入口](../../../experiments/tf_saci/cross_client_phase3a_evaluate.py) 的 `--cached-inference` 指向独立已核验解包目录，禁用 CUDA，独立新输出目录，复用 seed 20261201 的 2,000 次共享源图抽样。正式统计前必须另核云端环境与桥接一致。严格保留 Gate A/B/C、STOP 优先级、局部红旗和 HOLD_DEV_PROVENANCE。

## 4. 准备证据与边界

本地检查了 355 项锁内源文件、Dev 全量文件与 3 个视图、两份历史及三份当期恢复包中的 8+12 份终点哈希。9 项针对性测试通过，覆盖错误指纹、错误环境阻断、原包和终点包选择、轻量输出白名单和既有判定测试。无 CUDA 初始化、无模型推理、无统计、无 OpenI 提交。云端运行时间、挂载路径、镜像兼容性和实际跨设备差异仍待第一张卡验证。任一卡失败先取 STATUS 和 INFER.log，不自动重试或重训。
