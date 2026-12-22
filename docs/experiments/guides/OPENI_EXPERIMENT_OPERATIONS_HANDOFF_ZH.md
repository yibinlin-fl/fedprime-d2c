# FedPRIME-D2C：OpenI实验操作与跨窗口完整交接

## 现行操作规则（2026-12-15，优先于下文旧流程）

### Phase 3B 已结束，归档与技术验收分别登记

唯一任务已运行，执行版 `3efc991b0511cca8b4a6e0f5784d923f7d4582cf`。本地技术验收见[结果记录](../../research/status/CLE_HFL_CROSS_CLIENT_PHASE3B_RESULTS_ZH.md)，未经新授权不得重提。原启动卡仅用于追溯。[准备清单](../../../deliverables/cle_hfl_phase3b_20261214/PHASE3B_VERSION_IDENTITY.json)与正式执行回执分开保存。D 盘 `D:/ResearchProjects/FedPRIME-D2C/phase3b_20261214/` 下 `inputs/phase3b_b3_graph_bias.tar.gz` 是输入，绝不能代替 `returns/tf_saci_phase3b_b3_graph_s1_predictions.tar.gz`。

### 每条正式任务必须提前给出三张表

每个账号、每个任务在聊天里独立列全，按网页顺序逐栏填写。重复字段也写出，注明旧卡删改项，待确认的值不猜。填卡不授权上传、导出、启动或删除。

1. **输入数据集卡**。列所有者、中英文名、权限、真实 ID、版本、文件链接、搜索与收藏、挂载名及期望目录。逐文件标明复用或上传、绝对路径、字节、SHA-256、manifest、数据用途。新建另列分类、研究方向、许可、简介。排除旧包和同名错包。
2. **正式训练任务卡**。列登录账号、项目、分支、完整提交及同步状态、智算中心、资源类型和节点数、GPU 型号数量显存、CPU 和内存、时限和费用、Internet、TensorBoard、任务名和描述、镜像、数据集、模型、启动文件、每行参数名和值、声明、成功日志、失败处理、完整与轻量输出文件名、已建回收目录、证明范围和冻结验收条件。
3. **Recovery 云端归档数据集卡**。逐项提供下表实际网页值。来源任务、唯一版本、文件名、字节和哈希共同识别归档。运行前未知的结果字段在返回后补录。

| 归档字段 | B3 本次登记示例 |
|---|---|
| 所属账号 | chujiu |
| 数据集中文名称 | CLE-HFL-归因B3 |
| 数据集英文名称 | cle-p3b-b3-graph-s1-export |
| 权限 | 私有 |
| 分类 | 计算机视觉 |
| 研究方向 / 应用领域 | 图像分类 |
| 授权许可 | 留空 |
| 数据集简介 | CLE-HFL Phase 3B B3-Graph Seed 1 正式实验恢复归档，保存第20、30、40轮四端模型权重及训练恢复证据，用于后续科研复核和模型复用。 |
| 来源训练任务 | tf-saci-phase3b-b3-graph-s1 |
| 唯一导出文件 | `tf_saci_phase3b_b3_graph_s1_recovery_outputs.tar.gz` |
| 搜索、收藏与挂载 | chujiu 在“我拥有的”中选择。其他账号先获私有授权，按所有者和英文名搜索并收藏，任务中选择对应版本，核对挂载后的文件字节及 SHA-256。收藏不授予权限。 |

**操作顺序**。先查是否已有同身份、已验证的归档，有则复用。缺少目标时，由对应账号在「数据集管理」创建空目标，按第三表填完整字段。回到已完成的来源任务，定位准确的完整 Recovery，在「导出结果至数据集」中选择该目标。打开目标「数据集文件」核对导出完成、非空、文件名、实际字节和 SHA-256。平台不显示哈希时记录待核，在已获准的挂载中只读复核。再登记 ID、页面链接、版本、归档时间、有效期、可访问账号及实际复用结果。空数据集、导出中、简介存在或空白、收藏成功均不能证明文件可用。不得将任务侧哈希当作导出后独立校验。

### 代码与科研资产分离

- 固定代码根目录 `C:/Users/asus/Desktop/FedPRIME-D2C/` 仅新增源码、Git、Worktree、论文、协议、操作记忆、轻量报告和必要清单。固定科研资产根目录 `D:/ResearchProjects/FedPRIME-D2C/`。全部新增训练与评价集、权重备份、上传包、下载、预测、抽样、临时解压、中间产物、缓存和大型日志均在 D 盘。大型制品不入 Git。
- 每实验使用独立 D 盘目录，分开 inputs、returns、analysis、tmp。已有实验保持原目录结构。跨 Worktree 通过明确绝对路径和 SHA-256 共享，避免重复复制。出卡前必须创建实际回收目录并在聊天给出完整绝对路径。历史资产不自动移动或清理。以后迁移须先核引用、完整性、目标空间并获作者批准。
- 作者自行登录、上传、提交和导出。按账号逐张给出可独立照填的网页字段及每一行参数名和值。旧卡明确删除项和替换项。新建资源给中英文名、所属账号、权限、分类、研究方向、许可、简介以及上传原件路径、字节和 SHA-256。每个阶段完成或异常中止立即更新 [RESEARCH_CURRENT_STATE.md](../../../RESEARCH_CURRENT_STATE.md)，记录版本、证据、判定、阻断项、下一步和授权。

### 训练后同进程推理

自 2026-12-22 起，**后续每臂先回传 Recovery，再在原训练进程和原 GPU 内直接调用推理函数。** 检查入口及复用函数，不沿用旧 `publish_then_infer` 里另起 `spawn` 子进程的做法。冻结历史入口只供追溯，若新任务与旧协议有冲突须在运行前解决。此规则不限制后续本地 CPU 统计。

- 出卡前核对实际调用链，按任务时限预留打包回传、释放资源、完整推理、最终上传及故障回执时间。训练与评价仍分阶段，Dev 不得提前进入训练。
- 先保存规定轮次、轨迹与指纹，确认 Recovery 回传调用成功。释放训练模型、优化器、梯度、图与批次引用，检查显存余量，保留 CUDA 上下文。核对终点文件 SHA-256，逐端严格加载，使用 `eval()` 和 `inference_mode()`，继承冻结精度与样本顺序。不得为节省资源而静默更改批量、精度或设备。
- 训练开始和推理前分开记录 PID、CUDA 可用性、可见设备数、设备名、UUID、显存余量和剩余时限，核对同一进程及设备。若设备不可读，保留已取得的实值和原始异常。回执分别标出训练、Recovery 回传、推理和预测上传状态，失败时尽力回传脱敏堆栈与 HOLD。模拟检查不能代替真实云端交接验收。
- V0.12 三臂均完成 40 轮。CCRD γ=0 和 JTT-5 在新进程检查 CUDA 时失败，原错误将“不可用”和“可见数量不等于 1”合并，未记录各自实值。无法断定平台、跨午夜或运行超过四小时导致故障。保留原任务输出，先核对归档文件或必要的 D 盘备份，另获授权才可独立补推理。不得自动重训。

### 默认流程与归档提醒

1. 每臂一个 OpenI 任务。保存规定轮次 checkpoint 并回传完整 Recovery 后，在原训练进程内按冻结协议做 GPU 推理。核对当前实验的数据、版本与协议后，优先通过授权访问、搜索和收藏挂载已有训练集与固定 Internal Dev。禁止为共享擅自公开或重复上传。Dev 仅评价，不参与训练、教师选择、路由、调参或选轮。
2. 训练结束即提醒作者按第三表先核已有目标，必要时先建空数据集，再回原任务导出完整 Recovery。包内已含所需 checkpoint 时无需再导出单轮包。任务结果下载和归档副本分别核实实际期限，不承诺永久有效。
3. 打开「数据集文件」核对导出完成状态、版本、字节和哈希，接收账号确认实际挂载与读取。介绍空白、收藏成功或导出中都不足以确认归档完整。登记下列索引字段，未知值写待核实。默认不下载模型或 recovery，不强制本地双份备份。仅当持续导出失败、过期风险、平台政策变化、访问或完整性异常或作者明确要求时考虑 D 盘必要备份。
4. 本地仅回收轻量预测、日志、STATUS、必要回执和小型统计证据。保留源图身份与顺序的验证依据。用 CPU 完成验收、Bootstrap、判定与报告，不默认本机 GPU 推理，不继续开发本地散热监控。异常先查状态和日志，不自动重训或重复提交。

### Phase 3A 与 Phase 3B 云端资产统一索引（2026-12-15）

Phase 3A 三臂训练先于新工作流完成。作者已将指定 recovery 分别直接导出至数据集，内部 Dev 单独上传。三份训练原包已有本地历史副本，无需再次下载。Phase 3A Seed 1 训练源码为 `22c502d2292bafed78b67510bec8e4ab3577ccd9`。下列任务名按启动卡，原任务 ID、网页实际资源 ID、精确归档或上传日期、版本和归档有效期均待平台核实。登记英文名不能代替平台实际 ID。

| 账号 / 方法 | 原任务 | 中文名 / 英文名 | 文件 | 字节 | SHA-256 |
| --- | --- | --- | --- | ---: | --- |
| yundan / M0 ERM | tf-saci-phase3a-m0-s1 | CLE-HFL-复验M0 / cle-p3a-m0-s1-export | tf_saci_phase3a_m0_s1_recovery_outputs.tar.gz | 272419477 | `20001f393139c0af031d254cb942707572edad83eea3ba0d6f226adafdebf251` |
| suying / M1 单端 SSA | tf-saci-phase3a-m1-s1 | CLE-HFL-复验M1 / cle-p3a-m1-s1-export | tf_saci_phase3a_m1_s1_recovery_outputs.tar.gz | 272404858 | `afa70f2b171a241baace7344f91c68ffd57631e209f7300059f0129577d49526` |
| chujiu / M2 跨端残差 | tf-saci-phase3a-m2-s1 | CLE-HFL-复验M2 / cle-p3a-m2-s1-export | tf_saci_phase3a_m2_s1_recovery_outputs.tar.gz | 272406173 | `c54233e13db0df8c657d6ecdff81a21cc441191554b28b1134ff1aa07af07f5f` |
| chujiu / B3-Graph 私有 | tf-saci-phase3b-b3-graph-s1 | CLE-HFL-归因B3 / cle-p3b-b3-graph-s1-export | tf_saci_phase3b_b3_graph_s1_recovery_outputs.tar.gz | 272404630（本地原包） | 已核原包 `c45b0e4ad96e086caf5b6dd5d17fb8787e157f4aee1662f9d7b72ac23825c168` |
| suying / 固定 Dev | 上传，非训练任务 | CLE-HFL-内部Dev1000 / cle-hfl-internal-dev1000 | phase3a_internal_dev.tar.gz | 80937382 | `f7c5f47c00c53c9a0347fe2a31edf91eaa8641e2c4d32a92b3cfc9731c64aebb` |

- [四臂机器索引](../../../deliverables/cle_hfl_phase3b_20261214/OPENI_RECOVERY_REGISTRY.json)。B3 由作者确认已导出。本次补回原包与任务侧 STATUS 哈希一致，来源页面未指定。导出副本的大小、独立哈希、实际 ID、版本、链接、时间、期限、跨账号权限与挂载仍待确认。复用优先取该私有归档，不重复训练。3A 的文件身份由历史统一推理回执支持，当前权限与期限仍须另核。
- [推理任务](../current/CLE_HFL_PHASE3A_CLOUD_DEV_LAUNCH_ZH.md) `chujiu / tf-saci-p3a-dev-formal`（卡名，任务 ID 待核），入口 `f23b1f5`，代码参考 `f36887e`。作者确认 M0、M1 已通过搜索收藏，M2 自有。V100S 日志与回执证明四份对应字节可读，跨账号复用成功。回执未包含平台资源 ID 或 Dev 收藏操作记录。12 份终点验收通过，见[科研报告](../../research/status/CLE_HFL_CROSS_CLIENT_PHASE3A_RESULTS_ZH.md)。
- suying 的 M1 曾多次导出失败，作者删除失败空数据集、重建并再次导出后成功。原因未确认。再遇此情况先查状态与文件，作者确认确为空且批准后再尝试重建，仍失败再考虑下载上传。禁止擅删资源。

## 以下为早期项目记录，按当时日期理解

更新：2026-10-25（Asia/Shanghai）。仓库：`C:\Users\asus\Desktop\FedPRIME-D2C`。

> 2026-10-25：moderate入口提交`d8974be`已补齐Formal单arm限制、c2net/output_path训练前
> fail-closed和失败非零退出；11项入口/runner测试通过。该提交当前仅在本地，未推送，OpenI
> 不能使用旧远端commit启动。三账号各约100积分时，计划分别运行`asymhfl_erm`、
> `asymhfl_pew_ber`和`erm_g00`；每臂按9--13小时而非旧4小时估计预留。

本文集中记录本项目已经使用的OpenI数据上传、任务配置、输入选择、恢复包、结果下载与审计流程。
接手窗口先读根目录`AGENTS.md`、`docs/handoffs/latest.md`和`docs/README_ZH.md`，再读本文。
不需要为了恢复OpenI操作而通读大型历史日志。本文不是新实验授权，也不是可以直接执行的Formal启动卡。

跨项目通用Skill已安装为`C:\Users\asus\.codex\skills\openi-experiments`，可说“我要在OpenI跑实验”
或显式调用`$openi-experiments`。可维护源码：`deliverables/openi_experiments_skill_20261017/openi-experiments/`。
新课题使用其通用规范，不复制本文的FedPRIME数据包、预算与科学结论。

## 1. 接手时先恢复的最新决策

1. 论文主线是CLE-HFL的问题发现、paired DSA、local-first归因、taxonomy-assisted PEW+BER缓解、
   跨通信验证、领域比较及边界。不能写成通用无损插件或taxonomy-free方法。
2. 2026-10-15优先级已调整：已有M1是40轮、四臂、training seeds 0/1/2的matched正式证据，
   其原协议为16 local batches/client/round，必须如实披露。后来中断的64-batch高预算复验是
   可选耐久性检查，不再默认优先重跑。两套预算不得混表或互相冒充。
3. 下一科学优先项是moderate `asymhfl_erm`与`asymhfl_pew_ber`成对锚点；随后复用gamma=.9
   结果，只新增`erm_g00`与`erm_g05`完成剂量响应。复用前仍须核对实际配置、轨迹及评价合同。
4. moderate Local/FedMD/FedProto的40轮seed-0 Formal已完成。FedDF、两条AsymHFL先前的
   失败任务没有形成可用正式结果；不能把“完成训练的日志”当成完整科学证据。
5. 八行Axis II全满、JTT Formal及高预算Axis I复验都不是当前强制前置项。完整八行表未完成，
   不得提前写完整排名。第二private dataset、local-first多seed和taxonomy stress按预算与授权决定。
6. 原冻结V0.7不覆盖；继续写作使用独立V0.7-writing目录。实验补齐后再决定V0.8。
7. 没有在本文中授权付费、长时、Formal、多种子任务。接手窗口只能先检查、准备和给出完整启动卡。

详细优先级：`docs/experiments/current/CLE_HFL_PENDING_EXPERIMENT_PRIORITY_2026_10_15_ZH.md`。
若后续handoff有更新，以更晚的明确决策为准。

## 2. 本地代码与远端代码状态

编写本文前的本地基线：`32c7040552b6ad16647e06effa4b5b551a67f4bc`，分支`main`。
本地记录的`origin/main`为`0ed99a66fbf3258db9d599ffb04ab43ffed84233`，当时本地领先10个提交。
这是本地tracking ref快照，本轮没有fetch或push，不能代替远端实时检查；本文后续提交也不计入该数字。

关键历史提交：

| 提交 | 内容 | 编写前本地记录的推送状态 |
|---|---|---|
| `0ab080c` | moderate训练后恢复包、auto分析及失败状态 | 已包含在本地origin/main记录中 |
| `3ed6210` | Axis I中断事故记录 | 尚未包含在本地origin/main记录中 |
| `c083aab` | Axis I逐臂恢复包、Formal单arm单seed保护 | 同上 |
| `2a6414b` | Axis I上传上下文启动前检查及故障回归测试 | 同上 |

启动前重新检查：

```powershell
Set-Location 'C:\Users\asus\Desktop\FedPRIME-D2C'
git status --short
git rev-parse HEAD
git log --oneline '@{upstream}..HEAD'
```

只能提交当前任务拥有的文件，不能`git add .`把无关dirty修改带入提交。不得覆盖、回退或清理
其他窗口的修改。“提交”默认指本地提交。正常推送按下方作者授权规则执行。OpenI选中的远端commit必须
包含本次准备使用的入口修复。不能只改本机代码，却让OpenI继续拉旧代码。

### 作者的手动操作偏好

作者自己登录 OpenI、选择资源并提交任务时，助手负责本地核对，并直接在聊天给出**每个账号的网页填写值**及同一份完整启动卡。包含账号／项目、分支／实际提交、镜像／GPU／时限、启动文件、每个参数实值、每个数据集的英文名／中文名／拥有者／资源 ID。新增数据集明确可见性、分类、研究方向、许可、简介、上传文件路径、大小和 SHA-256。记录历史同名误选、跨账号使用和真实资源 ID。经作者确认的本地文件与远端文件分别记账。数据上传和任务创建分别按作者当轮指定的执行人和授权执行。

**科研账号分配（作者 2026-12-12 确认）**。作者可用的 OpenI 科研账号为 `suying`、`chujiu`、`yundan`。并行首选每账号一条任务，具体按平台规则、资源权限和作者授权执行。Phase 3A 由 `yundan` 提交 M0、`suying` 提交 M1、`chujiu` 提交 M2。历史项目文档、Git 历史及下载索引未找到 `yundan` 的项目、数据集或挂载记录。项目是否存在、三项资源能否勾选以及页面实际资源 ID，由作者网页验明。先复用已有资源，待验证的私有副本只上传同一原始压缩包。填卡逐账号公布项目、完整数据集字段、每项参数值、日志标志和回收路径。 [Phase 3A 三账号卡](../current/CLE_HFL_PHASE3A_OPENI_LAUNCH_CARD_ZH.md)

**源码推送规则（作者 2026-12-11 确认）**。CPU 实现和评审阶段默认只做本地提交。正式 OpenI 实验获得作者授权，且启动检查通过后，可以正常推送对应实验分支，无须重复确认推送。只用普通推送，遵守本轮单独指定的范围。推送后核对远端提交与启动入口，`main` 和强制推送不在此授权内。

CLE-HFL 固定 Map2 的原 training-only 条目为 **suying / SSA试验训练数据**，英文名 `CLE_TF_SACI_Gate1_Pilot_Map2_S0_20261125`，完整 ID `suying/CLE_TF_SACI_Gate1_Pilot_Map2_S0_20261125`。历史 Stage 3/4 已复用，`chujiu` 可以从数据集选择器的「所有」查找并按拥有者核对。历史同名的 **chujiu / SSA试验训练数据** 曾缺正确包。已知正确文件为 `tf_saci_gate1_pilot_training_input.tar.gz`（376,349,019 字节）。 2026-12-12 的文件清单截图显示原公开条目和 358.91 MiB 训练包仍在。作者确认可在使用账号下先收藏该公开原条目，再从任务卡「选择数据集 → 我收藏的」挂载。核对拥有者 `suying` 及页面完整 ID。「数据集介绍」和「数据集文件」分别承载说明与文件清单。 [历史挂载验收](../current/STAGE3_OPENI_LAUNCH_CARD_ZH.md)

## 3. 两种上传上下文：不能混淆

| 场景 | 凭据/上下文 | 用途 |
|---|---|---|
| Windows本机上传输入数据 | OpenI CLI及本机登录凭据 | 把tar.gz上传到OpenI数据集 |
| OpenI训练容器回传结果 | `c2net.context.prepare()`得到的context | 找到数据挂载目录、输出目录并调用`upload_output()` |

Windows已安装的CLI路径：

```text
D:\anaconda3\envs\pytorch\Scripts\openi.exe
```

本项目已使用版本为`openi==3.0.1`。凭据位置只记录路径：

```text
C:\Users\asus\.openi\token.json
```

2026-10-14本窗口只读认证检查返回账号`chujiu`且认证成功；2026-10-17编写本文时再次确认CLI与
凭据文件存在，但没有重新进行在线认证。后续窗口按需运行`whoami`，不能把旧认证结果当成永久有效。
不要输出或复制token.json内容。不要把Token放入聊天、启动卡、仓库、配置、日志或Git历史。

```powershell
& 'D:\anaconda3\envs\pytorch\Scripts\openi.exe' whoami
```

若确实失效，由用户在`https://openi.pcl.ac.cn/user/settings/applications`管理凭据，并在本机交互登录。
历史曾出现过Token明文暴露，不能找回或复用聊天里的旧Token。已有有效凭据时不重复登录、不升级CLI。

本机Token不能生成训练容器的c2net上下文。缺少c2net时，不能通过删除上传检查或伪造context让
长训练继续运行。`requirements.txt`没有显式安装c2net；平台镜像必须实际提供可用的c2net环境。

## 4. 输入包：moderate与strong严格分开

### 4.1 当前优先：moderate

```text
repo_id: chujiu/CLE_v2_Moderate_Alpha10_Rho05_Map2_Seed0_PEW_20261013
display name: CLE_v2_Moderate_Alpha10_Rho05_Map2_Seed0_PEW_20261013
remote filename: cle_hfl_v2_moderate_alpha10_rho05_map2_seed0_split0_with_pew.tar.gz
local file: C:\Users\asus\Desktop\FedPRIME-D2C\local_runs\cle_v2_moderate_alpha10_rho05\cle_hfl_v2_moderate_alpha10_rho05_map2_seed0_split0_with_pew.tar.gz
bytes: 893421220
SHA256: DEA800EC1465C45037E74E4B948DFB8D778F1354E8522B551438C6A515C9E588
extracted package: cle_hfl_v2_moderate_alpha10_rho05_map2_seed0_split0
```

该包已于2026-10-13由本机CLI上传成功，记录为100%、852.0 MiB、exit code 0。
2026-10-17再次实测本地bytes与SHA256，均与上面一致；本轮未重新审计远端文件内容。
优先复用现有公开数据集，无需因为改入口代码而重新上传未变化的数据。

冻结场景：`alpha=1.0 / rho=0.5 / map2 / partition seed0 / split0 / training seed0`，
包含`gamma=0/0.5/0.9`、四客户端私有数据、strict fit/audit、公共CIFAR-100、初始化、PEW
annotations与1000-source × 15-operator DSA网格。moderate仍是CIFAR-10 private，不算第二数据集。

### 4.2 strong / Axis I高预算可选复验

```text
historically used display name: CLE_v2_CrossBindingMaps_Seed0_PEW_20260911
local file: C:\Users\asus\Desktop\FedPRIME-D2C\local_runs\cle_v2_cross_scenario\cle_hfl_v2_cross_maps1_2_seed0_split0_with_pew.tar.gz
bytes: 1385820059
SHA256: BEA8E98737BF881C701DCFFF05F4E04C3A1E6095B7CF7702A5177260C2F186F5
Axis I extracted subpackage: cle_hfl_v2_cross_map2_seed0_split0
```

2026-10-17本地bytes与SHA256再次核对一致。上述是旧指南记录的数据集显示名，本文未在线复核
其完整owner/repo_id；若未来获准重跑，先确认实际挂载对象。不要为当前moderate任务误选这个1.3GB包。

strong参数为`alpha=0.5 / rho=1.0 / gamma=0.9`。旧factorial包、cross-map包、moderate包名称
相近，禁止只看“CLE”就选择。必须同时匹配入口期望文件名、包内目录、manifest、bytes和SHA256。

## 5. Windows大文件上传流程

项目历史记录的网页单文件上限是512MB，两种当前输入都超过它，因此沿用已验证的CLI流程。
这里不保证平台限制今后不变，也不要求为恢复上下文重新上传已存在的数据。

1. 确认目标数据集的owner/repo_id，必要时先在网页创建空数据集。
2. 核对本地绝对路径、字节数和SHA256，确认不是废弃包。
3. 运行`whoami`确认当前账号；保留已有登录凭据。
4. 得到上传授权后执行上传。以下是语法模板，尖括号必须替换，不能原样执行。

```powershell
$openiInputFile = '<absolute-file-path>'
(Get-Item -LiteralPath $openiInputFile).Length
(Get-FileHash -LiteralPath $openiInputFile -Algorithm SHA256).Hash
& 'D:\anaconda3\envs\pytorch\Scripts\openi.exe' dataset upload '<owner/dataset>' $openiInputFile --upload_name '<remote-file-name>' --max_workers 10
```

历史流程支持同一命令重试/续传；实际以CLI返回与远端文件状态为准，不能只凭进度显示“100%”
就断言上传成功。记录exit code、远端文件名、目标repo_id和本地完整性信息，不记录Token。
不要通过在聊天中贴Token完成登录。无需上传新数据时，直接在任务中搜索并挂载现有数据集。

## 6. OpenI任务的通用配置

创建任务前必须有用户授权和第12节的完整启动卡。网页字段实际名称可能变化，以下是项目合同：

1. 选择代码仓库`https://github.com/yibinlin-fl/fedprime-d2c`及经过核验的commit。
2. 挂载第4节与入口匹配的输入数据集，避免同时挂载多个同名包。
3. 固定GPU型号、数量、镜像和依赖版本。已有成本记录使用单张V100/V100S；不能无benchmark
   地把另一种GPU的理论峰值换算成成本。本文没有冻结新的镜像tag，启动卡必须补全实际镜像。
4. 填写对应启动文件和所有参数。OpenI入口采用下划线参数，如`confirm_formal`、`train_seed`；
   本地runner采用的`--confirm-formal`、`--train-seed`等连字符参数不能照抄到另一个解析器。
5. 检查日志的commit、c2net dataset_path/output_path、输入审计和完整配置，再判断是否正常运行。
6. 任务中止后优先检查已经上传的recovery与timing；不要假设临时容器仍存在或能下载其权重。

训练入口从`data_source`、`DATA_SOURCE`、`context.dataset_path`及若干平台数据目录定位输入。
`data_source=""`表示使用这些自动定位来源；明确路径只能填写容器中的真实挂载路径，不能填写
Windows本机路径。moderate入口要求恰好找到一个同名包，零个或多个都会拒绝。

## 7. 当前优先入口：moderate Axis II / dose

```text
OpenI startup: scripts/openi_cle_v2_moderate_entry.py
runner: scripts/run_cle_v2_moderate.py
analyzer: scripts/analyze_cle_v2_moderate.py
```

OpenI入口一共5个参数，下面列出代码默认值和任务选择规则：

| 参数 | 代码默认值 | 含义与规则 |
|---|---|---|
| `mode` | `benchmark` | `smoke / benchmark / formal`；必须显式写明 |
| `shard` | `axis2_plain` | 当前Formal操作规则只选一个具体arm |
| `confirm_formal` | `false` | Formal必须为字符串`true`，且先取得用户授权 |
| `data_source` | 空字符串 | 使用平台自动定位；或明确容器挂载路径 |
| `skip_install` | `false` | 默认安装requirements；只有镜像依赖核验完成才考虑true |

具体单臂名称：

```text
Axis II:
local_erm / fedmd_adapter / fedproto_adapter / feddf_fidelity
aughfl_fidelity / rahfl_fidelity / asymhfl_erm / asymhfl_pew_ber

Dose:
erm_g00 / erm_g05 / erm_g09 / pew_ber_g09
```

工程保留的多臂分片：`dose_all / axis2_all / axis2_plain / axis2_robust / axis2_asym`。
这些枚举存在不等于获得运行授权；当前Formal不能直接选它们。尤其不能直接运行`dose_all`
重复训练已可复用的gamma=.9锚点。

| mode | rounds | local batches/client/round | 用途 |
|---|---:|---:|---|
| smoke | 1 | 1 | 仅验证执行与产物 |
| benchmark | 2 | 8 | 仅验证平台和成本 |
| formal | 40 | 64 | 完整回传且经审计后才可形成科学证据 |

共同设置：training seed 0、pretrain 0、local epochs 1、batch size 64、public batch size 128、
每轮4个public batches、`skip_nonfinite=false`。此OpenI入口没有可自由设置的train_seed或gamma
参数；gamma由arm选择，不能擅自添加参数换协议。

普通基线走standard单视图；AugHFL/RAHFL保留AugMix。配对审计要求同loader家族的图像batch
轨迹匹配、跨loader家族的标签轨迹匹配，并继续核对split、初始化、seed、预算与公共数据。

P1两个任务分别选择`asymhfl_erm`和`asymhfl_pew_ber`；后续P2只新增`erm_g00`与`erm_g05`。
这只是任务映射，不是对其中任何Formal的启动授权。

## 8. Axis I入口：保留但不是下一默认任务

```text
OpenI startup: scripts/openi_cle_v2_spurious_final_entry.py
runner: scripts/run_cle_v2_spurious_final.py
analyzer: scripts/analyze_cle_v2_spurious_final.py
merge: scripts/merge_cle_v2_spurious_final_shards.py
```

| 参数 | 代码默认值 | 当前约束 |
|---|---|---|
| `mode` | `smoke` | `smoke / benchmark / formal` |
| `train_seed` | `1` | `0 / 1 / 2 / all`；Formal必须显式指定一个seed |
| `arm` | `all` | `erm / cvar_dro / pew_groupdro / pew_ber / all`；Formal只能选一个具体arm |
| `confirm_formal` | `false` | Formal显式true且需要用户授权 |
| `data_source` | 空字符串 | 平台自动定位或容器内明确路径 |
| `skip_install` | `false` | 依赖安装控制 |

`formal + arm=all`或`formal + train_seed=all`会直接拒绝。
非Formal的`train_seed=all`是seeds 1/2，不包含seed0，不能凭名称猜成0/1/2。
当前runner的smoke是1轮×1 batch；benchmark是2轮×64 batches；Formal是40轮×64 batches。
注意Axis I benchmark与moderate benchmark的local batch预算不同，不能交换成本估计。

单臂结果先描述性报告，四臂都到齐且输入、配置、grid、轨迹合同通过合并后，才计算四臂胜负。
历史`CLE_V2_SPURIOUS_FINAL_MAP2_ZH.md`中的旧整包名、16-batch耗时和未指定arm的命令是历史
协议，不能作为当前高预算复验启动卡。冻结门槛需要依据对应协议明确列出，不能套用早期
`Avg/Worst/WCCA/CFG`门槛到当前DSA主终点实验。

## 9. 失败保护：已实现内容与尚存边界

### Axis I

```text
验证单arm/单seed请求
-> prepare c2net；context/output_path缺失时训练前拒绝
-> 输入审计
-> 单臂训练
-> checkpoint-bearing recovery archive打包与上传
-> device=auto分析
-> 完成后上传不含checkpoint的轻量结果包
-> 非Formal有后续arm时才进入下一臂
```

恢复包上传调用抛错时不会开始分析。可捕获失败的timing标为`scientific_evidence=false`。
22项Axis I/Moderate恢复包及Axis I runner聚焦测试于2026-10-14通过；这不是云端恢复成功的证明。

### Moderate：2026-10-25已补齐关键启动与退出保护

moderate入口已实现“所选shard训练返回后立即上传checkpoint恢复包，再以auto分析”，失败timing
不标科学证据。提交`d8974be`进一步要求Formal只能选择一个具体arm，在安装依赖或训练前验证
真实c2net/output_path，并让训练/分析异常在上传现有恢复状态后保持非零退出。**恢复包边界仍是
整个所选shard，不是任意多臂内部逐arm；**Formal多臂shard现在会直接拒绝。

两入口的`device=auto`都只在分析选择设备时检查CUDA是否可用。它不保证分析中途GPU失效自动
重试，也不能让已经被平台杀死的CPU进程继续执行。

当前recovery主要保留模型checkpoint、配置与训练输出；不是已验证的完整训练续跑状态。
没有保证保存优化器、通信状态、所有RNG及loader状态，不能直接当成round-N无缝续跑包。
平台若在当前单臂训练结束前直接销毁容器，Python异常处理无法保证保住半途进度。

## 10. 输出文件、下载和离线分析

moderate输出名称由所选shard和mode确定：

```text
cle_v2_moderate_<shard>_<mode>_recovery_outputs.tar.gz
cle_v2_moderate_<shard>_<mode>_outputs.tar.gz
RUN_TIMING.json
```

例如P1两个单臂Formal在获准完成后应分别产生：

```text
cle_v2_moderate_asymhfl_erm_formal_recovery_outputs.tar.gz
cle_v2_moderate_asymhfl_erm_formal_outputs.tar.gz
cle_v2_moderate_asymhfl_pew_ber_formal_recovery_outputs.tar.gz
cle_v2_moderate_asymhfl_pew_ber_formal_outputs.tar.gz
```

Axis I名称：

```text
cle_v2_spurious_final_map2_trainseed<seed>_<arm>_<mode>_recovery_outputs.tar.gz
cle_v2_spurious_final_map2_trainseed<seed>_<arm>_<mode>_outputs.tar.gz
RUN_TIMING_<arm>.json
```

旧任务中恢复包含 checkpoint，轻量结果包不含 checkpoint。当前优先保留云端权重，仅下载轻量结果及回执。不同任务可能都有同名timing，
必须按任务分目录存放，不能覆盖。

本轮已创建的通用接收目录：

```text
C:\Users\asus\Desktop\FedPRIME-D2C\outputs\openi_downloads\openi_handoff_20261017
```

此目录仅便于交接；正式启动卡还应先创建每任务专属目录并给用户绝对路径。原始下载包保持
不变并计算SHA256；解压/恢复到新目录，拒绝覆盖旧输出，不批量删除文件。

若只有恢复包但分析未完成，先检查四客户端checkpoint及配置是否完整，再使用对应分析器做
离线分析，不必立刻重训。离线分析必须提供同一原始package、匹配mode/arm/shard/seed和全量
评价source，且先看分析器`--help`核对参数。CPU分析时间需另计；分析未完成前不能填论文表。
平台失败而连恢复包也没有时，日志无法重建权重，不得宣称可恢复。

正式验收至少核对：输入hash及manifest、实际代码commit、config hash、轮数/预算、四模型
checkpoint、完成标记、batch trace、完整分析和预测缓存，以及最终timing状态。
`scientific_evidence=true`只是程序状态字段，不等于方法科学门槛全部通过；仍须独立复算和判断。

moderate统一报告pooled/client DSA、operator-grid、clean、balanced-corrupted、seen/unseen、
`rho05_mixed_accuracy=0.5*clean+0.5*corrupted`、shuffled-binding null与source-bootstrap。
训练记录last-10 Avg/Worst/WCCA/CFG只作补充。source-bootstrap不是training-seed稳定性。
未预注册的P1/P2新门槛必须在看结果前明确冻结，不能照抄另一个实验的GO阈值。

## 11. GPU与资源预算：历史实测优先于机械外推

| 任务/记录 | 历史耗时或预算 | 使用限制 |
|---|---|---|
| moderate Local/FedMD/FedProto Formal | 3.345 / 3.364 / 2.901小时 | 已完成任务的实际训练时间，不保证别的方法同速 |
| moderate AsymHFL两轮benchmark | 曾机械外推每臂约4小时/24积分 | 后续实测已表明不足，不能再以30--35积分保证安全 |
| moderate AsymHFL--ERM失败任务 | 超过8小时仍未完成，止于round 31之后 | 若账号只有48积分/约8个V100小时，当前不能安全启动同预算one-shot |
| moderate AugHFL/RAHFL | benchmark外推约17小时/102积分每臂，曾建议110--120积分 | 只是旧成本估计，仍需明确授权与当前资源核验 |
| 133-batch full-epoch Local | 40轮训练外推约27.9小时/167.4积分 | 属另一预算，不能替代64-batch或moderate合同 |

历史V100按6积分/小时估算。2026-10-25用户报告三个账号各约100积分；按历史日志对下一批
AsymHFL/dose单臂采用约9--13小时、54--78积分的保守规划，并保留22--46积分尾部余量。实际
平台费率、任务时限和CPU分析保留仍须由创建页确认。多个账号总积分不能延长单个任务的寿命。跨账号只能分完整arm，
不得拼接一个arm的不同轮次，也不得因余额不足临时减少轮数或batch数后混入Formal表。

若资源不足，先冻结更保守的单任务资源门槛，或另行实现并验证完整状态分段续跑和外部周期
checkpoint。不能把“已经有训练后recovery包”当作已解决中途断电续训。

## 12. 每次给用户的完整启动卡

每账号每任务按文首三表独立填全。下列清单为补充核对项，归档目标必须在回原任务导出前就绪。以下各项必须填实值；未知项不能用“默认即可”略过。本文不提供一张已授权的新Formal卡。

```text
实验目的、允许证明什么、不能证明什么：
mode（smoke/benchmark/formal）：
用户授权范围与冻结门槛来源：
精确Git commit、分支、是否已push、OpenI实际选择commit：
镜像名称/tag、Python/PyTorch/CUDA版本：
复用现有数据集或新上传：
dataset display name及owner/repo_id：
输入包绝对本地路径、bytes、SHA256、远端文件名：
废弃/相似输入包警告：
OpenI startup file：
全部参数名=精确值（包括true/false、空字符串）：
内部固定的seed/rounds/local batches/batch size/public预算：
GPU具体型号/显存/数量：
账号资源、任务时限、预计训练+分析+上传时间、费用与保守余量：
benchmark-first要求或可沿用的benchmark及其局限：
预期recovery包、正式轻量包、timing文件名：
已经创建的绝对本地下载目录（每任务独立）：
完整性、配对审计、评价指标、预注册数值门槛和最终验收方式：
失败时能恢复什么、不能恢复什么：
```

Smoke只验证执行，benchmark只验证成本。任何付费、长时、Formal、多seed任务都需要用户明确
同意；文档里的历史批准、枚举选项或`confirm_formal=true`本身不能替代本轮授权。

## 13. 本地检查与常见故障

本地Python：`D:\anaconda3\envs\pytorch\python.exe`。本项目曾出现PATH/DLL冲突，优先按
交接记录使用完整Conda启动；若Conda本身报DLL重定位错误，2026-10-14曾验证在单个子进程内
优先设置pytorch及Library/bin的PATH后直接启动该Python可用。不要改系统PATH或覆盖用户环境。

2026-10-14验证用的测试文件：

```text
tests/test_openi_cle_v2_spurious_final_entry.py
tests/test_openi_cle_v2_moderate_entry.py
tests/test_cle_v2_spurious_final.py
```

三文件合计22 passed；静态编译和模拟CUDA不可用的auto->CPU检查通过。再次修改实现时只跑
受影响的聚焦检查，不默认启动训练或完整测试套件。pytest临时目录应新建于`local_runs/`，不要
为清理测试目录批量删除；仓库禁止递归/批量删除，单文件删除也需用户批准。

常见故障处理：

- 输入找不到/多个同名包：核对挂载、`data_source`和精确文件名，不能随便选第一个匹配。
- CUDA unavailable：区分训练与分析。训练需要约定GPU；分析启动auto可用CPU，但不能修复已销毁进程。
- output目录为空：检查recovery是否实际copy到context.output_path并调用upload_output，不能只看本地文件存在。
- 进程exit 0但无分析：moderate会捕获部分分析失败，必须看timing与完整产物。
- Formal all被拒：Axis I的预期保护，不得删保护绕过。
- 平台stopped且无checkpoint：记录工程中断，不能给科学NO-GO，也不能从accuracy日志重建DSA。
- 报告clean CFG=nan或缺某扩展split：先核对所用strong包的评价合同，不能直接诊断为训练NaN。

## 14. 最小查阅地图

除本文外按问题定位，不通读整个仓库：

| 问题 | 仓库内路径 |
|---|---|
| 执行约束与启动卡 | `AGENTS.md` |
| 最新状态与授权边界 | `docs/handoffs/latest.md` |
| 最新实验优先级 | `docs/experiments/current/CLE_HFL_PENDING_EXPERIMENT_PRIORITY_2026_10_15_ZH.md` |
| moderate具体合同 | `docs/experiments/current/CLE_V2_MODERATE_AXIS2_OPENI_2026_10_13_ZH.md` |
| 64-batch预算与Axis I保护 | `docs/experiments/current/CLE_HFL_BUDGET64_EXECUTION_2026_10_12_ZH.md` |
| moderate失败事实 | `deliverables/cle_v2_moderate_formal_failure_audit_20261014/RESULT_SUMMARY_ZH.md` |
| 已完成moderate三行 | `deliverables/cle_v2_moderate_axis2_plain_formal_seed0_20261014/RESULT_SUMMARY_ZH.md` |
| 历史M1三seed | `deliverables/cle_hfl_map2_multiseed_20260922/RESULT_SUMMARY_ZH.md` |
| 上传旧记录（确需追溯时） | `docs/project/CURRENT_PROJECT_MEMORY.md`中的“OpenI 大文件命令行上传记录 - 2026-09-09” |

`docs/experiments/guides/CLE_HFL_V2_OPENI_RUN_GUIDE_ZH.md`及9月旧指南含特定历史数据包与旧入口，
不能当成所有当前实验通用启动卡。`docs/archive/legacy/AGENT.md`不是当前权威指令。

## 15. 可直接复制给另一个窗口的指令

```text
请在 C:\Users\asus\Desktop\FedPRIME-D2C 恢复OpenI实验上下文。
按顺序读取 AGENTS.md、docs/handoffs/latest.md、docs/README_ZH.md，
再完整读取 docs/experiments/guides/OPENI_EXPERIMENT_OPERATIONS_HANDOFF_ZH.md。
不要递归扫描仓库，不要通读大型历史日志，不输出任何Token。
特别注意10月15日优先级调整：下一核心是moderate AsymHFL成对锚点，
Axis I高预算四臂复验已降为可选。区分本机CLI输入上传与容器c2net结果回传。
先汇报当前Git/push状态、输入包和失败安全差异；不要自行推送、上传、创建付费任务或启动Formal。
若我随后要求启动实验，先完成必要核验，并给出AGENTS.md规定的完整启动卡。
```
