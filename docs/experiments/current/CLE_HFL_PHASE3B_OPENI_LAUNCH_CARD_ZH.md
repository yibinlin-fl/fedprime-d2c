# Phase 3B · B3-Graph Seed 1 唯一正式启动卡

2026-12-15 · **仅供准备，当前禁止提交**。GPT/Gemini 联合实现终审 GO。作者尚未授权 GPU、解锁、推送或上传。下文给出一条任务的网页字段。正式版须以独立执行回执补全唯一 40 位提交和新锁值。缺任一值立即停止。

[当前状态](../../../RESEARCH_CURRENT_STATE.md) · [实现终审及冻结判据](../../research/status/CLE_HFL_CROSS_CLIENT_PHASE3B_PROTOCOL_ACCEPTANCE_ZH.md#joint-go) · [机器协议](../../../experiments/tf_saci/cross_client_phase3b_protocol.json) · [版本身份清单](../../../deliverables/cle_hfl_phase3b_20261214/PHASE3B_VERSION_IDENTITY.json) · [OpenI 操作交接](../guides/OPENI_EXPERIMENT_OPERATIONS_HANDOFF_ZH.md)

## 1. 版本与授权

本轮只训练 b3_graph，保留 M2 原图、同行集合、本端证据、总体 RMS、训练合同，破坏同行类别对应。M0/M1/M2 复用 Phase 3A 的 Seed 1 正式预测，不创建其他任务。

|角色|身份|
|---|---|
|协议冻结|2d24379ee0c1ab6d596d3df336c7bc25ec7e89d1，LF SHA-256 `4c8014d562ab386bebbceb9e9a558058b81d0a2b0dcde93ee1fa83b2c0f35d2a`|
|实现冻结|c11e57f57813652b2d306724eb96dce2d72905f6，原锁 files 下 366 项|
|原科研交接|ca1e437c7ff1c7200462ec9092f8487915f684a5|
|唯一科研文档及准备提交|[提交后回执](D:/ResearchProjects/FedPRIME-D2C/phase3b_20261214/PHASE3B_PREPARATION_RECEIPT.json) 的 preparation_commit。新工作树可用下方只读命令定位|
|当前锁|launch_authorized=false，LF SHA-256 `1127ebe097cba89e6334933bb4d67af80dbb53623d872d5c7c33fe7620233ce8`。不可用于提交|
|正式执行提交及新锁|尚未生成。只认 D:/ResearchProjects/FedPRIME-D2C/phase3b_20261214/PHASE3B_EXECUTION_RECEIPT.json 的 execution_commit、source_lock_lf_sha256 与 launch_authorized=true，须与 preparation_commit 关联|

```text
git log -1 --diff-filter=A --format=%H -- deliverables/cle_hfl_phase3b_20261214/PHASE3B_VERSION_IDENTITY.json
```

Git 清单内的准备和执行提交保留 null，分别由提交后回执解析，避免自引用。正式置换 NumPy 2.1.3，PCG64 20261214，SHA-256 `a19aa7f33efc3992ccc51f982269ef82d0c782444d0ed612fbe3b90adf9f6a9d`。独立 20261215 的 50 组仅为 fit 描述，不重抽。B3_RECEIPT.json、permutation.json 和四份 NPZ 原件身份见清单。

**仅在作者明确授权后执行以下版本操作。**

1. 在原 exp/tf-saci 工作树核对准备提交和未提交差异。只将 experiments/tf_saci/PHASE3B_SOURCE_LOCK.json 的 launch_authorized 从 false 置 true。比对新旧 JSON，除该字段外逐字节保持不变。核对原协议和全部 366 项，单独提交这一个锁文件。不要修改协议内 FROZEN_CPU_ONLY 或改动训练入口。
2. 从该提交读取锁，按原有换行规则计算新指纹。以下只读命令在授权提交落地后使用。记录完整提交、父提交、授权凭证、锁哈希和输入清单哈希。由执行回执生成填好这两个值的同一张卡的 D 盘执行副本，无须在 Git 内再提交自引用的卡。

```text
git rev-parse HEAD
python -B -c "import subprocess,hashlib,json; b=subprocess.check_output(['git','show','HEAD:experiments/tf_saci/PHASE3B_SOURCE_LOCK.json']); assert json.loads(b)['launch_authorized'] is True; print(hashlib.sha256(b.replace(bytes([13,10]),bytes([10]))).hexdigest())"
```

3. 本次只读 git ls-remote 核得 GitHub exp/tf-saci 为 `f36887edb6a061bb2648cfab667541debda8faed`，尚无 B3 实现。若继续由 GitHub 克隆，须先获推送授权。复核远端仍是祖先，无无关提交或私有大文件，再仅普通快进推送 exp/tf-saci。预期范围为上述远端提交（不含）至唯一 execution_commit（含），依次包含 e85029b、02f029e、2d24379、c11e57f、6a2438a、ca1e437、本次准备提交和独立授权提交。随分支发布 3A 报告及归档政策、3B 协议、实现、证据索引、科研文档、版本清单和授权锁。D 盘制品、账户凭据、权重和预测不入 Git。若有新提交或分叉，停止核对，不合并、不变基、不强推、不碰 main。
4. 作者同步 OpenI 项目后，逐位核对 GitHub、OpenI 项目和任务版本均指向该 execution_commit，保存网页任务 ID、链接、提交及时间凭证。仅看到分支名、短哈希或锁验证通过均不足以独立证明完整 Git 身份。

## 2. 网页填写

建议使用曾完成统一评价的 chujiu，实际账号、配额、挂载权限及平台时限待作者网页核实。每次只创建一条任务。

|字段|填写值|
|---|---|
|登录账号 / 项目|chujiu / fedprime-d2c|
|类型 / 智算中心|训练任务，启智混合智算集群，CPU/GPU，英伟达 GPU|
|资源|1 节点，页面 1×V100 32GB、8 CPU、50GB 内存。运行必须为单 Tesla V100S-PCIE-32GB|
|时限|平台整条任务最多 6 小时，包含挂载、训练、打包、推理和回传。网页确认限时或可用的等效停止措施后再提交|
|Internet / 可视化|按 3A 训练卡选是，TensorBoard 不勾选，不在线升级依赖|
|任务名称|tf-saci-phase3b-b3-graph-s1|
|描述|Phase 3B B3-Graph，Map2 Seed 1，40轮训练与第40轮四端内部Dev推理|
|镜像|ubuntu22.04-cuda11.8.0-py310-torch2.1.0-tf2.14.0|
|数据集|仅挂下节四项，每个原包一份。模型栏留空|
|代码分支|exp/tf-saci，必须另核执行回执的完整提交|
|启动文件|scripts/openi_tf_saci_phase3b_entry.py|
|平台声明|作者阅读后按平台要求确认|

**全部运行参数只有两行**。删除旧卡的 mode、weights、arm、pair、code_sha256、input_sha256、initialization_sha256、bias_sha256、skip_install 等旧字段。参数栏名称不加 --。

|参数名|正式填写值|
|---|---|
|source_lock_sha256|待授权，填执行回执的 64 位小写 source_lock_lf_sha256，当前不得填写旧值或占位文字|
|confirm_full|true|

等价正式命令模板，当前不生效。命令中的环境变量仅用于说明值的来源，网页粘贴实际哈希。

```sh
python -u scripts/openi_tf_saci_phase3b_entry.py --source_lock_sha256 "${AUTHORIZED_LOCK_SHA256:?missing authorized lock}" --confirm_full true
```

历史 M2 至打包前 3.9041 GPU 小时，历史 3A 三臂统一推理至打包前 71.217 秒。二者仅作排程参考，无 B3 实测。入口保留 21,000 秒 SIGALRM，理论余量 600 秒。它从入口开始计时，无法覆盖平台准备时间，须按平台计费起点监督总时限。不能确保预算则停止，禁止自动补跑。

## 3. 四个数据集与原件

|所有者 / 中文名|英文登记名|操作|
|---|---|---|
|suying / SSA试验训练数据|CLE_TF_SACI_Gate1_Pilot_Map2_S0_20261125|历史 ID suying/CLE_TF_SACI_Gate1_Pilot_Map2_S0_20261125，搜索收藏，检查“数据集文件”|
|chujiu / CLE-HFL-Stage5A-Seed1初始化|cle-hfl-stage5a-seed1-init|沿用作者 3A 网页所示 chujiu 条目，旧卡也有 suying 记录。实际 ID、权限和原包待核，仅挂一个|
|chujiu / CLE-HFL-Phase3B-冻结偏置|cle-hfl-phase3b-b3-graph-bias|拟新建，未上传，无已核实平台 ID|
|suying / CLE-HFL-内部Dev1000|cle-hfl-internal-dev1000|历史登记 suying/cle-hfl-internal-dev1000，收藏复用，仅供评价|

以平台实际资源地址、所有者、版本、文件名、挂载权限及字节哈希为准。收藏仅用于定位。旧条目没有介绍不代表没有文件。禁止挂 Phase 1 B3、Phase 2B 偏置、PEW、旧初始化或 3A 的 recovery 替代输入。训练包文件名中的 S0 是固定分区身份，训练时实际加载独立 Seed 1 初始化。

**唯一待新增包**　确认没有已授权同字节条目，再由作者获准后上传。新建字段沿用表内拟用中英文名和所有者，私有，计算机视觉，图像分类，许可留空（无已批准公开许可）。简介填“CLE-HFL Phase 3B Seed1 固定同行置换，含四端偏置、置换表及身份回执，仅供本次 B3-Graph 配对训练”。直接上传原始 tar.gz，约 2.35 MiB。不得重新打包、单独上传 NPZ 或把 D 盘路径填进云端参数。

- `C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_gate1_pilot_20261125/tf_saci_gate1_pilot_training_input.tar.gz`<br>
  376,349,019 字节，SHA-256 `226946dd70d5c0d71a6d1a135fe3b8c0267cab8e4775b2e77f6e80313b905351`

- `C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_stage5a_20261208/tf_saci_stage5a_seed1_initialization.tar.gz`<br>
  89,897,296 字节，SHA-256 `644bad748fa439af6c32c5b1d3c1e80b25f1fa87e7b20c76079441cd923c3535`

- `D:/ResearchProjects/FedPRIME-D2C/phase3b_20261214/inputs/phase3b_b3_graph_bias.tar.gz`<br>
  2,463,127 字节，SHA-256 `5b527ee178bc2b0ddca826ac76543ba2a9997f6d812ab14ce4e117ea3a4db825`

- `D:/ResearchProjects/FedPRIME-D2C/phase3a_cloud_eval_20261212/inputs/phase3a_internal_dev.tar.gz`<br>
  80,937,382 字节，SHA-256 `f7c5f47c00c53c9a0347fe2a31edf91eaa8641e2c4d32a92b3cfc9731c64aebb`

训练输入按 TRAINING_INPUT.json 核验，初始化为 manifest.json 及 client_0.pt 至 client_3.pt。偏置侧车根目录为 B3_RECEIPT.json、permutation.json、b3_graph/client_0.npz 至 client_3.npz。Dev manifest SHA-256 `2e96b59bef4c85e3226a4bd9c8700e908ee3b95487c9312ea9c578d7c1c0b0ec`。启动时由 c2net_context.dataset_path 查找挂载，使用其输出路径回传。

## 4. 正式运行时验收

- 先核 Python 3.10.13 实际导入、整包依赖摘要、非空 GPU UUID 和除 UUID 外完整环境。Ubuntu 22.04、NumPy 1.26.1、torch 2.1.0+cu118、torchvision 0.16.0+cu118、CUDA 11.8、cuDNN 8700、SciPy 1.11.3、Pillow 10.1.0、驱动 570.124.06。其余以版本清单 environment_except_uuid 为准。缺包、平台限时异常、环境或输入不匹配立即停止。保留平台原日志，早期异常可能没有 HOLD 文件。
- 日志 `[phase3b] B3-Graph Seed 1 training inputs verified` 及 RUN_STARTED.json 只说明入口读取了输入和声明的指纹。后续必须在 Round 0 前实际加载四端 NPZ，allow_pickle=False，通过 verify_cache、样本行、来源、标签、支持与数值核验。记录四端 Seed 1 初始化与 round 000、首轮 local phase 的实际日志。缓存异常即停，不跳过检查。
- Moderate CLE-v2 Map2，Partition 0、Binding 2、Training 1，α=1、ρ=.5、γ=.9，PoE λ=.5、权重 1。四端依次 ResNet10、ResNet12、ShuffleNet、MobileNetV2。AsymHFL-val，40 轮，私有每端每轮 64×64，公共 CIFAR-100 固定 5,000 成员，每轮 4×128，audit 批 256。Adam lr .001，weight decay 0，梯度裁剪 5。无新增增强或辅助模块。
- 据真实 backbone hook、损失回调、PHASE2B_ACTUAL_COMPUTE.json、metrics.csv、resolved 配置及 finish/check_training 回执验收。每端私有曝光 163,840、反向 2,560，合计曝光 655,360、反向 10,240。主模型前向 private/public/routing/other 应为 10,240/1,280/960/0。检查真实优化、完整轨迹及产物，不能以计划数替代实测，未单独记录首批参数变化时不得宣称已取得。
- 逐一比对机器协议 training_pairing 的九项 SHA-256。LOADED_INITIALIZATION.json、local_batch_trace.jsonl、exposure_trace.jsonl、public_trace.jsonl、phase2a_private_backward.jsonl、audit_trace_c0.jsonl 至 audit_trace_c3.jsonl。前四类 JSONL 各 160 行，四端 audit 各 240 行。按 config.resolved.json 核训练合同。允许训练结果产生的动态教师差异。
- 保留 checkpoints/round_020、round_030 和 checkpoints 根下 12 份 client 权重。核对指纹、结构、有限性与严格加载凭证。finish 记录哈希，不能据此单独断言所有权重严格加载或有限。20/30 仅验收，不推理。若缺凭证，保留云端 recovery，报告缺项并暂停裁决，未经批准不补开任务。
- 先上传 recovery、STATUS、日志，再按九项指纹配对。严格通过后才用同任务独立 spawn 推理，核对含 UUID 的同 GPU 环境。仅第 40 轮，四端各 1,000 Clean、15,000 Balanced Corrupted、15,000 Grid，共 124,000 张次。确定性 FP32，TF32 关闭，batch 64。确认四条 `[dev] b3_graph Cn round40 complete` 和 `[phase3b] predictions pending CPU verification`。pending_cpu 仍待验收。

## 5. 云端归档与本地轻量回收

任务结束立刻在 chujiu 任务 tf-saci-phase3b-b3-graph-s1 点击“导出结果至数据集”，优先保留 `tf_saci_phase3b_b3_graph_s1_recovery_outputs.tar.gz`。建议私有归档名 CLE-HFL-归因B3、cle-p3b-b3-graph-s1-export（拟用，未创建）。在“数据集文件”确认非空、可复用及实际到期日，核 recovery_sha256。按原规范任务下载先以 30 天管理，实际以平台提示为准，另核导出保存期。恢复包不能保证任意断点续训。默认不下载权重。

本地只收下列四份轻量文件及平台日志，原名保存至已建目录 `D:/ResearchProjects/FedPRIME-D2C/phase3b_20261214/returns/`。

```text
tf_saci_phase3b_b3_graph_s1_predictions.tar.gz
tf_saci_phase3b_b3_graph_s1_TRAIN.log
tf_saci_phase3b_b3_graph_s1_STATUS.json
tf_saci_phase3b_b3_graph_s1_INFER.json
```

失败时保存同前缀 HOLD.json、阶段日志及已有回执，在云端保留 partial_outputs.tar.gz 或已有 recovery。校验最终 TRAIN.log 对 INFER 中的摘要。任一失败、超时、丢件或漂移先记 TECHNICAL_HOLD，更新交接后停止，不重试。平台成功或首次上传均不能替代配对和科学验收。

## 6. 预测回传之后才执行的 CPU 流程

现阶段无 B3 预测、无正式统计。D 盘 `analysis/phase3b_cpu_dispatch.py` 是独立本地调用脚本，SHA-256 见版本清单。只做了语法解析。正式验收后从 exp/tf-saci 工作树根用本地 Python 3.11.13 执行，CPU 单线程，禁止本地 GPU。以下路径以 D:/ResearchProjects/FedPRIME-D2C/phase3b_20261214 为根。

1. 先独立验收任务、真实提交、锁、环境、配置、12 份权重、九项轨迹、计数、原包与轻量回执间的一致性。核对 B3 预测包内文件清单和终点指纹后，仅将预测包的 INFERENCE_RUN.json、b3_graph/client_0.npz 至 client_3.npz 安全还原至 analysis/accepted/predictions/。不得混入本地历史分片。
2. 验收人员据实生成 analysis/accepted/ACCEPTANCE.json。仅通过时可置 technical_pass=true、checkpoint_verification / pairing / environment / source_order 各为 PASS，填入 execution_commit、predictions_sha256、training_status_sha256、inference_run_sha256，附原始证据索引。脚本不能代签上游验收。PHASE3B_EXECUTION_RECEIPT.json 必须已生效。
3. 复核版本清单所列 Phase 3A 历史预测原包及 analysis_seed1/predictions/ 原件。核 Dev manifest、源图 ID、顺序、逐视图算子和严重度文件。预测 NPZ 无逐行 ID，顺序证据来自冻结写入器、视图索引双射及历史回执，不能仅凭形状认定配对。
4. 显式串联 paired_weights → 四次 score 和 stratified_dsa → paired_results。校验 PHASE3A_SOURCE_BOOTSTRAP_DRAWS.npz 的 `edb807c953ce0c01dd3c666f803dd38ced1676df2029560c221269bf957e73ce`。seed 20261201 重建 2,000×1,000 重数并与历史逐元素比较。四臂共享同一只读矩阵，逐次重算尾部。非空碰撞层核支持、2,000 个有效值和有限性。任何异常先停，不能静默剔除抽样。
5. 指定全新输出目录。保留 PHASE3B_BOOTSTRAP_RECEIPT.json、PHASE3B_SHARED_DRAWS.npz、四臂点值与 PHASE3B_RESULTS.json，记录原始输入、模型、Dev、抽样文件、共享矩阵、分层与逐臂调用输出指纹。共享区间只表征固定权重下的源图波动。

```text
D:/anaconda3/envs/pytorch/python.exe -B D:/ResearchProjects/FedPRIME-D2C/phase3b_20261214/analysis/phase3b_cpu_dispatch.py D:/ResearchProjects/FedPRIME-D2C/phase3b_20261214/analysis/accepted/ACCEPTANCE.json D:/ResearchProjects/FedPRIME-D2C/phase3b_20261214/analysis/formal_stats
```

完整输出 M2−B3、B3−M1、B3−M0、M2−M1、M2−M0、M1−M0。保留未舍入点值及 95% 源图配对区间。DSA 用原值，效用用 pp。

- 正向以 M2−B3 为主。A 要求 DSA ≤−.005 且上界 <0，Clean、Mixed 均 ≥−.5。B 要求 DSA 上界 ≤+.002，Clean、Mixed 均 ≥+.8 且 Mixed 下界 >0。
- 弱对照三项为 B3−M0 DSA ≥0、下降量严格小于 M1 对 M0 下降量的一半（无除法，等于一半不触发该项）、严重效用失败。最后一项仅看 Clean/Mixed，汇总差 <−2 且上界 <0，或任一端上界 <−5，不混入 DSA 不足条款。
- 消极证据包括 M2−B3 DSA 下界 >+.002、反向满足任一路径（区间取 [−上界,−下界]）、或 B3−M1 达任一路径且其 DSA 差不大于 M2−M1，两项效用差均不小于 M2−M1。
- 仅使用冻结判定器。技术异常优先 TECHNICAL_HOLD。正向与弱对照或消极证据冲突归 INCONCLUSIVE_HOLD。正向且无冲突归 ATTRIBUTION_SUPPORT。无正向而有消极证据归 ATTRIBUTION_WEAKENED。其他归 INCONCLUSIVE_HOLD。不重判 3A。
- Tier 3 必报逐端、逐类、逐算子、碰撞分层、尾部及支持量。披露单次置换、C2 Clean BA P100、C3 scale P98、cap_fraction P90、paired_win P14、子集能量差异、反向语义风险和 HOLD_DEV_PROVENANCE。结果最多支持单场景配方归因。保持封存边界。完成或异常中止后更新科研状态、latest、正式结果报告及本地提交，停止等待联合决策。
