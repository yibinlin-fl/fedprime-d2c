# CCRD｜M2-25(P) 第二训练种子复验准备与 OpenI 草卡

2026-12-24 · exp/tf-saci · 准备基线 `6572fef24b7ea34bb18fa135b52515ce6e4907c8`

**CPU 准备通过，建议提交协议评审。只需一条新增 S0 训练，预计无需上传新文件。当前不能启动。** 复用冻结的 25 维偏置包和已有 S0 M2-20、RAHFL-fidelity 云端预测。训练使用 Gate1 内置初态。三份云端挂载的访问权、版本及有效期仍待网页核实。

## 一　决策及配对可行性

CCRD 是论文核心框架，M2-20 继续作为当前主方法和稳定对照。M2-25(P) 为重点升级候选，最终特征版本未定。原 [Seed 1](CLE_HFL_LS_CCRD_P_S1_RESULTS_2026_12_23_ZH.md) 技术 PASS、科学 UNRESOLVED。保留全部历史 STOP/HOLD、P1 与 γ=0 安全性 UNRESOLVED、HOLD_DEV_PROVENANCE。暂停新增估计器、损失模块和双噪声 80 图追查。

**复用依据。** 原 [偏置构造](../../../experiments/ls_ccrd_p_s1/build.py) 读取 γ=.9 的锁定 OOF 向量、图、输入与同场景 20 维 A2 目标，数值路径不读取主模型初始化、训练种子或批次。训练种子改变主模型随机流。本次复核原向量文件、构造回执与四端 FP64 偏置哈希，原包生产者仍标作 `ls_ccrd_p_s1`，不改内部 arm、文件名或任何字节。消费臂、源码锁、预测及回执均独立登记为 `ls_ccrd_p_s0`。此复用只适用于本分区同一 fit、折号和数值合同。

| 客户端 | fit 行数 | CE 回退 | 原 20 维 A2 目标 RMS |
|---|---:|---:|---:|
| C0 | 8,501 | 3 | .9357944674 |
| C1 | 8,500 | 0 | .9059964091 |
| C2 | 8,496 | 12 | 1.1495029727 |
| C3 | 8,498 | 0 | 1.1255796181 |

身份按行号、源图、标签逐项核对。五折与可靠支持掩码逐元素匹配，按训练折计数 ≥20 重验。沿用 phi_full 25 维、原 M2 投影、全 fit×10 RMS、等比例行限幅 3 和无支持 CE。各端 RMS 绝对误差 <10⁻¹⁰。逐样本 PoE 使用 CE(z + 0.5b,y)，推理只看主模型。无新增拟合、特征生成或偏置重构。

**[T0 合同](../../../experiments/tf_saci/cross_client_phase2b_protocol.json)。** Moderate Map2，分区 0，绑定种子 2，训练种子 0，γ=.9、ρ=.5、α=1。四端依次为 ResNet10/12、ShuffleNet、MobileNetV2。保持 Seed 0 工厂重置、fit_loader_seed 20260909、逐轮逐端随机流、AsymHFL-val、固定 CIFAR-100 公共成员 5,000、每轮 4×128、audit batch 256、Adam .001、WD 0、裁剪 5。40 轮，每端每轮 64×64。R20/30/40 各四份权重，只评 R40。

**CPU 验收边界**

- 新配置对比 Phase 2B 原构造函数，在相同路径、设备下仅臂标识不同。原 343 项源码锁有三处历史演进，训练文件将读缓存及目标函数抽出为方法，另两处是 stage5a_dev_inference.py、stage5a_dev_metrics.py。当前三个版本均由既有 366 项锁固定。旧版并非逐文件同一版本，训练配对依据是实际合同和九项轨迹。当次锁另核对 56 个项目路径。
- 四端 I0 的原文件与历史指纹一致。合成 logits 验证全 fit 损失、梯度及回退，错误源 ID、误用 20 维缓存、错误锁和关闭锁均拒绝。回放 160 个首批图像和 655,360 次曝光身份，10,240 次合成反向回调。首批、曝光、反向三个摘要及四端 audit 摘要均匹配 T0。audit 逐端实际读一轮，按确定性内容重复 40 次核摘要。CPU Torch 2.8.0+cu126，仅 CPU。
- **仍须云端实证。** 未加载主模型，未实跑公共蒸馏。加载后四端张量、公共批次及其余七项实际轨迹必须全部匹配 Phase 2B M2。要求私有/公共/路由/其他实际前向为 10,240/1,280/960/0，私有反向 10,240。以实际组合验证与运行环境为准，不能仅由 CPU 结果宣称严格配对。出现不一致即技术暂停，保留回执，不放宽或自动重跑。
- 已核对 S0 云端八份原预测 SHA、四端 M2 末轮指纹、源图顺序和同源重数矩阵。模拟云端成功与推理失败回传顺序，不涉及真实 GPU、网络或计费。CPU 证据位于 D 盘本轮目录的 `checks/CPU.json`。复核命令为 `python -B -m experiments.ls_ccrd_p_s0.checks D:/ResearchProjects/FedPRIME-D2C/ls_ccrd_p_s0_20261224`，已有回执拒绝覆盖。

## 二　拟议科学合同，未经冻结

主比较固定为同种子 M2-25(P) 减 M2-20。按[评价 V1](CLE_HFL_EVALUATION_V1_ZH.md)，同一 Internal Dev 1,000 源图，四端每端 Clean 1,000、Balanced Corrupted 15,000、严重度 3 Grid 15,000，合计 124,000 张次。FP32、TF32 关、batch 64、确定性 eval 与 inference_mode。R40 端点不得择优。使用 `m2_convergence_v11_20261216/analysis/cloud_s0/PAIRED_DRAWS.npz` 的 source_multiplicities。与 Phase 2B 文件同为 2,000×1,000、种子 20261201，规范化小端 uint16 的 SHA-256 为 `9c3745b6885c526e08473ce618f4d500519bde60f88d5b979ce72bbe8e049904`。

每次抽样在同一源图重数下计算两侧指标再相减。保留原始计数、逐抽样差及有效次数，等尾 95% 区间记为 [L,U]。A/B/C 分别为参考正确、参考正确而目标错误、参考正确而转绑定错类。报告 B/A、CHR=C/A、DHS=C/B、(B−C)/A、共同正确 CHR 与覆盖率。严格核对整数计数关系与共同交集边界。合法零分母记 NA，不用 0 填补。报告置信度、熵，DSA 解释限定为定向概率响应。

**建议直接沿用 [S1 预设界值](../../../experiments/ls_ccrd_p_s1/rules.json) 中适用于严格 M2 比较的条款。** 这样复验同一效应量要求，不根据首种子结果调低门槛。历史 S0 M0 缺严格轨迹，因此本协议不执行 S1 的严格 M0 防线。若评审要求完整复刻双参照裁决，须等 P2 严格 M0 到位，不能用旧 M0 替代。

| 问题 | 提案，DSA 用原单位，其余差用 pp |
|---|---|
| 方向 | 唯一主终点 ΔDSA <0 表示方向一致，U<0 另报。Top-1 净增、CHR 分别核方向，不能替换主终点 |
| 实际效应 | DSA ≤−.010、净增 ≤−1、CHR ≤−.8，三项各 U<0，且共同正确 CHR 差 <0 |
| 效用保护 | Mixed ≥−.5 且 L>−1.5，Clean ≥−.8 且 L>−2，Corrupted ≥−.5 且 L>−1 |
| STOP 建议 | DSA >−.005 或 U≥0，或净增/CHR 任一 L>0，或汇总 Clean/Mixed 任一低于 −1 且 U<0，或任一端对应 U<−3 |
| 风险提示 | 任一端 Clean/Mixed 低于 −2；C3 DSA >+.005 且 L>0；总体 DSA 改善时 C1 brightness 贡献占比 >75%。均单列 |

无效证据或定义成立但有效重数不足 2,000，先 TECHNICAL_HOLD。已观测 STOP 优先于合法 NA，余下只有效应与保护全部满足才 REVIEW，否则 UNRESOLVED。以上是待审议提案，当前入口不自动执行科学裁决。

逐端报告 DSA、净增、CHR、DHS 与三项效用。保留全部 40 格及贡献，重点核 C2 高斯→9、C3 高斯→4、散粒→2。Grid、WCCA、CFG 同列，重抽时重新找最差格。另报固定 horse × shot_noise、horse × gaussian_noise 各端正确数、正确转错及错转正，每端 100、总计 400。WCCA 下降、CFG 上升、固定散粒马类退化或指定噪声格 DSA 上升均提示复核，给配对区间，避免按事后切片择优。

S1 已有 ΔDSA −.007320、净增 −.878 pp、CHR −1.251 pp、Mixed +.505 pp，WCCA −5.25 pp，散粒马类 30→9/400。未来并列 S0 与 S1 的绝对值、各自差和区间，分开报告方向、幅度、风险。即使 S0 达标，也不能把 S1 改判或选优势种子。源图区间不代表训练种子不确定性。若尾部损害重复或方向冲突，保留 M2-20 并审议适用边界。

**描述性副比较。** 同一云端口径对照 S0 RAHFL-fidelity 完整 40 轮，原 DSA .076160、Mixed 49.405%，M2-20 为 .116156、46.507%。历史 RAHFL 缺完整训练轨迹，仅可比较统一评价后的固定模型。核心代理沿用 COST_LEDGER，1 MAC 对应 2 FLOP，M2-20 约 884.010、RAHFL 约 4388.411 TFLOP。25(P) 无新增主干前反向，实际按各端公共步数核算，另列 25 维提取、共享统计、OOF、图、A2、缓存及通信。复用的边际费用不等于完整方法成本，不能据此主张实测加速。

## 三　OpenI 三部分启动草卡｜锁关闭，禁止提交

### 1　输入数据集

建议 chujiu 先核对有权访问的历史版本。共三份，默认新增上传 0 B。由 c2net 的 dataset_path 按原包名唯一定位，不填本地路径，不改包名，不解压重打。历史名称来自 S1 卡与回执，不代表平台当前可读。

1. suying / SSA试验训练数据，`CLE_TF_SACI_Gate1_Pilot_Map2_S0_20261125`。收藏复用。根层 TRAINING_INPUT.json、private、public、splits 和 initial_states。此处四端正是 I0。
   - `C:\Users\asus\Desktop\FedPRIME-D2C\local_runs\tf_saci_gate1_pilot_20261125\tf_saci_gate1_pilot_training_input.tar.gz`
   - 376,349,019 B · `226946dd70d5c0d71a6d1a135fe3b8c0267cab8e4775b2e77f6e80313b905351`
2. suying / CLE-HFL-内部Dev1000，`cle-hfl-internal-dev1000`。收藏复用，internal_dev/manifest.json。训练前仅核验包身份，成功保存 Recovery 后才准备 R40 评价视图。
   - `D:\ResearchProjects\FedPRIME-D2C\phase3a_cloud_eval_20261212\inputs\phase3a_internal_dev.tar.gz`
   - 80,937,382 B · `f7c5f47c00c53c9a0347fe2a31edf91eaa8641e2c4d32a92b3cfc9731c64aebb`
3. chujiu / CLE-HFL-LS25P偏置S1，`cle-hfl-ls25p-s1-bias`。复用原包根层 client_0.npz 至 client_3.npz，保留 S1 名称。
   - `D:\ResearchProjects\FedPRIME-D2C\ls_ccrd_p_s1_20261223\inputs\cle_ls_ccrd_p_s1_bias.tar.gz`
   - 2,458,574 B · `60cd0aad448b01cccf3779ff73c864d69c2292672ee87fd0823c8e8377653f95`

禁止挂 Stage5A Seed1 初始化、Phase 2B 的 20 维偏置、γ0 包、JTT 掩码或历史 Recovery。缺权限或版本不符时先暂停，按原权限核对合法副本。

### 2　任务与参数

| 字段 | 准备值 |
|---|---|
| 账号、项目 | chujiu / fedprime-d2c，启智混合智算集群，训练任务 |
| 分支 | exp/tf-saci。本次仅本地提交。待审议冻结及另行授权后才推送和同步，核准完整执行提交，禁止 main |
| 资源 | CPU/GPU，单节点 1×V100 32GB，8 CPU、50GB 内存。运行必须为 Tesla V100S-PCIE-32GB |
| 时限与积分 | 上限 6 小时。S0 M2 打包前 7,245 秒、S1 25(P) 训练 7,255 秒，既往同类约 2–4.5 小时，含准备回传建议预留 2.5–5 小时。暂按 6 积分/时为 15–30，最高 36，网页复核 |
| Internet、可视化、模型 | 否、不勾选、留空。挂以上三项。按实确认平台声明 |
| 名称 | tf-saci-ls-ccrd-p-s0 |
| 描述 | CLE-HFL Moderate Map2，LS-CCRD 25维P，Training Seed 0，40轮，先回传Recovery再原进程四端Internal Dev推理 |
| 镜像 | ubuntu22.04-cuda11.8.0-py310-torch2.1.0-tf2.14.0，需 c2net，Torch 2.1.0+cu118，TorchVision 0.16.0+cu118，按候选协议核完整环境 |
| 启动文件 | scripts/openi_ls_ccrd_p_s0.py |
| arm | ls_ccrd_p_s0 |
| source_lock_sha256 | 待授权版本生成，当前没有可运行值。禁止填下方关闭锁或 S1 指纹 |
| confirm_full | true，仅未来获准后填写 |

网页参数名不带双横线。当前候选 LF SHA-256 `5411102c2d97aa511fc6912499dedc56e4d2c1445bab719f2d70198adeecb043`。关闭锁 LF SHA-256 `a1ae2344150e0f3468eb9d6b2393b13b454ff76996d3fb9544021a799f315b64`，launch_authorized=false、authorized_runs=0。未来须明确冻结并独立授权，不能仅更换哈希。

预期日志依次出现 `[ls_ccrd_p_s0] verified inputs, Seed 0 and V100S; phi_full P`、四端 initial_states 加载、round 000 至 039、`Recovery verified, upload returned; same-process Dev`、四端 round40 complete、`predictions pending CPU verification`。先验包并回传，释放训练资源，在原进程同一设备推理，核 PID、设备号、UUID。入口起算训练截止 18,600 秒、Recovery 19,800 秒、最终上传 21,000 秒、异常 21,540 秒，平台硬上限 21,600 秒含可能的前置开销。失败保留 HOLD、日志与已有 Recovery，禁止自行重跑。

### 3　Recovery 和轻量回收

任务成功后由作者检查同身份归档。若无，chujiu 新建私有数据集 **CLE-HFL-LS25P归档S0**，英文名 `cle-hfl-ls25p-s0-export`，分类计算机视觉、领域图像分类、标签 CLE-HFL / LS-CCRD / Seed0，许可按实际权限。简介「Map2 γ=.9 T0，M2-25(P) R20/30/40 四端权重与训练轨迹，限内部复核」。从本任务仅导出 `cle_ls_ccrd_p_s0_recovery_outputs.tar.gz`。以 STATUS 为准核对字节与 SHA，登记任务、版本、ID、链接、权限、归档时间和期限。导出成功不等于副本完整性独立验收。若导出失败先保留任务，必要时下载原包至 D 盘核对。

本地目录已建 `D:\ResearchProjects\FedPRIME-D2C\ls_ccrd_p_s0_20261224\returns\`。默认下载下列四件，结果成功后仍须 CPU 验收。

- cle_ls_ccrd_p_s0_STATUS.json
- cle_ls_ccrd_p_s0_TRAIN.log
- cle_ls_ccrd_p_s0_INFER.json
- cle_ls_ccrd_p_s0_predictions.tar.gz

## 四　后续顺序

保留[完整投稿矩阵](CLE_HFL_SUBMISSION_ASSETS_2026_12_24_ZH.md)，本次仅改顺序。P1 为本次 S0 复验。P2 为 S0 严格 M0 完整 40 轮保留 R20、重建本种子掩码后再做 JTT-5。P3 为无绑定安全性与第二分区，P4 为独立性审查、协议冻结及作者单独授权后的一次确认。若 25(P) 获晋级讨论，须补同场景 γ0 的 M0 与 25(P) 安全性对照、第二分区自身 fit/折号/支持图/20 维 A2 参照及相应 M1、M2-20、25(P) 比较，不能沿用 γ=.9 或第一分区偏置代替，更不能继承 20 维结论。以上均未实施。

[候选机器协议](../../../experiments/ls_ccrd_p_s0/candidate.json) · [独立训练适配](../../../experiments/ls_ccrd_p_s0/train.py) · [验收脚本](../../../experiments/ls_ccrd_p_s0/checks.py) · [关闭锁](../../../experiments/ls_ccrd_p_s0/source_lock.json) · [云端入口](../../../scripts/openi_ls_ccrd_p_s0.py)
