# CLE-HFL 科研当前状态

更新于 2026-12-24，分支 `exp/tf-saci`。此文件是作者、GPT、Gemini 与 Codex 的共同交接入口。每个阶段完成或异常中止后原位更新，以冻结协议、原始回执和 Git 版本为事实依据。

### 2026-12-24｜投稿矩阵评审后补充

CCRD 为论文核心框架，M2-20 保持当前主方法与稳定对照，M2-25(P) 是重点升级候选，最终特征版本未定。S1 仍为 UNRESOLVED，保留全部历史 STOP/HOLD、P1 与 γ0 安全性未决、HOLD_DEV_PROVENANCE。暂停新估计器、损失及 80 图追加诊断。

[独立 S0 准备与候选判据](docs/research/status/CLE_HFL_LS_CCRD_P_S0_PREP_2026_12_24_ZH.md)。P1 先审 25(P) S0。P2 为 S0 M0 完整 40 轮保留 R20 后做 JTT-5，P3 为无绑定及第二分区，P4 为通过独立性审查后单独授权的最终确认。 本轮仅本地准备，CPU_PREP_PASS。25 维偏置原包在同一 P0、γ=.9、同折及支持下复用，三份输入。T0 九项仍须正式同一性核验。S0 历史 M0 不能替代严格参照。准备阶段结束。作者及 GPT 已通过评审，冻结提交 `945ec4cdae2b34c2c49c5563deb58096ac77c7ad`。[正式协议](experiments/ls_ccrd_p_s0/formal.json) LF SHA-256 `1e4cc7dedf44c92b55432f913406047ca511b2dc2274a058c323e3eb5e26cbcf`。仅授权作者手动提交一次 ls_ccrd_p_s0，预算上限 6 小时、36 积分，不自动重试。严格对照为 S0 M2-20，RAHFL 仅描述。任何关键身份、配对或算量验收不一致均 TECHNICAL_HOLD。执行版本和锁指纹见 D 盘 ls_ccrd_p_s0_20261224/OPENI_FORMAL_ZH.md。未代提交任务，不自动晋级。

### 2026-12-24｜联合决策与投稿证据盘点（顺序以上方为准）

**确定 CCRD（M2-20）为当前论文主方法。** M2-25(P) 作为特征扩展保留 UNRESOLVED。撤回 OM-CCRD，暂停 WPD-CCRD，关闭双噪声 80 张 fit 追加诊断，暂停新增方法设计。只在有实质反证或新信息来源时重议，不宣称理论天花板。优先投稿质量，保留全部历史 STOP/HOLD、P1 与 γ=0 安全性未决及 HOLD_DEV_PROVENANCE。

[资产矩阵、原始证据与投稿计划](docs/research/status/CLE_HFL_SUBMISSION_ASSETS_2026_12_24_ZH.md) · [长期定位](docs/research/status/CLE_HFL_M2_RESEARCH_POSITIONING_AND_FUTURE_VALIDATION_ZH.md)。五个 Recovery 的权重及九项轨迹核对一致。S0 M1/M2 与 S1 M0/M1/M2 均可复用，历史 M0 S0 仅探索。第二种子首选复用 S0 M2 云端预测，缺严格 M0 R20，需另审两段训练及独立掩码。后续依次审 γ0、第二分区及确认集资格。无新增实验授权。下列历史记录的阶段性建议按当时条件保留。

### LS-CCRD M2-25(P) Seed 1｜执行结果归档

[正式结果](docs/research/status/CLE_HFL_LS_CCRD_P_S1_RESULTS_2026_12_23_ZH.md) · [冻结协议](experiments/ls_ccrd_p_s1/formal.json) · [核心统计](deliverables/ls_ccrd_p_s1_20261223/LS_CCRD_P_S1_RESULTS.json)。技术 PASS，科学 UNRESOLVED，未触发 STOP。相对 M2-20，DSA −0.007320、绑定错类 Top-1 净增 −0.878 pp，均未达到预定改善幅度。CHR −1.251 pp、Corrupted +1.460 pp，C2 Clean/Mixed 预警，WCCA −5.250 pp。 保留 M2-20 为主候选。

chujiu 的 tf-saci-ls-ccrd-p-s1 已按 59efeb158181fe7a0f6ea4c54c98d19cc6bab610 完成唯一一次训练。执行入口 scripts/openi_ls_ccrd_p_s1.py，种子 1、Map2、γ=.9、40 轮。九项配对、原进程同 GPU 推理、124,000 张次及 2,000 次共享源图配对统计已通过。历史授权额度已用完，禁止依据旧锁重提。回传与抽样证据在 D:\ResearchProjects\FedPRIME-D2C\ls_ccrd_p_s1_20261223\analysis\formal_59efeb1。云端 Recovery 回执已核，私有导出副本及期限待核。保留 P1、γ=0 安全性未决、全部 STOP/HOLD 和 HOLD_DEV_PROVENANCE。

## 1. 研究目标与两章主线

CLE-HFL 研究异构联邦学习中的客户端局部捷径及其对跨端知识迁移的影响。CLE 场景让类别与图像损坏在各端按不同映射绑定。模型能够通过损坏模式获得局部预测收益，同时可能把损坏所关联的类别误认为图像的真实类别。

DSA 衡量在同源干预比较中，换成某个与错误类别绑定的算子时，模型对该错误类别的概率相对其他同源算子视图的变化。计算排除真类与该算子绑定类一致的样本。DSA 越低表示这项定向响应越弱，指标和分类效用需联合判断。使用同源、同严重度的设计以减少内容和强度混杂。 [DSA 识别与限制](docs/research/status/CLE_DSA_IDENTIFICATION_THEORY_2026_09_11_ZH.md)

- 第三章研究本地捷径抑制。在固定 HFL 协议下，比较如何降低损坏定向响应以及对 Clean、Mixed、逐端和尾部效用的代价。
- 第四章研究鲁棒知识迁移。audit 教师资格、逐端路由和公共数据蒸馏属于跨端迁移层。Phase 2B 固定 AsymHFL-val，第三章的干预实验不用于推断新的迁移机制已经有效。
- V0.11 历史主方法为 PEW+BER。PEW+BER 和 A8 都保留历史保底地位，以及各自已有的科学结论和实验身份。

## 2. 当前阶段与唯一优先任务

**2026-12-22｜V0.12 技术 PASS，等待作者、GPT 和 Gemini 评审。** [三臂正式报告](docs/research/status/CLE_HFL_V012_NEXT_RESULTS_2026_12_22_ZH.md) · [核心统计](deliverables/cle_hfl_v012_next_20261221/V012_RESULTS.json) · [CPU 回收](scripts/score_v012_next_returns.py)。γ=0 强非劣性 UNRESOLVED，未触发严重损害，C0 Mixed −2.587 pp。DiD +.053746 [.051771, .055668] 支持绑定相关差异，不能单独归因。γ=.9 CCRD 对 JTT-5 的 Mixed +5.111 pp，达到冻结综合竞争力条件，DSA 未显示优效，C3 定向响应更高。 保持 CCRD 为候选，尚无独立泛化结论。历史 STOP/HOLD、P1 UNRESOLVED 和 HOLD_DEV_PROVENANCE 不变。训练与补推理授权均已用完。

训练版 `c6e2671820456296c1aee4123b0ee624fd841982`。yundan 的 ERM 以原四件及云端严格权重记录验收，Recovery 原包未独立核验。CCRD γ=0、JTT-5 原推理子进程 GPU 检查失败的 TECHNICAL_HOLD 及原回执保留。导出曾失败，作者下载两包后以数据集复用。chujiu / CLE-HFL-零绑定CCRD归档S1（`cle-v012-ccrd-g0-s1-export`）及 suying / CLE-HFL-JTT五倍归档S1（`cle-v012-jtt5-s1-export`）[指纹](experiments/tf_saci/v012_recovery_dev.json)与本地 Recovery、实际云端挂载均相符。归档 ID、版本、时间、权限期限仍待平台凭证，不能据此认定导出接口成功。首次补推理创建失败，后由 chujiu 使用 `75397a5abe0f7192855db0f0d9def2590c00a56d` 同进程补评 8 个 R40，原 ERM 未重评。三臂共 372,000 张次。原件及抽样凭证在 `D:\ResearchProjects\FedPRIME-D2C\cle_v012_next_20261221`，正式分析目录为 `results_2`。

**2026-12-21 正式执行授权（历史）。** V012_POST_REVIEW_PROPOSAL_2 已获联合 GO，按原界值冻结。作者只授权 yundan 的 erm_g0_s1、chujiu 的 ccrd_g0_s1 和 suying 的 jtt5_s1 各一次，单任务 6 h，作者本人提交。只看 `D:\ResearchProjects\FedPRIME-D2C\cle_v012_next_20261221/OPENI_FORMAL_ZH.md` 和同目录 EXECUTION.json 核对提交与正式锁，禁止复用草卡、旧锁或自动重跑。未有新结果。 [冻结协议](experiments/tf_saci/v012_next_s1.json) LF SHA-256 `2b33576dda199bd49cd54480dad9366240aaf9f34e08e635a7c242a6278062d5`。γ=0 同场景安全性按区间执行，逐端 −3 pp 仅预警，严重损害复用 Protocol v2 效用条款。DiD 仅支持性解释。JTT-5 为强度敏感性对照，Mixed 为唯一优效主终点。拟合授权已耗尽。保留历史 STOP/HOLD、P1 UNRESOLVED 与 HOLD_DEV_PROVENANCE。

**2026-12-21 评审前背景。** 独立投稿质量、原创性和实际竞争力优先，12 月底初稿为弹性目标。[三臂准备报告](docs/research/status/CLE_HFL_V012_NEXT_PREP_2026_12_21_ZH.md) · [启动草卡](docs/experiments/current/CLE_HFL_V012_NEXT_OPENI_DRAFT_ZH.md) · [协议提案](experiments/tf_saci/v012_next_s1.json) · [CPU 核验](deliverables/cle_hfl_v012_next_20261221/CPU_EVIDENCE.json)。下文为评审前记录，执行授权以本节首条为准。

P1 正式归档 UNRESOLVED。1,152 张有效冲突图，校正错类排名增量 +.002397，区间跨零。原始提高 / 不变 / 下降 363 / 381 / 408，平均接近零仍有双向变化。共享随机数与冲突选择限制参考对照，C0 双图退化无法直接归因于投影，自然语义消减未证实。关闭 fit 追加分析，不做 ΔS，不开发 RW-CCRD。类频均衡、自适应尺度、多尺度特征仅条件性保留。

**12 月 21 日联合评审后。** 本轮授权的 20 次 γ=0 CPU 探针拟合已完成并关闭。四端缓存通过数值审计，15 条 CE 回退。C3 五折可靠节点数已据实更正。实际放大约 2.01–2.37 倍，C3 限幅 8.61%，仅提示风险。[离线结果](docs/research/status/CLE_HFL_V012_G0_AUDIT_2026_12_21_ZH.md) · [数值证据](deliverables/cle_hfl_v012_next_20261221/G0_NUMERICAL_AUDIT.json) · [偏置回执](deliverables/cle_hfl_v012_next_20261221/G0_BIAS_RECEIPT.json)。γ=0 Gate0 同定义参照已获本场景批准。四臂差中差须并列绝对 DSA 和 G(0)，仅作针对性支持。拟按 Protocol v2 分开强非劣、未决与严重损害，逐端 −3 pp 仅提示风险。竞争力拟以 Mixed 为唯一优效主终点。JTT-5 可单独申请强度敏感性对照，JTT-20 保留。三把 GPU 锁关闭，判据未冻结，未上传或推送，等待联合评审。

**V0.12 主候选及固定对照为 M2，最终投稿算法未定，暂称 CCRD（Cross-Client Residual Debiasing，跨客户端残差去偏方法）。** 名称尚未查重，历史名称、算法与证据不改。按[联合评价 V1.0](docs/research/status/CLE_HFL_EVALUATION_V1_ZH.md)并列报告概率、决策、错误转移、效用和成本，与[定位备忘](docs/research/status/CLE_HFL_M2_RESEARCH_POSITIONING_AND_FUTURE_VALIDATION_ZH.md)同步。保留全部历史判定。

**2026-12-20 双外部基线技术验收 PASS。** [正式报告](docs/research/status/CLE_HFL_V012_EXTERNAL_S1_RESULTS_2026_12_20_ZH.md) · [核心统计](deliverables/cle_hfl_v012_external_results_20261220/EXTERNAL_S1_RESULTS.json) · [事前设计](docs/research/status/CLE_HFL_V012_EXTERNAL_S1_PREP_ZH.md) · [准备凭证](deliverables/cle_hfl_v012_external_20261219/CPU_EVIDENCE.json)。正式执行 `b4e75fd5c8d8300afb6a5fc95cece8be67c518d2`。CVaR-DRO 批内 top-13/64，JTT 复用 M0 S1 第 20 轮 7,657/33,995 错例掩码，重置后 20 倍批内归一化加权。各完成 40 轮主训练和 124,000 张次推理。四组比较共享原 2,000 次源图抽样。CPU 保护退出记录保留，逐类 Mixed 键名兼容处理后已从预测独立核对。

M2 对 CVaR-DRO / JTT 的 Mixed 高 17.201 / 14.701 pp，但 DSA 高 .070390 / .058167，绑定错类净增高 .560 / 5.159 pp。两项主比较均为 −+。共同正确参考下的 CHR 差为 −2.426 / +1.709 pp。描述性比较不新增科学 PASS 或 STOP。该轮已结束，后续权限见本节首条。

作者确认两项 Recovery 已云端归档。按启动卡登记 chujiu / `cle-cvar-dro-s1-export` 与 suying / `cle-jtt-s1-export`。两臂 STATUS 的包大小和指纹见核心统计，实际归档名称、资源 ID、链接、权限、期限及云端字节一致性待核。两项授权已用完，不自动复用执行锁。

**上阶段 DSA 统计。** [五臂错误转移报告](docs/research/status/CLE_HFL_DSA_TRANSITIONS_2026_12_19_ZH.md) · [核心统计](deliverables/cle_hfl_dsa_transitions_20261219/DSA_TRANSITIONS.json)。保留定向概率响应 DSA。M2 对 M0 的 CHR、DHS 均低，对 M1 的 CHR 低 0.94 pp 而 DHS 区间跨零。共同正确参考下 M2 / RAHFL-Budget 的配对 CHR 为 12.50% / 7.46%，旧等权条件转入为 15.51% / 11.18%。CR-BTD 对 M2 的 B/A 低 2.32 pp，但原分类效用失效与 STOP 不变。

**投稿竞争力核查完成，仍停止新增方法训练。** [专项报告](docs/research/status/CLE_HFL_SUBMISSION_COMPETITIVENESS_ZH.md) · [证据](deliverables/cle_hfl_submission_20261218/SUBMISSION_EVIDENCE.json)。可直接用 S1 M0 作 ERM。旧 Axis I 的 CVaR-DRO 和 PEW+GroupDRO 为不同分布下的 40×16，JTT 仅旧筛选。M2 S1 fit 每端抽 256 张，控制端、竞争类、真类后竞争差 r=+.00387，冲突仅 31 张可用，方向不稳。关闭 CR-OCD，不能据此推断因果或天花板。

**CR-BTD Seed 1 技术 PASS，科学 STOP。第三章停止新增方法训练，等待作者、GPT 和 Gemini 科研评审。** [正式报告](docs/research/status/CLE_HFL_CR_BTD_S1_RESULTS_ZH.md) · [核心统计](deliverables/cle_hfl_cr_btd_20261218/CR_BTD_S1_EVIDENCE.json) · [协议](experiments/tf_saci/cr_btd_s1.json)。执行 27b4412ef60b0954af058d9df2b8dcf811598d10，任务 tf-saci-cr-btd-s1。保留 M2 PoE，端类 Q4 原始半权，归一到端类均值 1。唯一授权已使用，历史锁只作身份凭证。禁止重提、调参、叠加模块或恢复 CR-TMS、CR-CST、纯标量替代路线。

相对 M2，DSA −.019027、绑定错误类 Top-1 净增 −2.947 pp 均达到改善要求且 95% 配对区间上界 < 0。Mixed −1.962 pp 跌破 −.5 pp。按作者与 GPT 已确认的严格 M0 参照，Clean −3.050 pp [−4.250, −1.850] 触发严重效用失效。C3 相对 M2 的 Clean −6.2 pp，汇总马 × shot_noise 由 30/400 降至 8/400。保留全部历史判定和 HOLD_DEV_PROVENANCE。

40 轮训练 7,282.04 秒，核心代理 882.723 TFLOP，四端 655,360 次实际曝光与权重指纹、九项配对、12 份云端权重验收回执及 124,000 张次预测通过。原 2,000 次共享源图抽样已核对。数据在 D:/ResearchProjects/FedPRIME-D2C/cr_btd_s1_20261218/ 的 returns 和 analysis/formal。Recovery 源包 272,419,552 字节。chujiu/cle-cr-btd-s1-export 为拟归档位置，平台导出状态与副本有效期待确认，原包 SHA-256 见核心统计。

[原静态核查](docs/research/status/CLE_HFL_CR_BTD_FEASIBILITY_ZH.md) · [统计](deliverables/cle_hfl_cr_btd_20261218/CR_BTD_FIT.json)。M2 Q4 绑定一致纯度 73.50%，覆盖一致 40.53%、冲突 14.12%。模拟绑定一致占比 45.34% → 41.32%，冲突权重保留 106.21%，损坏保留 92.49%，Kish 率 94.23%。关注 C0 冲突误降权、C1 效用、C3 损坏质量。

**联合讨论已关闭 CR-CST 频谱迁移，保留任务 A 的供体排序正面证据。** [CR-CST 零训练报告与四端样例](deliverables/cle_hfl_m3_cr_cst_20261218/CLE_HFL_M3_CR_CST_ZH.html) · [统计与指纹](deliverables/cle_hfl_m3_cr_cst_20261218/CR_CST_FIT.json)。GPT 与 Gemini 优先验证跨端残差引导的单视图跨类频谱迁移。160 组真实曝光哈希匹配，同批异类供体绑定一致率为 M2 70.13%、M1 60.41%、同类随机期望 45.20%。四端冻结 M2 第 40 轮 CPU 检查共 1,000 个 fit 受体，固定幅值混合 0.5。排序相对随机的供体概率 +0.53 pp，转向供体 79 对 85，真类准确率原图 81.7%、随机 55.8%、排序 53.2%。支持供体筛选，额外决策响应与受体语义保持证据不足。未测训练后效应，未授权新实验。

**M3（CR-TMS）联合设计评审 REVISE，单次只读筛查未满足全部条件，暂不训练。** [核查报告](docs/research/status/CLE_HFL_M3_TMS_FEASIBILITY_ZH.md) · [统计](deliverables/cle_hfl_m3_20261217/M3_TMS_FIT.json)。在 Seed 1 复用的 33,995 行 M2 fit 缓存上，δ=0 → 1，冲突与 Clean 平均总权重比 1.173 → 2.184，仍低于 2.5。支持内目标纯度 33.34% → 44.66%，目标覆盖 73.33% → 41.07%。C1 缺目标列，C3 Clean 激活仍达 54.01%。未测训练梯度或效用，不追加参数搜索。CR-TMS 保留 REVISE 及全部历史判定。

[Seed 1 Grid 缓存诊断](docs/research/status/CLE_HFL_GRID_DSA_DIAGNOSTIC_ZH.md)与[逐端统计](deliverables/cle_hfl_rahfl_budget_s1_20261216/GRID_DSA_DIAGNOSTIC.json)已完成。M2 / RAHFL-Budget 最大概率均值 .6922 / .5114，熵 .8785 / 1.3618 nat。绑定错误类 Top-1 净增 14.074 / 7.913 pp。共同正确参考配对占 24.15%，条件 DSA .120426 / .057519。固定温度改变幅度，决策差异仍在。DSA 衡量定向概率响应，无法单独识别完整捷径依赖或分离置信度的因果贡献。原 STOP 不变，等待评审。

**RAHFL-Budget-S1 四件回传技术 PASS，冻结判据 STOP，等待论文定位联合评审。** [结果报告](docs/research/status/CLE_HFL_RAHFL_BUDGET_S1_RESULTS_ZH.md) · [配对证据](deliverables/cle_hfl_rahfl_budget_s1_20261216/BUDGET_S1_EVIDENCE.json) · [五臂归档](deliverables/cle_hfl_rahfl_budget_s1_20261216/OPENI_RECOVERY_REGISTRY.json)。M2 第 40 轮对 RAHFL 第 8 轮（预算利用率 99.1353%），Clean +17.525 pp、Balanced Corrupted +8.843 pp、Mixed +13.184 pp。四端 Mixed 都提高，但 ΔDSA +.061476 [+.059085, +.063692]，下界超过 +.002，单独触发 STOP，优先于四端 ΔDSA 均超过 +.020 的诊断红旗。效用保护线全部通过。

作者转述 GPT 复算后建议执行，Gemini 历史意见倾向停止扩展。冻结版本 911afc14ddcb18e657649de0b6d25a7e7b62b4c9，执行 ef7d0ef329e1aa354a1d25b27dbfc8be0a95fb7f。单 V100S 云端训练 8 轮、先回传 Recovery 再隔离推理，至最终上传前约 3 小时。核心代理 878.019 对 M2 的 885.677 TFLOP，通信、曝光和系统耗时不同。124,000 张次通过验收，原 3A 预测和 2,000 次共享抽样已复用。统计字段 AWAIT_JOINT_REVIEW 原样保留。作者确认已保存云端模型，导出副本指纹及有效期待核。D:/ResearchProjects/FedPRIME-D2C/rahfl_budget_s1_20261216/ 存放四件原件、统计和 BUDGET_S1_JOINT_REVIEW_ZH.txt。执行锁保留历史状态，一次性授权已使用。

**Phase 3B B3-Graph Seed 1 技术 PASS，科学裁决 INCONCLUSIVE_HOLD。** 补件消除了原 TECHNICAL_HOLD。M2−B3 的 DSA −.022616 [−.024296, −.020950]、Clean +3.450 pp、Mixed +3.229 pp，两条正向路径均通过。但 B3−M0 Clean −3.300 pp、Mixed −2.465 pp 均触发弱对照，真实类别对齐的独立贡献仍未确定。作者、GPT 与 Gemini 已联合评审，保留原判，关闭 B3 追加归因训练。禁止追加置换种子、B4/B5、针对 C1 调参或外推单次置换。

[3B 正式结果与归因限制](docs/research/status/CLE_HFL_CROSS_CLIENT_PHASE3B_RESULTS_ZH.md) · [正式证据索引](deliverables/cle_hfl_phase3b_20261214/PHASE3B_EVIDENCE_INDEX.json) · [四臂云端归档](deliverables/cle_hfl_phase3b_20261214/OPENI_RECOVERY_REGISTRY.json)。准备 `0017ccc6b892e8a57a499e9ce4b530500dbf9d5e`，执行 `3efc991b0511cca8b4a6e0f5784d923f7d4582cf`。原 HOLD 归档 08dfeed 完整保留。3B 结果版本 99e3f3eb9361a2d6da7773ec3aee8e3bb3861ee4，回执见 D 盘 analysis/accepted/RESULT_ARCHIVE_VERSION.json。

新 GPT 窗口负责科研决策建议、数学分析、方法设计与结果审查，旧窗口仅存档。Gemini 独立批判性评审。Codex 在原窗口及工作树执行已批准的工程、取证与统计。作者负责最终科研裁决、GPU 授权和亲自提交 OpenI。每次正式结束或异常中止更新本文件、latest、结果报告与本地版本。

新窗口最小阅读顺序为本文件 → [当前方法总纲](docs/research/status/CLE_HFL_CURRENT_METHOD_OVERVIEW_ZH.md) → [V1.1 统一评价结果](docs/research/status/CLE_HFL_M2_S0_DEV_RESULTS_ZH.md)。追溯实现可读 [Phase 3B 协议及 CPU 验收](docs/research/status/CLE_HFL_CROSS_CLIENT_PHASE3B_PROTOCOL_ACCEPTANCE_ZH.md)。交接导航见 [latest](docs/handoffs/latest.md) 和[文档索引](docs/README_ZH.md)。检查实现时再读[机器协议](experiments/tf_saci/cross_client_phase3b_protocol.json)、[证据索引](deliverables/cle_hfl_phase3b_20261214/CPU_EVIDENCE_INDEX.json)和[源码锁](experiments/tf_saci/PHASE3B_SOURCE_LOCK.json)。

### 第三章收敛 V1.1 · Seed 0 同评技术验收通过，有限预算对照已完成

[本轮同评](docs/research/status/CLE_HFL_M2_S0_DEV_RESULTS_ZH.md) · [验收索引](deliverables/cle_hfl_m2_s0_dev_20261216/S0_EVIDENCE.json)。作者提交，执行基线 1081266253239396d3ffaed4442ccd7f3e77fd95 已推送。V100S 同任务八份末轮权重、248,000 张次、CPU 2,000 次配对统计完成。M2 S0 对旧 RTX 的 Grid 预测类别全同，另两视图命中无翻转，仅此组桥接。同轮 M2−RAHFL 的 DSA +.039997、Clean −.600 pp、Corrupted −5.197 pp、Mixed −2.898 pp、WCCA −5.000 pp。C0 Mixed −8.820 pp，四端 DSA 均升高。S0 核心算量代理约少 79.86%，未测等预算优势，未证实系统加速。评审材料在 D:/ResearchProjects/FedPRIME-D2C/m2_convergence_v11_20261216/S0_JOINT_REVIEW_ZH.txt。

下表保留旧评价口径，本次比较请用上方同评报告。旧值摘自 [Axis II 历史回收报告](docs/research/status/CLE_AXIS2_RAHFL_RECOVERY_2026_11_08_ZH.md)和 [Phase 2B 内部 Dev 报告](docs/research/status/CLE_HFL_CROSS_CLIENT_PHASE2B_RESULTS_ZH.md)。已核私有训练输入和分区，评价文件与采样口径不匹配。Seed 0 数值仅作描述性并列。

| 方法 | DSA ↓ | Clean % | Corrupted % | Mixed % |
| --- | ---: | ---: | ---: | ---: |
| AugHFL-fidelity | .084157 | 50.500 | 43.808 | 47.154 |
| RAHFL-fidelity | .074984 | 51.225 | 45.277 | 48.251 |
| M2 | .116156 | 52.050 | 40.963 | 46.507 |

M2 相对 M1 已有 DSA 降低和分类效用改善证据。相对历史 PEW+BER，M2 的分类效用更高，DSA 仍更高。尚未证明 M2 优于 RAHFL 或 AugHFL。M2 沿用 AsymHFL-val 联邦蒸馏，未启用 RAHFL 的 AugMix、JSD、DCL。针对局部损坏捷径的跨端残差机制以及可能较小的额外计算和通信负担值得核验。

[零 GPU 核查与提案](docs/research/status/CLE_HFL_M2_CONVERGENCE_CPU_AUDIT_ZH.md) · [证据清单](deliverables/cle_hfl_m2_convergence_20261216/EVIDENCE_INDEX.json)。三种偏置各有 33,980 个有效样本。M2 相对 M1 在四端降低 Clean 真类 margin，C3 净均值 −.039。不能从 RMS 和排名判断实际梯度或语义反转。C1 原 STOP 保留。

旧 S0 训练输入 18/18 同哈希，完整配对轨迹缺失。RAHFL 末轮四权重在本机，AugHFL 仅有轻量包，云端留存未知。核心训练计算代理 M2 S1 885.68、R S0 4,388.41、Aug S0 2,373.82 TFLOP。M2 与 B3 预算相同仍有约 45% 计时差，缺冷启动、同步 GPU 和真实传输计量。

联合评审优先路线 B、保留 A、暂缓 C。四种主张分开评估，即同轮低成本近似、等计算优势、满足最低效用的权衡、同轮独立性能。取消 V1.0 的联合要求，不设新阈值。M2 S1 对 M0 的 DSA 相对降 31.65%，核心算量约增 0.33%。相对历史 R/Aug 的估算节约约 79.82%/62.69%，未证系统加速或严格优势。8.07 轮为历史粗算，当前以前述逐轮上下界为准。原成本账本与评审 TXT 内容一致，仅换行不同。

当前建议停止 M2 追加实验，保留同轮与等算量问题各自的结论，讨论分类收益和定向风险之间的权衡。无额外训练、推送、γ=0、独立启封或第四章授权。保留历史全部 STOP/HOLD。

[投稿与最小充分证据规范](docs/research/status/CLE_HFL_M2_RESEARCH_POSITIONING_AND_FUTURE_VALIDATION_ZH.md)按 RQ1–RQ5 组织证据。新增实验先答七问，优先复用及只读 CPU，区分必要、条件和可选。S0 同评已完成，预算 S1 已完成。γ 针对性与条件性互补仍为储备。

### Phase 3B 任务与回收

- 实测 V100S，NumPy 1.26.1 的冻结训练路径读取四份偏置，四端加载后初始化、私有首批及全曝光、公共、反向及四端 audit 共九项 SHA 与 3A 一致。私有曝光 655,360，反向 10,240。前向私有/公共/路由/其他为 10,240/1,280/960/0。至最终上传前 7,765.949 秒。原 INFER 保留 pending_cpu。补验确认训练与推理同环境，12/12 权重 CPU 严格加载且有限，四个终点与 124,000 张次预测及 Dev 顺序通过。打包前 B3 比 3A M2 少 6,331.325 秒，仅记实际差异。
- fit 偏置相对 M1 的 Clean / Corrupted RMS 在 M2 四端均下降 / 上升，在 B3 四端均上升 / 下降。低 Clean BA 或涉及反向语义和过减，不能直接推断梯度或语义学习。即使支持归因也仅限指定场景的一次置换。

- `exp/tf-saci` 从 `02f029e` 先提交协议 `2d24379`，再提交实现 `c11e57f57813652b2d306724eb96dce2d72905f6`。原交接 `ca1e437c7ff1c7200462ec9092f8487915f684a5` 保留。原执行提交已正常推送，本次报告仅本地。保留原工作树中 Stage 5A 启动卡、OpenI 规范和 latest 的三个无关差异。
- 只在原 M2 边的同行端置换类别，保留本端、图、投影和 PoE。五折固定一张同行表。NumPy 2.1.3 PCG64 正式 20261214、独立审计 20261215。原映射 SHA-256 `a19aa7f33efc3992ccc51f982269ef82d0c782444d0ed612fbe3b90adf9f6a9d`。

| 同行 | 可靠类（升序） | 对应 π 值 | 节点 / 边 | 有效 / fit | 纯 CE | a B3/M2 |
| --- | --- | --- | --- | --- | --- | --- |
| C0 | 0 1 2 3 4 6 7 8 9 | 4 9 6 7 8 2 0 3 1 | 9 / 33 | 8498 / 8501 | 3 | 0.6034 |
| C1 | 0 1 2 3 4 5 6 | 6 5 3 2 0 4 1 | 7 / 20 | 8500 / 8500 | 0 | 0.5400 |
| C2 | 0 1 3 4 5 6 7 8 9 | 3 9 1 6 0 7 4 5 8 | 9 / 33 | 8484 / 8496 | 12 | 0.6353 |
| C3 | 0 1 2 3 4 5 6 7 8 9 | 7 2 6 1 3 4 0 5 9 8 | 10 / 38 | 8498 / 8498 | 0 | 0.6735 |

- 身份置换精确复现历史边差、投影和最终偏置。五折 20 图、33,980/33,995 支持、15 行 CE 回退及 A2 目标 RMS 通过。四端 B3 Clean BA 为 28.01%、35.84%、31.07%、22.09%，Unbound 同源 win 为 66.93%、67.94%、75.12%、61.19%。C2 BA 高于 50 组，C3 a 在 P98。禁止重抽。离线结果不能确定主模型归因。
- 启动前 23 项 CPU 测试已通过，本次未重复。3A 历史预测与抽样原件 SHA-256 及冻结 Dev 三视图源图映射已核，完成 2,000 次共享源图 Bootstrap、六组差值及 Tier 3。C2、C3 相对 B3 的 Mixed 提升最大，C1 相对 M0 的 Clean −3.300 pp。3A STOP 保留。
- 协议 LF SHA-256 `4c8014d562ab386bebbceb9e9a558058b81d0a2b0dcde93ee1fa83b2c0f35d2a`。仅授权版本把 launch_authorized 改为 true，执行锁 `e1a2ec02326aace1407cae38dbf3e18ebc1929a3259ced050de69f66a5971d44`。入口 `scripts/openi_tf_saci_phase3b_entry.py`。锁仍保留历史值，不构成再次执行许可。
- `D:/ResearchProjects/FedPRIME-D2C/phase3b_20261214/` 下保留 returns、PHASE3B_EXECUTION_RECEIPT.json、analysis/v2_acceptance 原回执及 analysis/FIT_AUDIT.json。以 analysis/accepted/ACCEPTANCE.json 和 analysis/formal_stats/PHASE3B_RESULTS.json 为准，同目录有抽样回执、逐次统计及完整分层表。
- 作者确认 chujiu 已私有导出 CLE-HFL-归因B3 / cle-p3b-b3-graph-s1-export，原任务 tf-saci-phase3b-b3-graph-s1。本地 Recovery 与 STATUS 同哈希，云端导出副本、实际 ID、访问权和保存期限仍待核。优先复用云端归档。
- Protocol v2 仅向前适用。Tier 1 强绑定严格 M0 对照看 ΔDSA≤−.010、上界<0、汇总 Clean/Mixed≥−1 pp，M1 看双路径。Tier 2 区分严重效用失败和去偏不足。Tier 3 强制披露尾部和局部风险。不得重判 3A。
- 3B 主比较 M2−B3，配对 2,000 次、seed 20261201。先技术 HOLD，再看双路径、B3 对 M0 的质量红旗、反向收益及对 M1 的必要性挑战。正向且对照合格、无冲突才支持归因。冲突或正向遇弱对照则未决，独立消极证据削弱归因。细则仅按冻结报告第 7 节。不可将不显著解释为等效。
- 不启动 γ=0、Seed 2、其他候选或新分区，不推送、不动 main，不访问 CINIC-10 和历史 sealed。保持 HOLD_DEV_PROVENANCE。其他研究路线见方法总纲，均未授权。

### 历史基线和原判定

**Phase 3A Seed 1 三臂训练及评价技术验收 PASS，科学判定 STOP。** [正式报告](docs/research/status/CLE_HFL_CROSS_CLIENT_PHASE3A_RESULTS_ZH.md) 随本地提交 `e85029b411643b0fec7d9ecbcb719bc7f297ca60` 保存。 GPT 与 Gemini 联合评审认可 Phase 2B 工程 PASS 与科学 `SCREENING_PASS`，批准跨训练种子严格复验。新 M0 AsymHFL-val ERM 与 M1/M2 共用历史 Seed 1 初始化、Partition Seed 0、Binding Seed 2、Map2 γ=.9 与 40 轮配对训练预算。M1/M2 直接复用八份冻结偏置，λ=.5。CPU preflight 三臂全部通过，160 条逐轮首批、完整采样行序、初始化及首批公共和 audit 指纹吻合。

Phase 2B 的 M2−M1 DSA −.006807（源图 95% 区间 [−.008667, −.004869]）、Clean +2.000 pp、Mixed +1.978 pp。保留 WCCA −3.750 pp、CFG +8.150 pp、C1 DSA +.014949、C3 狗 Clean 59%→33%、C3 frost −.156134 以及 shot_noise +.031966、snow +.138966。新只读诊断发现非狗 frost 狗概率和参考视图狗概率均下降。C3 的 C0 教师资格 17→23 轮，C1 40→40 轮。Clean 概率及逐教师贡献缺档。继续保持 `HOLD_DEV_PROVENANCE`。 [Phase 2B 正式结果](docs/research/status/CLE_HFL_CROSS_CLIENT_PHASE2B_RESULTS_ZH.md) · [Phase 3A 冻结与只读诊断](docs/research/status/CLE_HFL_CROSS_CLIENT_PHASE3A_PROTOCOL_ZH.md)

| Seed 1 | DSA ↓ | Clean % | Corrupted % | Mixed % | Grid % | WCCA % | CFG pp ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M0 | .167600 | 53.575 | 39.860 | 46.718 | 39.782 | 3.500 | 35.975 |
| M1 | .127624 | 51.875 | 40.223 | 46.049 | 40.277 | 2.250 | 28.900 |
| M2 | .114561 | 53.725 | 41.238 | 47.482 | 41.423 | 7.500 | 30.950 |

- Gate A 唯一止损项为 C1 Clean，M2 453/1,000 对 M0 486/1,000，−3.300 pp [−5.203, −1.400]，低于 −3.0 pp。M1 仅 451 张，故不能把损失全部归因于跨端残差。M2−M0 汇总 DSA −.053039、Clean +.150、Mixed +.764 pp。
- Gate B 两条路径通过，M2−M1 DSA −.013063 [−.014463, −.011540]，Clean +1.850、Mixed +1.433 pp。Gate C 通过，WCCA 相对 M0/M1 各 +4.000/+5.250，CFG −5.025/+2.050 pp。无局部 DSA 或类别 Mixed 红旗。按预注册，Gate A 的 STOP 优先。
- C0 对 M1 的 DSA 上升 .007668，Mixed −2.027 pp。C1 狗 Mixed −12.067 pp。C3 狗 Clean 回升 4 pp，frost DSA 低于 M1 但高于 M0。马×shot_noise 仍为最差格。保留历史技术中止、Phase 2B SCREENING_PASS、Phase 1 HOLD、A6/A8 STOP 和 PEW+BER、A8 保底地位。
- Seed 0 使用本地 RTX 3050，M0 为历史探索性基准。Seed 1 三臂同一 V100S 严格配对。未经桥接不精确汇总两个种子。固定权重源图区间不代表训练随机性，维持 HOLD_DEV_PROVENANCE。

Phase 3A 科学评审已结束。上列历史结果不因 Protocol v2 改写。

### 长期科研工作流（2026-12-12 起）

- `C:/Users/asus/Desktop/FedPRIME-D2C/` 仅新增源码、Git 与 Worktree、论文、协议、记忆、轻量报告和索引。固定资产根 `D:/ResearchProjects/FedPRIME-D2C/`，跨 Worktree 用绝对路径共享数据、备份、上传包、回收、预测、Bootstrap、中间文件、解压缓存和大日志。每实验独立目录，发卡前先建回收目录并在聊天给绝对路径。不得重复复制、提交大文件或自行迁移历史资产。
- 自 2026-12-22 起，后续 OpenI 单卡训练先保存并回传 Recovery，释放训练资源，在原训练进程内复用同一 GPU 直接推理，不另起 GPU 子进程。出卡前核查调用链、时间余量和失败回传，执行时记录并核对两阶段 PID、设备 UUID 和 CUDA 检查实值。见[同进程交接规范](docs/experiments/guides/OPENI_EXPERIMENT_OPERATIONS_HANDOFF_ZH.md#训练后同进程推理)。V0.12 的独立补推理仅用于已中断任务。
- 已有训练集与固定 Dev 经授权搜索、收藏、挂载并验版本，避免重复上传。Dev 只评价，禁止参与训练、教师路由、调参或选轮。默认仅在 D 盘回收预测、日志、STATUS 及必要回执，本地 CPU 统计。不再开发本地散热监控。
- 每账号每任务预给输入、训练、Recovery 归档三张完整表。先核同身份归档，需新建时在数据集管理先建空目标，再回已完成任务导出，核实际文件、权限、指纹和期限。归档期限另核，不强制本地双备份。仅遇持续失败、过期风险、政策变化、访问或完整性问题或作者明确要求时考虑 D 盘备份。
- 按[操作规范及云端索引](docs/experiments/guides/OPENI_EXPERIMENT_OPERATIONS_HANDOFF_ZH.md)记录实际证据。阶段结束或异常中止立即原位更新本文件的版本、状态、证据、阻断点和授权边界。

## 3. 方法机制与历史指标

| 方法 | 机制 |
| --- | --- |
| A0 / M0 | AsymHFL-val、私有 CE。历史 A0 以 M0 身份复用。 |
| A1 PEW+BER | learned PEW 生成伪环境组标签。BER 按类别和有效环境组重分配经验风险质量，再按当前批次有效权重计算分类损失。 |
| A2 SSA-PoE | 单端折外线性探针从 20 维低层纹理统计产生偏置。训练用 `CE(z + .5·b,y)`，推理读取主模型原始 logits。 |
| A3 SSA-PoE + CE-anchor | 单端 SSA 和 PoE，另用 CE anchor 保护分类效用。 |
| A6 Naive | 原单端 SSA-PoE 与 MixStyle，固定 λ=.5。 |
| A7 Aligned | 对 A6 使用的 SSA 偏置做 MixStyle 供体及混合系数同步插值。 |
| A8 Static-Prop | 单端 SSA-PoE 与 MixStyle，使用 `λₖ=clip(2.5Sₖ,.25,1.25)` 的固定四端向量。 |
| A9 Mean-Match | 同 A8 的 MixStyle，四端统一用 A8 曝光加权平均 λ。 |
| M1 | 使用共享标准化坐标、共同类别支持图与统一后处理的单端 SSA 偏置，固定 PoE。 |
| M2 | 同支持图、投影和尺度控制，边分数扣除真实同行等权平均 margin，固定 PoE。 |
| B3-Graph | 在 M2 的同行端按固定双射替换类别列。已完成。去偏保留通过，但效用触发弱对照。 |

### 已完成的内部 Dev 历史结果

| Training Seed | 方法 | DSA | Clean % | Mixed % |
| --- | --- | ---: | ---: | ---: |
| 0 | A0 ERM | .183887 | 48.925 | 42.808 |
| 0 | PEW+BER | .092757 | 45.600 | 41.529 |
| 0 | A2 SSA-PoE | .133188 | 49.525 | 43.762 |
| 0 | A6 Naive | .111415 | 49.725 | 44.509 |
| 0 | A8 Static-Prop | .078596 | 49.550 | 44.610 |
| 0 | M1 | .122963 | 50.050 | 44.529 |
| 0 | M2 | .116156 | 52.050 | 46.507 |
| 1 | A0 ERM | .167600 | 53.575 | 46.718 |
| 1 | PEW+BER | .093045 | 44.375 | 40.419 |
| 1 | A6 Naive | .100327 | 51.200 | 46.014 |
| 1 | A8 Static-Prop | .082368 | 50.400 | 45.336 |

表中 M0/A0、A2、A8、PEW+BER 的 Seed 0 结果都是历史结果。M1/M2 的 Seed 0 正式权重与评价已验收。此处表中 Seed 1 为历史 Stage 5A，Phase 3A 同环境严格三臂结果单列在第 2 节。PEW-only 及曾误名 BER-only 的条目须按训练配置解读，历史 A1 消融命名不能证明 learned PEW 未开启。 [Stage 3](docs/research/status/CLE_HFL_RECONSTRUCTION_STAGE3_RESULTS_ZH.md) · [Stage 4B](docs/research/status/CLE_HFL_RECONSTRUCTION_STAGE4B_RESULTS_ZH.md) · [Stage 5A](docs/research/status/CLE_HFL_RECONSTRUCTION_STAGE5A_RESULTS_ZH.md)

### 历史判定与边界

| 阶段 | 已记录判定与解释 |
| --- | --- |
| 旧 strict AsymHFL-val | 12 轮 Seed 0/1/2 在固定历史 CLE 场景通过原耐久与稳定性筛选。历史配置和指标口径由当时协议定义。 |
| Gate 0 | 同源损坏图的 OOF BA 由 25.97% 升至 56.14%，Clean 仍可预测类别。该结果只支持统计探针可提取类和损坏混合信号。 |
| Gate 1 | 两个固定参数 SSA Pilot 未达到预注册联合重构目标。开发候选 10,000 张中至少 8,363 张有历史暴露，其余 1,637 张独立性未证实。 |
| Stage 2 | 保留 Vanilla MixStyle 和 CC-Mix 的正式对照数据，CC-Mix 未晋级。 |
| Stage 3 | A6 略优于单端 SSA，Gate A/D 通过、C 失败。A7 相对 A6 的 DSA 增加 .018933，Gate E 失败。 |
| Stage 4A/4A-R | 两训练分区复核支持数据侧信号的可重复性。弱绑定与 Clean 同时含类别信息，数据代理阶段为 Conditional GO。 |
| Stage 4B | A8、A9 均未通过 Gate A，且 A8 未通过相对 A9 的 Gate F。后续跨训练种子验证获条件授权，所有原判定保留。 |
| Stage 5A | 原 A6/A8 云端文本轨迹验收技术 HOLD，实际有效 FP32 系数及补数位级匹配后补充工程验收通过，原失败记录保留。Seed 1 科学 A6 STOP、A8 STOP，后续矩阵 HOLD。 |
| Phase 1 | 真实同行差分降低 Clean 类别泄漏，定向响应可测，真实同行相对单端或置换同行的排序优势未建立，科学 HOLD。 |
| Phase 2A | 源图分组、图投影、身份、缓存、数值和训练接入 CPU 工程 PASS。 |
| Phase 2B | M1/M2 工程验收和 SCREENING_PASS 均获联合评审认可。 |
| Phase 3A | 本机过热触发 TECHNICAL_HOLD，云端同环境三臂评价验收后解除。技术 PASS。Gate A 因 C1 Clean 触发 STOP，Gate B/C 通过，无红旗，停止自动实验。 |
| Phase 3B | 补件后技术 PASS。M2 相对 B3 的两条正向路径均通过，消极证据三项全否，B3 效用红旗触发 INCONCLUSIVE_HOLD。 |

历时结果遵循各阶段冻结取样和评价协议。原有 Gate、历史结果和回执不可溯及改写。 [Phase 1](docs/research/status/CLE_HFL_CROSS_CLIENT_SHORTCUT_IDENTIFIABILITY_PHASE1_ZH.md) · [失败机制诊断](docs/research/status/CLE_HFL_RECONSTRUCTION_STAGE5A_FAILURE_DIAGNOSIS_ZH.md)

## 4. Phase 1 和 Phase 2A 的证据

- Phase 1 复现两分区、四端两种 γ 的 16 份原 OOF。共享坐标单端 B1 到真实同行 T1 的 Clean BA 在两个分区均大幅下降（35.18%→12.35%，38.52%→11.83%）。Bound/Unbound AUROC 也由 .660→.5145 和 .698→.5026。
- 定向错误类的同源差值仍可测。有效同行和共同支持随标签偏斜而变。真实同行相对单端或置换同行的排序优势未建立。最大团裁剪会丢弃部分真实任务类别。
- Phase 2A 20 张实际训练折图全部连通。真实 fit 覆盖由 29,468 / 33,995 增至 33,980 / 33,995。C0 狗 3 行、C2 鸟 12 行两臂共同走纯 CE。
- M1 与 M2 按端匹配 A2 的 OOF 偏置 RMS。四端 Clean BA 从 28.16%、39.20%、32.55%、24.86% 降至 6.86%、19.85%、9.20%、5.41%。
- C3 的 fit/shot_noise 同源 win 从 95.45% 降到 59.09%（22 对）。C0 最终 M2 的同源 win 点估计低于 50%。定向信号弱化的局部风险需要主模型结果验证。
- 15 项 Phase 2A CPU 测试通过。合成测试支持损失接入、缓存脱梯度、错误样本拒绝和配额计数，Phase 2B 后续提供了完整的 Seed 0 两臂 GPU 训练、实际计算与严格配对证据。

[Phase 1 研究报告](docs/research/status/CLE_HFL_CROSS_CLIENT_SHORTCUT_IDENTIFIABILITY_PHASE1_ZH.md) · [Phase 2A 验收](docs/research/status/CLE_HFL_CROSS_CLIENT_PHASE2A_VALIDATION_ZH.md)

## 5. 已知失效机制与待验证假设

- 低层统计兼具自然类别和损坏线索。损坏 γ 对照可识别绑定响应变化，两个 S 值的比值无法识别自然语义占比。
- SSA 的 PoE 偏置改变训练梯度。偏置范数相同仍会有几何、截断和分类边界差异。梯度增大或事后加回偏置改善效用不构成训练时语义擦除的因果证据。
- Stage 5A Seed 1 内部 Dev 的 C3 frost 出现相对 ERM 的 DSA 反弹。gaussian_noise 需要区分回吐部分改善与超过 ERM。现有日志支持检查教师资格和路由变化，逐教师蒸馏机制证据不足。
- 同行可能共享真实类信息或同向损坏绑定，标签偏斜也影响图边和同行集合。最小二乘恢复间接类坐标无法补出真实缺失的直接同行证据。
- 两个训练种子内均观察到 M2 相对 M1 的总体改善，真实类别对齐的独立贡献、局部保护和跨分区泛化仍待验证。
- 内部 Dev 有历史暴露，保持 `HOLD_DEV_PROVENANCE`。源图区间仅描述固定模型的评价样本波动。CINIC-10 与历史 sealed 继续封存。
- 当前为集中模拟。未来联邦化需定义每折统计量、可靠类别与探针参数交换，另行评估隐私与信任。

## 6. 冻结算法与训练协议（Phase 2B，Phase 3A 变化见第 9 节）

- 特征 `phi_tex` 20 维，历史 L2=.01 多项线性探针及折内先验处理。源图分组五折，四端只用同一个外层训练折的样本数、均值、平方偏差和建立共享特征坐标。
- 本端训练折类计数 ≥20 的类别构成节点。同一类别对至少两个真实同行各自可靠时成边。图连通是前置条件。
- 固定边 c→c′，M1 的边分数 `D¹=sₖ,c−sₖ,c′`。M2 使用 `D²=D¹−meanⱼ(sⱼ,c−sⱼ,c′)`。两臂均投影 `u=(BᵀB)⁺BᵀD` 且 `sum(u)=0`。
- 对可靠列中心化，其他列置零。真类不可靠则整行置零。方向保持的行限幅为 `b=u×min(a,3/max|u|)`，缩放系数按端匹配历史 A2 的 RMS。
- 私有损失 `CE(z+.5·stopgrad(b),y)`。以行、源图和任务标签三重匹配读缓存。两臂的偏置证据是唯一预设干预变化。训练状态可以进一步影响教师资格、路由及蒸馏输入。
- Moderate CLE-v2 Map2，Partition Seed 0，Training Seed 0，Binding Seed 2，γ=.9，α=1，ρ=.5。四端 ResNet10、ResNet12、ShuffleNet、MobileNetV2。
- 40 轮，每端每轮 64 私有批次×64 张。固定 CIFAR-100 5,000 公共成员，每轮 4×128。原 AsymHFL-val、初始化、Adam 与 Seed 0 随机流。
- 两臂各用相同镜像和库的 V100S 32 GB。每臂上限 6 GPU 小时，总上限 12 GPU 小时。保留 20、30、40 轮四端检查点。
- 必须实测每臂 655,360 私有曝光（每端 163,840）、10,240 私有反向及 `private/public/routing/other = 10240/1280/960/0` 主模型前向。
- 比较第 40 轮模型，冻结 1,000 张内部 Dev 源，2,000 次共享源图配对 Bootstrap。评价 DSA、Clean、Balanced Corrupted、Mixed、Grid、WCCA、CFG，以及逐端、逐类、逐算子和碰撞分层。C3 单列 frost 与 shot_noise。

[正式协议](experiments/tf_saci/cross_client_phase2b_protocol.json) · [训练机制](docs/research/status/CLE_HFL_CROSS_CLIENT_PHASE2A_IMPLEMENTATION_ZH.md) · [草案原件](docs/research/status/CLE_HFL_CROSS_CLIENT_PHASE2B_PROTOCOL_DRAFT.md)

## 7. Phase 2B 筛查、止损与历史 M0 使用

M2−M1 均使用未舍入差值。效用差使用百分点。

| 条件 | 门槛 |
| --- | --- |
| 去偏增强 | ΔDSA ≤−.005，95% 上界 <0，汇总 Clean/Mixed 各 ≥−.5 pp |
| 效用增强 | ΔDSA 95% 上界 ≤+.002，汇总 Clean/Mixed 各 ≥+.8 pp，Mixed 95% 下界 >0 |
| 逐端保护 | 每端 Clean/Mixed 各 ≥−3 pp |
| 局部风险红旗 | 任一客户端 ΔDSA >+.020 |
| 历史 M2−M0 Gate A | ΔDSA ≤−.010，95% 上界 <0，汇总 Clean/Mixed 各 ≥−1 pp，每端各 ≥−3 pp |

判定顺序如下。

1. 技术 HOLD。任何资产、配对、预算、数值、实际计数或恢复包实质问题。
2. STOP。严格比较违反任一逐端 −3 pp 或汇总 −.5 pp 效用线，或 DSA 区间下界 >+.002，或触发历史 Gate A 止损。历史止损沿用历史效用护栏或 DSA 区间下界 >−.010。
3. 诊断 HOLD。汇总满足至少一条路径且任一端触发局部 DSA 红旗。
4. 筛查 PASS。技术通过，至少一条路径成立，逐端效用保护通过，无红旗，历史探索性 Gate A 数值达标。
5. 科学 HOLD。其他情况。路径二 Clean 只要求点估计提升。

Phase 2B Seed 0 的 M0 裁决为 `EXPLORATORY_HISTORICAL_REUSE_AUTHORIZED`。完整 40 轮公共批次顺序、实际私有曝光和反向、完整运行环境、加载后初始化张量哈希未留存。该历史比较只参与 Phase 2B 的算力取舍，不能当作严格复验。M1 与 A2 的算法实现不同，性能差异不能直接归因于环境。筛查 PASS 仅供联合评审决定是否授权复验。

## 8. 版本、制品与权限

- 分支 `exp/tf-saci`。Phase 1 `d8f3c61`，Phase 2A 图投影 `319fd1b`，缓存和工程验收 `28ef53b`。本轮后续版本由当前分支 Git 历史与源码锁追踪。
- 原训练包复用 OpenI 公开数据集 **suying / SSA试验训练数据**，资源 ID `suying/CLE_TF_SACI_Gate1_Pilot_Map2_S0_20261125`。包 SHA-256 `226946dd70d5c0d71a6d1a135fe3b8c0267cab8e4775b2e77f6e80313b905351`。 2026-12-12 网页「数据集文件」确认原包仍在（358.91 MiB）。作者确认其他账号可收藏原条目，并在填卡时从「我收藏的」选用。原条目仍为固定 Map2 的首选来源。
- Phase 2A 资产位于主工作区 `local_runs/tf_saci_cross_client_phase2a_20261210/full_acceptance_20261210/`。缓存回执 SHA-256 `18d562deb08ed3ead225019c4297c40db203418ca702e831bb0dbfa19d1a2ea3`，各端指纹见原回执和资产清单。
- Phase 2B 网页由作者操作。为两账号分卡，`suying` 跑 M1，`chujiu` 跑 M2。两账号分别上传相同字节的私有侧车，中文名 **CLE-HFL-Phase2B-冻结偏置**，英文名 `cle-hfl-phase2b-frozen-bias`。每张卡挂本账号唯一一份偏置包和 `suying` 名下的原训练数据。实际资源 ID 以网页为准。 [完整填卡](docs/experiments/current/CLE_HFL_PHASE2B_OPENI_LAUNCH_CARD_ZH.md)
- Phase 2B 新资产和检查回执放在主工作区 `local_runs/tf_saci_cross_client_phase2b_20261211/`。原始回收按臂放在 `outputs/openi_downloads/tf_saci_cross_client_phase2b_20261211/m1/`、`m2/`。原评价 `internal_dev/`，CPU 复核 `internal_dev_recovered/`，复核和 Windows 排查证据见综合报告。
- Phase 2B 任务仅包含 M1、M2，平台硬时限 6 小时每臂。封存数据、算法、超参数、主分支、历史资产与 V0.11 保留。禁止 A0 重训、A9、Seed 2、MixStyle、Static-Prop、Anchor、JS 和 λ 搜索。
- 作者自 2026-12-11 起的源码推送规则。CPU 实现与评审阶段默认只做本地提交。正式 OpenI 实验获得授权且启动检查通过后，允许正常推送对应实验分支，无须重复确认。该授权限于普通推送，不包含 `main`、强制推送或改由助手提交任务。 [项目操作记忆](docs/experiments/guides/OPENI_EXPERIMENT_OPERATIONS_HANDOFF_ZH.md#作者的手动操作偏好)
- GPT 与 Gemini 接受 Phase 2A 工程 PASS，作者批准上述预算和历史复用方式。Phase 3A 训练源码已同步，本轮评价报告仅做本地提交。任何结果均须停在联合评审，额外实验另行授权。

## 9. Phase 3A 交付与后续

- 训练冻结源码为 `22c502d2292bafed78b67510bec8e4ab3577ccd9`。源码锁 SHA-256 为 `d13d625c140ce45ba6b610c6421e98ec0f8c2701fa7e1bfe681eefd5d88fdd7d`。启动前验收、匹配数据身份和原诊断 JSON 保存在主工作区 `local_runs/tf_saci_cross_client_phase3a_20261211/`。
- 作者确认可用于科研的 OpenI 账号为 `suying`、`chujiu`、`yundan`。优先一账号一条任务并行，按平台规定、资源权限和作者授权执行。本次 `yundan` M0、`suying` M1、`chujiu` M2 的 V100S、Seed 1 初始化、训练包、偏置包与源码锁均已核验。
- 单臂 V100S 32 GB，硬限 6 GPU 小时，三臂合计上限 18 小时。使用 20/30/40 轮回收，评价只使用第 40 轮及既定内部 Dev。保留历史 STOP/HOLD、PEW+BER 与 A8 保底地位。
- 训练回收在主工作区 `outputs/openi_downloads/tf_saci_cross_client_phase3a_20261211/{m0,m1,m2}/`。成功回执至打包前 2.0320、3.8703、3.9041 GPU 小时，合计 9.8064 小时，不含平台开销及中断尝试。九组轨迹摘要一致，36 份权重严格加载。每臂实测 655,360 次私有曝光、10,240 次反向，前向满足第 6 节合同。
- 同一预检目录的 `PHASE3A_TRAINING_ACCEPTANCE.json` SHA-256 为 `1393bac8436e3daf8738bd0456d3cb32099f885277f04e9f709ca263d5571652`。本次中止证据见 `PHASE3A_DEV_HOLD_20261212.json`、`internal_dev/GPU_TELEMETRY.jsonl`。训练证据完好。
- 2026-12-12 本机 RTX 3050，FP32、TF32 关闭、batch 64。M1 四端短测完成，正式推理在 M0 C0 Grid 采到 87°C，超过 83°C 保护线后退出。物理内存峰值 78.8%，高于 75% 目标，未触发 80% 暂停线。M0 C0 Clean 和 Corrupted 两份断点已验，Grid 无回执，禁止使用。完整模型 0/12，该次未进入 CPU 统计。断点未混入云端结果。
- Phase 3A 仅改变训练种子并加入严格配对 M0。Gate A 与 Gate B 主条件沿用第 7 节数值。Gate C 对 M0/M1 的 ΔWCCA 各 ≥0/−3 pp、ΔCFG 各 ≤+2/+5 pp。汇总任一类 Mixed 同时落后两基准 >8 pp 或任一端任一类较 M1 落后 >15 pp 触发红旗。按[冻结协议](docs/research/status/CLE_HFL_CROSS_CLIENT_PHASE3A_PROTOCOL_ZH.md)执行。以本次 STOP 为准。
- 本地中止回执与间歇检查留档，原技术 HOLD 在本次三臂统一云端评价验收后解除。作者已完成三份训练 recovery 直接导出及 Dev 上传。chujiu 在单个推理任务中读取了全部四个匹配原包，平台 ID 与归档期限待核实。云端归档无需再次下载。
- 推理入口 `scripts/openi_phase3a_dev.py` 版本 `f23b1f5`，本地统计基线 `f36887e`。评价指纹 `b388a6836c1ab45fef28330b07d82777ed169c008e470a557f81bdaba60ca566` 及源码锁一致，平台 HEAD 未独立回传。12 模型 372,000 张次。云端打包前 71.217 秒。FP32、TF32 关闭、确定性、batch 64。CPU 统计用 2,000 次共享源图抽样，seed 20261201，已复核抽样频数、点值和判定。
- D 盘证据根 `D:/ResearchProjects/FedPRIME-D2C/phase3a_cloud_eval_20261212/`。原件 `returns/formal/`，审查记录 `analysis_seed1/ACCEPTANCE.json`，纯云端预测 `analysis_seed1/predictions/`。在 `analysis_seed1/stats/` 中查 `PHASE3A_DEV_RESULTS.json`（SHA-256 `bc3a1d8e817918e3015990eb5289d085b8e6186bdad7acfba0d897d06a69eae6`）、`PHASE3A_SOURCE_BOOTSTRAP_DRAWS.npz` 及 `SUPPLEMENT.json`。科研报告见第 2 节。
