# FedPRIME-D2C Session Handoff

Updated: 2026-12-24

## 2026-12-24｜M2-25(P) Seed 0 已冻结，限作者手动提交一次

[准备报告与草卡](../research/status/CLE_HFL_LS_CCRD_P_S0_PREP_2026_12_24_ZH.md) · [投稿矩阵](../research/status/CLE_HFL_SUBMISSION_ASSETS_2026_12_24_ZH.md)。CCRD 为论文核心框架，M2-20 保持当前主方法与稳定对照，M2-25(P) 是重点升级候选，最终特征版本未定。S1 仍为 UNRESOLVED，保留全部历史 STOP/HOLD、P1 与 γ0 安全性未决、HOLD_DEV_PROVENANCE。暂停新估计器、损失及 80 图追加诊断。

P1 先审 25(P) S0。P2 为 S0 M0 完整 40 轮保留 R20 后做 JTT-5，P3 为无绑定及第二分区，P4 为通过独立性审查后单独授权的最终确认。 T0 七项 CPU 回放匹配，加载后张量及公共批次待云端实证。三包复用，不挂 S1 初始化。[正式协议](../../experiments/ls_ccrd_p_s0/formal.json)与[独立授权锁](../../experiments/ls_ccrd_p_s0/source_lock.json)已生效。仅 ls_ccrd_p_s0 一次，禁止自动重试。准备草卡已过期，以 D 盘 ls_ccrd_p_s0_20261224/OPENI_FORMAL_ZH.md 为准。以下旧待办按历史时点理解。

## LS-CCRD M2-25(P) Seed 1｜执行结果归档

[正式报告](../research/status/CLE_HFL_LS_CCRD_P_S1_RESULTS_2026_12_23_ZH.md)。技术 PASS，科学 UNRESOLVED，未触发 STOP。相对 M2-20，DSA −0.007320、绑定错类 Top-1 净增 −0.878 pp，均未达到预定改善幅度。CHR −1.251 pp、Corrupted +1.460 pp，C2 Clean/Mixed 预警，WCCA −5.250 pp。 保留 M2-20，不追加训练。执行 59efeb1 的原进程推理及 CPU 统计完成，单次授权用尽。云端归档导出和期限待核。

## 第三章 V0.12｜三臂技术 PASS，待联合科研评审

[结果](../research/status/CLE_HFL_V012_NEXT_RESULTS_2026_12_22_ZH.md) · [机器统计](../../deliverables/cle_hfl_v012_next_20261221/V012_RESULTS.json) · [归档及执行边界](../../RESEARCH_CURRENT_STATE.md)。训练 `c6e2671`，补推理 `75397a5`，合计 372,000 张次，2,000 次共享源图统计已完成。γ=0 强非劣性 UNRESOLVED，未触发严重损害，C0 Mixed −2.587 pp。DiD +.053746 [.051771, .055668] 支持绑定相关差异，不能单独归因。γ=.9 CCRD 对 JTT-5 的 Mixed +5.111 pp，达到冻结综合竞争力条件，DSA 未显示优效，C3 定向响应更高。 保留原推理 HOLD 记录与 HOLD_DEV_PROVENANCE。禁止自动追加实验或重提旧卡。

**后续训练默认要求**是先回传 Recovery，释放训练资源，在原训练进程内直接推理。出卡前核对调用链，运行时核对 PID 和 GPU UUID，参见[项目长期规范](../experiments/guides/OPENI_EXPERIMENT_OPERATIONS_HANDOFF_ZH.md#训练后同进程推理)。本次独立补推理是异常恢复。

### 原三臂授权记录（已执行）

V012_POST_REVIEW_PROPOSAL_2 已获联合 GO，按原界值冻结。作者只授权 yundan 的 erm_g0_s1、chujiu 的 ccrd_g0_s1 和 suying 的 jtt5_s1 各一次，单任务 6 h，作者本人提交。只看 `D:\ResearchProjects\FedPRIME-D2C\cle_v012_next_20261221/OPENI_FORMAL_ZH.md` 和同目录 EXECUTION.json 核对提交与正式锁，禁止复用草卡、旧锁或自动重跑。未有新结果。 [冻结协议](../../experiments/tf_saci/v012_next_s1.json)。按各 arm 独立回收，保持封存。

### 评审前记录

[离线结果](../research/status/CLE_HFL_V012_G0_AUDIT_2026_12_21_ZH.md) · [启动草卡](../experiments/current/CLE_HFL_V012_NEXT_OPENI_DRAFT_ZH.md) · [候选协议](../../experiments/tf_saci/v012_next_s1.json) · [机器证据](../../deliverables/cle_hfl_v012_next_20261221/G0_NUMERICAL_AUDIT.json) · [包回执](../../deliverables/cle_hfl_v012_next_20261221/G0_BIAS_RECEIPT.json)。本轮授权的 20 次 γ=0 CPU 探针拟合已完成并关闭。四端缓存通过数值审计，15 条 CE 回退。C3 五折可靠节点数已据实更正。实际放大约 2.01–2.37 倍，C3 限幅 8.61%，仅提示风险。禁止重复拟合。待审 G(0)、差中差、效用防线和 Mixed 主终点。JTT-5 可单独申请。三臂均锁定，无新模型结果。P1 UNRESOLVED，不追加诊断。以下为历史背景。

### 12 月 20 日双外部基线技术 PASS

先读[科研当前状态](../../RESEARCH_CURRENT_STATE.md)、[联合评价 V1.0](../research/status/CLE_HFL_EVALUATION_V1_ZH.md)、[正式报告](../research/status/CLE_HFL_V012_EXTERNAL_S1_RESULTS_2026_12_20_ZH.md)及[核心统计](../../deliverables/cle_hfl_v012_external_results_20261220/EXTERNAL_S1_RESULTS.json)。M2（暂称 CCRD）相对 CVaR-DRO、JTT 的 Mixed 高 17.201、14.701 pp，但 DSA 和绑定错类净增也更高。共同参考正确时 M2 的 CHR 低于 CVaR、高于 JTT。两条授权已用完，作者确认已导出 Recovery，云端文件未独立核验。原任务结束，后续按页首权限执行。保留全部历史判定和 HOLD_DEV_PROVENANCE。以下早期安排仅供追溯。

### 作者长期论文工作流

逐节写作、交叉评审、统一定稿。GPT 负责科研设计与正文，Gemini 负责独立评审与语言润色，Codex 负责工程、统计、证据核验及 LaTeX 实施。正式论文配图优先基于真实实验数据，使用 Matplotlib、TikZ、SVG 等可复现矢量方案，避免明显生成式 AI 视觉风格。

遇到新方法数学设计、创新性与可发表性判断、指标数学有效性审查、复杂实验协议冻结、投稿前全文模拟审稿，提前提醒作者将网页端 GPT 思考强度切换至「极高」。

## 第三章｜DSA 五臂错误转移诊断完成

[报告](../research/status/CLE_HFL_DSA_TRANSITIONS_2026_12_19_ZH.md) · [统计](../../deliverables/cle_hfl_dsa_transitions_20261219/DSA_TRANSITIONS.json)。M2 对 M1 的 CHR 降低，DHS 区间跨零。共同正确配对中 RAHFL-Budget 的 CHR、DHS 仍较低。CR-BTD 总体 B/A 降低，效用损失仍在。原 DSA、历史判定和 HOLD_DEV_PROVENANCE 不变，停止新增训练，等作者、GPT 与 Gemini 评审。

## 第三章｜投稿竞争力核查完成，等待论文定位评审

[报告](../research/status/CLE_HFL_SUBMISSION_COMPETITIVENESS_ZH.md) · [机器证据](../../deliverables/cle_hfl_submission_20261218/SUBMISSION_EVIDENCE.json)。M0 S1 可复用。旧三种子 CVaR/PEW+GroupDRO 与当前合同不匹配，旧 JTT 只有筛选。M2 小样本条件竞争差相关 +.004，冲突样本不足，暂缓 CR-OCD。未获新增训练或启封授权，保留全部历史判定。

## 第三章｜CR-BTD Seed 1 技术 PASS，科学 STOP，停止新增方法训练

[正式报告](../research/status/CLE_HFL_CR_BTD_S1_RESULTS_ZH.md) · [核心统计](../../deliverables/cle_hfl_cr_btd_20261218/CR_BTD_S1_EVIDENCE.json)。执行 27b4412，唯一授权已用。九项配对、实际权重与正式推理通过。相对 M2 的 DSA −.019027、Top-1 净增 −2.947 pp 达标，但 Mixed −1.962 pp 未通过。相对已确认的严格 M0，Clean −3.050 pp 触发严重效用失效。任务内 Recovery 指纹已核对，云端导出副本待核。不重训、不调参，保留历史判定和 HOLD_DEV_PROVENANCE。等待作者、GPT 与 Gemini 科研评审。

## 第三章｜CR-CST 频谱迁移关闭，保留供体筛选结论

[CR-CST 零训练报告与四端样例](../../deliverables/cle_hfl_m3_cr_cst_20261218/CLE_HFL_M3_CR_CST_ZH.html) · [统计与指纹](../../deliverables/cle_hfl_m3_cr_cst_20261218/CR_CST_FIT.json)。四端 M2 供体选择均有富集，但固定 0.5 迁移相对随机只增加 0.53 pp 供体概率，转入供体类少 6/1,000，真类准确率下降 2.60 pp。联合讨论决定关闭本版迁移。未解锁 GPU，历史判定不变。

## 第三章｜M3-CR-TMS 保留 REVISE

[一次性只读核查](../research/status/CLE_HFL_M3_TMS_FEASIBILITY_ZH.md) · [轻量统计](../../deliverables/cle_hfl_m3_20261217/M3_TMS_FIT.json)。δ=1 的冲突与 Clean 均重比 2.184，未达 2.5，另四项通过。支持内目标纯度 44.66%，覆盖 41.07%。暂不进入 Seed 1 训练，无参数搜索或 GPU 授权，历史判定不变。

## 第三章｜RAHFL-Budget-S1 回传技术 PASS，按冻结规则 STOP

[Grid 置信度诊断](../research/status/CLE_HFL_GRID_DSA_DIAGNOSTIC_ZH.md) · [四臂统计](../../deliverables/cle_hfl_rahfl_budget_s1_20261216/GRID_DSA_DIAGNOSTIC.json)。R 预测更平坦，四端绑定错误类 Top-1 净增也更低。共同正确子集仍有差距，不能归因于单一机制。未重新推理，原 STOP 不变，待评审。

[结果报告](../research/status/CLE_HFL_RAHFL_BUDGET_S1_RESULTS_ZH.md) · [回执及判据](../../deliverables/cle_hfl_rahfl_budget_s1_20261216/BUDGET_S1_EVIDENCE.json) · [五臂云端索引](../../deliverables/cle_hfl_rahfl_budget_s1_20261216/OPENI_RECOVERY_REGISTRY.json)。执行 ef7d0ef329e1aa354a1d25b27dbfc8be0a95fb7f。M2 第 40 轮对 RAHFL 第 8 轮（预算利用率 99.1353%），Clean +17.525 pp、Balanced Corrupted +8.843 pp、Mixed +13.184 pp。四端 Mixed 都提高，但 ΔDSA +.061476 [+.059085, +.063692]，下界超过 +.002，单独触发 STOP，优先于四端 ΔDSA 均超过 +.020 的诊断红旗。效用保护线全部通过。

唯一任务已用完。作者确认云端已保存，导出副本待独立核验。D:/ResearchProjects/FedPRIME-D2C/rahfl_budget_s1_20261216/ 下有 returns、analysis、BUDGET_S1_JOINT_REVIEW_ZH.txt。保留 3A STOP、3B INCONCLUSIVE_HOLD、HOLD_DEV_PROVENANCE。等待作者、GPT、Gemini 讨论论文定位，不追加实验。

## 第三章 V1.1｜Seed 0 同评完成

[八模型结果](../research/status/CLE_HFL_M2_S0_DEV_RESULTS_ZH.md) · [验收证据](../../deliverables/cle_hfl_m2_s0_dev_20261216/S0_EVIDENCE.json)。执行基线 1081266253239396d3ffaed4442ccd7f3e77fd95 已推送，作者提交一次云端推理。CPU 验收与 2,000 次共享源图统计通过。同轮 M2−RAHFL 的 DSA +.039997、Clean −.600 pp、Corrupted −5.197 pp、Mixed −2.898 pp、WCCA −5.000 pp。C0 Mixed −8.820 pp，四端 DSA 均升高。S0 核心算量代理约少 79.86%，未测等预算优势，未证实系统加速。

交付 D:/ResearchProjects/FedPRIME-D2C/m2_convergence_v11_20261216/S0_JOINT_REVIEW_ZH.txt，机器结果同根 analysis/cloud_s0/。保留 HOLD_DEV_PROVENANCE 和历史判定。后续有限预算结果见上方。

## CLE-HFL｜Phase 3B 技术 PASS，科学 INCONCLUSIVE_HOLD

先读[科研当前状态](../../RESEARCH_CURRENT_STATE.md)、[正式结果](../research/status/CLE_HFL_CROSS_CLIENT_PHASE3B_RESULTS_ZH.md)及[机器索引](../../deliverables/cle_hfl_phase3b_20261214/PHASE3B_EVIDENCE_INDEX.json)。执行版 `3efc991b0511cca8b4a6e0f5784d923f7d4582cf`。保留 08dfeed 原技术 HOLD，补回两包后已验收 12 份权重、九项配对轨迹和 124,000 张次预测。D:/ResearchProjects/FedPRIME-D2C/phase3b_20261214/analysis/ 下见 accepted/ACCEPTANCE.json、formal_stats/PHASE3B_RESULTS.json。

M2−B3 DSA −.022616、Clean +3.450 pp、Mixed +3.229 pp。两路径通过，但 B3 相对 M0 的两项汇总效用触发弱对照。保留 3A STOP、HOLD_DEV_PROVENANCE。已联合评审，不重训、推送或解封。优先复用 chujiu 私有 CLE-HFL-归因B3，见[云端索引](../../deliverables/cle_hfl_phase3b_20261214/OPENI_RECOVERY_REGISTRY.json)。

[长期定位与投稿规范](../research/status/CLE_HFL_M2_RESEARCH_POSITIONING_AND_FUTURE_VALIDATION_ZH.md) · [方法总纲](../research/status/CLE_HFL_CURRENT_METHOD_OVERVIEW_ZH.md) · [三部分启动卡](../experiments/guides/OPENI_EXPERIMENT_OPERATIONS_HANDOFF_ZH.md)。完整强基线与机制比较分开，后续选择等待作者、GPT 与 Gemini 联合决策。以下均为历史快照。

## CLE-HFL｜Phase 3A Seed 1 技术验收 PASS，科学判定 STOP

三臂 V100S 统一预测 372,000 张次及本地 CPU 2,000 次共享源图 Bootstrap 已验收。C1 Clean 对严格 M0 下降 3.300 pp，触发 Gate A 止损。Gate B 两条路径与 Gate C 通过，无红旗。原判定已保留。Seed 0 未桥接，维持 HOLD_DEV_PROVENANCE。报告提交 `e85029b`。证据根 `D:/ResearchProjects/FedPRIME-D2C/phase3a_cloud_eval_20261212/`。跨工作树复用 D 盘资产，每阶段完成或中止更新状态。 [当前状态](../../RESEARCH_CURRENT_STATE.md) · [正式报告](../research/status/CLE_HFL_CROSS_CLIENT_PHASE3A_RESULTS_ZH.md) · [长期规范](../experiments/guides/OPENI_EXPERIMENT_OPERATIONS_HANDOFF_ZH.md)

## CLE-HFL｜Phase 2B 筛查 PASS，等待联合评审（exp/tf-saci）

M1/M2 各 40 轮严格训练配对验收通过。保留的八份内部 Dev 预测经独立 CPU 分块复算，冻结双路径和历史探索性 Gate A 通过。M2−M1 DSA −.006807，Clean +2.000、Mixed +1.978 pp，WCCA −3.750、CFG +8.150 pp。重启后发现 Windows 图形内核转储记录，具体黑屏原因未确认。保持历史 STOP/HOLD 与 `HOLD_DEV_PROVENANCE`，等待联合评审。 [科研当前状态](../../RESEARCH_CURRENT_STATE.md) · [正式结果](../research/status/CLE_HFL_CROSS_CLIENT_PHASE2B_RESULTS_ZH.md)

## CLE-HFL｜Phase 2A 实现及 CPU 工程验收完成（exp/tf-saci）

M1/M2 八份 Γ=.9、Partition Seed 0 缓存冻结，匹配历史 A2 RMS、±3、零和和 15 行纯 CE 回退。真实 fit 图验收、梯度与 15 项 CPU 测试通过。M2 的信号回归显示更低 Clean 泄漏及局部绑定指标减弱，训练价值待验证。Phase 1 HOLD 与历史 A6/A8 STOP 保留。

等待联合评审 M0 复用与 Phase 2B 门槛。原 A0 配置和 160 条私有首批匹配，40 轮真实公共顺序、反向与曝光证据不齐，训练 HOLD。机器凭证为主工作区 `local_runs/tf_saci_cross_client_phase2a_20261210/full_acceptance_20261210/`。 [工程验收](../research/status/CLE_HFL_CROSS_CLIENT_PHASE2A_VALIDATION_ZH.md) · [Phase 2B 草案](../research/status/CLE_HFL_CROSS_CLIENT_PHASE2B_PROTOCOL_DRAFT.md)

## 2026-12-10 CLE-HFL｜跨端探针差分 Phase 1 完成（exp/tf-saci）

两分区各四端 fit 的 16 份原 SSA OOF 精确复现。P1 真实同行差分在两分区明显减少 Clean 类别泄漏，Bound/Unbound AUROC 同时接近 0.5。错类同源定向仍可见，相对单端和置换同行的排序优势未建立，且共同支持随分区明显变化。Phase 1 科学判定 HOLD，等待联合评审。

保持 A6 STOP、A8 STOP 及原矩阵 HOLD，PEW+BER 与 A8 作为历史保底候选保存。机器结果位于主工作区 `local_runs/tf_saci_cross_client_p1_20261210/`。 [Phase 1 研究报告](../research/status/CLE_HFL_CROSS_CLIENT_SHORTCUT_IDENTIFIABILITY_PHASE1_ZH.md)

## 2026-12-10 CLE-HFL Stage 5A｜失败机制复盘第一阶段完成（exp/tf-saci）

维持 A6 STOP、A8 STOP、后续矩阵 HOLD，关闭 Static-Prop 晋级分支。原 OOF 缓存显示干净图也有类别预测性，损坏子集响应随绑定增强；逐类效用关联随训练种子变化。Seed 1 C3 的 frost DSA 超过 ERM，gaussian_noise 只回吐部分改善。可复原教师资格变化，逐教师蒸馏证据缺失。Seed 0 分类效用负交互及 DSA 区间跨零的结论保留。

只读复算完成，下一步仅待评审。机器表在主工作区 `local_runs/tf_saci_stage5a_20261208/stage5a_failure_diagnosis_20261210/`，外部候选及历史 sealed 继续封存。 [失败机制报告](../research/status/CLE_HFL_RECONSTRUCTION_STAGE5A_FAILURE_DIAGNOSIS_ZH.md)

## 2026-12-09 CLE-HFL Stage 5A｜补充验收通过，Seed 1 四臂评价完成（exp/tf-saci）

按联合评审补充合同，四臂均通过终点验收。A6/A8 云端 Float64 随机轨迹换行规范化后精确匹配，与 CPU 计划的 Float32 有效系数及补数均位级一致。原 OpenI Failed 和文本 SHA-256 失败记录保留。 [补充工程验收](../research/status/CLE_HFL_RECONSTRUCTION_STAGE5A_RECOVERY_ACCEPTANCE_ZH.md)

Seed 1 内部 Dev 四臂与源图配对区间复算完成。A8 对 A1 的 ΔDSA 为 −0.010678、Clean/Mixed +6.025/+4.917 pp，WCCA 对 A6 通过工程保护。A6 和 A8 均触发相对 A0 的 Gate A 效用保护，科学判定均为 STOP，后续矩阵 HOLD。等待 GPT、Gemini 与作者复核。机器结果在主工作区 `local_runs/tf_saci_stage5a_20261208/stage5a_recovery_dev_20261209/`。CINIC-10、历史 sealed 继续封存，维持 `HOLD_DEV_PROVENANCE`。 [Seed 1 科研结果](../research/status/CLE_HFL_RECONSTRUCTION_STAGE5A_RESULTS_ZH.md)

## 2026-12-08 CLE-HFL 重构 Stage 5A｜工程回放与启动送审（exp/tf-saci）

Stage 5A 的 Seed 0 A0/A1 等价回放和 Seed 1 A0/A1/A6/A8 四臂 CPU 预检通过。正式源码冻结在 `9d15794b12c92065750b370f966fc5646b464b96`。四臂使用统一的 Seed 1 初始化、固定 5,000 张公共成员、原私有分区、A1 冻结 learned PEW 及原 OOF。Stage 4B 的历史 Gate 原样保留。A9 待 Seed 1 的 A8 ADVANCE 后单独申请。CINIC-10 与历史 sealed 继续封存。

最终启动审查为 GO，作者批准四臂训练并选择每账号手动提交一张卡。配对入口按 `suying` A0→A6、`chujiu` A1→A8 调用冻结单臂入口并逐臂回传。远端同步、侧车挂载与首轮实测待验收。 [冻结预注册](../research/status/CLE_HFL_RECONSTRUCTION_STAGE5A_LAUNCH_PREP_ZH.md) · [Seed 0 回放](../research/status/CLE_HFL_RECONSTRUCTION_STAGE5A_SEED0_REPLAY_ZH.md) · [Seed 1 CPU 预检](../research/status/CLE_HFL_RECONSTRUCTION_STAGE5A_CPU_PREFLIGHT_ZH.md) · [启动卡](../experiments/current/STAGE5A_OPENI_LAUNCH_CARD_ZH.md)

## 2026-12-08 CLE-HFL 重构 Stage 4B｜正式验收与十臂评价完成（exp/tf-saci）

A8/A9 各 40 轮通过验收，两臂 24 份权重和全部私有批次曝光均核实，160 条首批与 MixStyle 轨迹匹配历史 A6。两臂实际平均 λ 均为 0.752694065661545。1,000 源内部 Dev 十臂评价和独立复算完成。A8 DSA/Clean/Mixed 为 `0.078596 / 49.550 / 44.610`，A9 为 `0.072950 / 48.450 / 43.891`。

两臂分别因 C2 Clean −3.100 pp、C0 Clean/Mixed −7.100/−4.797 pp 未过基础 Gate A，均未过 C/D/G，A8 对 A9 未过 F。按冻结规则保留固定 A6，结束本轮 λ 探索。报告 `docs/research/status/CLE_HFL_RECONSTRUCTION_STAGE4B_RESULTS_ZH.md`，机器结果 `local_runs/tf_saci_stage4b_20261207/stage4b_internal_dev/`。历史 sealed、外部确认和 V0.11 状态照旧。

## 2026-12-07 CLE-HFL 重构 Stage 4A-R｜OOF 跨训练分区复核完成（exp/tf-saci）

仅改变 Moderate Map2 的分区 seed 0→1，原 fit 视图逐像素重现。两分区的腐坏 ΔS 均四端、五折同向上升，排除低支持类的计分结果一致；新分区的全 fit S 排序改变，干净图仍有类别统计。数据侧为 Conditional GO，固定 A6 仍是候选。候选静态 λ 和平均干预强度对照待交叉评审。

报告见 `docs/research/status/CLE_HFL_RECONSTRUCTION_STAGE4A_REPLICATION_ZH.md`，机器文件在主工作区 `local_runs/tf_saci_stage4a_r_20261207/`。本轮未启动 OpenI/GPU 或正式外部评价。

## 2026-12-03 CLE-HFL 重构 Stage 4A｜fit 诊断与外部工程验收完成（exp/tf-saci）

同源 γ=0/.9 的四端 OOF 增益在腐坏子集均上升，干净图仍有类别信号。数据侧为 CONDITIONAL GO，先在另一匹配的 fit 分区复核。三套冻结模型的 C3 相对偏置尺度中位数均最高，在线尺度对齐暂不投 GPU。保留固定 A6 为候选。

冻结 CINIC-10 ImageNet-only 外部来源候选 1,000 张，另取互斥的 20 张完成 CPU 工程 smoke。外部候选尚无推理结果，独立性认证有限，原内部 Dev 仍为 `HOLD_DEV_PROVENANCE`。报告见 `docs/research/status/CLE_HFL_RECONSTRUCTION_STAGE4A_DIAGNOSIS_ZH.md`。机器证据位于主工作区 `local_runs/tf_saci_stage4a_20261203/`。新训练和正式外部确认待批准。

## 2026-12-03 CLE-HFL 重构 Stage 3｜八臂统一评价完成（exp/tf-saci）

SSA-PoE + Vanilla MixStyle 已实现 A6 Naive 和 A7 Aligned，源码提交 `c9edf53`。41 项聚焦测试、四架构配对训练 smoke、16 条实际偏置复算和八臂 Dev 工程 smoke 已通过。原 Gate 1 training-only 归档的 23 个成员和 Stage 2 六臂终点均已核验，可直接复用。梯度探针仅为 fit 内固定模型机制证据。

两臂 40 轮回传验收通过，20/30/40 共 24 份新权重及六臂 24 份历史终点通过哈希和严格加载。160 条首批轨迹、A4 Vanilla 干预轨迹及 A7 CUDA 偏置回放全匹配。八臂在冻结 1,000 源内部 Dev 统一评价并复算。A6 DSA/Clean/Mixed 为 `0.111415 / 49.725 / 44.509`，A7 为 `0.130348 / 50.675 / 45.198`。A6 通过 A/D，A7 仅通过 A，两臂均未通过 C。A7 对 A6 的 DSA 差 +0.018933，E 未通过。DSA 2×2 交互区间跨零。

保留 A6 固定配方候选，暂缓 A7 和 λ 强度实验。证据仍是固定 Map2、单训练种子和具有历史暴露的内部 Dev，原 `HOLD_DEV_PROVENANCE` 保留。实验报告 `docs/research/status/CLE_HFL_RECONSTRUCTION_STAGE3_RESULTS_ZH.md`，机器证据在主工作区 `local_runs/tf_saci_stage3_20261203/`。

## 2026-12-02 CLE-HFL 重构 Stage 2｜内部开发集评价完成（exp/tf-saci）

两条 OpenI 新臂 40 轮回传验收完成，20/30/40 轮共 24 份权重及 160 条配对首批轨迹已核验。六臂锁定第 40 轮后在 1,000 源内部 Dev 完成统一评价和复算。Vanilla 的 DSA/Clean/Mixed 为 `0.162615 / 52.225 / 45.908`，CC-Mix 为 `0.156496 / 50.700 / 44.758`。两条均通过 A；CC-Mix 相对 Vanilla 的 DSA 降低 0.006119，Clean/Mixed 下降 1.525/1.150 pp，未通过 B；两臂均未通过相对 PEW+BER 的 C。

单训练种子，Dev 有 844 张已知历史暴露，独立开发/确认仍为 `HOLD_DEV_PROVENANCE`。保留原始恢复包。评价器解包副本合计 596,473,920 字节，`DEV_VERIFICATION.json` 已列逐文件可回收清单。报告见 `docs/research/status/CLE_HFL_RECONSTRUCTION_STAGE2_RESULTS_2026_12_02_ZH.md`。

## 2026-12-01 CLE-HFL 重构 Stage 1 准备完成（仅 exp/tf-saci）

moderate Map2 原训练合同保持。内部 Dev 从 10,000 候选中固定抽 1,000 源（每类 100），与当前训练源隔离，已知历史暴露 844 张。原独立开发集 `HOLD_DEV_PROVENANCE` 保留。四组既有 40 轮权重通过复用核验。Vanilla MixStyle 与类别均衡供体 CC-Mix 两臂通过四架构 CPU 配对 smoke，六臂 Dev 入口通过工程 smoke。BER 与特征扰动的 fit-only 诊断已归档。

Stage 2 待批准新增两条 40 轮 GPU 任务，四条历史臂直接复用。冻结协议、回传、启动和评价见 `docs/research/status/CLE_HFL_RECONSTRUCTION_STAGE1_ZH.md`。本轮未启动 GPU 训练，SSA 历史 Pilot 判定保留，PS-PID 暂缓。

## 2026-11-29 TF-SACI Gate 1-Pilot 统一评价完成（仅 exp/tf-saci）

OpenI `6daf5dc` 两臂 40 轮验收、20/30/40 轮权重和 160 条首 batch 配对通过。四臂第 40 轮权重先冻结，再完成统一 sealed 评价和复算。PoE 的 DSA/Clean/Mixed 为 `0.132736 / 49.850 / 44.109`，CE-anchor 为 `0.150941 / 50.950 / 44.807`。两臂均通过 Clean、Mixed 目标，均超过 DSA 上限 `0.090024`。两臂 DSA 各有 4/4 客户端低于 ERM、高于 PEW+BER。CE-anchor 提高汇总效用，同时相对 PoE 增加 DSA `0.018205`。完整指标、成本和产物见 `experiments/tf_saci/GATE1_PILOT_RESULTS_2026_11_25_ZH.md`。

证据限于固定 map2、训练 seed 0 的探索性 Pilot。原 Gate 1 开发集仍为 `HOLD_DEV_PROVENANCE`。阶段结果已归档，下一决策是是否另立独立开发与确认协议。CC-Mix、PS-PID 关闭，原 Pilot 方案和 V0.11 保留。

## 2026-11-24 TF-SACI Gate 1 开发集来源审计（仅 exp/tf-saci）

10,000 个候选 CIFAR-10 train ID 与当前 fit/audit 无交集，但至少 8,363 个在已核验历史实验中出现，其余 1,637 个无法证明独立。状态 `HOLD_DEV_PROVENANCE`。独立开发集和 lambda 待冻结，Gate 1 未启动。候选外部开发资产、原协议配对、CE-anchor、选参和 Go/No-Go 门槛见 `experiments/tf_saci/GATE1_DEV_AUDIT_2026_11_24_ZH.md` 与 `experiments/tf_saci/gate1_protocol.json`。现有 runner 会构造正式测试 loader 并每轮评估，Gate 1 需要在候选训练和选参阶段隔离该路径。V0.11 不改。

## 2026-11-23 TF-SACI 候选方法（仅 exp/tf-saci）

SSA Gate 0 已完成，两次 CPU 运行的 16 份 OOF 缓存逐字节一致。主描述符在同源损坏 fit 子集的平衡准确率从 25.97% 到 56.14%，干净 fit 子集仍为 29.42%–33.44%，四端均触发语义警示。下一步先验明独立开发集，再决定是否进入 SSA-PoE / CE-anchor 的匹配 Gate 1。CC-Mix、PS-PID 未启动，V0.11 继续作为论文底本。

分支实验入口和边界见 `experiments/tf_saci/README.md`，结果见 `experiments/tf_saci/RESULTS_2026_11_23_ZH.md`。源图级缓存留在原工作区的 `local_runs/tf_saci_gate0_verified_20261123/`。

## 2026-11-23 恢复 CLE-HFL 主线，准备重构方法部分

当前任务回到 CLE-HFL 小论文。方法重构的范围待作者明确，可能涉及论文组织、PEW+BER 算法设计或实现。论文底本和事实来源分开索引，便于换窗口或压缩上下文后恢复。大论文备选方向的讨论和预检保留在下文。

- 论文底本为 V0.11。主文件在 `deliverables/cle_hfl_latex_v0_11_20261028/source/main.tex`，方法文件在同目录的 `sections/method.tex`，按 Problem Setup、Paired Diagnosis and Identification、Taxonomy-Assisted Local Mitigation 组织。网页审稿交接在 `deliverables/cle_hfl_full_paper_web_handoff_20261031/`。该包先于 11 月 8 日 Axis II 最终结果，使用时需同时核对下文结果报告。
- 已有证据链包括 strong CLE 的 paired counterfactual 与 DSA、本地优先形成的 HFL-vs-Local 归因、独立机制协议与主评价协议、粗粒度 PEW+BER 的匹配评估和效用边界。PEW 使用公共合成损坏族标签，私有样本得到伪环境，BER 做类别内环境支持平衡。DSA 在具体损坏算子层评价。区分训练期分组与评价粒度，保留 DSA 识别理论、代理不可识别结果和 BER 的条件界。
- 复用结论时区分 Axis I 固定 map2 的四臂三训练种子（40 轮，每轮每端最多 16 个私有 batch）与 Axis II 主评价八行（seed 0，报告见下文）。匹配 AsymHFL 对照支持 PEW+BER 降低 DSA，同时记录性能代价。完整 RAHFL 在该 Axis II 协议下的 DSA 更低、Mixed 更高。
- 研究证据、理论、五图版本及论文交接入口见 `docs/README_ZH.md`。复用历史方法前核对相应 verdict，包括 CVRS 及其他冻结的负结果。若重构涉及改算法，先写清目标、假设、可观测量、与已有方法的差异、最小证伪对照及成本，再由作者确认。

## 2026-11-10 学位论文备选 B｜Kaggle 八臂预检已验收

普通图像损坏下固定目标客户端与全系统损坏量，比较 RAHFL-Local、均匀、集中 A、集中 B，训练种子 0/1。
Kaggle 第 8/12 轮均完整，预测复算与配对核验通过。均匀获益且集中受损的 ±1.0 pp 预检门槛未达成；
第 12 轮集中对均匀的差异随 seed 反向。单轮公共协作前后变化混合公共前向状态与蒸馏，未完成归因。
作者确认收住该候选，追加训练和方法开发停止。详见
`docs/research/status/HFL_PEER_CORRUPTION_KAGGLE_RESULTS_2026_11_10_ZH.md`。
作者否决预算受限的客户端图像恢复。新选题继续查重，训练端短时损坏后的协作恢复仅为待审候选。

## 2026-11-09 学位论文开题备选 A 归档

12月10日开题。作者优先探索与小论文同属图像损坏与模型异构联邦学习、但独立于CLE的新问题。
备选A保留五章规划，小论文为第3章，第4章新增同边际强弱训练 × 参考/换绑测试的配对对照。
已有四客户端元数据、64对图像渲染和缓存预检；严格两臂训练尚未运行。
规划和验收清单：`docs/research/status/HFL_CORRUPTION_THESIS_BACKUP_PLAN_2026_11_09_ZH.md`。

## 2026-11-08 Axis II RAHFL 补分析通过，八行齐全

OpenI原任务40轮训练及四权重回传完整，分析中停止。用原checkpoint和经核对的输入在本机RTX3050补评估
约86秒。8行seed-0协议、160条首batch标签及预测缓存核对通过。第6行DSA/Grid/Clean/Corrupt/Mixed =
`0.074984 / 45.882 / 51.225 / 45.277 / 48.251`。RAHFL的DSA低于AugHFL和AsymHFL+PEW+BER，
Mixed最高。匹配AsymHFL两臂仍支持PEW+BER降低DSA，同时Mixed有代价。原V0.11待集中回填。
完整八行和恢复依据：`docs/research/status/CLE_AXIS2_RAHFL_RECOVERY_2026_11_08_ZH.md`。

## 2026-11-08 Axis II AugHFL Formal 通过验收

主评价八行表现已验收7/8行。AugHFL仅training seed 0，40轮 × 64本地batch，输入/源码身份及
与已有六行的160条首batch标签记录匹配。第5行DSA/Grid/Clean/Corrupt/Mixed =
`0.084157 / 44.765 / 50.500 / 43.808 / 47.154`，DSA和Grid已从缓存复算。
AugHFL比AsymHFL+PEW+BER的DSA低0.005867、Mixed高5.593pp，属于固定seed跨方法比较。
训练23h12m57s、分析1h19m17s，按此前费率合计约147.22积分。OpenI日志确认20/30/40轮回传。
报告：`docs/research/status/CLE_AXIS2_AUGHFL_FORMAL_2026_11_08_ZH.md`。
RAHFL平台状态STOPPED但页面显示40轮progress包与训练恢复包，待用户下载后审计并本机补分析。

## 2026-11-07 修复 OpenI 无 Git 元数据时的鲁棒基线启动失败

首次AugHFL使用823af64，依赖安装后因容器内无 `.git`，`git rev-parse HEAD` 退出128。日志未进入训练。
改用所运行源码、配置和第三方实现的SHA256指纹，续训拒绝源码不匹配。23项本地检查通过，含无Git导出
目录启动及两臂中断恢复对照。重开使用修复版，原数据、shard与参数沿用。真实平台20轮上传仍待确认。

## 2026-11-07 两条鲁棒基线的中途回传与续训已完成本地验证

用户确认固定在20/30/40轮回传，训练前先上传身份记录。新增仅对AugHFL/RAHFL单臂Formal启用的
完整状态快照与恢复，输入/代码/环境身份冲突拒绝续训。原训练结束后、分析前的recovery与正式包保留。
22项CPU聚焦检查通过，两方法实际通信/本地目标的小模型smoke中连续/带快照/中断恢复的最终权重、
指标和trace一致。OpenI真实中途上传尚待首次任务验证。实现提交d51e438已按用户授权推送并核对远端。
用户准备使用两号各160积分，启动与恢复卡：`docs/experiments/current/CLE_ROBUST_ROUND_RECOVERY_OPENI_2026_11_07_ZH.md`。
下一步由用户分别启动AugHFL与RAHFL单臂Formal并保留实际commit。第20轮前只有身份回执，未完成上传的进度
仍可能随平台硬停丢失。续跑所需的是progress包，不能把旧纯权重recovery称为完整续训状态。

## 2026-11-07 Axis II FedDF Formal 通过验收

主评价八行表现在完成 6/8 行，AugHFL 和 RAHFL 待补。FedDF map2、seed 0、40 轮 × 64 本地
batches 协议、40 轮记录、四权重及双包一致性已核验。与已有五行的 160 个首 batch 哈希全部一致，
六行 DSA 和 grid accuracy 已用预测缓存复算。第 4 行 DSA/Grid/Clean/Corrupt/Mixed =
`0.149599 / 40.557 / 53.250 / 40.057 / 46.653`。训练 5h20m56s，分析 1m59s，
按此前 V100 费率折算约 32.29 积分（账单另核）。FedDF 的实测不用于外推两条鲁棒基线。
报告与可填表行：`docs/research/status/CLE_AXIS2_FEDDF_FORMAL_2026_11_07_ZH.md`。

## 2026-11-05 已完成Axis I预算历史已澄清

已局部读取9月13/22/28日记忆、实际40×16合同及10月15日保留M1决策。40是联邦轮次，
每轮每client最多16个batch，每batch64；不是40个完整epoch。历史map2 fit计数为
8498/8500/8499/8497，满预算每方法每seed163840私有图次，约4.82个等效fit遍历。
9月28日提出充分训练复验；10月15日保留原结果为固定预算机制证据、昂贵复验降为可选。
新说明：`docs/research/status/CLE_AXIS1_FROZEN_BUDGET_HISTORY_2026_11_05_ZH.md`。
旧四臂与JTT补充应锚定原合同；不混入后来的64-batch默认。无训练、无实验代码修改。

## 2026-11-04 JTT与冻结Axis I公平性审计完成，旧入口暂不可启动

用户仅授权审计。已检查12个实际四臂配置、三seed配对trace、旧JTT runner/入口/损失及原论文。
发现当前通用runner已变40×64，而已完成四臂是40×16；JTT补充必须锚定冻结配置。
旧JTT默认原map/seed0、两阶段均40轮，batch自归一化一般不等于全数据重采样目标，
且没有阶段性checkpoint回传、分析仍CUDA-only。fit-only mask索引与重新初始化路径通过核验。
CPU数值反例和mock索引审计已保存，现有五项局部测试通过；没有修改训练代码或启动训练。
报告：`docs/research/status/CLE_JTT_FAIRNESS_AUDIT_2026_11_04_ZH.md`；配套MATCHED_PROTOCOL_DRAFT同目录。
机器证据及网页增量：`deliverables/cle_jtt_fairness_audit_20261104/`。旧12轮适配结果不能推广为JTT本体无效。
候选方案：同map2/seed、最终40×16，独立早期识别与固定错误集重采样；12+40/lambda20仅草案，
不声称同总算力。下一步需独立入口实现/恢复保护/小型smoke/benchmark后才可讨论Formal。

## 2026-11-04 主评价八行表剩余三行启动卡已核验

用户选择可先后移CIFAR-100，询问八行表剩余FedDF/AugHFL/RAHFL的完整启动设置。
三项共用现有893421220-byte主评价包及`openi_cle_v2_moderate_entry.py`，只换单臂shard；
表已完成5/8行，旧机制FedDF A/B不能抵本表待跑行。11项配置/回传聚焦检查再次通过；输入
SHA256重新核验一致。GitHub main只读确认`32f4050`，实验代码与当前本地一致，无需推送论文。
完整卡：`docs/experiments/current/CLE_MAIN_AXIS2_REMAINING_THREE_OPENI_2026_11_04_ZH.md`。
FedDF按约100积分保守规划，AugHFL/RAHFL建议单号110--120、优先120积分；不保证刚100够。
三个`outputs/openi_downloads/main_axis2_*_formal_s0_20261104/`目录已创建。
本轮只准备说明、核验和目录，没有创建OpenI任务或运行训练。下一步由用户选择预算合适的单臂。

## 2026-10-31 V0.11网页端写作审稿包已准备

用户继续签到积累OpenI积分，当前先审表达与论证，不新增付费训练、不改论文。
新完整交接/事实锁/两阶段提示词/PDF及源码原字节副本/五图独立候选集中在：
`deliverables/cle_hfl_full_paper_web_handoff_20261031/`，README给出最小上传集合。
包名`CLE_HFL_WEB_REVIEW_V0_11_20261031.zip`，大小1582107 bytes，ZIP条目哈希核验通过；
引用审计仍继承10月14日，未冒称本轮重核全部文献。V0.11及旧包未修改；新图尚未接入PDF。
先让网页端给原句/位置/理由/最小建议，不输出AI生成概率，不自动全文humanize。
返回目录已创建：`local_runs/paper_web_review_returns/v0_11_20261031/`。
下一步收到网页意见后核验科学事实，再选两个小节局部修改；CIFAR-100 benchmark仍待启动授权。

## 2026-10-30 图3—5修订完成，五图候选等待作者确认

续完昨日图3并完成图4/5；当前候选为工作区`figures/`中的
`fig_local_first_multiseed_v2`、`fig_objective_tradeoff_v3`、`fig_dose_response_v4`。
三图与TikZ图1/2 v7统一衬线字体及克制配色；保留所有种子/效用端点，移除大标题、
强调环和重复统计条。独立复算、来源/产物hash、旧版完整性通过；三张原尺寸与通栏校样
均已实际查看，无重叠/裁切。源码、CSV/JSON与PDF/SVG/PNG完整留存。
恢复：`deliverables/cle_hfl_figures_v1_20261028/README_ZH.md`及
`REFINED_DATA_FIGURES_REVIEW_20261030_ZH.md`，版本历史见`FIGURE_VERSION_LOG.md`。
V0.11及旧图未替换。下一步作者确认五图风格，再决定接入新论文快照；不启动训练。

## 2026-10-30 图1/2已完成TikZ修订候选，等待作者看图

已实际查看RAHFL Fig.3、AugHFL Fig.3与FCCL Fig.2，按计算路径重绘图2/图1。
新候选在`deliverables/cle_hfl_figures_v1_20261028/figures/`：
`tikz_pew_ber_execution_v7`、`tikz_cle_paired_dsa_v7`，均有TEX/PDF/PNG/SVG/JSON。
图2明确PEW分组与任务loss并行汇合为BER风险、梯度回到任务模型，公共预测通信另列；
图1减少标签墙并保留真实binding与paired图像。所有10张PDF嵌图像素与来源一致，显示宽高比
为1.000，无旋转或镜像；两图静态检查0 CRITICAL，原尺寸及通栏缩放均已实际查看。
参考依据、复现和修复历史：工作区`REFERENCE_REDRAW_REVIEW_20261030_ZH.md`；
`FIGURE_REVISION_PLAN_20261030.md`是本次有界清单。旧图、失败中间版、V0.11均未覆盖。
下一步作者确认新图风格，再修图3—5的标题/标记等细节；尚未接入新论文快照，不启动训练。

### 前置重新审查结论（已据此修图）

用户反馈配图仍有模板感和疑似倾斜。已重新打开五张原图及图2页内效果；定量确认图2公共
缩略图被横向拉宽约20%、图1paired图约2.8%压窄，未发现显式旋转操作。图2还存在
“BER→模型”易被误读为输入预处理的问题，应改为任务模型loss与伪环境分支汇合为BER risk，
并明确公共输入上的通信接口。图3—5重点收敛标题/重复说明/过强强调，不改数据。
详细审查：`deliverables/cle_hfl_figures_v1_20261028/VISUAL_REAUDIT_20261030_ZH.md`；
几何JSON与复核脚本同目录。上一轮未裁切检查不足以作为最终视觉通过结论。
该次审查未改图；随后已完成上面的新候选，V0.11仍保留原样。
清理旧文件是已完成旁支，压缩上下文时只留完成状态；科研绘图仍是主线，不新增训练。

## 2026-10-28 五图已接入独立V0.11并完成版面检查

当前绘图工作区为`deliverables/cle_hfl_figures_v1_20261028/`，V0.10保持不变。
选定图1为`fig_cle_paired_dsa_v4`，图2为`fig_pew_ber_execution_v3`，图3为
`fig_local_first_multiseed_v1`；图4新增`fig_objective_tradeoff_v2`（四臂×三seed），
图5新增`fig_dose_response_v3`（主评价剂量响应+六种效用差分）。均保留源码及PDF/SVG/PNG。
图3/4/5数值与冻结汇总交叉校验通过，来源/环境写入JSON；图4/5逐版附CSV和源码快照。
图1明确C=1及合法DSA target，图2与实现一致展示六种粗伪环境。旧图/中间版本全部保留。
V0.11源码：`deliverables/cle_hfl_latex_v0_11_20261028/source/main.tex`。
该目录上一层含PDF、Overleaf ZIP、`PDF_QA_ZH.md`和`RELEASE_AUDIT.json`。
五图在第4/6/8/9/10页；内置/本地编译成功，16页已渲染目视检查，无超宽和未定义引用。
原结果表内容、公式集合、引用键及未参与接入的章节均核验不变；未新增实验。

绘图环境：`D:\ResearchTools\envs\paper-figures\Scripts\python.exe`。
恢复入口：工作区`README_ZH.md`、`PAPER_PLAN.md`、`FIGURE_VERSION_LOG.md`，
图4/5数据与复现见`FIGURES_4_5_REVIEW_ZH.md`。下一步由作者查看V0.11页内效果，再按目标
会议处理页数和浮动表；当前内部稿仍有pending表，末页单独为成本表，不能称最终投稿排版。
候选仅本地留存/提交，push仍需用户明确要求。

## 2026-10-27 论文协议命名收敛为机制协议与主评价协议

从V0.9不可变快照派生V0.10。论文可见叙事不再反复使用`moderate protocol`，统一为：

```text
mechanism protocol        alpha=.5, rho=1, gamma=.9
                          用于问题存在、paired DSA、local-first与Axis I机制比较
main evaluation protocol  alpha=1, rho=.5, gamma={0,.5,.9}
                          用于剂量响应、DSA--utility权衡与Axis II领域比较
```

两者参数差异只在实验设置中集中说明；后文使用固定简称。主评价协议不是为了事后“降低难度”，
而是通过固定clean--corrupted mixture同时测量shortcut与任务效用。历史脚本、结果目录和归档文件名
中的`strong`/`moderate`工程标识保持不变。当前论文入口与网页端交接为：

```text
deliverables/cle_hfl_latex_v0_10_20261027/source/main.tex
deliverables/cle_hfl_full_paper_web_handoff_20261027/CLE_HFL_FULL_PAPER_WEB_HANDOFF_ZH.md
```

## 2026-10-26 Local-first三训练种子完成并回填V0.9

CLE-v2固定`seed0_split0`、12轮x16 local batches的HFL/Local × gamma0/.9 factorial现已完成
training seeds 0/1/2。三个seed的`Delta_HFL`为`0.119889/0.123717/0.124638`，
`Delta_Local`为`0.107960/0.127287/0.131210`，`Delta_comm`为
`0.011929/-0.003570/-0.006573`。均值加样本标准差分别为
`0.122748+/-0.002518`、`0.122152+/-0.012446`、`0.000596+/-0.009929`。

方向性shortcut、binding-specificity与local-first机制门槛在3/3 seed中复现；Seed 0/1通过完整
预注册门槛，Seed 2的strong-CLE HFL grid accuracy为`19.0683%`，低于20%学习下限，因此完整
verdict为`INCONCLUSIVE_UNDERTRAINED`。论文必须写成“2 GO、1 undertrained sensitivity”，
不得声称三seed完整门槛全过，也不得丢弃Seed 2。

Seed 1/2实测总时长分别约8.750/8.778 V100小时，合计约105.17积分，显著超过原预算。正式汇总：

```text
deliverables/cle_v2_local_first_multiseed_20261026/RESULT_SUMMARY_ZH.md
deliverables/cle_v2_local_first_multiseed_20261026/PAPER_TABLE.csv
deliverables/cle_v2_local_first_multiseed_20261026/ARTIFACT_MANIFEST.csv
```

已从V0.8不可变快照派生V0.9，回填三seed表、Abstract/Introduction/Method/Discussion/Conclusion，
并将seed-0堆叠图替换为三seed effect/communication图。当前写作入口：

```text
deliverables/cle_hfl_latex_v0_9_20261026/source/main.tex
deliverables/cle_hfl_full_paper_web_handoff_20261026/CLE_HFL_FULL_PAPER_WEB_HANDOFF_ZH.md
```

V0.9已通过桌面内置LaTeX编译。按DSA主终点收敛后的有效Overleaf包为
`deliverables/cle_hfl_latex_v0_9_20261026/CLE_HFL_LATEX_V0_9_DSA_PRIMARY_OVERLEAF_20261026.zip`，
大小`908032` bytes，SHA256=`D9B2FDEF2C9837A09BBE2D9A2946357CA853E351CFAC89C211B2B2FB49DF75F3`；
ZIP根目录`main.tex`及路径结构已验证。仍需用户侧Overleaf PDF逐页视觉终检。
论文正文只报告3/3 DSA机制门槛复现；辅助20%学习下限仍保留在内部正式审计报告中，不占正文叙事。

下一科学优先级仍是第二private dataset benchmark与bounded taxonomy stress；尚未授权新付费任务。

### 冻结的剩余实验优先级

```text
P1 投稿优先：CIFAR-100第二private task
   当前：输入/入口/审计完成，benchmark与Formal未跑
   顺序：seed-0 benchmark -> 审计成本/学习水平 -> 用户授权后才可Formal

P2 投稿优先：bounded taxonomy stress
   当前：未冻结最终协议、未运行
   默认：先做checkpoint复用的evaluation-only coverage stress，不直接重训

P3 条件性：moderate Axis II剩余3行
   FedDF-fidelity / AugHFL / RAHFL均未完成moderate Formal
   只有最终正文保留完整8行表时才必须补；否则删除pending行
   算力优先级：RAHFL > AugHFL > FedDF

P4 可选：FedMD四目标复现、JTT Formal、EIIL联邦适配、更多partition/map/seed
   不阻塞当前成稿；只有正文作对应直接胜负主张时才升级
```

明确不再运行：local-first更多seed/40轮扩展、operator-level PEW、新BER模块、昂贵strong
full-budget Axis I复验。用户当前转入科研配图阶段，不应因画图而重启方法扩展。

## 2026-10-25 Moderate Axis II与剂量响应Formal完成

四个OpenI单臂Formal已完整回传并通过包、配置、40轮预算、四客户端checkpoint、batch pairing、
prediction-cache和正式分析审计。固定协议为`alpha=1.0, rho=.5, map2, partition seed0,
training seed0, 40轮x64 local batches`。输入仍为`893421220` bytes、SHA256
`DEA800EC1465C45037E74E4B948DFB8D778F1354E8522B551438C6A515C9E588`。

ERM剂量响应为：

```text
gamma=0.0  DSA=-0.000730  shuffled-null p=.546454
gamma=0.5  DSA= 0.039679  shuffled-null p=.000999
gamma=0.9  DSA= 0.184514  shuffled-null p=.000999
```

相邻gamma增量的5,000次source-paired bootstrap CI均严格大于零，支持seed-0受控单调剂量响应。
在完全匹配的gamma=.9 AsymHFL两臂中，PEW+BER把DSA从`0.184514`降至`0.090024`，绝对下降
`0.094490`、相对下降`51.21%`，4/4客户端同向；control-minus-method的source-bootstrap CI95
为`[0.091877,0.097081]`。Grid/Corrupt/Seen/Unseen accuracy分别变化`+0.967/+0.765/
+0.920/+0.337`个百分点，但Clean与rho=.5 Mixed下降`4.350/1.793`个百分点。因此结论是
“显著抑制CLE、效用有非均匀代价”，不是无损或通用插件。

完整报告与论文表：

```text
deliverables/cle_v2_moderate_axis2_dose_formal_seed0_20261025/RESULT_SUMMARY_ZH.md
deliverables/cle_v2_moderate_axis2_dose_formal_seed0_20261025/PAPER_TABLE.csv
deliverables/cle_v2_moderate_axis2_dose_formal_seed0_20261025/ARTIFACT_MANIFEST.csv
```

V0.8已由V0.7-writing派生并回填dose表和Axis II两条AsymHFL行；Axis II当前完成5/8行，
FedDF/AugHFL/RAHFL仍为pending。完整网页端交接也已同步到2026-10-25。当前写作入口与交接为：

```text
deliverables/cle_hfl_latex_v0_8_20261025/source/main.tex
deliverables/cle_hfl_full_paper_web_handoff_20261025/CLE_HFL_FULL_PAPER_WEB_HANDOFF_ZH.md
```

V0.8 Overleaf包为
`deliverables/cle_hfl_latex_v0_8_20261025/CLE_HFL_LATEX_V0_8_MODERATE_FORMAL_OVERLEAF_20261025.zip`，
大小`917759` bytes，SHA256=`D873E08C81E7FECF7F75E0F1503BC45CF6FB4EF06153DF016D5AD0FF3879ACBF`；
ZIP根目录与内置LaTeX编译均已验证。用户回传V0.8 PDF的目标目录已预建为
`local_runs/paper_compiled_returns/v0_8_20261025/`。

下一付费优先级是P3 local-first多seed、P4第二private dataset与P5 bounded taxonomy stress；
不得把本次source bootstrap写成training-seed稳定性。

2026-10-25已完成P3工程准备：确认seed-0正式证据为12轮x16 local batches而非full-fit；新增
`scripts/openi_cle_v2_local_first_multiseed_entry.py`，只运行pending seeds 1/2并逐seed先上传
checkpoint-bearing recovery包。10项聚焦测试与seed1四臂本地真实smoke通过。按seed-0实测，
新增两seed预计约53--60积分，建议安全余额65积分；尚未push或启动付费Formal。完整指南：
`docs/experiments/current/CLE_V2_LOCAL_FIRST_MULTISEED_OPENI_2026_10_25_ZH.md`。

## 2026-10-25 三账号实验恢复前安全复核完成

用户报告三个OpenI账号各约100积分，明确准备恢复实验。下一批仍按10月15日优先级：账号A
`asymhfl_erm`、账号B`asymhfl_pew_ber`、账号C`erm_g00`，均为moderate map2、seed0、40轮
x64 batches单臂Formal；`erm_g05`等待前三项结果和余额后再启动。历史实测推翻了4小时乐观
外推，当前按约9--13小时/54--78积分每臂规划；100积分约16.7个V100小时，仍须在创建页核对
实际费率与任务时限。

moderate入口提交`d8974be`已补齐Formal单arm限制、缺失c2net/output_path时训练前fail-closed、
以及训练/分析失败在回传现有recovery/status后保持非零退出；入口与runner共11项聚焦测试通过。
moderate输入本地复核仍为`893421220` bytes、SHA256
`DEA800EC1465C45037E74E4B948DFB8D778F1354E8522B551438C6A515C9E588`，复用已上传公开数据集，
不需重新上传。三个任务下载目录已预建于`outputs/openi_downloads/`。

提交`d8974be`尚未推送，因此当前**还不能创建OpenI任务**。需要用户明确要求push后，才能给出
以远端实际commit为准的最终三张启动卡并开始任务。

## 2026-10-17 独立OpenI数据集上传Skill已安装

`openi-dataset-upload`已安装到`C:\Users\asus\.codex\skills\openi-dataset-upload`；完整指南为
`docs/experiments/guides/OPENI_DATASET_UPLOAD_GUIDE_ZH.md`，源码位于
`deliverables/openi_dataset_upload_skill_20261017/openi-dataset-upload/`。覆盖网页先建集、名称与
repo_id、手动/CLI、Token复用、上传卡和分级验收；记录3.0.1失败登录可能回显Token的实际边界。
用户补充默认按单文件500MB分流：不超过500MB（含）网页手动，超过500MB用CLI，已同步安装版。
14项生成器检查及PowerShell语法/字面路径核验通过，Skill校验通过，安装8文件hash与源码一致。
未创建远端数据集、读取Token明文、登录或上传，也未启动实验；科学优先级保持不变。

## 2026-10-17 Kaggle跨项目Skill已获确认并安装

用户已在审阅默认网页Notebook拉仓库的设计后明确确认安装，现已安装到
`C:\Users\asus\.codex\skills\kaggle-experiments`。设计与安装记录为
`docs/experiments/guides/KAGGLE_EXPERIMENT_SKILL_DESIGN_ZH.md`；可维护源码位于
`deliverables/kaggle_experiments_skill_design_20261017/kaggle-experiments/`，包含七份操作/官方
来源文档、Notebook骨架与本地生成器。
用户补充默认网页新建Notebook，粘贴代码后按仓库地址自行拉项目，不要求生成/上传.ipynb；
交付已改为可复制代码单元，.ipynb和CLI仅为可选路线。区分30小时预算与账号实际quota、
T4×2与单卡使用、working写盘与已保存版本Output，明确Save & Run All会新会话重跑。
安装13文件SHA256与源码一致，Skill校验通过，安装后生成器验证默认只生成可复制代码单元。
未登录Kaggle、上传Notebook或启动GPU；FedPRIME科学优先级和OpenI入口状态不变。

## 2026-10-17 通用OpenI实验Skill已创建并安装

`openi-experiments`已安装到`C:\Users\asus\.codex\skills\openi-experiments`，可通过自然语言
“我要在OpenI跑实验”或`$openi-experiments`调用。源码位于
`deliverables/openi_experiments_skill_20261017/openi-experiments/`，含通用启动卡、c2net回传合同、
Windows上传背景、原项目隔离示例和显式文件hash清单工具。Skill格式、引用与自动发现元数据校验
通过；清单工具8项场景验证通过，安装7文件SHA256与源码一致。仅创建/安装Skill，没有推送、
上传数据或启动实验；本项目科学优先级与moderate入口待复核状态不变。

## 2026-10-17 OpenI跨窗口完整操作交接已集中

新入口：`docs/experiments/guides/OPENI_EXPERIMENT_OPERATIONS_HANDOFF_ZH.md`，集中本机CLI、
凭据位置（无Token）、输入包/哈希、容器c2net、单臂参数、恢复包与下载、资源边界和完整启动卡。
两种输入包本地bytes/SHA256再次匹配；未重传或启动实验。指南明确Axis I已有上传上下文启动前
保护，moderate仍需Formal前失败安全复核，不能把整个shard恢复包误当逐臂上传。当前科学优先级
保持下节10月15日决策，Axis I高预算复验不恢复为默认必做项。

## 2026-10-15 待补实验优先级已收敛

V0.7-writing中的13处`[EVIDENCE NEEDED]`已归并为8类独立缺口。现有Axis I M1已经是40轮、
四臂、training seeds 0/1/2的matched Formal，因此后来中断的昂贵full-local-budget复验降为可选
耐久性检查，不再默认作为投稿前必须项。JTT Formal与完整八行Axis II也不再作为强制前置条件；
可通过删除未主张的pending行和缩减领域表保持诚实。

当前付费优先顺序：先补moderate `AsymHFL--ERM`与`AsymHFL+PEW+BER`成对锚点；复用两条
`gamma=.9`结果，只新增ERM `gamma=0/.5`完成剂量响应；若认真冲CCF-B，再补local-first三seed、
第二private dataset三seed、一个bounded taxonomy stress，以及按预算选择FedDF或RAHFL领域锚点。
完整决策见`docs/experiments/current/CLE_HFL_PENDING_EXPERIMENT_PRIORITY_2026_10_15_ZH.md`。

本轮只整理优先级，没有授权或启动任何付费、Formal或多种子实验，也尚未删除论文红色标记。

## 2026-10-14 V0.7-writing V4真实编译与逐页审计通过

用户已在Overleaf成功上传V4兼容包并回传15页PDF：
`local_runs/paper_compiled_returns/v0_7_writing_v4/CLE_HFL_LATEX_V0_7_WRITING_V4_OVERLEAF_COMPAT_20261014.pdf`，
大小`779291` bytes，SHA256=`9C5FD8F3FBADC500D901FEFC9102758CEB57B14CEDCB38A6504C4E94D631FDFE`。
15/15页逐页视觉检查通过；无空白页、无文本越界、无表图裁切，`??`、`[?]`、未解析引用和交叉
引用均为0。五张科研图均在最终PDF中清晰可读。详细审计：
`deliverables/cle_hfl_latex_v0_7_writing_20261014/PDF_QA_V4_ZH.md`。

当前稿仍使用通用双栏模板并保留13处红色`[EVIDENCE NEEDED]`，因此状态是“内部写作稿编译与
版面通过”，不是“投稿净稿完成”。原始冻结V0.7未被修改；唯一继续写作入口仍是
`deliverables/cle_hfl_latex_v0_7_writing_20261014/source/`。

## 2026-10-14 V3上传失败已定位并生成V4兼容包

Overleaf截图确认V3上传失败。本地检查发现V3虽然通过ZIP完整性测试，但`tar -a`把所有条目写成
`./main.tex`等带前缀路径，根目录不存在严格的`main.tex`。现已使用标准`.NET ZipArchive`
重新生成只含编译必需文件的V4包：28个条目，`main.tex`在根目录，路径统一使用`/`，无`./`
前缀、无反斜杠、`testzip=None`。V4路径为
`deliverables/cle_hfl_latex_v0_7_writing_20261014/CLE_HFL_LATEX_V0_7_WRITING_V4_OVERLEAF_COMPAT_20261014.zip`，
大小`306306` bytes，SHA256=`160C2162645E20A5C73FDB489936B350535433611A9AC23E15396D304501FA4B`。
V3及更早writing包禁止继续上传。Overleaf编译PDF回传目录已预建为
`local_runs/paper_compiled_returns/v0_7_writing_v4/`。

## 2026-10-14 V0.7-writing第二轮图表、实验骨架与源码审计完成

冻结V0.7仍保持不变；所有本轮修改只发生在
`deliverables/cle_hfl_latex_v0_7_writing_20261014/source/`。五张旧式/占位视觉已统一为可复现的
学术图（证据链、DSA与proxy边界、local-first归因、Axis-I双端点和双协议职责），并提供
PDF/SVG/PNG与生成脚本。实验章节新增RQ1--RQ7表，明确每个研究问题的主要端点和完成状态；
moderate Axis II仍只有3/8行完成，所有缺口继续显式标红。

第二轮语言审计已去除模板化转折和重复总结；20个引用键已按一手来源核对，反事实医学论文届次
已修正。源码静态审计结果：20/20引用键、21/21 input、5/5正文图、18个唯一标签和6个交叉引用
均完整，环境配对无异常；五张PDF均为单页并完成目视检查。由于本机没有LaTeX编译器，尚需
Overleaf真实编译和逐页版面终检，不能把静态检查写成“已成功编译”。

当前唯一writing上传包以本文件顶部V4兼容包记录为准。旧writing包仅作历史快照。

## 2026-10-14 V0.7-writing第一轮论证与证据审计完成

冻结V0.7源码与`UPDATED_OVERLEAF_20261014.zip`保持不变。独立写作版位于
`deliverables/cle_hfl_latex_v0_7_writing_20261014/source/`，已完成Abstract、Introduction、
Related Work、Method关键边界、Experiments、Discussion和Conclusion的第一轮改写，并新增
`CLAIM_EVIDENCE_AUDIT_ZH.md`与`REVISION_LOG_ZH.md`。改写统一采用“CLE-HFL问题—paired DSA
诊断—local-first归因—taxonomy-assisted PEW+BER缓解—边界验证”的四贡献结构，不再把PEW
单独包装为taxonomy-free创新或把PEW+BER写成通用无损插件。

moderate Axis II已将Local/FedMD/FedProto三行Formal写入工作稿；其余五行、submission-budget
Axis I、local-first seeds 1/2、第二private dataset和bounded taxonomy stress继续明确标为pending。
静态审计确认20个引用键均存在、8个主文件input均存在、2张图片均存在；本机无`pdflatex`，仍需
Overleaf编译与PDF视觉终检。新结果到达前不得直接改Abstract结论或把pending表当成Formal证据。
Overleaf工作包为`deliverables/cle_hfl_latex_v0_7_writing_20261014/CLE_HFL_LATEX_V0_7_WRITING_OVERLEAF_20261014.zip`，
大小`52779` bytes，SHA256=`A4CCF6554ABD80DE0DAF47ACA91D3F548AEBCC3F149BB6394DDC4E497F41964C`。

## 2026-10-14 V0.7 Overleaf包与最新源码重新同步

V0.7源码已在2026-10-13更新双难度协议和moderate Axis II八行骨架，但原9月25日ZIP未同步。
当前有效上传包已重新生成并逐项核验关键文件内容：
`deliverables/cle_hfl_latex_v0_7_20260925/CLE_HFL_LATEX_V0_7_UPDATED_OVERLEAF_20261014.zip`，
大小`46501` bytes，SHA256=`CA7CF600A6984E9D228AFF31BC58093AC822588237612F9F82F94B4349170093`。
旧`CLE_HFL_LATEX_V0_7_CLEAN_OVERLEAF_20260925.zip`只保留为历史快照，禁止继续上传或续写。

## 2026-10-14 Axis I strong四臂Formal中断且旧入口零回传

用户提供的完整OpenI日志`zhou1_allt492732840-log (3).txt`确认：ERM、CVaR-DRO和
PEW+GroupDRO均完成40轮并各自保存4个client checkpoint；最后一臂PEW+BER仅完成
round 0--18，随后任务被平台写入`stopped`。日志没有Python traceback、NaN或OOM，但OpenI
失败任务没有任何可下载文件。前三臂虽完成训练，因checkpoint留在已销毁的临时容器且没有完成
统一DSA分析，不能恢复为正式论文证据。

根因包含平台停止，但旧入口`scripts/openi_cle_v2_spurious_final_entry.py --arm=all`也存在明确的
失败安全设计缺陷：四臂训练与分析全部成功后才统一打包/upload，中途停止会令此前已完成臂一起
丢失；分析还硬编码`device=cuda`。Moderate入口的2026-10-14恢复包修复不会自动覆盖这个独立的
Axis I入口。

Axis I入口现已完成失败安全修复：非Formal选择`arm=all`时会逐臂独立训练；每一臂训练完成后先
打包并上传含checkpoint的recovery archive，再以`device=auto`执行分析并上传不含checkpoint的
正式轻量包。后一臂失败不再丢失此前已完成臂；失败或分析未完成的timing一律
`scientific_evidence=false`。Formal现在fail-closed拒绝`arm=all`或`train_seed=all`，强制每个
OpenI任务恰好一个arm和一个training seed。2026-10-14再次复核时补上上传上下文检查：缺少
c2net或output_path时在安装/训练前拒绝启动，避免将未执行的上传当作成功。Axis I/Moderate
恢复包及Axis I runner共22项聚焦测试通过，覆盖上传失败禁止分析、分析失败保留恢复包、后一臂
失败保留前一臂结果。CPU回退发生在分析启动时CUDA不可用的情况下；不承诺分析中途CUDA故障
自动重试。平台硬停止仍可能丢失正在训练的当前臂；此次仅本地验证与提交，未推送或启动重跑。

## 2026-10-14 Moderate三项Formal平台中断与入口修复

FedDF与AsymHFL+PEW+BER均完整训练40轮并在临时容器保存4个checkpoint，但旧入口随后以硬编码
`--device cuda`启动统一分析；此时平台GPU已不可用，两项均报`CUDA requested but unavailable`，
并因打包/upload位于分析之后而没有回传结果包。AsymHFL--ERM仅完成0--31轮后被平台写入
`stopped`，无Python traceback、NaN或OOM；它不是完整Formal。日志不能重建权重或DSA，因此
第4、7、8行仍未完成；仅Local/FedMD/FedProto第1--3行可正式填表。事故报告：
`deliverables/cle_v2_moderate_formal_failure_audit_20261014/RESULT_SUMMARY_ZH.md`。

入口已修复：训练结束后立即打包并上传含checkpoint的`*_recovery_outputs.tar.gz`，分析改用
`device=auto`，并在分析失败时保留恢复包且将`scientific_evidence=false`。静态编译及6项聚焦
测试通过，并已随提交`0ab080c`推送到`origin/main`。用户确认OpenI失败任务已无法下载临时
checkpoint，因此FedDF/PEW+BER需重训，AsymHFL--ERM也需从头重跑。每账号下一周期若只有
48积分/约8个V100小时，仍不足以安全完成实测超过8小时的AsymHFL--ERM；再次启动前必须先冻结
更保守的资源门槛，或实现并验证保存完整模型、优化器、通信与RNG状态的可审计分段续跑。

## 2026-10-14 Moderate Axis II AsymHFL benchmark通过

`axis2_asym` benchmark完成`asymhfl_erm`与`asymhfl_pew_ber`两臂：2/2完成，合同为moderate
map2/seed0、2轮x8 batches，8条local-batch trace SHA256完全一致，统一分析完整。训练
`227.981s`、分析`156.547s`；benchmark数字不是科学证据。按每臂round耗时机械外推，两个单臂
40轮x64 batches Formal各约`4.05h/24.3积分`与`3.95h/23.7积分`，建议各预留30--35积分。
报告：`deliverables/cle_v2_moderate_axis2_asym_benchmark_20261014/RESULT_SUMMARY_ZH.md`。

若有三个账号，下一批最优分配为：账号A运行`feddf_fidelity`补第4行，账号B运行
`asymhfl_erm`补第7行，账号C运行`asymhfl_pew_ber`补第8行。AugHFL/RAHFL Formal继续因
约102积分/臂暂缓；`dose_all`不在本批运行。

## 2026-10-14 Moderate Axis II前三项plain Formal完成

moderate map2、training seed0、40轮x64 batches的`local_erm`、`fedmd_adapter`和
`fedproto_adapter`三个单臂Formal均完成并通过审计。三臂合同一致且160条local-batch trace的
SHA256完全相同。正式结果为：Local DSA/Grid/Mixed=`0.168374/39.830/45.467`，FedMD=
`0.167835/38.732/44.389`，FedProto=`0.160788/39.250/44.868`。三臂DSA均显著超过约0.027的
shuffled-binding p95。FedMD相对Local的配对DSA差异`-0.000539`且95% CI跨零；FedProto相对
Local降低`0.007587`（约4.51%，CI`[-0.009359,-0.005880]`），但统一utility略低。结论是普通
HFL通信没有自动消除CLE，FedProto只有小幅shortcut缓解，不能替代针对性方法。

运行时间分别为Local `3.345h`、FedMD `3.364h`、FedProto `2.901h`。报告：
`deliverables/cle_v2_moderate_axis2_plain_formal_seed0_20261014/RESULT_SUMMARY_ZH.md`。
八行表当前完成第1--3行；FedDF及两条AsymHFL Formal未跑。`axis2_asym` benchmark仍是下一核心
工程门槛。AugHFL/RAHFL benchmark已通过，但Formal因每臂机械估算约17小时/102积分暂缓。

## 2026-10-13 Moderate Axis II robust benchmark通过但Formal成本高

OpenI `axis2_robust` benchmark完成AugHFL与RAHFL两臂：2/2完成，均使用正确AugMix多视图与
`lambda_jsd=12`；RAHFL额外使用DCL和AsymHFL-val。`skip_nonfinite=false`下local/communication
loss全部有限，两臂8行trace SHA256完全一致，全套统一指标生成。训练`765.594s`、分析
`122.334s`，总计`14.799min`。Benchmark数值不是科学证据。

按更新量机械外推，两臂40轮x64 batches Formal合计约34.03 V100小时，平均每臂约17.01小时/
102积分；单臂应预留110--120积分。因只剩两个有积分账号，下一步优先运行较便宜且对论文核心
更关键的`axis2_asym` benchmark；若Local Formal正在运行则继续，不中断。报告：
`deliverables/cle_v2_moderate_axis2_robust_benchmark_20261013/RESULT_SUMMARY_ZH.md`。

## 2026-10-13 Moderate Axis II plain benchmark通过

OpenI `axis2_plain` benchmark完成Local/ERM、FedMD、FedProto和FedDF四臂，合同为moderate
`alpha=1.0/rho=.5/gamma=.9/map2/seed0`、2轮x8 batches、standard单视图loader。4/4完成，
loss有限；四臂8行local-batch trace文件SHA256完全相同，统一DSA/clean/corrupted/seen/unseen/
mixed分析全部生成。训练`298.182s`、分析`221.839s`，总计`8.667min`。Benchmark数值不是
科学证据；它只授权四个plain方法进入单臂Formal。按更新量机械外推四臂合计约13.25 V100小时/
79.5积分，建议两个有积分账号每次各跑一个完整单臂，禁止跨账号拼接轮次。

AugHFL/RAHFL为多视图路径，仍须先跑`axis2_robust` benchmark。报告：
`deliverables/cle_v2_moderate_axis2_plain_benchmark_20261013/RESULT_SUMMARY_ZH.md`。

## 2026-10-13 Moderate剂量响应/Axis II runner已实现并完成本地smoke

冻结输入`alpha=1.0, rho=0.5, map2, seed0/split0, gamma={0,0.5,0.9}`现已有独立runner、
分析器与OpenI入口：`scripts/run_cle_v2_moderate.py`、`scripts/analyze_cle_v2_moderate.py`和
`scripts/openi_cle_v2_moderate_entry.py`。剂量响应为AsymHFL-ERM的gamma三点加gamma09
PEW+BER；Axis II为Local/FedMD/FedProto/FedDF/AugHFL/RAHFL/AsymHFL-ERM/
AsymHFL+PEW+BER八行。分析器统一输出DSA、client DSA、operator-grid、clean、balanced
corrupted及rho05 mixed accuracy和shuffled-binding null。

完整输入结构fail-closed审计、dose prepare-only、真实moderate Local CPU smoke（1轮x1 batch、
4 checkpoints）及完整指标推理已通过；3项聚焦测试通过。Smoke数值不是科学证据。当前未启动
任何新的付费Formal；下一步先提交/push后由用户决定是否上传大于512MB的输入并启动OpenI
benchmark。指南：`docs/experiments/current/CLE_V2_MODERATE_AXIS2_OPENI_2026_10_13_ZH.md`。

旧strong Local/FedMD 40轮包已审计为完整有效，但只归档、不进moderate Axis II主表。Local：
DSA=`0.303081`、grid acc=`27.2100`、训练`11.14h`；FedMD：DSA=`0.276923`、grid acc=
`26.7683`、训练`11.21h`。两者shuffled null均显著，确认strong协议shortcut存在；FedMD仅使
DSA下降`0.026159`且效用未改善，不能替代新的moderate领域比较。

新moderate输入已于2026-10-13上传至公开OpenI数据集
`chujiu/CLE_v2_Moderate_Alpha10_Rho05_Map2_Seed0_PEW_20261013`。远端文件名与本地文件名一致，
CLI显示`100% / 852.0MiB`并以exit code 0结束。runner提交`49b7bd5`与上传记录提交`eab7323`
已推送到`origin/main`；现在允许按指南创建moderate benchmark，但Formal仍未授权。

## 2026-10-13 Axis I strong budget64 Formal运行状态

用户提供的OpenI日志`zhou1_allt492732840-log (2).txt`显示任务未卡死：ERM、CVaR-DRO与
PEW+GroupDRO均已完成40轮，最后一个PEW+BER正在运行且日志持续更新；检查时到round 2/40。
日志无Traceback、SIG或训练NaN。`clean CFG=nan`及缺少`same/swapped`是旧strong输入没有对应
扩展split的报告警告，不是训练失败。该任务是strong map2、training seed0、budget64的四臂
full-budget复验，以DSA为主要终点；完成前不得用逐轮accuracy作结论。下载目录已预建为
`outputs/openi_downloads/axis1_strong_budget64_seed0_20261013/`。

旧strong Local/FedMD Formal即使完整也不进入论文表；仅做一次工程归档审计。接收目录已预建为
`outputs/openi_downloads/strong_context_archived_20261013/local/`与`fedmd/`。

## 2026-10-13 中等难度CLE补充数据集已生成

新增补充场景固定为held-out map2、Dirichlet `alpha=1.0`、private corruption rate `0.5`与
`gamma={0,0.5,0.9}`；它不替换现有`alpha=0.5/rho=1.0/gamma=0.9` strong stress主场景。
三种gamma严格共享source、label、severity、corruption mask、fit/audit split和初始化。完整包包含
4x10000私有样本、1000-source x15-operator DSA网格、公共CIFAR-100和复用冻结checkpoint得到的
三组PEW annotations。实际rho=`0.499325`，被损坏样本中的binding占比依次为
`0.092275/0.543701/0.907401`；完整性审计PASS。压缩包大小`893421220` bytes，SHA256为
`DEA800EC1465C45037E74E4B948DFB8D778F1354E8522B551438C6A515C9E588`。当前只完成数据制品，
尚未冻结或实现其OpenI训练协议，不得启动Formal。说明：
`docs/experiments/current/CLE_V2_MODERATE_ALPHA10_RHO05_DATASET_2026_10_13_ZH.md`。

2026-10-13论文协议职责已同步：V0.6保持不可变，V0.7内部骨架、投稿实验矩阵与网页端交接均
采用“双难度、不混表”的结构。strong协议继续支撑问题存在、DSA、local-first和Axis I；moderate
协议待实现后支撑`gamma=0/0.5/0.9`剂量响应、clean/corrupted utility与Axis II HFL领域表。
moderate仍是CIFAR-10，不能替代M3第二private dataset。新数据压缩包已二次流式审计：217个
archive entries（其中178个文件）全部可读，解压总字节`986797088`，PEW annotation形状与取值合法，压缩包bytes/SHA256与上文
完全一致。因包大于512MB，未来需命令行/API上传；但OpenI runner尚未适配gamma05、clean mask与
分层utility评价，当前不得上传后直接启动Formal。

用户随后冻结论文呈现边界：旧strong Local/FedMD不进入论文正文或附录表，仅保留为内部工程
记录；Axis II只用moderate协议运行八行主表：Local、FedMD、FedProto、FedDF、AugHFL、RAHFL、
AsymHFL--ERM、AsymHFL+PEW+BER。主表必须同时报告DSA与grid/clean/corrupted/overall utility，
不能因strong协议准确率低而隐藏utility，也不能把不同协议结果混在同一排行表。

完整网页端论文交接（1290+行）已同步到2026-10-13，路径为
`deliverables/cle_hfl_full_paper_web_handoff_20260911/CLE_HFL_FULL_PAPER_WEB_HANDOFF_ZH.md`；它现在
包含V0.6/V0.7/V0.8职责、strong/moderate双协议、M1三seed完成状态、moderate剂量响应、八行
Axis II、待补顺序与网页端上传边界。`20260925`短文件已明确降级为历史增量摘要，禁止单独用于
生成或重写论文。

## 2026-10-12 Axis II默认AugMix泄漏已修复；旧local benchmark仅作工程诊断

Axis I `pew_ber` budget64两轮V100 benchmark完成：训练`412.342s`、分析`6.750s`，输入、合同、
完成标记、预测缓存与8条batch trace完整；它只授权Axis I 40轮四臂seed-0 Formal，不是科学
证据。用户随后启动Axis I四臂Formal，当前等待结果。

Axis II首个`local` benchmark日志揭示旧v5配置虽设`cl_module=none, lambda_jsd=0`，却因默认
`local_loader_mode=augmix`仍生成多视图、执行三倍前向和零权重JSD，并让增强视图更新BatchNorm。
下载产物已隔离审计：两轮训练共`3831.226s`，两轮分别为`1866.961s`和`1953.184s`，分析
`35.665s`；显存峰值仅约`2.89GB`，而trace明确记录每个batch含4个`64x3x32x32`视图。这确认
主要瓶颈是`num_workers=0`下的CPU在线AugMix与无效多视图计算，而不是Local/ERM或V100本身。
该任务不是Formal，其DSA/accuracy与耗时不得进入论文或推算修复后协议。

代码已升级为v6：Local/FedMD/FedProto/FedTGP/FedDF/KT-pFL/FCCL/RHFL强制使用standard
单视图loader；只有AugHFL/RAHFL保留原生AugMix。trace新增独立label哈希；同loader家族要求
完整batch哈希一致，跨loader家族要求标签轨迹一致，并继续锁定相同split、sampler seed、初始化
与训练预算。FedProto/FedTGP切换到单视图时还暴露并修复了共享训练函数的分支问题：它们的
通信损失现在会在standard与AugMix两条路径中执行。本地静态编译、配置断言和28项聚焦测试
均已通过。Axis II所有Formal重新冻结为未授权；还必须先完成修复后standard与AugMix代表臂的
OpenI benchmark。

修复后v6 `local` benchmark已完成并PASS：合同为v6，`local_erm=standard`，trace每批仅一个
`[64,3,32,32]`视图，输入/完成/预测/配对审计完整。两轮训练`819.799s`、分析`45.094s`，
相对旧v5错误链路的`3831.226s`加速`4.67x`、训练耗时下降约`78.6%`；显存峰值由约`2.89GB`
降至约`1.29GB`。按训练时间机械外推40轮约`4.55h/27.3`个V100积分，但正式成本仍以实际
Formal为准。该benchmark不是科学证据；下一工程门槛是v6 `aughfl`代表性多视图benchmark。

## 2026-10-12最终训练预算冻结为40轮×64 batches；Axis I可独立拆臂

在任何新Formal运行前，依据2026-10-09的V100成本benchmark，将Axis I、FedMD四目标扩展与
Axis II统一冻结为`40 rounds x 64 local batches/client/round`，batch size 64、public batches 4、
pretrain 0。map2完整loader为133 batches，因此新预算约等于19.25个本地epoch：是旧16-batch
pilot的4倍更新量，同时约为full-epoch成本的一半。旧16-batch和133-batch结果均不得混入新表。

Axis I入口新增`arm=erm/cvar_dro/pew_groupdro/pew_ber`，允许四条Formal跨账号独立运行；每包
独立分析，最终由`scripts/merge_cle_v2_spurious_final_shards.py`核验输入、协议、配置哈希、评价
grid与batch trace后才计算四臂冻结门槛。Axis II原有单臂`shard`保持。预算说明：
`docs/experiments/current/CLE_HFL_BUDGET64_EXECUTION_2026_10_12_ZH.md`。真实map2上的Axis I
`pew_ber`单臂CUDA smoke已完成训练、4-client checkpoint、单臂预测缓存和分析；Axis I、Axis II、
FedMD三类Formal合同均确认`max_local_batches=64`、每轮256次总客户端更新、约19.248本地epoch。
22项聚焦测试与静态编译通过。Smoke数值无科学意义。尚未启动付费实验；下一步只运行Axis I
`pew_ber`两轮budget64 benchmark，核定最昂贵核心臂成本后再授权单臂Formal。

## 2026-10-09 full-epoch Local成本benchmark完成：130积分不足单臂Formal

OpenI `1 x V100 32GB` 上，held-out map2、training seed 0的`Local/ERM`完成两轮完整
strict-fit epoch benchmark。输入审计、配置、输出、batch trace和分析完整；每客户端每轮133个
batches，四客户端合计532次optimizer updates。训练耗时`5032.9761s`，两轮分别为
`2492.0652s/2530.1851s`，平均每轮`41.852min`。线性估算40轮仅训练约`27.90h`，按V100
`6积分/h`约`167.4`积分；加上安装、解压、Formal分析和波动，单臂应至少预留`180`积分。

因此当前每账号约130积分时，禁止直接启动one-shot 40轮Formal；三个账号总积分不能解决单任务
中途耗尽问题。下一步只能继续累计到单号至少180积分，或先实现并验证保存完整训练/通信/RNG
状态的可审计分段续跑。若评估A100，必须先跑同一两轮成本benchmark，不得按理论峰值猜测。
本次benchmark不是科学证据，任何准确率或DSA数值不得填入论文表。报告：
`deliverables/cle_hfl_full_epoch_cost_benchmark_20261009/RESULT_SUMMARY_ZH.md`。

## 2026-10-02 CLE三点剂量响应零训练审计完成

历史`gamma=0.6`四客户端checkpoint已从`outputs/cle_rahfl_diagnostic_outputs.tar.gz`恢复，并
在Phase-A0完全相同的1000-source x 16-operator、severity 3网格上完成零训练审计。端点
`gamma=0/0.9`复用封存softmax cache，只新增`gamma=0.6`的64,000次前向。

```text
gamma       0.0          0.6          0.9
pooled DSA -0.000302     0.077541     0.201321

delta 0->0.6  +0.077843, CI95 [0.075040, 0.080635]
delta 0.6->0.9 +0.123780, CI95 [0.120450, 0.127230]
gamma0.6 shuffled null p95 0.022842, p=0.000999
```

预先冻结的D1--D4全部通过，verdict=`MONOTONE_DOSE_RESPONSE_SUPPORTED`。这加强了受控CLE问题
存在性与DSA特异性，但仍是历史seed0、post-hoc CLE-v1证据，不证明现实发生率、训练随机性或
PEW+BER效果。没有启动付费任务或新训练。报告：
`deliverables/cle_shortcut_dose_response_gamma06_20261002/RESULT_SUMMARY_ZH.md`。

## 2026-09-28 最终训练协议恢复为full epoch；旧16-batch结果降级

七月RAHFL诊断配置复核确认：`alpha05`是Dirichlet `alpha=0.5`，并非`gamma=0.5`；当时实际运行
`gamma=0/0.6/0.9`。`gamma=0.9`的Avg为`46.72%`。该配置虽无预训练，但40个通信轮中每轮完整
遍历10,000张私有数据，约40个本地epoch；当前领域表每轮只训练16个batch，40轮仅约4.8个
epoch。当前约20--23%的共同低准确率首先归因于统一预算不足，不能进入最终论文表。

Axis I与Axis II的CLE-v2/map2/partition/DSA/fit-audit-test协议均不改变；只恢复训练预算：

```text
pretrain_epochs=0
rounds=40
local_epochs=1
max_local_batches=null       # 每轮完整strict-fit loader
batch_size=64
public_batches_per_round=4
skip_nonfinite=false
```

当前map2 strict-fit为`8498/8500/8499/8497`张，每客户端每轮均为约133 batches；40轮约40个本地
epoch。旧b16 map2四臂三seed与旧HFL context结果保留为low-budget pilot/机制筛选，不再作为最终
accuracy-bearing主表证据。V0.7保持不可变；V0.8必须将低预算Main Table 3数字先恢复为待证据，
再由full-epoch Formal替换。

Axis I保留AsymHFL四目标主比较；未来可追加相同四目标的FedMD通信复现，但必须使用同一full-
epoch预算。Axis II正文优先保留Local/FedMD/FedProto/FedDF/AugHFL/RAHFL及两条AsymHFL锚点；
KT-pFL/FCCL/RHFL/FedTGP实现与候选位置保留，等算力允许再补，不得遗忘或用旧低预算结果填表。
RAHFL官方`40 pretrain + 40 communication`只作为单独family-fidelity补充，不与0+40统一领域表混表。

代码已升级为full-epoch配置，但付费Formal未授权。真实map2本地验证已经完成：

- Local--FedMD与Local--RAHFL各完成2-round、2-batch pairing，均为`all_arms_match=true`；
- AsymHFL四目标与预留FedMD四目标各完成1-round CUDA smoke、checkpoint及paired DSA分析；
- 五个prepare-only合同均确认benchmark/formal使用full strict-fit epoch，四客户端每轮分别为
  `133/133/133/133` batches，共`532`个optimizer steps。

所有上述smoke/pairing数值均不是科学证据。下一步只运行Local、FedMD、RAHFL的2-round
full-epoch OpenI benchmark估算真实成本，再决定40轮Formal范围。

## 2026-09-27 HFL领域表暂停：共同低学习水平、AugHFL数值失败与FedProto成本修复

held-out map2领域表已收到Local、FedMD、RAHFL-style和AugHFL四个40轮seed-0包。Local/FedMD/
RAHFL-style的last-10 Avg分别为`21.4993/19.9177/22.9247`，共同处于低学习水平；固定
`16 batches/client/round`在40轮内只相当于每客户端约4.8个完整epoch，不能称充分训练或官方
RAHFL 40+40复现。RAHFL完整日志无NaN、无非有限梯度和跳batch，当前结果只可作为统一低预算
adapter证据。

旧AugHFL虽完成40轮和DSA分析，但日志累计`486/2560=18.98%`次非有限梯度跳过；分析器错误将其
标为scientific evidence。该包永久禁止进入论文表。旧FedProto因第1轮后每轮完整扫描四客户端
private fit集，运行约5小时仅到round 7，用户主动停止；无科学结果。原1-round benchmark在round 0
跳过prototype聚合，未测到steady-state成本。

代码现已将RAHFL/AugHFL JSD切换为数值稳定实现，并在HFL context强制
`skip_nonfinite=false`；FedProto改为从实际本地训练批次累计prototype，下一轮聚合，不再额外扫描
private fit集。真实map2本地验证已经完成：Local b32 smoke运行通过；FedProto的2-round pairing
运行通过，Local与FedProto各8条本地batch trace逐项匹配，`all_arms_match=true`，且第二轮成功使用
由本地训练批次累计的prototype。修复后的AugHFL与RAHFL也分别完成真实map2两轮pairing，均无
非有限loss/gradient或跳batch，且与各自Local锚点的8条batch trace完全匹配。上述结果只证明工程
执行、数值路径和配对，不是科学证据。

新增Local b32/b64学习水平Kill Test入口，只允许先跑2-round benchmark；Formal未授权。完整协议：

```text
docs/experiments/current/CLE_HFL_LEARNING_FLOOR_KILL_TEST_2026_09_27_ZH.md
scripts/openi_cle_hfl_learning_floor_entry.py
```

在Kill Test决定最终优化预算之前，暂停所有新的S2领域表Formal；M1 map2四臂三training-seed
matched结论不撤销。

## 2026-09-25 FedMD Formal运行中；HFL领域表改为可负担单臂协议

用户已启动held-out map2、training seed 0、40轮FedMD四目标Formal；当前等待结果，不得把benchmark
数字当证据，也不预先承诺seed 1/2。若seed 0通过全部冻结门槛，它首先承担跨通信复现；只有结果
临界、训练随机性成为核心质疑或正文升级为FedMD稳定性主张时，才补额外seed。

五组benchmark均完成且输入/pairing通过：FedMD四目标训练`170.10s`，`cheap_a`训练`749.02s`，
`cheap_b`训练`750.83s`，FedTGP训练`2732.72s`，RHFL训练`2776.35s`。FedTGP与RHFL单轮均约
46分钟，40轮各需约31小时，因此从当前必做主表移为条件性长算力扩展，不允许通过事后削减server
epochs、quality scan、轮数或batch混入40轮表。

HFL context现保留原`cheap_a/cheap_b/fedtgp/rhfl` benchmark入口，并新增八个单臂Formal shard：
`local/fedmd/fedproto/feddf/kt_pfl/fccl/aughfl/rahfl`。practical merge严格要求八个40轮、seed-0、
map2 Formal包，跨账号核验contract、input fingerprint、config SHA256、评价grid与batch trace；再与
既有两条AsymHFL锚点形成十行领域表。审计确认四目标FedMD使用`standard` loader，而领域表FedMD
沿用现有统一AugMix-view loader协议，两者不得静默复用。当前工程已通过19项聚焦测试、八单臂
真实map2 `prepare-only`合同审计及`local`单臂两轮CUDA pairing smoke；下一步只需提交推送后
按单臂启动Formal。所有smoke数值均非科学证据。

## 2026-09-25真实map2 smoke与pairing全部通过

真实`cle_hfl_v2_cross_map2_seed0_split0`输入审计PASS。输入包大小`1385820059` bytes，SHA256
为`BEA8E98737BF881C701DCFFF05F4E04C3A1E6095B7CF7702A5177260C2F186F5`；manifest与PEW
checkpoint哈希均通过，包含40000条私有训练样本、1000个paired sources和15个operators。

FedMD四目标smoke首次发现PEW本地训练器的通信白名单未登记已有`fedmd`策略；最小修复只扩展
组合白名单，不改变FedMD/PEW/BER目标。修复后ERM、CVaR-DRO、PEW+GroupDRO、PEW+BER四臂
均完成1轮真实CUDA smoke、4客户端checkpoint与paired DSA分析，四臂local trace匹配。

十个HFL方法随后完成真实map2两轮pairing：每臂8条`round/client/batch`记录，10/10逐项匹配，
`all_arms_match=true`。此前FedTGP/RHFL通信读取private loader造成的batch顺序漂移已在真实输入上
确认消除。所有smoke/pairing数值均非科学证据。当前状态为`BENCHMARK_READY / FORMAL_NOT_AUTHORIZED`。
完整报告：`deliverables/cle_hfl_map2_execution_validation_20260925/RESULT_SUMMARY_ZH.md`。

## 最终定位、held-out map2统一协议与V0.7骨架

论文定位已冻结为CLE-HFL的`diagnosis--attribution--mitigation study`；PEW+BER是其中
taxonomy-assisted、communication-agnostic的本地缓解模块，不宣称任意HFL算法上的通用无损
插件。最终证据链为：`存在 -> 归因 -> 方法 -> 跨通信 -> 领域比较 -> 外部边界`。local-first
的准确表述是shortcut主要在本地优化形成并在异构联邦协作中持续存在，现有通信不能可靠洗掉；
禁止写成“通信无关”或“不是联邦问题”。

最终HFL领域表固定使用held-out map2，而不是map1：map1继续承担cross-binding复现；map2未参与
五臂筛选，且已有40轮三training-seed主方法结果，因此十个HFL方法只需在同一map2协议运行，
即可复用seed-0的`AsymHFL--ERM`与`AsymHFL+PEW+BER`形成十二行表。S2入口已经迁移到
`cle_hfl_v2_cross_map2_seed0_split0`，分片合并器新增scenario/partition/map/evaluation-seed及
batch-trace哈希审计；`scripts/merge_cle_hfl_domain_table.py`只有在既有AsymHFL结果与十臂表的
场景、轮数、seed、评价grid和batch轨迹全部一致时才允许合并。

新增FedMD四目标跨通信复现入口：`scripts/openi_cle_v2_fedmd_objectives_entry.py`，比较
`ERM/CVaR-DRO/PEW+GroupDRO/PEW+BER`，固定FedMD通信、map2、40轮和16 local batches。
该实验尚未运行，Formal未授权；必须先完成真实map2输入上的smoke/benchmark与配对审计。

V0.7内部LaTeX骨架位于`deliverables/cle_hfl_latex_v0_7_20260925/source/`，已同步上述定位、
FedMD跨通信槽位和十二行领域表；V0.6保持不可变。新的网页端交接为
`deliverables/cle_hfl_full_paper_web_handoff_20260925/CLE_HFL_FULL_PAPER_WEB_HANDOFF_ZH.md`。
20项聚焦测试已通过；尚未启动OpenI或其他付费实验。

## 投稿候选与S2双OpenI账号拆臂决策

当前投稿候选按现实优先级记录为：`ECAI 2027 (CCF-B)`主目标，`ECML PKDD 2027
(CCF-B)`第二目标，`IJCNN 2027 (CCF-C)`稳妥备选，`UAI 2027 (CCF-B)`仅在进一步强化
DSA识别/统计理论后作为条件性候选；`AISTATS 2027 (CCF-C)`虽主题匹配，但2026-09-29摘要、
2026-10-06全文截止过近，不建议为赶会破坏实验纪律。已核验日期中，IJCNN 2027全文截止为
2027-01-31，ECAI 2027全文截止为2027-04-14；ECML PKDD/UAI 2027正式截稿日仍待官网发布。

用户现有两个OpenI账号，分别剩余约15和16个V100小时，并确认可选择相同V100、相同镜像和
相同数据集。S2可按完整实验臂跨账号拆分，账号身份本身不是科学变量；但必须冻结同一commit、
输入SHA256、镜像/依赖、GPU型号、training seed 0、初始化、partition、轮数、local batch预算、
公共batch与评价协议。严禁将同一arm的不同轮次跨账号拼接。两账号应各跑一个预注册的
`Local/ERM`重复锚点，仅用于平台漂移审计；最终表不得事后挑选较好锚点，且跨账号runtime不得
作为方法效率比较。

当前S2仍是单training-seed（seed 0），不是十臂三seed。40轮十臂乐观下限约78.2 V100小时，
两个账号合计31小时仍不足；拆账号只缩短并行墙钟时间，不减少总GPU小时。推荐优先等待实验室
服务器完成统一40轮Formal；若最终只能使用31小时，必须在看正式结果前另行冻结成本受控的
S2-v3协议并重新benchmark，不能把短预算结果冒充原40轮Formal。

工程状态（2026-09-24更新）：已实现`all/cheap_a/cheap_b/fedtgp/rhfl`显式分片、分片contract、
逐臂完成清单、独立输出命名和四分片离线合并审计。`cheap_a`固定为Local/FedMD/FedProto/
AugHFL，`cheap_b`固定为FedDF/KT-pFL/FCCL/RAHFL；pairing模式会为无Local的分片自动加入
Local校准臂，Formal不会重复训练Local。合并器只有在四分片Formal、输入审计、config SHA256、
arm覆盖、预测grid及十臂local batch trace全部一致时才产出总表。15项聚焦测试、静态编译和CLI
参数smoke通过；尚未在真实输入上完成双账号pairing，因此还不能给Formal启动卡或启动付费任务。
此记录不构成Formal授权。

## LaTeX V0.6-SKILL已归档并完成独立审查

网页端返回的V0.6源码ZIP与13页PDF已原样归档到
`deliverables/cle_hfl_latex_v0_6_20260923/`，ZIP SHA256为
`F441A814B88E921FE36DE632D99E9DBCA16D9A1063B43FDD5B5533570C8B011B`，PDF SHA256为
`0E3F91A7B9196AA32FF50DC6BBC61B3D81CC19DA374F8F53779F008DAF6E6896`。V0.6相对V0.5在
会议稿结构、叙事和去重复防御表达上明显提升，但暂不晋升为唯一事实source of truth：网页端使用
2026-09-11旧handoff，错误地把已冻结并实现、仅缺结果的M3 CIFAR-100协议和S1 motion-blur
taxonomy stress降回`dataset/protocol pending`。此外包内label审计称15->15，实际交付源码为
15->13（仅删除两个未引用legacy labels）；`draftskeletonfalse`也不能隐藏全部正文证据占位符。
逐页视觉检查无裁切/重叠/缺页，但13页internal PDF仍含红色pending，最后一页留白明显，且尚未
使用目标会议官方模板。完整审查：

```text
deliverables/cle_hfl_latex_v0_6_20260923/ARCHIVE_AND_REVIEW_ZH.md
```

下一稿先做V0.6.1/V0.7事实状态同步与内部术语清理，不覆盖V0.6；关键实验未完成前不得称
submission-ready。

## S2 loader配对修复完成，待真实两轮Kill Test

S2 benchmark发现的private DataLoader generator污染已由通用通信隔离层修复：任何pre-local或
post-local通信读取private fit loader后都会恢复loader/sampler generator状态，防止改变本地训练
batch顺序；FedProto后续轮次也被覆盖。新增`mode=pairing`固定2轮、每客户端2个local batches，
并将FedTGP/RHFL/FedProto的昂贵私有扫描压到1；只验证十臂local trace是否逐项匹配，不产生性能
证据。26项相关回归测试、静态编译和两轮合成generator Kill Test通过。S2 Formal仍未授权，必须
先取得真实输入上的`10/10 arm trace match`并在目标服务器重新benchmark成本。

若转到实验室服务器，无需重跑既有OpenI论文证据；但S2 Formal尚未存在，因此必须在实验室服务器
从同一commit、同一输入哈希和同一协议完整运行十臂，不能把OpenI benchmark臂与实验室Formal臂
拼成一张表。不同GPU/软件栈需披露；同一matched比较内部必须同平台、同配置成组完成。

## S2-v2十臂benchmark完成：执行PASS，当前Formal NO-GO

OpenI S2-v2 benchmark完成，输入审计、十臂输出、config和分析均完整，无NaN；总训练
`7039.47s`、分析`191.91s`。FedTGP与RHFL各约46分钟，其余每臂约3分钟。按逐轮成本估计，
40轮Formal乐观下限约78.2小时，且Formal还增加local/test/audit预算，远超用户剩余额度。

独立检查还发现公平性阻塞：8臂local trace完全一致，但FedTGP/RHFL形成另一组trace。两者在
pre-local通信中遍历private fit loader并推进DataLoader generator，而`paired_local_rng`没有恢复
loader generator state。FedProto与Local首轮相同则是预期warm-up：round 0尚无global prototype。
判定`EXECUTION_BENCHMARK_PASS / FORMAL_NO_GO_UNDER_9H / PAIRING_FIX_REQUIRED`，所有benchmark
数值禁止作为论文证据。完整报告：

```text
deliverables/cle_hfl_context_benchmark_20260922/RESULT_SUMMARY_ZH.md
```

当前不得启动S2 Formal。若未来继续，先修复loader-state隔离，再做至少2轮低成本配对Kill Test。

## M2多seed Formal因成本超预算主动停止

用户于2026-09-22停止M2 local-first seeds 1/2任务。回传日志显示任务无报错，但Formal未设置
`max_local_batches`，每客户端约8500个fit样本、batch size 64，即每轮约133个local batches；
运行8.5小时后仍仅位于train seed 1首臂`h0_b`的round 11 local phase。完整八臂预计需要约
50--70小时，超过用户剩余9小时OpenI额度。该中止不产生完整配对contrast，无科学结论，也不是
NO-GO。禁止把partial h0结果纳入论文。M2暂缓，若未来恢复必须重新冻结显式local-batch预算并
benchmark-first，不能与既有full-fit seed-0直接混合。

当前下一科学执行项仍为M3 CIFAR-100 `mode=benchmark, train_seed=0`，仅用于测量PEW训练、四臂
1-round/8-batch训练和分析成本；benchmark不是科学证据。M3 Formal仍未授权。

## S2-v2十臂HFL context与FedTGP Kill Test完成

当前S2从六臂扩展为十臂：Local/ERM、FedMD、FedProto、FedTGP、FedDF、KT-pFL、FCCL、RHFL、
AugHFL、RAHFL。FedMD/FedProto/RHFL为已有核心实现回接；FedTGP依据AAAI 2024原论文与官方代码
实现trainable global prototypes和adaptive-margin服务器目标。20项相关回归测试通过，FedTGP一轮真实
CLE CPU smoke完成并保存4客户端checkpoint。判定`GO_AS_PROTOCOL_MATCHED_FEDTGP_CORE_ADAPTER`，
不得称官方完整recipe；smoke数值无科学意义。S2-v2仍固定统一40轮、`pretrain_epochs=0`，当前不做
单独AugHFL/RAHFL官方40+40表。S2-v2尚未运行OpenI benchmark/Formal；M2仍由用户在OpenI运行，
本地工作未启动任何付费任务。

```text
docs/research/baselines/CLE_HFL_S2_V2_AND_FEDTGP_KILL_TEST_2026_09_22_ZH.md
scripts/run_cle_hfl_context.py
```

## M1 held-out map2多训练种子Formal完成并GO

2026-09-22收到training seeds 1/2两个Formal包，并与既有seed 0合并。三个seed均通过单seed
I0/S0/P1--P5门槛，聚合四项稳定性门槛全部通过：

```text
verdict = GO_MAP2_TRAINING_SEED_STABILITY
ERM-BER DSA contrast       0.179060 +/- 0.008594
GroupDRO-BER DSA contrast  0.133947 +/- 0.011518
BER-CVaR DSA contrast     -0.015184 +/- 0.015411
BER-CVaR grid delta       +5.9567 +/- 2.3151 pp
BER-ERM last10 Avg delta  +4.5877 +/- 0.1569 pp
```

三seed主结果为：ERM DSA `0.250530+/-0.008670`、CVaR `0.086654+/-0.005514`、PEW+GroupDRO
`0.205417+/-0.008045`、PEW+BER `0.071470+/-0.011288`。BER相对ERM和GroupDRO在3/3 seeds
均降低DSA；相对CVaR在3/3 seeds pooled DSA也更低且utility更高，但per-client DSA并非统一支配。
本结论限于固定map2、partition seed0和CIFAR-10受控CLE，不覆盖partition/dataset/真实部署。

```text
deliverables/cle_hfl_map2_multiseed_20260922/RESULT_SUMMARY_ZH.md
deliverables/cle_hfl_map2_multiseed_20260922/MULTISEED_SUMMARY.json
```

V0.5方法主表、跨设置表、per-client表、seed uncertainty表、摘要/实验/讨论/结论已同步更新。
下一实验为M2 local-first seeds 1/2 Formal；当前没有运行中任务。

## LaTeX V0.5实验表骨架已建立

2026-09-22在不覆盖V0.4的前提下新建V0.5，并将最终实验职责写入可编译LaTeX骨架。当前正文
五表为：协议/信息边界、M2 local-first、M1 map2方法比较、跨map/base/dataset复现、S2 HFL
context；附录包含Oracle、S1 taxonomy stress、PEW/BER distribution audit、per-client架构审计、
seed/source不确定性分离和计算/通信成本。JTT只保留条件性O1 Formal槽位。

```text
source: deliverables/cle_hfl_latex_v0_5_20260922/main.tex
matrix: deliverables/cle_hfl_latex_v0_5_20260922/EXPERIMENT_TABLE_MATRIX_ZH.md
zip:    deliverables/CLE_HFL_LATEX_V0_5_EXPERIMENT_SKELETON_OVERLEAF_20260922.zip
```

已完成seed-0数字原样保留；未完成单元用红色`pending`，smoke/benchmark不得填入。设置
`\draftskeletonfalse`可隐藏完全pending的整张表。静态检查通过：input解析、label唯一性、ref解析、
LaTeX括号/环境平衡和ZIP CRC；本机无`pdflatex/latexmk/tectonic`，所以Overleaf编译和PDF视觉终检
仍待用户返回。当前没有启动OpenI任务；M1已完成，下一科学执行项为M2 Formal seeds 1/2。

## 相邻论文实验图审计完成，待补实验再次确认可执行

2026-09-22逐页审计RHFL、AugHFL、RAHFL、FedERL与DART PDF。RAHFL/AugHFL核心private
task仍主要是CIFAR-10/CIFAR-10-C，公共数据为CIFAR-100；其说服力来自corruption/noise轴、
逐客户端大表、消融和同构/异构设置，并非大量数据集或结果图。较新的DART扩展到第二private
task、多个robust benchmark、public dataset、架构和resource Pareto图，提高了2026年的实验
覆盖预期。完整审计：

```text
docs/research/status/CLE_HFL_RELATED_PAPER_EXPERIMENT_FIGURE_AUDIT_2026_09_22_ZH.md
```

V0.4当前两图均为概念/理论图，投稿终稿至少需要新增：M2解锁的local-first effect plot和M1解锁
的map2 DSA--utility trade-off plot。M3完成后可增加跨场景DSA forest plot；S1/S2及PEW/BER审计
图优先放附录。待补实验统一执行卡仍为：

```text
docs/experiments/current/CLE_HFL_SUBMISSION_EXECUTION_READY_2026_09_17_ZH.md
```

M1已完成并GO；M2实现与输入契约已完成，可在用户授权后启动；M3/S1/S2/JTT必须benchmark-first。
核心matched实验保持`pretrain_epochs=0`；PEW独立公共预训练。S2当前是protocol-matched 40轮
context table，不是RAHFL官方40+40 recipe。没有自动启动任何OpenI任务。

## LaTeX V0.4历史模块化快照

2026-09-21按用户要求将单文件LaTeX V0.3机械拆分为模块化V0.4。当时的入口为：

```text
deliverables/cle_hfl_latex_v0_4_20260921/main.tex
deliverables/CLE_HFL_LATEX_V0_4_MODULAR_OVERLEAF_20260921.zip
```

V0.4包含独立`sections/`、`tables/`、`figures/`和`references.bib`。递归展开全部`\input`并
忽略空白后，与V0.3全文完全一致，`CONTENT_EQUIVALENCE=PASS`；本步没有修改论文数字、公式、
引用、证据占位符或科学边界。ZIP共19个文件、`40266` bytes，SHA256为
`E31D53FFDCA2D59E10BC22B364CB277BC0337A70414F78B57A8C3B4B1D425108`，压缩包CRC检查通过。
V0.4现作为V0.5之前的不可变模块化快照；V0.3保留为拆分前对照，两者均不得覆盖。

网页端去AI味改写、逐节提示词、科研图重设计原则和四张建议核心图记录在：

```text
deliverables/cle_hfl_latex_v0_4_20260921/WEB_REVISION_AND_FIGURE_GUIDE_ZH.md
```

网页端每次只改一个`sections/*.tex`，不得改数字、公式、citation key、`[EVIDENCE NEEDED]`或
扩大seed/dataset/taxonomy边界。当前两张图暂时保留；后续图稿应先冻结科学问题和真实数据输入，
再用可复现Matplotlib/TikZ/SVG实现，避免生成式宣传图风格。没有启动任何实验。

## 当前主线与暂停点（用户于2026-09-17再次确认）

当前研究主线不是组会PPT。近期FedPIN英文汇报PPT仅为一次性旁支任务；未来上下文压缩时只需保留
“用户曾准备FedPIN组会汇报”这一句，不保留多轮PPT提示词、页数设计或生成过程。

论文线目前主动暂停在LaTeX V0.3：用户将先学习LaTeX，并完整阅读V0.3以理解CLE-HFL的论文
结构和证据闭环。完成这两项后，主线恢复为投稿前实验，不继续无休止润色，也不新增方法。实验恢复
顺序仍以冻结矩阵为准。2026-09-17已按用户要求完成待补实验工程：M1 held-out map2四臂40轮
training seeds 1/2、M2 HFL-vs-Local seeds 1/2、M3 CIFAR-100第二private dataset、S1 bounded
taxonomy stress、S2 faithful HFL context以及条件性JTT Formal均已有runner、审计、分析和OpenI
入口。新CIFAR-100 clean输入包已生成并通过数据审计；它不复用由CIFAR-100公共图像训练的主实验
PEW，而是在OpenI用CIFAR-10公共图像训练一次新PEW，以避免公共/私有source重叠。当前没有运行
中的训练任务；benchmark、Formal或
长任务仍需单独授权。统一执行入口：

```text
docs/experiments/current/CLE_HFL_SUBMISSION_EXECUTION_READY_2026_09_17_ZH.md
```

## LaTeX V0.2已终检，V0.3完成两处纯排版修复

用户回传的V0.2 Overleaf PDF共11页，逐页视觉检查确认无缺页、裁切、重叠、黑块或未解析引用；
V0.1中的Table 3过小、Oracle表漂移到References之后和占位caption问题已修复。终检仅发现两处
剩余排版问题：第4页JSD/DSA逻辑式跨越双栏并挤入页脚，第9页Oracle五列表字体仍偏小。V0.3
已将逻辑式拆为两行，并将Oracle表缩为三列、把last-five数字移入紧邻正文。所有实验小数、18个
citation key和科学边界与V0.2保持一致。V0.3当前等待Overleaf编译确认，没有启动训练实验。

```text
deliverables/cle_hfl_latex_v0_2_20260916/CLE_HFL_LATEX_V0_2_OVERLEAF_COMPILED.pdf
deliverables/cle_hfl_latex_v0_3_20260916/main.tex
deliverables/cle_hfl_latex_v0_3_20260916/V0_2_COMPILE_AUDIT_ZH.md
deliverables/CLE_HFL_LATEX_V0_3_OVERLEAF_20260916.zip
local_runs/paper_compiled_returns/v0_3/
```

V0.3 Overleaf包为`28746` bytes，SHA256
`83CADA48B868E34374B417D9BCECEA59702DD0AC9A1A2AB798E4EEB4FA979443`。

## LaTeX V0.2已按网页端第一轮审稿完成证据受控修订

用户已在Overleaf成功编译LaTeX V0.1，11页PDF逐页检查无裁切、重叠、黑块或缺失引用；视觉审计
发现Table 3字体过小、Oracle Table 4漂移到References之后及占位caption。V0.1源码和编译PDF已
归档保留。网页端第一轮审稿原文及裁决已归档；V0.2接受seed-0限定、local-first措辞降级、精确
CLE sampling law、pooled DSA公式、estimand decomposition解释、BER直观解释、图1弱化及表格
修复，拒绝提前指定第二数据集、删除待补标记或扩展新方法。V0.2现作为已编译历史版本保留；
当前source of truth已晋级为仅含排版修复的V0.3。没有启动任何训练实验。

```text
deliverables/cle_hfl_latex_v0_1_20260915/CLE_HFL_LATEX_V0_1_OVERLEAF_COMPILED.pdf
deliverables/cle_hfl_latex_v0_2_20260916/main.tex
deliverables/cle_hfl_latex_v0_2_20260916/WEB_REVIEW_ADJUDICATION_ZH.md
deliverables/CLE_HFL_LATEX_V0_2_OVERLEAF_20260916.zip
local_runs/paper_compiled_returns/v0_2/
```

V0.2 Overleaf包完整性：`28806` bytes，SHA256
`F81084F4A3AAEFE274A9E26334B62DED47BF8791CAEFF9C9F0BD29FDD930DD5A`。包内仅含
`main.tex`、`references.bib`、`README_ZH.md`及两张图的PDF/SVG，不含网页端原始审稿文本。

## 论文版本与源码职责已明确

网页端英文V0.1、事实审计V0.2、引用审计V0.3、会议压缩V0.4均已独立保留；早期AAAI PDF也作为
legacy快照归档。当前论文事实内容以V0.4为基线，当前可编译源码已晋级为仓库中的LaTeX V0.2
`main.tex`。Overleaf只用于编译与预览；若在Overleaf手工编辑，必须下载source
ZIP交回仓库做diff和合并，禁止仓库与Overleaf同时修改形成双源。

```text
deliverables/cle_hfl_paper_draft_v0_1_20260914/CLE_HFL_PAPER_DRAFT_V0_1.md
deliverables/cle_hfl_paper_draft_v0_2_20260914/CLE_HFL_PAPER_DRAFT_V0_2.md
deliverables/cle_hfl_paper_draft_v0_3_20260914/CLE_HFL_PAPER_DRAFT_V0_3.md
deliverables/cle_hfl_paper_draft_v0_4_20260915/CLE_HFL_PAPER_DRAFT_V0_4.md
deliverables/cle_hfl_latex_v0_1_20260915/main.tex       历史排版快照
deliverables/cle_hfl_latex_v0_2_20260916/main.tex       已编译历史版本
deliverables/cle_hfl_latex_v0_3_20260916/main.tex       当前source of truth
```

## 投稿版完整实验矩阵已整理

当前论文实验按优先级整理为单一规划入口：M1 held-out map2四臂40轮training seeds 1/2、
M2 HFL-vs-Local四臂training seeds 1/2、M3第二private dataset为投稿前必须补；bounded taxonomy
stress与精简faithful HFL context table为强烈建议；JTT Formal、partition seed及更多插件底座为
条件性可选。CDep、operator/hierarchical PEW及新loss明确不做。该规划不构成实验授权，当前仍
没有运行中的训练任务。

```text
docs/experiments/current/CLE_HFL_SUBMISSION_EXPERIMENT_MATRIX_2026_09_15_ZH.md
```

## V0.4已转换为LaTeX会议稿并生成两张论文图

当前V0.4已机械转换为venue-neutral双栏LaTeX，保留18个citation key、7处内部
`[EVIDENCE NEEDED]`标记、四张表及全部冻结边界。两张新矢量图分别展示CLE-HFL证据链/信息
边界，以及paired DSA/proxy non-identifiability。PDF与SVG均已生成，PDF已转PNG逐图检查，
未发现文本重叠、裁切或不可读元素。

```text
deliverables/cle_hfl_latex_v0_1_20260915/main.tex
deliverables/cle_hfl_latex_v0_1_20260915/references.bib
deliverables/cle_hfl_latex_v0_1_20260915/figures/
deliverables/cle_hfl_latex_v0_1_20260915/README_ZH.md
deliverables/CLE_HFL_LATEX_V0_1_OVERLEAF_20260915.zip
scripts/build_cle_hfl_latex.py
scripts/render_cle_hfl_paper_figures.py
```

当前主机未安装`pdflatex/xelatex/latexmk`，故完整论文尚未执行TeX编译；Overleaf包可直接上传，
目标会议确定后再替换官方class/style并进行逐页PDF检查。没有启动或授权任何训练实验。

## 英文会议压缩稿V0.4已完成事实审计

网页端V0.4已审计并提升为当前会议压缩内部主稿，约5165词；V0.3继续保留为完整证据长稿。
V0.4保持operator-level CLE-v2/DSA、family-level PEW+BER、Oracle operator仅边界消融、
CDep缺席、FedDF utility失败、CVaR逐客户端例外、JTT screen-only和source-bootstrap条件性等
冻结边界。关键数字全部可定位回现有冻结证据，18个真实引用key均能解析。

```text
deliverables/cle_hfl_paper_draft_v0_4_20260915/CLE_HFL_PAPER_DRAFT_V0_4.md
deliverables/cle_hfl_paper_draft_v0_4_20260915/CLE_HFL_V0_4_AUTHOR_AUDIT.md
deliverables/cle_hfl_paper_draft_v0_4_20260915/FACT_AUDIT_ZH.md
deliverables/cle_hfl_paper_draft_v0_4_20260915/references.bib
```

当前待补实验仍全部未授权、未运行。优先顺序是：先冻结map2四臂40轮S1/S2协议和成本；再决定
HFL-vs-Local S1/S2；第二private dataset及bounded taxonomy stress需另行设计，未冻结为SVHN
或leave-one-operator-out。新增协作规则：以后指定用户放置文件前，先创建目标文件夹并提供绝对路径。

## 英文长初稿V0.3完成引用审计

网页端V0.1先修订为事实审计版V0.2，现已形成引用审计版V0.3。最终粒度继续冻结为：CLE-v2
数据生成和DSA评价使用concrete operator；PEW+BER训练只使用coarse family伪环境；Oracle
operator仅为不可部署边界消融，不是候选PEW。V0.3已将`[REF TO VERIFY]`清零，正文18个
citation key均有对应BibTeX；独立审计记录正式发表、workshop、仅预印本和实现忠实度边界。
FedCD仍只能写成arXiv 2024；FedDF-fidelity和CVaR-DRO均不得写成官方算法逐行复现。
CDep仍未进入草稿，没有运行或授权新实验。

```text
deliverables/cle_hfl_paper_draft_v0_2_20260914/CLE_HFL_PAPER_DRAFT_V0_2.md
deliverables/cle_hfl_paper_draft_v0_2_20260914/REVISION_NOTES_ZH.md
deliverables/cle_hfl_paper_draft_v0_3_20260914/CLE_HFL_PAPER_DRAFT_V0_3.md
deliverables/cle_hfl_paper_draft_v0_3_20260914/references.bib
deliverables/cle_hfl_paper_draft_v0_3_20260914/CITATION_AUDIT_ZH.md
```

## 相关工作发表格局已形成导师与网页端双用途材料

已核验并整理CLE-HFL最近邻工作的正式发表状态、时间线、研究重合和不可冒领边界。RAHFL明确为
IEEE TPAMI 2025正式论文及ICCV 2023 AugHFL扩展；FedPIN为ICML 2024；个性化FL spurious
features有NeurIPS 2021 workshop早期版和TMLR 2024正式版；FedCD截至本次只核验到arXiv 2024。
文档同时正面纳入GroupDRO、GEORGE、EIIL、JTT和MIDL counterfactual诊断先例。安全定位仍是
`具体CLE-HFL问题 + paired DSA理论 + local-first归因 + taxonomy-assisted PEW/BER + 受控边界`，
禁止声称首次联邦spurious learning、首次伪环境发现或首次反事实shortcut评价。

```text
docs/research/status/CLE_HFL_RELATED_WORK_PUBLICATION_LANDSCAPE_2026_09_14_ZH.md
deliverables/cle_hfl_full_paper_web_handoff_20260911/CLE_HFL_FULL_PAPER_WEB_HANDOFF_ZH.md
```

## 论文结构、模拟审稿与投稿观察表已更新

网页端初稿交接文档已扩展为完整投稿结构：Introduction五段、Related Work四组、RQ1--RQ6
实验组织、主表/机制图、limitations及16类模拟审稿攻击—回答—待补证据。论文主叙事固定为
`CLE-HFL问题 + paired DSA理论 + local-first归因 + PEW/BER结构性干预 + 受控复现与边界`，
不以“新插件结构”作为唯一创新。

截至2026-09-13已核实候选：AISTATS 2027（CCF-C）摘要`2026-09-29`、全文`2026-10-06`
AoE；IJCNN 2027（CCF-C）regular paper `2027-01-31`；ECAI 2027（CCF-B）full paper
`2027-04-14`。AISTATS仅为激进冲刺候选，设置`2026-09-20`内部决策点；若完整英文骨架、
相关工作核验和补实验清单尚未就绪，停止赶该截稿。当前没有因此授权新的付费或Formal实验。

```text
deliverables/cle_hfl_full_paper_web_handoff_20260911/CLE_HFL_FULL_PAPER_WEB_HANDOFF_ZH.md
docs/project/CURRENT_PROJECT_MEMORY.md
```

## Proxy不可识别性与DSA必要性理论闭环完成

BER到真实CLE行为之间的唯一显式理论缺口已按诚实边界闭合。新定理证明：在不约束
`P(E_hat|E,Y)`时，相同`P(Y,E_hat)`可对应真实`Y-E`依赖为0或强依赖的两个潜在世界；因此
proxy下降不能无条件证明真实CLE下降。现有PEW误差TV界被保留为条件性桥，WEC-BER的误差
通道迁移失败被纳入前提边界，禁止用混淆矩阵反演换名复活。

CPU零训练验证读取冻结Stage-1概率缓存和CVRS Formal `result.json`：同一可观测proxy构造的
两个潜在世界真实TV为`0/0.8`；identical-view `JSD=0`但cached `DSA=0.119644`；MobileNetV2
上CVRS相对Public-JSD的proxy下降`0.088854`，真实DSA反升`0.013000`。N0--N4全部PASS，
10项聚焦测试全部通过。由此得到限定推论：在本文CLE证据协议中，方法若只优化proxy目标，必须
额外报告paired DSA或等价target-aligned estimand；不声称DSA是所有shortcut问题唯一指标。

```text
docs/research/status/CLE_PROXY_NONIDENTIFIABILITY_THEORY_2026_09_13_ZH.md
scripts/validate_proxy_nonidentifiability.py
deliverables/cle_proxy_nonidentifiability_20260913/RESULT_SUMMARY_ZH.md
deliverables/cle_proxy_nonidentifiability_20260913/PROXY_NONIDENTIFIABILITY_THEORY.png
```

这完成的是理论逻辑闭环，不是BER无条件性能定理，也不替代training-seed和第二数据集证据。

## Held-out map2 40轮四臂Formal全部冻结门槛通过

原binding map五臂12轮screen已晋级`ERM/CVaR-DRO/PEW+GroupDRO/PEW+BER`，JTT不进入
最终表。新协议在未参与筛选的binding map2上固定40轮、16 local batches、train seed0和strict
AsymHFL-val，禁用AugMix/JSD/DCL/CDep。结果前已冻结shortcut、BER-vs-ERM、BER-vs-
GroupDRO及BER-vs-CVaR准确率—DSA折中门槛。8项单元测试和真实CUDA一轮四臂训练/配对
分析通过；smoke无科学意义。提交`5ea5861`已push至`origin/main`。OpenI Formal完成，输入审计、
四臂各40行metrics、各160条完全匹配local traces及独立预测缓存复算全部通过：

```text
                 DSA       grid acc   last10 Avg  last10 Worst  WCCA   CFG
ERM              0.260308  20.3067    19.8578     16.3007       0.000  32.8325
CVaR-DRO         0.088982  20.4567    18.6700     14.0380       0.125  27.7775
PEW+GroupDRO     0.214575  20.7883    20.9562     17.8140       0.025  31.5275
PEW+BER          0.077741  23.7433    24.4518     20.4727       2.650  22.8025
```

`ERM-BER=0.182567` CI95 `[0.180596,0.184407]`；`GroupDRO-BER=0.136834` CI95
`[0.134952,0.138706]`；`BER-CVaR=-0.011240` CI95 `[-0.012355,-0.010092]`。I0/S0/P1--P5
全部PASS，verdict=`GO_FOUR_ARM_HELDOUT_MAP2`。BER相对ERM/GroupDRO在4/4客户端降低DSA；
相对CVaR只支持pooled优势，c0/c1 DSA仍由CVaR更低。BER grid accuracy在4/4客户端均最高。

```text
scripts/openi_cle_v2_spurious_final_entry.py
docs/experiments/current/CLE_V2_SPURIOUS_FINAL_MAP2_ZH.md
```

正式报告：`deliverables/cle_v2_spurious_final_map2_20260913/RESULT_SUMMARY_ZH.md`。下一步不扩展
新方法；先精读最近shortcut文献，再冻结纯BER training-seed稳定性和第二数据集的最小协议。

## 最终基线审计与spurious-correlation五臂Screen已完成

九种HFL基线已完成代码/协议分级：Local/ERM、FedMD、RHFL、FedProto、AugHFL、FedDF、
KT-pFL、FCCL、RAHFL。最终表必须使用`aughfl_fidelity/feddf_fidelity/kt_pfl_fidelity`，
早期同名适配器12轮结果只作历史筛选；FCCL、FedMD、RHFL、FedProto仍应标为protocol-matched
core adapter。12轮肯定不足以作为最终主表，只能筛选晋级者。

新增五臂保持相同strict AsymHFL-val通信、初始化、single-view输入和fit/audit/test角色：

```text
ERM / JTT / CVaR-DRO / PEW+GroupDRO / PEW+BER
```

JTT和CVaR完全不读取PEW；JTT第一阶段只从fit错误构造冻结集合，第二阶段从共同initial states
重训。PEW+GroupDRO共享冻结PEW分组但不调用BER。全新目录真实CUDA smoke、五臂checkpoint、
4/4客户端完整JTT fit推理、20-source DSA及逐batch配对均通过；smoke数值无科学意义。
OpenI 12轮screen已经完成：CVaR取得最低DSA `0.034980`；PEW+BER DSA为`0.037889`，但取得
最高operator-grid accuracy `21.1267`、最高last-5 Avg `19.3430`和更低CFG。PEW+BER相对ERM
使DSA降低82.36%；相同PEW分组下也显著优于PEW+GroupDRO。该结果仅作选择，晋级四臂见本
handoff首节；若声称完整RAHFL性能，仍须明确处理共享40轮预训练与40轮通信预算。

```text
docs/research/baselines/CLE_HFL_FINAL_BASELINE_AUDIT_2026_09_12_ZH.md
docs/experiments/current/CLE_V2_SPURIOUS_BASELINE_SCREEN_ZH.md
```

## KT-pFL/FCCL独立插件扩展已完成本地smoke

KT-pFL与FCCL并非本轮新实现；仓库已有各自的通信策略。本轮没有修改
`fedprime/communication/baselines.py`，只增加独立四臂协议：

```text
kt_b = standard CE + kt_pfl_fidelity
kt_p = PEW hard-BER CE + identical kt_pfl_fidelity
fc_b = standard CE + FCCL
fc_p = PEW hard-BER CE + identical FCCL
```

四臂均禁用AugMix/JSD/DCL/CDep，并共享数据、初始化、私有batch轨迹和各自成对相同的通信预算。
22项回归测试、本地1-round真实CUDA smoke、四臂checkpoint与paired DSA分析全部通过；KT与FCCL
两组的Base/Plugin轨迹均完全匹配。smoke未形成可识别shortcut，只证明执行链路，不能作为论文
证据。OpenI benchmark与Formal均未授权；下一步先由用户确认协议和Formal门槛，若确认再跑
benchmark估算四臂成本，不能直接启动Formal。

```text
docs/experiments/current/CLE_V2_KT_FCCL_PEW_BER_PLUGIN_ZH.md
scripts/openi_cle_v2_kt_fccl_plugin_entry.py
```

## Cross-map1 Formal四门全过：跨binding-map复现GO

2026-09-12只改变客户端特定class-operator binding map、固定partition/evaluation/training seed、
初始权重、public数据、评价grid与同一冻结PEW的map1 Formal完成。纯两臂为`h9_b`与
`h9_b+PEW/BER`，CDep禁用；输入审计、48条paired local traces和预测缓存独立复算全部通过：

```text
DSA: 0.113761 -> 0.049531
reduction: 0.064230 (56.46%), CI95 [0.063105, 0.065328]
client reductions: [0.064195, 0.047682, 0.085614, 0.059428]
operator-grid pooled: 20.9450% -> 21.4583%
last-5 delta: Avg +0.7040, Worst +1.0760, WCCA +0.3500, CFG -9.8550
gates: I0/L0/C1/C2 all PASS
verdict: GO_PEW_BER_CROSS_MAP1
```

该结果允许主张shortcut形成与PEW+BER缓解不依赖唯一一张偶然binding map；它不覆盖新partition、
训练seed、corruption库、severity、数据集或真实场景。原Stage-2整体NO-GO仍保留，不得被本次
报告性效用指标覆盖。旧两臂cross-runner的map2/all未单独续跑；map2后来按本handoff首节的
四臂40轮held-out协议正式运行并GO。总耗时`8311.44 s`（约2.31 V100小时）。
原始包4,457,718 bytes，SHA256
`8DA64B4E6669CE7534ADEA023E54EFAEB51353073EE85261E0F1768F2BD688E1`。

```text
deliverables/cle_v2_cross_map1_formal_20260912/RESULT_SUMMARY_ZH.md
docs/experiments/current/CLE_V2_CROSS_SCENARIO_BINDING_MAP_ZH.md
```

## Cross-map结果已纳入论文主表、机制图和初稿证据链

论文核心材料已按“问题—诊断—归因—干预—受控验证”闭环生成。统一主表同时列出原AsymHFL map、
新binding map1及native-CE FedDF-fidelity三项Formal DSA结果，并保留各自效用变化与冻结overall
verdict。机制图将CLE形成、paired DSA、local-first、PEW/BER和两类复现轴连接起来，底部明确
taxonomy-assisted、效用非一致以及不能外推到新partition/seed/dataset/real domain的边界。

```text
deliverables/cle_hfl_paper_core_artifacts_20260912/
  PAPER_MAIN_TABLE_ZH.md
  PAPER_MAIN_TABLE.csv
  PAPER_MECHANISM_EVIDENCE_CHAIN.png
  PAPER_MECHANISM_EVIDENCE_CHAIN.pdf
  PAPER_MECHANISM_EVIDENCE_CHAIN.svg
  plot_paper_mechanism_figure.py
  README_ZH.md
```

网页端初稿交接文档与主表/机制图已加入40轮held-out map2四臂Formal；下一步优先做最新文献与
投稿证据缺口审计，不自动启动新方法扩展。

## BER机制理论与CPU Kill Test完成：失衡压缩PASS，PEW误差界仍平凡

当前hard BER已形式化为有效经验分布`Q_gamma`：类内环境质量正比于
`min(n_ce,32)^0.5`，因此无cap区域log支持优势压缩为原来的`0.5`倍；在共同支持且
`gamma=0`的理想条件下，`Y`与伪环境独立。生产PyTorch loss与有效分布公式的直接测试通过。

固定CLE-v2 `seed0_split0/gamma09` strict-fit的CPU零训练审计全部冻结门槛通过：

```text
code/theory identity max error: 7.32e-16
pseudo TV: 0.487505 -> 0.199744, relative -59.03%, 4/4 clients decrease
true-family TV: 0.634914 -> 0.433513, relative -31.72%, 4/4 clients decrease
true-family environment-only Bayes advantage: 0.313840 -> 0.240863, -23.25%
verdict: PASS
```

真实family只用于离线审计，不进入训练。BER有效分布下PEW family误差为`0.507--0.575`，使
`TV(Y,E)<=TV(Y,E_hat)+2 epsilon`上界截断为平凡`1.0`；不得宣称无条件真实环境去相关、DSA
必为零或准确率必提升。client2的真实TV也下降38.66%，故其任务损伤不能归因于“BER没有压缩
CLE分布”。下一平台任务仍是已准备的cross-map benchmark，不因本审计增加Formal授权。

```text
docs/research/status/CLE_BER_MECHANISM_THEORY_2026_09_11_ZH.md
deliverables/ber_mechanism_theory_20260911/
scripts/audit_ber_mechanism.py
```

## DSA识别理论v2与Cross-Binding-Map S2完成

DSA理论已从三个代数性质扩展为完整的识别对象与五项验证：paired contrast在
`m(z,o')=s(z)+r(z,o')`下消除operator-invariant语义基线，识别binding-specific operator
response；补充了受控binding注入恢复、operator-invariant位移消除、shuffled-binding
specificity及source-level推断。v2缓存/构造验证全部冻结门槛通过：已知强度恢复最大误差
`6.66e-16`，不变位移误差`8.33e-17`，真实binding `0.241071`高于null p95 `0.026786`
（`p=0.000999`）；`n=1000`的95%保守Hoeffding半径为`0.085894`。这不等于跨场景因果充分性。

Cross-binding-map协议已完成S0--S2。新map1/map2固定partition seed0、evaluation seed、training
seed0、初始模型、公共数据、评价source和同一冻结PEW checkpoint，只改变binding map；纯两臂为
`h9_b`与`h9_b+PEW/BER`，CDep禁用。两张map的一轮CUDA smoke、20-source分析、配对轨迹、输入
审计和20项测试均通过；smoke数值不是科学证据。唯一有效输入包：

```text
local_runs/cle_v2_cross_scenario/cle_hfl_v2_cross_maps1_2_seed0_split0_with_pew.tar.gz
bytes: 1385820059
SHA256: BEA8E98737BF881C701DCFFF05F4E04C3A1E6095B7CF7702A5177260C2F186F5
entry: scripts/openi_cle_v2_cross_scenario_entry.py
```

map1 Formal的科学结论见本handoff首节。旧`openi_cle_cross_scenario_40round_entry.py`及
seed1_split1/seed2_split2包同时改变partition、重训PEW并含CDep，禁止用于本协议。

```text
docs/research/status/CLE_DSA_IDENTIFICATION_THEORY_2026_09_11_ZH.md
docs/experiments/current/CLE_V2_CROSS_SCENARIO_BINDING_MAP_ZH.md
deliverables/cle_hfl_full_paper_web_handoff_20260911/CLE_HFL_FULL_PAPER_WEB_HANDOFF_ZH.md
```

## CLE-HFL网页端论文初稿交接包已完成

已将完整证据链整理为自包含网页端GPT交接文档：CLE-HFL场景、paired DSA、strong directional
shortcut、HFL-vs-Local local-first归因、DSA识别理论、BER机制理论、AsymHFL与FedDF-fidelity
上的PEW+BER结果、Oracle粒度边界及cross-binding-map Formal复现。文档同时给出统一证据表、
贡献边界、可写/不可写主张、建议论文结构、正式表图路径、投稿前缺口和网页端GPT任务提示。

```text
deliverables/cle_hfl_full_paper_web_handoff_20260911/
  CLE_HFL_FULL_PAPER_WEB_HANDOFF_ZH.md
```

文档以最新CLE-v2 Formal为主链，早期CLE-v1只作为先导场景说明；明确保留“shortcut mitigation
GO / architecture-uniform utility未建立 / frozen overall plugin NO-GO”的分层结论。该交接包
可用于生成初稿，但不等于已经确认无需补实验；下一步先让网页端GPT完成投稿证据缺口审计。

## Native FedDF-fidelity × coarse PEW+BER Formal完成：机制迁移，插件总门NO-GO

用户指出matched-robust设计不能证明真正插件性后，该设计及其smoke立即作废。现冻结第二底座
原生CE两臂：`fd_b=standard CE+FedDF-fidelity`，`fd_p=PEW-grouped hard BER-weighted CE+
相同FedDF-fidelity`。两臂共享同一CLE场景、初始化、single-view私有batch、公共预算和修复后的
post-local FedDF server distillation；AugMix/JSD/DCL/CDep全部禁用。唯一目标差异是PEW分组与
BER重加权。仍只称protocol-matched FedDF fidelity adapter，不声称官方完整recipe复现。

12轮×16 local batches/client/round Formal已完成，输入审计、配置哈希、48条配对local trace、
checkpoint预测及独立缓存复算均通过：

```text
DSA 0.136989 -> 0.029012, reduction 0.107977 (78.82%)
CI95 [0.106498, 0.109417], 4/4 clients positive -> P1 PASS
operator-grid 18.4917 -> 18.4517 -> L0 FAIL（两臂均低于20%）
last-5 delta: Avg -0.6660, Worst +0.2147, WCCA -0.1000, CFG -13.2350
I0 PASS, L0 FAIL, P1 PASS, P2 FAIL
verdict: NO_GO_PEW_BER_FEDDF_PLUGIN_SEED0
```

允许结论是PEW+BER的CLE shortcut抑制从AsymHFL迁移到native-CE FedDF-fidelity；不允许宣称
通用无损插件或架构一致效用。结果不是单调崩溃：operator-grid pooled仅下降0.04pp，但冻结
last-5 Avg下降0.666pp，且逐客户端效用不一致。不得改门槛、调权重或补seed翻案。

原始Formal包4,496,390 bytes，SHA256
`A6328074227F08A6C89BF68727C4725CEEE826EB9D08DB09626C74A241E20F38`，总耗时0.4012 V100
GPU-hours。报告：

```text
deliverables/cle_v2_feddf_plugin_formal_20260911/RESULT_SUMMARY_ZH.md
```

```text
docs/experiments/current/CLE_V2_FEDDF_PEW_BER_PLUGIN_ZH.md
scripts/openi_cle_v2_feddf_plugin_entry.py
docs/research/status/CLE_HFL_PAPER_CLOSURE_2026_09_11_ZH.md
```

## Oracle粒度Formal完成：真实分组有效，但operator细分无实质收益

固定CLE-v2 `seed0_split0`、gamma0.9、training seed 0、12 rounds的Oracle family/operator/
类别内随机operator三臂Formal已完成，输入审计、配置哈希和48条配对训练轨迹通过；独立缓存复算
与平台JSON完全一致。

```text
DSA: OF 0.017232, OO 0.015783, RO 0.067895
RO-OO 0.052112, CI95 [0.051231, 0.052983] -> G1 PASS
OF-OO 0.001449, CI95 [0.001086, 0.001790] -> G2 FAIL
grid Avg: OF 21.9333, OO 21.5200, RO 18.7817 -> L0 FAIL
last-5 Avg: OF 21.0960, OO 20.0273; zero-recall均13 -> G3窄幅FAIL
verdict: NO_GO_OPERATOR_GRANULARITY_GAP
hierarchical_pew_training_authorized: false
```

主结论由G2决定：operator相对family的绝对DSA改善仅`0.001449`，距离`0.02`门槛约13.8倍，
按客户端还出现一正一负的明显异质性。真实operator分组相对随机分组显著有效，说明环境对应关系
确实重要；但粗family已经捕获几乎全部可用粒度收益。不得实现层次化/operator PEW，或用调参、
补seed、改门槛复活。该结果不解决ShuffleNet/client2任务效用问题。

原始包6,633,253 bytes，SHA256
`B133F578255308764A1AB6ECD41ACB66421FA75A73A75AF7864BA16681D7054C`；总耗时3.4518 V100
GPU-hours。报告：

```text
deliverables/cle_v2_oracle_granularity_formal_20260911/RESULT_SUMMARY_ZH.md
```

## DSA理论缓存验证完成

DSA三个预注册命题已在Stage-1正式预测缓存上以CPU零训练方式验证：exchangeable projection
的DSA为`-2.50e-20`，gamma0经验最大绝对DSA为`0.001914`；HFL/Local的11点概率混合曲线
严格单调，最大仿射误差`2.78e-17`；三个完全相同预测视图的最大JSD为0，而h9 HFL DSA仍为
`0.119644`。全部冻结门槛通过，但只支持代数性质、经验零点和JSD不充分反例，不外推跨场景结论。

```text
docs/experiments/current/CLE_DSA_THEORY_CACHE_VALIDATION_ZH.md
deliverables/cle_dsa_theory_validation_20260911/
```

## Pure PEW+BER Stage-2 Formal完成：CLE抑制有效，原四门总判定NO-GO

固定`seed0_split0` gamma0.9、training seed 0、12 rounds、每客户端每轮16 batches的纯插件A/B
已完成：

```text
h9_b = AugMix/JSD/DCL + strict AsymHFL-val
h9_p = h9_b + frozen public PEW + hard BER
```

CDep未使用，48条local trace完全匹配。正式结果为：

```text
DSA 0.119644 -> 0.041252, reduction 0.078392 (65.52%)
source-bootstrap CI95 [0.077191, 0.079601], 4/4 clients positive
last-5 delta: Avg +1.7323, Worst -0.3760, WCCA +0.3500, CFG -9.2600
gates: I0 PASS, L0 PASS, P1 PASS, P2 FAIL
frozen verdict: NO_GO_PEW_BER_STAGE2_SEED0
```

P2仅因预注册`Worst>=+1.0`失败；WCCA通过。事后论文解释可记为`CLE mitigation efficacy: GO / architecture-uniform
utility: NOT ESTABLISHED`，但不得覆盖原Formal verdict。结果包4,454,630 bytes，SHA256为
`1719D2C3801986FCA7BAAEF9CC89AFCCD5D7818470C94AA67C4139FFC993CD79`。协议、结果与归因为：

```text
docs/experiments/current/CLE_V2_PEW_BER_STAGE2_OPENI_ZH.md
scripts/openi_cle_v2_plugin_stage2_entry.py
scripts/analyze_cle_v2_plugin_architecture_attribution.py
deliverables/cle_v2_plugin_stage2_architecture_attribution_20260910/
```

零训练归因发现client2/ShuffleNet的operator-grid accuracy下降5.1733，但不能归因为“小模型容量”，
因为架构与非IID客户端划分固定绑定。损失为类别选择性重分配：automobile/ship/truck召回降为0，
airplane/horse分别提升29.60/21.20。PEW误分不能单独解释（automobile的PEW family accuracy约80%仍
坍缩），全局BER权重过大也不能单独解释（client2最大样本乘数四客户端最低）。当前最准确定位是
`ShuffleNet/client2 pair上的类别决策重分配`。下一步先讨论一个架构×数据交叉的低成本Kill Test；
不得直接调BER权重、补seed或把相关性写成因果。

本地进程直接调用`D:\anaconda3\envs\pytorch\python.exe`会继承Codex优先PATH并可能加载冲突DLL；
已复现原生退出码`0xC06D007F`。改用`D:\anaconda3\Scripts\conda.exe run -n pytorch python`
后Matplotlib与RTX 3050 CUDA均通过。后续本地实验统一完整Conda启动。

## CLE-v2 Mechanism Stage-1 Formal：四门全过，正式 GO

2026-09-10 完成固定 `gamma0/gamma0.9 × HFL/Local` 四臂、training seed 0、12 rounds Formal。
输入审计 PASS，四臂均完成，gamma 内 HFL/Local 本地轨迹匹配；PEW/BER/CDep 均未使用。
结果包 SHA256 为 `A23312C97A1B9FE2A4DAA8341BB83CD326553A550726CE626097FF68AF4FF4B2`。

```text
pooled DSA: h0_b -0.000245, h9_b 0.119644, l0_b -0.001914, l9_b 0.106046
HFL CLE effect:   0.119889, source-bootstrap CI95 [0.118050, 0.121562]
Local CLE effect: 0.107960, source-bootstrap CI95 [0.106145, 0.109678]
communication add-on: 0.011929
Local/HFL share: 90.05%
h9 shuffled-binding: null p95 0.029559, p=0.000999
```

L0/M1/M2/M3 全部通过，verdict 为 `GO_CLE_V2_MECHANISM_STAGE1`；不触发32-batch补跑。
该结果证明固定 CLE-v2 场景中存在 binding-specific directional shortcut，且机制主要
local-first；通信仅在 pooled 平均上形成较小附加效应，客户端通信差值并非全为正。它不证明
PEW+BER 有效，也不证明跨训练 seed 或跨 CLE 场景成立。40,000 是可用私有数据集规模，不代表
每个模型完整遍历全部40,000个唯一样本。

论文机制表、图和独立复算报告位于：

```text
docs/experiments/current/CLE_V2_MECHANISM_STAGE1_OPENI_ZH.md
deliverables/cle_v2_mechanism_stage1_20260910/
```

该纯插件A/B现已作为Stage-2完成实现和本地smoke。不得把旧三seed`PEW/BER+CDep`结果写成纯
PEW+BER-only归因；粒度消融和其他底座必须等待Stage-2 Formal verdict。

## CLE-v2 × PEW+BER 八臂 OpenI Benchmark 已通过，Formal 因成本未授权

用户已批准完成统一的 `HFL/Local × gamma0/gamma0.9 × baseline/plugin` 八臂实现、正式数据与公共 PEW 准备，但未批准 OpenI Formal。正式包、静态审计、5/5 单元测试以及八臂一批次 CUDA smoke 均已完成；同一 gamma 下四臂的 source/AugMix 首批轨迹完全一致。PEW 只在公共 CIFAR-100 上训练一次并冻结；真实 corruption metadata 仍为报告/DSA 专用。

OpenI V100S `mode=benchmark` 已完成。结果包 SHA256 为
`3D3112775B69A794729F4391E8A45EFA3B31F738332D2EA3D90520BDA11194E4`；输入 lineage、
八臂配置及 gamma00/gamma09 内配对训练轨迹均通过完整性审计。八臂实际运行耗时
`1550.4681 s`，峰值显存 `5394.32 MB`。完整协议与冻结六门槛见：

```text
docs/experiments/current/CLE_V2_PEW_BER_FACTORIAL_CLOSURE_OPENI_ZH.md
scripts/openi_cle_v2_factorial_entry.py
```

benchmark 每客户端只执行 8 个 local batches；Formal 为 132 batches、12 rounds。一阶
换算约 `78.45 V100 GPU-hours`，且未计准完整 audit/test/DSA 扩展开销。因此当前判定为
`BENCHMARK_PASS / FORMAL_NOT_AUTHORIZED`。本阶段没有产生科学结果；benchmark 准确率禁止引用。
精确审计见 `deliverables/cle_v2_factorial_benchmark_20260909/RESULT_SUMMARY_ZH.md`。

首次 OpenI benchmark 在首臂 `h0_b` 的 local phase 以 `SIGABRT` 退出。复现审计发现
benchmark/formal 原配置启用了 `num_workers=2`，而 AugMix 数据变换含局部 Lambda；该路径在
Windows 明确触发不可序列化错误，并在 OpenI worker 进程中不稳定。现已将八臂所有模式固定为
`num_workers=0`；这只改变加载吞吐，不改变样本、batch、随机种子、损失、轮数或八臂协议。
修复后原失败臂已按完整 benchmark 设置（每客户端 8 batches）本地 CUDA 跑通，5/5 聚焦测试
通过。失败任务不构成科学结果；成功 benchmark 也只用于链路和成本判断。

2026-09-09 正式输入包已通过 `openi==3.0.1` 命令行上传至
`chujiu/CLE_v2_Factorial_Seed0_PEW_20260909`，CLI 返回 100%。由于上传使用的 Token 曾在聊天
中明文出现，必须撤销并轮换；仓库只记录 CLI 流程与本机凭据路径，不保存 Token。当前不允许
创建 Formal、付费长任务或多种子任务；下一步先讨论降本或代表性 full-round 成本测试。

## Latest Artifact: CLE-HFL / DSA / Local-First / PEW+BER Web Discussion Handoff

A self-contained GPT Web discussion document now records the complete four-stage research chain,
exact mathematical objects and results, RAHFL inheritance, PEW+BER evidence limits, frozen negative
routes, and the mandatory questions for any proposed plugin extension. It explicitly separates the
CLE-v1 Phase-A0/A1a mechanism evidence from the CLE-HFL v2 PEW+BER method evidence and does not
authorize implementation or experiments:

```text
deliverables/cle_hfl_pew_ber_plugin_discussion_20260908/
  CLE_HFL_PEW_BER_GPTWEB_HANDOFF_ZH.md
```

## Latest Decision: WEC-BER Phase-0 Fails Public Error Transfer

The zero-training, CPU-only WEC-BER witness-error transfer gate is complete. The primary channel was
corrected before execution to a `6 observed x 5 latent` matrix: PEW unknown remains an observable
outcome but is not treated as a base corruption family. Each operator cross-fit scores only its true
family column. Public outputs were sealed before any private oracle could be opened.

```text
G1 numerical identifiability: PASS
G2 operator error transfer:   FAIL
G3 public recovery:           PASS
G4 private support/risk:      NOT OPENED
verdict:                      NO_GO_WEC_BER_ERROR_TRANSFER
TRAINING_NOT_STARTED
```

The pooled public Q is full rank with min singular value `0.258820` and condition number `3.813622`,
but operator cross-fit median/p75 column L1 are `0.309333/0.526667`, above the frozen `0.25/0.35`
limits. Dominant-confusion preservation is `68.75%`. Severity dependence is also high (max
Frobenius `0.649774`, maximum diagonal-recall range `57.50 pp`). Therefore pooled invertibility does
not establish a transferable PEW error channel. G3 cannot override the mandatory G2 failure.

Private oracle, DSA and GPU were not opened/used. The exact PEW+BER archive also lacks a classifier
checkpoint (`save_final=false`), so private risk recovery was independently unavailable. Do not
revive WEC-BER by deleting hard operators, selecting families, tuning lambda/threshold/gates, adding
seeds, or implementing severity-aware training. Full evidence:

```text
deliverables/wec_ber_phase0_20260907/RESULT_SUMMARY_ZH.md
deliverables/wec_ber_phase0_20260907/PHASE0_MANIFEST.json
scripts/analyze_wec_ber_phase0.py
fedprime/methods/witness_error_correction.py
configs/wec_ber_phase0_seed0.json
tests/test_witness_error_correction.py
```

## Current Objective: PEW Paper Convergence / Web Draft Handoff Ready

The user has frozen LCRE/CVRS and authorized a conservative small-paper convergence path. The exact
final method is `calibrated hard PEW + hard BER + AugMix/JSD/DCL + strict AsymHFL-val`, with CDep
removed. A zero-GPU static code/evidence audit is complete. The original implementation and entries
remain present; private corruption metadata is diagnostic-only, while training uses hard PEW
pseudo-environments and fit-only client-local class-by-environment counts.

The paper package is:

```text
deliverables/pew_paper_convergence_20260906/PEW_PAPER_WEB_HANDOFF_ZH.md
deliverables/pew_paper_convergence_20260906/PEW_CODE_AUDIT_ZH.md
deliverables/pew_paper_convergence_20260906/EVIDENCE_LEDGER_ZH.md
deliverables/pew_paper_convergence_20260906/TABLE1_MAIN_BASELINES.csv
deliverables/pew_paper_convergence_20260906/TABLE2_ABLATIONS.csv
deliverables/pew_paper_convergence_20260906/TABLE3_OPERATOR_LOO.csv
```

Primary exact-method evidence is fixed-scenario, training-seed-0, 12-round main comparison,
ablation, operator-level LOO and efficiency. Historical three-seed and 40-round positive packages
included CDep and must remain supporting early-system evidence, never exact PEW+BER evidence. The
paper must be framed as a controlled CLE-HFL benchmark plus taxonomy-assisted empirical mitigation,
not taxonomy-free method novelty or universal SOTA. No experiment is active or authorized. The next
action is a web-GPT manuscript draft followed by a sentence-level evidence audit in this repository.

## Current Objective: LCRE M0 Implemented / Local Benchmark Complete / Formal Locked

The user authorized a new cheap method gate for Label-Conditioned Response Equalization (LCRE).
LCRE penalizes the class-balanced between-label component of centered PRIME logit responses,
`mean_q Var_c(E[delta_q|Y=c]) / stopgrad(E_q_bal)`. It uses only private fit images and task labels;
it does not read public CIFAR-100 carriers, corruption metadata, severity, CLE binding or DSA during
training. It is a method hypothesis, not an identification, novelty or causal-mechanism claim.

Implementation is isolated from CVRS history:

```text
method: fedprime/methods/lcre.py
runner: scripts/run_cle_lcre_m0.py
OpenI:  scripts/openi_cle_lcre_m0_entry.py
config: configs/cle_lcre_m0_seed0.json
spec:   docs/experiments/current/CLE_LCRE_M0_CHEAP_METHOD_GATE_ZH.md
tests:  tests/test_lcre.py
```

Focused tests are `13/13 PASS`. The real-checkpoint CUDA smoke completed on RTX 3050 for
ResNet10/client0 and MobileNetV2/client3 with Baseline/Private-PRIME-JSD/LCRE. All output checkpoints
strict-loaded; private/AugMix traces matched across all three arms per architecture; JSD/LCRE probe
traces matched; BN running-stat audits passed; taxonomy/public/oracle assets were not opened. LCRE
active-class counts were 6 and 7 in smoke, with zero skips. Verdict:
`SMOKE_ONLY_NO_SCIENTIFIC_DECISION`.

The corrected 8-step local benchmark also passed all integrity checks. LCRE active-class counts were
`{5:1,6:1}` for ResNet10 and `{7:2}` for MobileNetV2; skip rate was zero. The wall-clock projection
for the complete six-arm, three-epoch training portion is `8150.01 s / 2.2639 RTX-3050 GPU-hours`,
excluding final Phase-A0 evaluation. This local number cannot establish the frozen `<=1 V100
GPU-hour` cost gate. Verdict: `BENCHMARK_ONLY_NO_SCIENTIFIC_DECISION`.

No Formal has started. The next permitted action requires user direction: either stop, or run an
OpenI V100 benchmark using the existing 109142359-byte CVRS M0 v2 archive to obtain a platform-valid
cost estimate. Formal remains locked behind a later explicit user approval and
`--mode=formal --confirm-formal`. Do not tune lambda, active-class rules, probes, epochs or gates.

## Current Objective: Post-CVRS Research Decision / No Active Experiment

The user explicitly ended the open-ended P5/P6/P7 mechanism-audit loop and authorized implementation
of one working method candidate:

```text
CVRS = Class-Visible Routing Suppression
```

For unlabeled public carriers and frozen generic probes, CVRS penalizes normalized persistent
class-directional logit response, `mean_q ||mean_u delta_q(u)||^2 / stopgrad(E_q)`. It does not infer
corruption taxonomy or a private CLE binding. M0 is a cheap matched local-adaptation kill test from
the existing H9 round-40 ResNet10/client0 and MobileNetV2/client3 checkpoints with three arms:
unchanged private AugMix/JSD/DCL only, plus ordinary public JSD, or plus CVRS. The historical artifacts
contain no optimizer state, so all arms use a fresh matched Adam and the experiment must be described
as short adaptation rather than seamless round-41 continuation.

Implementation, focused unit tests, a real-checkpoint CUDA tiny smoke and a local CUDA benchmark are
complete. Unit tests are 7/7 PASS, including one-batch numerical equality with the original RAHFL
private loss. Smoke passed both architectures and all three arms; private batch/AugMix trace hashes
were identical across arms. Smoke verdict is `SMOKE_ONLY_NO_SCIENTIFIC_DECISION`.

The local 8-private-step benchmark also preserved matched traces and returned
`BENCHMARK_ONLY_NO_SCIENTIFIC_DECISION`. On the RTX 3050 it projected `7786.66 s / 2.163
single-GPU hours` for the six-arm 3-epoch training portion, excluding final held-out routing and DSA
evaluation. That local estimate has now been superseded for cost planning by the completed OpenI
V100S benchmark below.

The final compact archive is `109142359` bytes with SHA256
`E9427A55DBE2545AF9D5A1EBD8BEA5B18C41C84D7FE89D06674165F4109E3818`. It contains only private
images/labels for clients 0/3 and no private corruption IDs, methods, severities or source metadata.
The M0-specific loader never opens such metadata. A local smoke verified all six arms and matched
private traces after this tightening. The older 172255488-byte package is superseded and must not be
uploaded.

The OpenI benchmark is now complete on `Tesla V100S-PCIE-32GB`. All frozen input, checkpoint and
Bank-A/B hashes matched; evaluation assets were not extracted; and each architecture's three arms
used an identical private batch/AugMix trace. Mean private/public step times were `0.117390/0.124062 s`.
The projected six-arm, three-epoch training portion is `328.047 s / 0.091124 single-GPU hours`,
excluding held-out routing and final DSA/accuracy evaluation. This is about `23.74x` faster than the
local RTX 3050 projection. Archive SHA256 is
`570BC2B57E8012750DCCD575E617A675E3C492A3E429F6BD25FA202700E6AE7D`; verdict remains
`BENCHMARK_ONLY_NO_SCIENTIFIC_DECISION`.

```text
raw: outputs/openi_downloads/cle_cvrs_m0_seed0_benchmark/cle_cvrs_m0_seed0_benchmark_outputs.tar.gz
```

```text
spec:   docs/experiments/archive/CLE_CVRS_M0_CHEAP_METHOD_GATE_ZH.md
config: configs/cle_cvrs_m0_seed0.json
method: fedprime/methods/cvrs.py
runner: scripts/run_cle_cvrs_m0.py
OpenI:  scripts/openi_cle_cvrs_m0_entry.py
packer: scripts/prepare_cle_cvrs_m0_openi_input.py
tests:  tests/test_cvrs.py
```

Frozen M0 details: public training uses only K0-B Ua (500 unlabeled CIFAR-100 carriers) with Bank A;
held-out routing uses disjoint Ub positions 500:756 with Bank-B probes 0:15. Public steps freeze BN
running statistics. Lambda was set once per regularized arm to 10% of the initial exact private-loss
gradient norm and then frozen. Formal sealed all taxonomy-free training and held-out outputs before
opening the existing DSA oracle. Communication was not modified and no detector trigger, CRSF or
lambda grid was used.

The seed-0 Formal is now complete and independently checked at the artifact/gate-arithmetic level.
Archive SHA256 is `5916858CC71A7AFF1F18B4EEB90F7D3D0C9A13E0B695BFD2F7F7B278861DAB27`.
The taxonomy-free result seal and all six output checkpoint hashes matched. ResNet10 passed all four
gates: CVRS reduced DSA `0.293632 -> 0.219023` (`25.409%`), beat JSD by `0.036972`, and improved
Avg/Worst by `0.500/2.800 pp`. MobileNetV2 reduced DSA `0.172066 -> 0.129098` (`24.972%`) and
improved Avg/Worst by `1.4375/6.100 pp`, but failed the decisive CVRS-vs-JSD gate: JSD DSA was
`0.116098`, so `DSA_JSD - DSA_CVRS = -0.013000`, below the frozen `+0.02` threshold.

```text
verdict: NO_GO_CVRS
full_hfl_training_authorized: false
report: deliverables/cle_cvrs_m0_formal_20260905/RESULT_SUMMARY_ZH.md
raw: outputs/openi_downloads/cle_cvrs_m0_seed0_formal/cle_cvrs_m0_seed0_formal_outputs.tar.gz
new-session prompt: deliverables/cle_cvrs_m0_formal_20260905/NEW_SESSION_PROMPT_ZH.md
```

CVRS lowered its taxonomy-free routing proxy more than JSD on MobileNetV2, yet had worse oracle DSA;
the proxy-to-harm link is therefore not architecture-stable. Do not tune lambda, alter the gate, use
pooled means to override the per-architecture contract, add seeds, or start full HFL. CVRS is frozen
as a negative method result.

## Immediate Next Action

There is no active training, OpenI task or implementation candidate. The CLE-HFL scenario remains
empirically established, but the latest taxonomy-free mitigation is not a method GO. The next session
must first make a research-level decision using the existing evidence; it must not restart an old
negative route merely because a new chat has less context.

Any new method proposal must confront the latest counterexample: a generic public-response proxy can
fall substantially while the true class-corruption DSA is worse than ordinary Public-JSD on another
architecture. A proposal therefore needs either an identifiable signal that is closer to harmful
pairwise class routing, an explicitly justified additional observable, or a narrower claim. Do not
implement or run anything until that proposal has a frozen mathematical objective, distinction from
Public-JSD/PEW/CRSF/CVRS, a minimal attribution design, and a cheap kill gate.

If a later implementation reaches OpenI readiness, follow the required launch card in `AGENTS.md`:
state commit/push status, dataset reuse or upload, exact file path/bytes/SHA256, startup file, every
parameter/value, GPU/cost, expected archive, download folder, metrics and frozen gates.

## Latest Decision: P4 Rejects HFL Decoupling; Marginal Profile Cannot Specify Pairwise Action

P4 used only sealed K0-B/P2, Phase-A1a, P3-A clean-base and P3-A permutation/null outputs. It ran no
model inference, GPU/OpenI, PRIME, training or permutation search. The harmful matrix uses exactly the
original DSA binding-family and valid-source condition, only for post-hoc explanation.

```text
verdict: GENERIC_ROUTING_ALIGNS_WITH_HARMFUL_ROUTING_BUT_TARGET_RULE_FAILED
recommendation: INFORMATION_MAY_EXIST_IDENTIFIABILITY_AUDIT_REQUIRED
method_go: false
```

The proposed HFL-vs-Local decoupling hypothesis is false: H9 mean generic/harmful cosine/Spearman is
`0.8496/0.7091`, versus L9 `0.8459/0.4667`; both have Top-3 overlap `0.8333`. The split instead comes
from how the fixed rank reversal acts on the full pairwise harmful-routing matrix. H9 targeted signed
destructive percentile is only `42.5%`, while L9 is `100.0%`; this matches the P3-A DSA split of
`60.1%` versus `0.0%` (lower DSA percentile is better).

Generic probes therefore recover class marginal salience but have not identified the pairwise map
needed for intervention. P2/P3-A remain NO-GO. Do not search a better permutation, use oracle M_harm
as a loss, start P3-B or train. If the user continues, the only permitted next step is a paper-level
identifiability audit of whether taxonomy-free observables can determine the missing pairwise map.

```text
report: deliverables/post_no_go_p4_routing_targetability_gap_20260904/P4_ROUTING_TARGETABILITY_GAP_AUDIT.md
analyzer: scripts/analyze_post_no_go_p4_routing_targetability_gap.py
```

## Latest Decision: P3-A Complete / Generic Profile Not a Valid HFL Targeter

The user authorized the exact missing-data completion: the same 1,000 Phase-A1a CIFAR-10 clean
sources were forwarded through all 16 H0/H9/L0/L9 round-40 checkpoints. This was clean-only local
RTX 3050 inference: no training, backward, corruption/PRIME generation or checkpoint modification.
Disabling Ampere TF32 matched the sealed V100 reference within `5.36e-7` maximum probability error,
with 100% argmax agreement. The output is `4 x 4 x 1000 x 10`, SHA256
`4D24CFC...0A7A7F`.

The original frozen P3-A then ran as a pure CPU output-space counterfactual. K0-B Bank-A + carrier
half Ua alone defined each arm/client rank-reversal class permutation. Seed `20260904` generated
1,000 unique random derangements per arm/client before binding, corruption family or DSA were read.
All response magnitude/geometry/K0-B-risk invariants passed; maximum error was `3.64e-10`.

```text
verdict: CLASS_IDENTITY_CAUSAL_BUT_GENERIC_PROFILE_NOT_TARGETING
status:  NO_GO_TO_METHOD
```

H9 DSA changed `0.204270 -> -0.013220` and L9 `0.205189 -> -0.061513`, with 4/4 clients positive.
However, the decisive HFL targeting gate failed: H9 targeted was at random-null percentile `60.1%`,
not the required bottom 10%. L9 alone was at `0.0%`. Thus changing class identity strongly changes
signed DSA, but the P2 taxonomy-free profile does not identify a specifically harmful HFL routing
assignment better than random. P2 remains an observational descriptor only. Do not run P3-B, tune
the permutation/profile, design a routing loss or start training.

```text
spec: docs/experiments/archive/P3A_ROUTING_IDENTITY_CAUSAL_AUDIT_ZH.md
clean exporter: scripts/run_p3a_clean_base_completion.py
analyzer: scripts/analyze_post_no_go_p3a_routing_identity.py
report: deliverables/post_no_go_p3a_routing_identity_causal_audit_after_clean_completion_20260904/P3A_ROUTING_IDENTITY_CAUSAL_AUDIT.md
```

## Latest Decision: P2 CLE-Specific Class-Visible Routing Audit Complete

P2 reused the complete K0-B round-40 H0/H9/L0/L9 response grid: four heterogeneous clients, two
independent 64-recipe PRIME banks and two disjoint 500-carrier halves. It ran pure NumPy analysis
only: no checkpoint load, model inference, PRIME generation, training, GPU or OpenI. All 16 response
hashes and their Phase-B0 final-round checkpoint lineage matched. Taxonomy-free outputs were written
and SHA256-sealed before Phase-A1a DSA and original K0-B risk were opened.

```text
CLE_SPECIFIC_CLASS_VISIBLE_ROUTING
+ CLASS_ROUTING_EXCEEDS_GENERIC_FRAGILITY
status: CANDIDATE_MECHANISM_FOR_CAUSAL_AUDIT
```

Across all eight system/bank/half pooled slices, the mean-client H9/H0 or L9/L0 ratios were
`1.596--2.008x` for output-spectrum concentration, `4.178--5.262x` for normalized positive
class-routing strength and `2.176--2.614x` for class-profile concentration. Every slice had 4/4
positive-chi clients. Strong-CLE class profiles were highly stable: minimum cross-half cosine
`0.997664`, minimum cross-bank cosine `0.975400`. Raw centered-response energy increased only
`2.154--3.187x`, so the normalized structural contrast is not just uniform generic fragility.

The new object does not obviously reduce to K0-B R. Across all 16 observations, positive routing
strength correlates with DSA at Pearson/Spearman `0.9810/0.8969`, compared with K0-B R at
`0.8648/0.8616`; its residual Pearson association after K0-B R is `0.9305`. More importantly, across
the eight matched CLE effects, positive routing-strength delta tracks DSA delta at
`0.9459/0.9524`, while `chi_out` delta does not (`-0.0030/0.1667`). Therefore the candidate is the
explicit stable nuisance-to-class routing profile/strength, not another scalar spectrum detector.

This is still observational, single-seed and retrospective. It does not revive CRSF and does not
authorize training or a new loss. The next permitted step is a paper-only causal-routing audit
design that must isolate routing identity/strength from raw response magnitude and K0-B detection;
no paid experiment is currently authorized.

```text
report:   deliverables/post_no_go_cle_specific_routing_audit_20260904/P2_CLE_SPECIFIC_ROUTING_AUDIT.md
seal:     deliverables/post_no_go_cle_specific_routing_audit_20260904/primary_taxonomy_free_manifest.json
analyzer: scripts/analyze_post_no_go_cle_specific_routing_p2.py
```

## Latest Decision: Post-NO-GO Class-Readout Audit P1 Complete

The final zero-cost representation audit loaded only CPU state dictionaries and existing
K1-C-Minimal moments/Grams/DSA. It ran no model inference, PRIME generation, optimization, GPU or
OpenI job. All checkpoint/classifier hashes and representation dimensions matched; all 24 response
matrices reconstructed their saved Grams with maximum error `9.55e-13`.

```text
READOUT_COUPLING_REMAINS_INTACT
+ GLOBAL_CHI_MISSES_CLASS_VISIBLE_GEOMETRY
+ READOUT_WEIGHTED_GEOMETRY_TRACKS_DSA
status: CANDIDATE_MECHANISM_FOR_NEXT_AUDIT
```

CRSF's class/probe routing-matrix cosine is `0.995453` for ResNet10 and at least `0.999689` for
MobileNetV2; dominant-mode readout-coupling cosine is at least `0.997850`; Top-3/Top-5 class-norm
sets remain unchanged. Yet the exploratory readout-weighted chi tracks DSA changes better than
global chi: after removing the functionally duplicated L9/ResNet rows, descriptive Pearson/Spearman
are `0.9980/0.9429` versus `0.9643/0.7143`. RawSpec supplies sign counterexamples where global chi
falls while readout-weighted chi and DSA worsen.

This is not a method GO and does not revive CRSF. H0/L0 feature-space responses, independent seeds
and full client/architecture coverage are missing, so CLE specificity and causal mediation remain
unproven. No new training or paid experiment is authorized.

```text
report:   deliverables/post_no_go_class_readout_audit_20260904/P1_CLASS_READOUT_ROUTING_AUDIT.md
assets:   deliverables/post_no_go_class_readout_audit_20260904/ARTIFACT_AVAILABILITY.md
analyzer: scripts/analyze_post_no_go_class_readout_p1.py
```

## Latest Decision: Post-NO-GO Mechanism Audit P0 Complete

The CPU-only P0 audit is complete. It used only existing K0-B, K1-B0, K1-C0 and K1-C-Minimal
artifacts; it loaded no checkpoint, generated no PRIME view, ran no model forward/backward pass and
used no GPU or OpenI job.

The allowed mechanism diagnoses are:

```text
GLOBAL_SPECTRUM_IS_WEAK_PROXY
+ CLASS_ROUTING_REMAINS_INTACT
+ ARCHITECTURE_DEPENDENT_CONTROLLABILITY
+ SPECTRAL_REDUCTION_BY_TAIL_REDISTRIBUTION
```

CRSF preserved the class-routing vector almost exactly: H9/L9 client-binding cosines were
`0.998579/0.998559`, rank correlations `1.000000/0.998496`, and Top-3/Top-5 overlap was 100%.
Pooled chi-to-DSA conversion efficiency was only `0.433/0.423`. Spectrally, CRSF reduced lambda-1
by 6.43% on average but increased tail energy by 6.21%; the principal-vector cosine remained
`0.999693`. ResNet10 carried most of the weak effect, while MobileNetV2 barely responded. H9/L9
client0 outputs are bit-identical and must not be counted as independent ResNet replications.

```text
report:   deliverables/post_no_go_mechanism_audit_20260904/POST_NO_GO_AUDIT.md
inputs:   deliverables/post_no_go_mechanism_audit_20260904/ARTIFACT_AVAILABILITY.md
analyzer: scripts/analyze_post_no_go_mechanism_p0.py
```

K1-C-Minimal remains `NO_GO_CRSF_INTERVENTION`; this audit does not authorize tuning, B-to-A,
additional architectures, replication, full training or a new method. There is currently no paid
experiment to run. The next step is a research decision about whether CLE should be approached at
the class-conditional routing level or whether the representation-intervention branch should stop;
P0 itself does not make that decision.

## Latest Decision: K1-C-Minimal Causal Intervention NO-GO

The old exact K1-C-FULL route is frozen as `SUPERSEDED_BEFORE_FORMAL`. It produced no calibration or
formal scientific result and must not be restarted. Its specification and implementation remain only
for provenance. K1-C0 remains a 10/10 observational GO: it established a CLE-associated generic
response-spectrum concentration, not that CRSF surgery works.

K1-C-Minimal is now implemented to test only the missing causal arrow:

```text
reduce response-spectrum concentration -> does real CLE DSA decrease?
```

The preregistered primary uses H9/L9, ResNet10/client0 and MobileNetV2/client3, A-to-B only, and
Frozen/CRSF/RawSpec. Correction uses 512 prespecified D_surgery carriers and 16 prespecified Bank-A
probes for five accepted steps at initial LR 1e-4. Every step retains exact post-update objective,
anchor-KL <= 0.02, rollback and deterministic LR halving. There is no separate LR calibration.
Evaluation remains full and independent: D_holdout 2,000 x all 64 Bank-B probes, sealed before CLE
binding and DSA are opened.

```text
spec:    docs/experiments/current/CLE_K1_C_MINIMAL_CAUSAL_GATE_OPENI_ZH.md
config:  configs/cle_k1_c_minimal_seed0.json
runner:  scripts/run_cle_k1_c_minimal.py
OpenI:   scripts/openi_cle_k1_c_minimal_entry.py
tests:   tests/test_cle_k1_c_minimal.py
```

Focused regression is 14/14 PASS. A real-checkpoint CUDA smoke completed with verdict
`SMOKE_ONLY_NO_SCIENTIFIC_DECISION`: frozen selection hashes verified, both CRSF and RawSpec accepted
one exact step, all metrics were finite, bounded in-memory streaming wrote no transformed-input disk
cache, and no oracle/evaluation assets were loaded. This is execution evidence only.

The OpenI benchmark completed and independently passed the engineering cost gate. It ran one H9/ResNet10 context without
oracle/evaluation assets, used 544 MiB bounded prefix arrays and 341.9 MiB peak CUDA allocation, and
projected Minimal Formal at 894.39 seconds / 0.2484 single-GPU hours. Allow 30--45 minutes as a
conservative 2--3x envelope because MobileNetV2 was not directly timed and oracle cost was proxied.
This was not scientific evidence.

Minimal Formal has now completed and was independently recomputed from the sealed response moments and
oracle predictions. Verdict: `NO_GO_CRSF_INTERVENTION`. H9/L9 CRSF unseen-chi reductions were only
`5.369%/5.452%` versus the frozen 15% gate; CRSF-minus-RawSpec advantages were only
`3.838/3.959 pp` versus 10 pp. DSA reductions were `0.005237/0.005193` (`2.322%/2.308%`) versus the
`0.05 or 25%` gate, with only `0.00549/0.00590` advantage over RawSpec versus 0.02. ResNet10 carried
most of the weak effect; MobileNetV2 chi and DSA changes were near zero.

All 31 artifact hashes and 18 pre-oracle seal hashes matched. Raw moments/Gram and all six prediction
files reproduced chi, DSA and reporting metrics exactly. All eight intervention traces completed five
accepted monotone steps; maximum final KL was 0.019646. This is a scientific method failure, not an
execution failure. Stop CRSF: no B-to-A, remaining architectures, tuning, replication or full training.
K1-C0 remains an observational mechanism result only; K0-B remains offline audit only.

```text
benchmark archive sha256: D16E82F85FFA636DBEE50086BF6A083F932BB1F8833F3F7E366F5E90AF24F2D4
formal archive sha256:    E07B9E75E2AEDDE0C1B3A4FF018CE0B4FD90EAA6CB88144D6E0D98588E43D4CA
report: deliverables/cle_k1_c_minimal_formal_20260904/RESULT_SUMMARY_ZH.md
```

## Previous Objective: K1-B0 CDR-SNR Shared Representation Localization

## Current Objective: K1-B0 CDR-SNR Shared Representation Localization

K1-A head-only SDMN formal is now frozen as `NO_GO_DIRECTIONAL_SURGERY`; do not tune or revive it.
K0-B's taxonomy-free detector remains valid, but changing only the classifier head did not close the
detect -> intervene -> CLE reduction loop.

The active stage is the zero-training K1-B0 localization gate. It asks whether the frozen K0-B
high-risk PRIME probes expose a carrier-stable, high-vs-energy-matched-specific and cross-bank
transferable nuisance subspace in the penultimate representations of H9/L9, stronger than matched
H0/L0. It does not yet perform SNR surgery or full FL training.

```text
spec:      docs/experiments/current/CLE_K1_B0_CDR_SNR_OPENI_ZH.md
engine:    fedprime/engine/cle_shared_nuisance_routing.py
analyzer:  scripts/analyze_cle_k1_b0_cdr_snr.py
OpenI:     scripts/openi_cle_k1_b0_cdr_snr_entry.py --mode=formal
selection: fedprime/augmentations/assets/cle_k1_b0/selection_manifest.json
tests:     tests/test_cle_shared_nuisance_routing.py
```

The selection manifest was reconstructed from the independently audited K0-B formal archive
`1E02A16C...88608`; it freezes H9/L9 active probes, top-20% rho probes and weights for both 64-recipe
banks. Local INSPECT verified all 16 frozen checkpoints, both bank hashes, D_select hash
`731B8CFF...F6CA`, and D_rep hash `321C0910...40EE`. The tiny local smoke passed with verdict
`SMOKE_ONLY_NO_SCIENTIFIC_DECISION`; no labels/evaluation assets were read and no optimizer,
backward, training or checkpoint write occurred.

Next action: run the unchanged 535,256,689-byte Phase-B0 OpenI dataset with
`scripts/openi_cle_k1_b0_cdr_snr_entry.py --mode=formal`. Download the compact
`cle_k1_b0_cdr_snr_seed0_formal_outputs.tar.gz`, audit all 20 frozen gates, and stop. A GO only
authorizes design of cross-bank SNR surgery; it does not authorize starting it automatically.

## Latest Formal Gate: K0-B v2 Taxonomy-Free Generic Probe

K0-A formally passed and K0-B v2 is now implemented without training or checkpoint writes. Its
primary object is carrier-stable plus class-selective response, not ordinary split-direction
reproducibility:

```text
spec:       docs/experiments/current/CLE_GENERIC_PROBE_K0B_OPENI_ZH.md
bank code:  fedprime/augmentations/frozen_prime.py
statistics: fedprime/engine/cle_generic_probe_gate.py
analyzer:   scripts/analyze_cle_generic_probe_k0b.py
OpenI:      scripts/openi_cle_generic_probe_k0b_entry.py --mode=smoke
tests:      tests/test_cle_generic_probe_k0b.py
```

Two complete 64-recipe PRIME banks are versioned under
`fedprime/augmentations/assets/cle_generic_probe_k0b/`. Their preregistered canonical hashes are
`6CAE529D...3DC01` and `4A53497E...BF4E`. Every primitive composition, spectral state,
displacement field, color coefficient, filter kernel, strength, mixture weight and depth is fixed
before inference and reused for every carrier.

The formal OpenI result was independently verified from all 16 raw response tensors and is
`GO_TO_K1_CHECKPOINT_SURGERY`. HFL and Local each passed all eight frozen gates; generic-fragility
kill was false. HFL K delta was `+0.252727`, combined R ratio `4.901569`, and both bank ratios were
`5.739226/4.317300`. Local K delta was `+0.232752`, combined R ratio `4.385780`, and both bank ratios
were `5.166668/4.094945`. Both systems had 4/4 positive-R clients. Manual S/Dcf/K/R recomputation
matched the returned metrics to maximum absolute error `5.56e-17`.

```text
result:  cle_generic_probe_k0b_seed0_formal_outputs.tar.gz
bytes:   234888047
sha256:  1E02A16C765D8AB976A692D444FA9DAEBE38C30F8279CD6DCCFC49D1BFF88608
report:  deliverables/cle_generic_probe_k0b_20260902/RESULT_SUMMARY_ZH.md
```

K1-A head-only SDMN is now implemented through INSPECT, smoke and numerical-calibration modes:

```text
spec:    docs/experiments/current/CLE_K1_SDMN_HEADONLY_OPENI_ZH.md
engine:  fedprime/engine/cle_sdmn_headonly.py
runner:  scripts/run_cle_k1_sdmn_headonly.py
OpenI:   scripts/openi_cle_k1_sdmn_headonly_entry.py --mode=smoke
tests:   tests/test_cle_sdmn_headonly.py
```

INSPECT verified all 16 checkpoints, both frozen banks, CIFAR-100 and the existing CLE evaluator
assets. Focused K1/K0 regression is 20/20 PASS. The local H9-client0/A-to-B tiny smoke ran Frozen,
Targeted, Direction-Sham, Random-Probe and Generic-Invariance, wrote full checkpoints/traces/hashes,
kept every anchor KL below 0.003, and reproduced identical split/selection/features/metrics/traces in
a second run. Its verdict is only `SMOKE_ONLY_NO_SCIENTIFIC_DECISION`.

The OpenI smoke is now independently audited and passed: archive/manifest hashes matched, public
split overlap was zero, all four surgery objectives decreased, maximum anchor KL was `0.002898`,
all checkpoints changed only `linear.weight/bias`, and raw unseen responses reproduced reported
S/Dcf/K/R exactly. Verdict remains `SMOKE_ONLY_NO_SCIENTIFIC_DECISION`.

The OpenI calibration artifact was independently audited. All 16 client/fold cases passed at
`1e-4`, two passed at `3e-4`, and none passed at `1e-3`. The raw result had a JSON naming collision
where the per-step LR trace overwrote the candidate scalar; the underlying traces are complete and
the scalar is unambiguously recoverable, so no rerun is required. The corrected schema and frozen
per-client/fold LR values are versioned in
`configs/cle_k1_sdmn_headonly_calibration_seed0.json`.

Formal K1-A is now implemented with Adam, 10 steps, anchor KL `<=0.02`, backtracking factor `0.5`
and at most 12 rollbacks. Its 2,000-image surgery pool preserves the exact calibration hash after
adding a disjoint 2,000-image holdout. It runs Frozen/Targeted/Direction-Sham/Random-Probe/Generic-
Invariance for H9/L9 and both A-to-B/B-to-A folds. Taxonomy-free unseen-bank artifacts are written
and hashed before the CLE binding, true corruption grid, DSA/WCCA/CFG or task labels are opened.

Next action: run the unchanged Phase-B0 OpenI dataset with
`scripts/openi_cle_k1_sdmn_headonly_entry.py --mode=formal`. Stop when K1-A returns one of its three
frozen verdicts; do not start full training, modify communication, or revive PNCB/PEW/BER.

## Latest Formal Gate: K0-A Public-Carrier Transfer Oracle

The CLE-HFL topic remains active, but PNCB-SCDW remains stopped. The only current method-candidate
gate is a zero-training test of the cross-carrier directional moment:

```text
spec:     docs/experiments/current/CLE_PUBLIC_CARRIER_K0A_OPENI_ZH.md
engine:   fedprime/engine/cle_public_carrier_moment.py
analyzer: scripts/analyze_cle_public_carrier_k0a.py
OpenI:    scripts/openi_cle_public_carrier_k0a_entry.py --mode=smoke
tests:    tests/test_cle_public_carrier_k0a.py
```

K0-A reuses the existing 535,256,689-byte Phase-B0 input archive containing CIFAR-100 and all 16
frozen round-40 H0/H9/L0/L9 checkpoints. It selects 1,000 CIFAR-100 train images with seed 20260901,
does not use their labels, and applies the existing 16 operators at severity 3 only as an oracle
mechanism audit. Blind centered class-vs-rest logit responses are saved and hashed before client-class
binding and operator-family truth are opened for scoring.

Focused regression and local smoke passed. The formal OpenI result was independently recomputed and
is `GO_TO_K0_B`: HFL and Local each passed all 10 preregistered gates. H9/H0 mAP was
`0.796627/0.406176` (delta `+0.390451`); L9/L0 was `0.811235/0.411342` (delta
`+0.399894`). Both systems had 4/4 positive clients and both null tests at `p=0.000999001`.
Directional-strength and coherence bootstrap CI95 lower bounds were strictly positive.

```text
result:  cle_public_carrier_k0a_seed0_formal_outputs.tar.gz
bytes:   48651705
sha256:  AA260672FED05C991DDEF2308342BD88150CA8A36FD8366EF9A9E85B2E523168
report:  deliverables/cle_public_carrier_k0a_20260901/RESULT_SUMMARY_ZH.md
```

The next action is K0-B taxonomy-free generic-probe design. K0-A used the true operator bank and
binding only for oracle scoring, so it does not authorize DME/K1 training. Preserve the local-first
interpretation; the result does not support communication amplification.

Full self-contained handoff for GPT Web discussion:

```text
docs/research/status/CLE_PNCB_SCDW_CURRENT_RESEARCH_HANDOFF_FOR_GPTWEB_2026_08_31_ZH.md
```

It records the problem, evidence chain, PNCB/SCDW mathematics, weakest assumptions, Phase-B0 data
and gates, smoke audit, conditional Phase-B1 design, claim boundaries and eight external-review
questions. A formal-result addendum now supersedes its earlier pending status.

## Latest Formal Result: PNCB Bridge NO-GO

The frozen Phase-B0 formal run completed and was independently checked from its returned probability
cache:

```text
result:  cle_public_canonicalization_phase_b0_seed0_formal_outputs.tar.gz
bytes:   31788115
sha256:  8F824A6EF21AFDF8E8CF089530786882FE684504079C17160DFD2205D140BE2C
verdict: NO_GO_PNCB_BRIDGE

PASS: G1 semantic preservation, G4 HFL retrieval,
      G6 relative overlay margin, G7 clean artifact null
FAIL: G2 old-nuisance contraction, G3 family separability reduction,
      G5 Local retrieval
```

The PNCB completed all 10 epochs and its training loss decreased by 18.77%, so the failure is not an
execution failure. It preserved semantics (worst canonical accuracy delta `-0.5875pp`) but increased
within-source cross-operator variance by `12.2267%` instead of contracting it by at least `25%`.
Family separability fell by only `9.4729%` versus the frozen `30%` requirement. Local gamma9
retrieval was mAP `0.593924`, hit `0.65`; both missed their gates. G6 passed only because overlay was
even more dispersive; it cannot override absolute G2 failure.

Decision: stop the current PNCB-SCDW route. Do not implement or run Phase-B1 classifier/SCDW A/B/C,
do not tune SCDW weights, and do not rescue the bridge by epoch/channel/loss-only tuning. SCDW as an
abstract object was not directly trained, but its required contraction bridge is absent. Any future
bridge must be a new paper candidate with a new pre-result argument and gate, not a renamed revival.

```text
report: deliverables/cle_public_canonicalization_phase_b0_20260831/RESULT_SUMMARY_ZH.md
```

## Latest Paper Design: Public Canonicalization + Signed Directional Withdrawal

The paper-only intervention-bridge design is complete:

```text
docs/research/status/CLE_PUBLIC_CANONICALIZATION_DIRECTIONAL_WITHDRAWAL_DESIGN_2026_08_30_ZH.md
```

Directly overlaying another fixed corruption bank on already-corrupted private images is rejected:
it does not overwrite the original degradation and revives an artificial taxonomy. The conditional
candidate instead uses the public unlabeled data already required by heterogeneous logit
communication to learn a frozen Public Nuisance Canonicalization Bridge (PNCB). The bridge is trained
only by public corrupted-to-source reconstruction; it consumes no private class, corruption, family
or binding metadata.

For private image `X`, the client obtains `C(X)` and estimates, for every wrong class, the signed
probability withdrawal `p(c|X)-p(c|C(X))` over samples whose task label is not `c`. The proposed SCDW
loss penalizes only a positive one-sided lower confidence bound, stop-grads the standard-error
threshold and canonical probability, and keeps the existing AugMix/JSD/DCL objective. A separate
canonical-view CE term is mandatory, as is a `bridge-only` arm for attribution. The method adds no
communication and is compatible with heterogeneous backbones because it operates in input and class-
probability spaces.

This is only `CONDITIONAL GO`. Its weakest assumptions are semantic preservation, contraction of the
original hidden degradation, label-independent public reconstruction, paired observability and
limited cancellation of harmful directions. The next gate is bridge-only, before classifier
training:

```text
Identity bridge
vs AugMix overlay
vs public canonicalizer

audit: semantic preservation, source-conditioned nuisance contraction,
       H9/L9-vs-H0/L0 hidden-binding retrieval, clean artifact null,
       and per-client consistency
```

If the public canonicalizer cannot preserve semantics while contracting the old degradation, the
candidate is `NO-GO`; SCDW weights must not be tuned to rescue it. If it passes, the first classifier
experiment is a matched `baseline / bridge-only / bridge+SCDW` 12-round screen. Only the Phase-B0
bridge harness and execution smoke are authorized; no formal OpenI run or classifier training has
started, and no communication method, PEW/BER revival or fixed corruption labels should be added.

Phase-B0 implementation is now complete without classifier training:

```text
spec:       docs/experiments/current/CLE_PUBLIC_CANONICALIZATION_PHASE_B0_ZH.md
model:      fedprime/models/public_canonicalizer.py
engine:     fedprime/engine/cle_directional_withdrawal.py
train:      scripts/train_cle_public_canonicalizer_phase_b0.py
analyzer:   scripts/analyze_cle_public_canonicalization_phase_b0.py
OpenI:      scripts/openi_cle_public_canonicalization_phase_b0_entry.py
tests:      7 focused tests passed; 16/16 final checkpoints strict-loaded
smoke:      4 public images, one CPU batch, execution-only PASS
formal run: NOT STARTED
```

The four approximately 173 MiB H0/H9/L0/L9 Phase-A1a arm archives are now local and verified. Each
contains four final and four round-12 checkpoints; the Phase-B0 input intentionally extracted only
the 16 final round-40 checkpoints. The slim OpenI package is complete:

```text
input:  local_runs/cle_public_canonicalization_phase_b0/
        cle_public_canonicalization_phase_b0_seed0_inputs.tar.gz
bytes:  535256689
sha256: DFB766F6494A5F61AA16F45666EC250A30501066AB54D89C984CD2324293B9BC
entry:  scripts/openi_cle_public_canonicalization_phase_b0_entry.py --mode=smoke
```

It contains only the frozen 1,000-source evaluation arrays, CIFAR-100 public tar, 16 final
checkpoints and a per-file hash manifest; private Phase-A1a training arrays and round-12 duplicate
weights are excluded. The OpenI entry defaults to smoke and verifies both the archive hash and every
manifest file before execution.

The OpenI end-to-end smoke passed on 2026-08-30:

```text
result:  cle_public_canonicalization_phase_b0_seed0_smoke_outputs.tar.gz
bytes:   3344564
sha256:  C57D3A9BE84E04FDDBB35402DF011B59294D78B532951346476182A891E81E54
verdict: SMOKE_ONLY_NO_SCIENTIFIC_DECISION
```

All 19 manifest files verified, all 16 classifiers ran on CUDA, the temporary PNCB completed exactly
one epoch/two batches, and the analyzer used 20 balanced sources, all 16 operators and severity 3.
Independent NPZ inspection found all 12 probability tensors at shape `(4,20,16,10)`, all values
finite and maximum probability-sum error `2.38e-7`. Smoke bridge metrics are not scientific evidence:
the temporary two-batch PNCB showed semantic loss and no nuisance contraction, which is expected to
remain uninterpretable under the frozen smoke rule. The next action is user approval for one formal
`--mode=formal` bridge-only run. Do not alter the seven gates or start classifier/SCDW training. No
Phase-A1a retrain is required.

## Latest Zero-Training Gate: PIDR Recovers Hidden Binding Under Oracle Probes

The paper-only definition, identifiability counterexample, weakest-assumption analysis and 2024--2026
collision audit are complete:

```text
docs/research/status/CLE_LOCAL_FIRST_DIRECTIONAL_SHORTCUT_IDENTIFIABILITY_AUDIT_2026_08_30_ZH.md
```

The current CIFAR CLE construction is a valid controlled stress test and DSA is a binding-specific
directional diagnostic, but neither is evidence that class--corruption spurious correlation is a newly
discovered real-world phenomenon. Real acquisition/quality shortcuts are documented; the cyclic four-
family map and gamma 0.9 are synthetic controls and must be described as such.

The population local-first directional shortcut risk is the DSA causal estimand. It is not identifiable
from a single already-corrupted image, its task label and i.i.d. AugMix views: two worlds can have the
same complete observable transcript while the model uses the degradation in one and the semantic
feature in the other. A view-residual, spectral or clustering rewrite would either miss persistent base
shortcuts or revive frozen C3R/CRSR-style negatives.

The only conditional candidate is Probe-Indexed Directional Promotion Risk (PIDR). It requires a
semantic-preserving intervention bridge whose distinguishable probes overwrite rather than merely
overlay the relevant degradation and cover every harmful direction. Under those assumptions PIDR
upper-bounds the unknown binding-set probability promotion up to coverage and intervention errors.
This is not yet a method GO: FedPIN, FedCD, ShortcutProbe, FedDDL, FedCAug, GIC and recent unlabeled
debiasing methods create strong collisions.

The approved zero-training oracle gate is complete. It reused the existing round12/round40 prediction
caches; no training and no inference ran. The estimator read only probabilities, task labels and 16
probe tensor identities. Binding and operator-family metadata were opened only after all promotion
matrices existed, for scoring and null tests.

Round-40 formal result:

```text
arm   PIDR       mAP       AUC       class-to-family hit
H0    0.024559   0.441855  0.510677  0.225
H9    0.175479   0.844847  0.923906  0.850
L0    0.025401   0.430622  0.507083  0.275
L9    0.174728   0.865557  0.933177  0.875

HFL mAP delta:      +0.402993
Local mAP delta:    +0.434935
positive clients:   4/4 and 4/4
class/probe null p: 0.000999 for H9 and L9
verdict:             GO_TO_INTERVENTION_BRIDGE_DESIGN
```

All six frozen gates passed for both HFL and Local. Round12 already showed the same pattern. This
establishes oracle-side directional observability: distinguishable degradation probes can recover the
hidden class binding without giving the estimator a family taxonomy. It does not establish that
i.i.d. AugMix views overwrite the base degradation, that training without clean sources is identified,
or that PIDR is method-novel relative to ShortcutProbe/FedCD.

```text
engine:     fedprime/engine/cle_probe_directional_promotion.py
analyzer:   scripts/analyze_cle_pidr_zero_training_gate.py
tests:      10 focused tests passed
result:     deliverables/cle_pidr_zero_training_gate_20260830/
commit:     bd37fc6 (local only; not pushed)
```

Next action superseded by the PNCB-SCDW bridge-only gate above. Do not implement a classifier loss or
start 12-round training until that gate passes.

## Current CLE Result: Directional Shortcut Is Local-First; Communication Amplification NO-GO

The bad-teacher / wrong-routing / shortcut-propagation story remains parked. Historical D2C and
Oracle D2C results, FedFalsify attribution and the beta0/beta4 coupling screen do not support making
teacher selection the dominant CLE mechanism.

A narrower zero-training screen asked whether the historical `gamma=0.9` RAHFL
models directionally move predictions toward classes bound to an applied corruption family more
than matched `gamma=0.0` models. Existing assets were audited: the 272,728,582-byte historical
archive contains all four `gamma=0/0.9` client checkpoints. Existing balanced tests repeat the same
source indices across corruptions but independently sample severity and omit explicit source IDs,
so the formal audit must regenerate a deterministic paired evaluation grid from 1,000 clean images:
16 old-CLE operators, severity 3, eight checkpoints, 128,000 forward items.

Formal inference ran on OpenI; the local RTX 3050 was used only for archive/hash checks, tiny
synthetic dry-runs and an independent recomputation from the returned probability cache. The frozen
protocol used Directional Shortcut Alignment, a `gamma09-gamma00` contrast, group-size-preserving
shuffled binding maps, paired bootstrap, integrity gates and five scientific promotion gates.

Implementation and artifact status:

```text
spec:           FROZEN
implementation: COMPLETE
focused tests:  3 passed
checkpoint load: 8/8 strict CPU PASS
input package:  cle_shortcut_alignment_phase_a0_seed0_inputs.tar.gz
input bytes:    184575308
input sha256:   C1F6823E186DDAF6DB44A38BCBDA300C78B9F1B4702C5E84B7AEE3A485499EFE
OpenI run:      COMPLETE
result archive: cle_shortcut_alignment_phase_a0_seed0_outputs.tar.gz
result bytes:   4883205
result sha256:  CCC91ED4EC3F08C6CA6433CA275423AD3E32EDB824993F7760F94A8A49B4B76F
code commit:    e005689 (pushed to origin/main)
```

Frozen specification:

```text
docs/experiments/current/CLE_SHORTCUT_ALIGNMENT_PHASE_A0_OPENI_ZH.md
```

All input-integrity checks passed. The OpenI summary and an independent recomputation from the
returned `predictions.npz` agree exactly:

```text
gamma00 pooled DSA: -0.0003018894
gamma09 pooled DSA:  0.2013210658
delta DSA:           0.2016229552
paired CI95:         [0.1964123272, 0.2072188988]
positive clients:    4/4
pooled shuffled p:   0.000999001
client shuffled p:   0.000999001 for all 4 clients
verdict:             GO_TO_MATCHED_PARTITION_DESIGN (G1--G5 all PASS)
```

Secondary changes from `gamma00` to `gamma09` were Avg `52.2422 -> 46.8250`, Worst
`43.4188 -> 37.9375`, WCCA `36.0000 -> 19.3125`, CFG `2.6500 -> 11.8813`, and paired
prediction-flip rate `0.148325 -> 0.353404`. This is strong evidence that CLE induces a directional
corruption-to-class shortcut under the historical RAHFL protocol. It does not yet show that the
effect is caused or amplified by federation, communication or model heterogeneity. Passing Phase-A0
permits only the matched-global Local-D/Local-E attribution design; it is not a paper or method GO.

Checkpoint provenance was re-audited on 2026-08-30. The eight weights were copied byte-for-byte
from `outputs/cle_rahfl_diagnostic_outputs.tar.gz`, specifically the four final client checkpoints
under each of `diag_rahfl_cle_alpha05_gamma00_seed0` and `diag_rahfl_cle_alpha05_gamma09_seed0`.
They are project-trained historical diagnostic models with matched alpha 0.5, seed 0, architectures,
optimizer, local epochs, public batches and AugMix/JSD+DCL+AsymHFL configuration; only the intended
CLE dataset root differs. Their resolved configs set `pretrain_epochs=0` and `rounds=40`. Therefore
Phase-A0 is an internally valid post-hoc matched diagnostic, but it is not evidence from the canonical
40-pretrain + 40-communication RAHFL schedule. The old prepared gamma00/gamma09 dataset archives are
not currently present locally, so exact client-label/source-index identity cannot now be byte-audited;
the deterministic generator uses the same alpha, seed and `partition_seed=seed`, which establishes
the intended matched partition. Any promoted paper experiment must persist partition/source hashes.

Phase-A1a completed on OpenI on 2026-08-30 using four jointly matched 40-round arms:
`H0/H9 = strict AsymHFL-val at gamma 0/0.9`, `L0/L9 = Local-only at gamma 0/0.9`.
All arms used the same code, source partition, labels, severities, persisted fit/audit split,
per-client initial weights and arm-independent private-loader RNG. Runtime hashes verified that HFL
and Local saw identical first-batch labels and all AugMix/DCL views in every round and client. Final
test labels remained reporting-only. The returned probability tensors were independently recomputed.

Round-40 formal DSA result:

```text
H0  0.0015228341        H9  0.2042704937
L0  0.0008234010        L9  0.2051892788
HFL CLE effect:          +0.2027476596
Local CLE effect:        +0.2043658778
communication A_pool:    -0.0016182182
paired source CI95:      [-0.0033365882, 0.0001283891]
positive clients:        1/4
top-1 amplification:     +0.0025799851
H9 shuffled-map p:       0.000999001
verdict:                 NO_GO_FL_SPECIFIC_AMPLIFICATION
```

G1--G3 failed; G4--G5 passed. At round 12, `A_pool=-0.0169168048` with CI entirely below zero,
but this early suppression disappeared by round 40. CLE itself is strong and reproducible in both
training systems: controls have DSA near zero, while gamma09 has DSA about 0.204; Avg falls about
6--7pp, WCCA falls 20--26pp, CFG rises from about 2.8 to about 12, and paired prediction flips rise
from about 0.15 to about 0.36. The supported mechanism is therefore `CLE -> local-first directional
shortcut`; strict AsymHFL neither materially amplifies nor durably suppresses it.

```text
code commit: 6199dd8 (pushed to origin/main)
input: cle_shortcut_amplification_phase_a1a_seed0.tar.gz
input bytes/sha256: 408228487 / 6322F16513C6980CDC5904D7EF91204A241205BC76DCCE8BC450E635519B4202
result: cle_shortcut_amplification_phase_a1a_seed0_analysis_outputs.tar.gz
result bytes/sha256: 19322309 / FDF1BEC2395334DD3816BC9C3F594B01D814DB22C0CC245CD1378A45180F397C
spec: docs/experiments/current/CLE_SHORTCUT_COMMUNICATION_AMPLIFICATION_PHASE_A1A_ZH.md
```

The user explicitly chooses to continue CLE. Do not revive bad-teacher, routing-amplification,
D2C/Oracle-D2C, PEW/BER-as-core, or tune/repeat Phase-A1a to rescue communication amplification.
The next stage is paper-only design and collision audit for a genuinely local-first directional
shortcut-suppression object that uses no environment/corruption labels, no clean counterpart and no
source index. It must be distinguished from AugMix/JSD, AugMax, consistency regularization,
IRM/VREx, GroupDRO/CVaR, counterfactual invariance and all frozen project negatives before code or
new training. The Phase-A1a bootstrap covers evaluation-source uncertainty only; seed 0 alone does
not establish training-seed stability.

## Superseding Topic-Selection State: Stop Extending RAHFL by Adding One More Difficulty

There is currently no active paper method, implementation task, local run or OpenI run. Preserve
all RAHFL/CLE-HFL/PEW+BER code and evidence, but do not restart any candidate below without a new
paper-level argument that changes its mathematical core.

The adversarial-attack / dual-robustness extension is now formally `PAPER NO-GO`. Model-
heterogeneous FL with adversarial robustness, malicious clients, logit poisoning and trustworthy
heterogeneous distillation already has direct adjacent literature. A narrower story such as
`robustness-profile conflict`, `teacher-ranking conflict`, `routing-amplified poisoning` or
`corruption-camouflaged poisoning` does not by itself create an independent method contribution;
its likely defense reduces to existing detection, trust weighting or robust logit aggregation.
Do not run the proposed Phase-A0, add PGD/FGSM/AutoAttack, modify RAHFL, implement a poisoning
harness or design a defense for this route.

Current corruption/robustness topic pool:

```text
severity heterogeneity:                 NO-GO
compound corruption:                    NO-GO as a paper core
corruption--label coupling:             EXPERIMENTAL SCREEN NO-GO
communication-induced forgetting:       low-value diagnostic; do not invest
robustness propagation:                 composition-risk conditional idea; no active test
data cleaning / sample removal:         NO-GO for the intended paper narrative
availability--corruption coupling:      NO-GO due direct collisions
dynamic corruption:                     NO-GO / highly crowded
compression robustness:                 high composition risk; not active
adversarial attack / dual robustness:   FORMAL NO-GO
PEW+BER:                                strong baseline, not the paper method core
```

The search rule is changed. Do not ask what extra factor RAHFL lacks. Start from an effective
2024--2026 centralized robustness objective or method and identify a necessary information object
that becomes unavailable, non-decomposable or incomparable in FL: global distributions, cross-
sample pairing, global hard-example order, cross-domain statistics, a common parameter space,
stable/unstable feature identities, a centralized reference model, or global corruption
statistics. A candidate advances only if all of the following are made explicit before code:

```text
centralized problem and why its method works
the exact necessary information that is broken by federation
why the fracture is nontrivial and not a toy protocol choice
the weakest assumption that repairs identifiability/executability
2024--2026 collision audit, including federated variants
available datasets/code and a cheap falsification test
```

Next action: paper-only reverse search from centralized robustness methods to genuine federated
structural fractures. Do not implement, run experiments or proactively commit during topic
selection.

## Completed Historical Result: RAHFL Corruption--Label Coupling Phase-A

This completed screen asked whether a fixed amount of annotation noise causes an additional penalty
when wrong labels concentrate on high-severity corrupted samples, and whether RAHFL/HFL amplifies
that penalty. It is retained for provenance and is not an active topic.

Frozen Phase-A1a comparison:

```text
Independent:     beta=0
Strong Coupled:  beta=4
same frozen corrupted images, disjoint client partition, fit/audit split,
20% noisy-label count and true-class -> wrong-class transition matrix
```

Each of four heterogeneous clients has 10,000 mutually exclusive CIFAR-10 samples and an exact
9,000/1,000 fit/audit split. The fit labels contain exactly 1,800 errors per client. The same noisy
label manifest is used by local CE pretraining and communication-round CE/DCL. Trusted clean audit
labels are routing-only; final test labels are reporting-only. The actual legacy RAHFL IID helper is
disjoint, but the default `Network/pretrain.py` and `HHF/RAHFL.py` IID branches independently sample
clients and may overlap; the new disjoint split is an explicit protocol choice.

Implementation status:

```text
commit: 999fee0 (pushed to origin/main on 2026-08-24)
focused tests: 2 passed
beta0/beta4 1+1 smoke: passed
artifact audit: all checks passed
formal 40+40: not started
OpenI seed0 10+10 screen: completed; no promotion
```

The artifact audit recovered a frozen image SHA256 beginning `e20128a7ad50`, verified 40,000 unique
client samples, exact 9,000/1,000 splits, identical flip matrices, clean audits and unchanged tests.
Mean severity among noisy fit samples is 2.5029 for beta=0 and 3.5699 for beta=4.

OpenI input and entry:

```text
dataset: rahfl_coupling_phase_a_seed0_prepared.tar.gz
bytes: 327018418
sha256: AE5F9524AF594963C790016FB386BD0EB600ACD84BBC1D12EF57DA7393D1835F
entry: scripts/openi_rahfl_coupling_phase_a_entry.py
args: --mode=both
```

The completed entry copied condition archives and the paired JSON summary to
`c2net_context.output_path`, then called `upload_output()`. Returned files included
`rahfl_coupling_phase_a_screen_seed0_beta0_outputs.tar.gz`,
`rahfl_coupling_phase_a_screen_seed0_beta4_outputs.tar.gz`,
`rahfl_coupling_phase_a_screen_seed0_both_outputs.tar.gz`, and
`rahfl_coupling_phase_a_screen_seed0_summary.json`.

The OpenI 10+10 screen completed on 2026-08-24. Independently recomputed beta0-minus-beta4 results
were final Avg/Worst `-1.90/-1.83pp`, last-3 Avg/Worst `-2.01/-1.37pp`, and all-10 Avg/Worst
`-0.40/-0.07pp`. Beta4 was better, not worse. Before the first collaborative phase, beta4 clean-audit
accuracy was already +2.45pp on average and higher for all four clients, so the reverse signal began
in local pretraining rather than an AsymHFL amplification failure. Configs differed only by name and
beta; both have rounds 0--9 and four checkpoints. Verdict: `SCREEN NO-GO`; do not promote to 40+40,
Local/Centralized diagnostics, beta/noise sweeps, or a post-hoc inverted paper claim. Evidence:
`deliverables/rahfl_coupling_phase_a_screen_20260824/RESULT_SUMMARY_ZH.md`.

## Latest Topic Reset: Federated Source-Graph Weak Supervision Is the Conditional Primary

After parking corruption/CLE-HFL/PEW-BER as the paper mainline, a benchmark-first screen of recent
federated topics removed heterogeneous LoRA, federated calibration/conformal prediction, open-world
category discovery, incomplete-modality multimodal FL, federated causal overlap recovery and generic
pairwise-risk optimization because direct 2024--2026 methods already cover their central mechanisms.

One candidate survives for a strict theory gate:

```text
Federated Source-Reliability Completion
under Private and Partially Overlapping Labeling Functions
```

Clients hold unlabeled data and private subsets of programmatic labeling functions. They do not send
samples, LF code or per-sample weak-label matrices; they send aggregate LF-pair agreement moments.
The union co-observation graph can contain reliability information absent from every local graph. In
the minimal binary conditionally-independent model, `M_jk = a_j a_k`. Disconnected graphs are not
globally alignable; connected bipartite graphs retain a multiplicative scale ambiguity; a connected
non-bipartite graph plus one orientation anchor can identify source reliability in the ideal model.

This is not a claim that federated weak supervision is new. WSHFL already mines and shares
parameterized candidate LFs, and US20230237321A1 already transfers weak labels through cross-client
sample similarity without sharing LF code. The only possible new core is the identifiability and
recovery of partially overlapping private source reliabilities from aggregate co-observation
statistics. WRENCH and BOXWRENCH provide public weak-supervision tasks and code.

Verdict:

```text
source-graph weak supervision: CONDITIONAL GO FOR THEORY GATE
global survival concordance:   HIGH-RISK BACKUP ONLY
implementation / experiment:   NONE / NONE
commit:                        NONE (user requested no proactive commits)
```

Evidence:

```text
docs/research/status/CCF_B_FEDERATED_TOPIC_RESET_SCREEN_2026_08_17_ZH.md
```

Next action: paper-only impossibility and identifiability audit for the source-graph candidate. It
must handle disconnected/bipartite graphs, abstention, client-dependent LF accuracy, finite-sample
error, natural WRENCH/BOXWRENCH domain partitions and exact collisions with WSHFL/FlyingSquid/the
weak-supervision patent. Do not implement or run experiments before this gate passes.

## Latest Theory Gate: Federated Ordinal Boundary Completion Is NO-GO

The proposed topic on completing missing ordinal severity boundaries across clients has completed
its paper-only audit. The application is real, and the direct Federated Ordinal Learning study
already observes that missing adjacent classes reduce the information needed to learn ordinal
boundaries. However, the candidate does not create a new identifiable FL object.

For homogeneous models, every cumulative cutpoint risk remains a weighted sum of client risks, so
one-step FedSGD exactly recovers the centralized gradient even when each client's local cutpoint
optimum diverges. Multiple-local-step bias is ordinary client drift; cutpoint-wise prevalence
correction collides with FedLC, while class deficiency is covered by FedGELA and SSDI. The proposed
boundary-complementarity statistic reduces to `Var_w(p_i,k)` via the law of total variance.

For heterogeneous models, client score/cutpoint scales are incomparable without shared parameters,
common inputs or a shared proxy, and label counts plus boundary support cannot identify the missing
input-label mapping. Adding common inputs reduces the protocol to FedMD/FedH2L plus ordinal
encoding; adding a shared proxy reduces it to FedeKD-style reliable bidirectional distillation.
FedeKD already evaluates model/data heterogeneity on RetinaMNIST and Diabetic Retinopathy.

Verdict:

```text
ordinal severity task / missing-boundary phenomenon: REAL / ALREADY DOCUMENTED
client-boundary observability diagnostic:            VALID BUT SIMPLE
homogeneous FL method novelty:                        NO-GO
heterogeneous FL without bridge:                      UNIDENTIFIABLE
heterogeneous FL with bridge:                         KD COMPOSITION / NO-GO
implementation / experiment / commit:                 NONE / NONE / NONE
```

Evidence:

```text
docs/archive/methods/FEDERATED_ORDINAL_BOUNDARY_COMPLETION_AUDIT_2026_08_17_ZH.md
```

Do not implement boundary-support weighting, cutpoint teacher routing, ordinal public-logit
distillation or a shared ordinal proxy. Select a new problem only after establishing a target that
is neither additively solved by standard federated gradients nor bridged by existing heterogeneous
KD.

## Latest New-Topic Screen: No Paper-GO Candidate Outside Model-Heterogeneous HFL Yet

The user has explicitly allowed the new paper topic to leave model-heterogeneous HFL and rejected
any CLE-HFL + PEW/BER benchmark fallback. A final problem-first screen therefore removed corruption,
public logits, heterogeneous backbones and KD from the required core.

Federated backward-compatible representations are paper `NO-GO`: centralized BCT, BC-Aligner and
multi-generation compatibility already cover the mechanism, and federating their local loss does
not create a new FL object. Client optimizer autonomy is `NO-GO` because Federated Blended
Optimization already treats heterogeneous local optimizers as black boxes, while FedPM/FedPAC
directly cover incompatible preconditioner geometries. Cross-client deduplication is `NO-GO` due
EP-MPD and FedRW. Heterogeneous label maturity/delay is real but currently reduces to local
inverse-maturity correction plus delayed-feedback learning and ordinary aggregation, so it is also
method `NO-GO`.

The final theory gate also rejected repeated adaptive use of client-private validation sets. Across
rounds, server proposals do depend on reused audit responses, so the statistical problem is real.
Define the useful diagnostic:

```text
FVI_i(T) = I(H_T ; A_i | training transcript and other clients' audits).
```

For sub-Gaussian loss, the expected client validation optimism is controlled by
`sqrt(2 sigma^2 FVI_i(T) / m_i)`. However, Reusable Holdout/Thresholdout already permits arbitrarily
adaptive queries based on the entire previous transcript. Running one mechanism per client remains
valid when the server uses other clients' answers to construct later proposals: relative to a target
audit set, the rest is adaptive post-processing and mechanisms on disjoint data. Thus the per-client
FVI vector adds reporting granularity but no new joint validity mechanism. DP-Hype additionally
covers local evaluation, noising, secure aggregation and private federated selection.

Verdict:

```text
federated adaptive validation-reuse problem: REAL
per-client FVI diagnostic:                   VALID BUT NOT A NEW METHOD
paper core / implementation / experiment:    NO-GO / NONE
all PEW/BER or model-HFL fallbacks:           EXCLUDED BY USER
```

Evidence:

```text
docs/research/status/FEDERATED_NEW_TOPIC_FINAL_SCREEN_2026_08_17_ZH.md
```

Next action: obtain the user's boundary decision: either the new topic may leave federated learning
entirely, or it must remain in FL while accepting new real data / observable side information.
Do not change code, run experiments or commit.

## Latest Theory Gate: Client Architecture Transition Core Is NO-GO

The conditional primary on personalized knowledge continuity after the same client changes
architecture has completed its paper-only identifiability/nontriviality audit. If the old client
function is queryable on the relevant input distribution, ordinary local old-to-new distillation is
the optimal projection into the new hypothesis class for the pure preservation objective; no
federated transcript can lower that objective. If old outputs are unavailable or observed only on a
finite transfer set, two worlds can have identical local observations and federated transcripts but
opposite old personalized functions on an unqueried positive-mass region, so uniform recovery is
impossible.

Adding current federated knowledge changes the objective from preservation to collaborative task
improvement and reduces to historical-local + current-global dual/multi-teacher distillation. This
directly collides with pFedSD/comprehensive KD, pFedKT and FedPSD, while AdaptFL and FedKDNAS already
cover real-time resource changes, changing client architectures and heterogeneous KD. Cross-
architecture KD and adaptive dual-teacher CAKD cover the remaining transfer mechanism.

Verdict:

```text
architecture-transition scenario reality:       GO
ATR / FTG as controlled evaluation metrics:      GO
FL-specific identifiable preservation target:   NO-GO
non-dual-teacher method object:                  NO-GO
CCF-B core / implementation / experiment:        NO-GO / NONE
```

Evidence:

```text
docs/archive/methods/CLIENT_ARCHITECTURE_TRANSITION_IDENTIFIABILITY_AUDIT_2026_08_17_ZH.md
```

Do not implement an architecture-switch runner, old+global teacher loss, architecture-specific
temperature/projector/gate, or run local/OpenI experiments. The only survivor from the prior screen
is the architecture-conditioned collaboration-benefit diagnostic, and it remains a benchmark-only
conditional route rather than a CCF-B method paper.

## Latest Topic Convergence: One Conditional Primary and One Diagnostic Backup

A top-down screen compared six non-corruption topics against current literature, frozen negative
routes, existing infrastructure and a one-to-two-month CCF-B window. Proxy-data coverage, receiver
capacity/learnability, heterogeneous label spaces and model-heterogeneous federated unlearning all
have direct collisions and are paper `NO-GO` for this project.

The only conditional primary is personalized knowledge continuity when the *same client* changes
architecture during federation. AdaptFL already assigns resource-specific architectures under
round-wise resource changes, and FedKDNAS selects an architecture every round while exchanging
public-reference logits. Therefore dynamic architecture selection itself is not new. The remaining
question is whether architecture-switch loss and personalized-knowledge continuity admit an
FL-specific object that beats the strongest local old-to-new KD and cannot reduce to an old-local +
current-federation dual teacher. This has not passed its theory gate and must not be implemented yet.

The sole backup is a diagnostic/benchmark on architecture-conditioned collaboration benefit, using
matched data twins across backbones to separate architecture from data. Collaborative fairness,
individual benefit over Local and low-end-device inclusiveness already exist, so this is not yet a
method-paper contribution and is retained only if the user accepts a diagnostic paper.

Evidence:

```text
docs/research/status/CCF_B_TOPIC_CONVERGENCE_MATRIX_2026_08_17_ZH.md
```

Next action: paper-only identifiability/nontriviality audit for architecture transitions. Do not
change code, run experiments, revive frozen routers, or commit for this screen.

## Latest Theory Gate: Missed-Knowledge Path Is Valid but Paper NO-GO

The ordered replay gate for a returning model-heterogeneous client has completed without code or
experiments. A minimal non-injective student-response construction proves that endpoint-only and
mean-teacher distillation can remain at an information-degenerate point, while chronological and
reverse replay select opposite final branches. Thus order can contain information absent from the
final aggregate teacher. A standard contraction bound also relates recovery error to initial
staleness, weighted teacher-path compression error, and local optimization/capacity error.

The paper gate nevertheless fails. Pro-KD, progressive distillation's implicit-curriculum theory,
Continuation-KD and curriculum extraction directly cover the advantage of intermediate teacher
checkpoints over a final teacher. FAPD already brings progressive, capacity-aware distillation into
federated learning; FedGKD uses historical global teachers; FedLFH uses client historical
trajectories. Path-variation recovery bounds are standard dynamic-regret/tracking results. The exact
returning-client/public-logit protocol was not found verbatim, but its method is an obvious
composition rather than a new CCF-B core.

Verdict:

```text
ordered-path mathematical phenomenon: GO
new KD principle:                     NO-GO
CCF-B rejoining-client core method:   NO-GO
implementation / experiment:          NONE
```

Evidence:

```text
docs/research/status/REJOINING_HETERO_LOGIT_RECOVERY_AUDIT_2026_08_17_ZH.md
docs/archive/methods/MISSED_KNOWLEDGE_PATH_THEORY_GATE_2026_08_17_ZH.md
```

Keep data-corruption x model-HFL parked as the current submission mainline, preserve all existing
RAHFL/CLE-HFL/PEW+BER assets, and do not implement or tune the missed-path candidate.

## Latest New-Topic Audit: Public-Logit Privacy Is Real but Not a New Core

The public-logit privacy route was audited against the exact current protocol. Every round exposes
per-client, per-public-sample 10-way probability vectors before receiver-specific AsymHFL routing.
The resulting transcript can support label-distribution and membership inference; this is a real
risk, not merely a paper story.

It does not pass the novelty and feasibility gates. PoPETs 2025 already attacks public-dataset-assisted
federated distillation, including CIFAR-10 private / CIFAR-100 public. USENIX Security 2024 directly
studies architecture-dependent privacy leakage. FedMD-NFDP, one-shot/noisy federated KD,
Selective-FD, CoFedMID and secure heterogeneous FD aggregation surround the available defenses.
Under formal DP, the worst-case sensitivity of probability releases is architecture-independent;
under empirical architecture-aware perturbation, protection is attack-specific and provides no
worst-case privacy claim. Privacy-budgeted teacher-query routing is the only less-directly occupied
formulation, but query utility is counterfactual and fewer deterministic queries do not themselves
provide DP.

Verdict:

```text
privacy risk in the current communication:              REAL
heterogeneous leakage as an empirical audit:             VALID BUT WEAK
architecture-aware logit release as a paper core:        NO-GO
privacy-budgeted teacher-query routing:                  CONDITIONAL, THEORY INCOMPLETE
implementation / local attacks / OpenI:                  NONE
```

Evidence:

```text
docs/archive/methods/MODEL_HETERO_PUBLIC_LOGIT_PRIVACY_AUDIT_2026_08_17_ZH.md
```

Do not implement per-backbone noise, temperature, top-k, argmax, query dropping or an attack-AUC
controller. The next independent topic screen should examine late-joining/intermittent heterogeneous
clients and must first distinguish itself from asynchronous FL, stale-update revival and continual HFL.

## Latest Theory Audit: Compound Degradation Does Not Rescue the Current Paper Core

The compound-degradation route was formalized without corruption labels, quality metadata, client
filtering or sample downweighting. Its sole candidate, Federated Compound Interaction Risk (FCIR),
measures whether adding an augmentation after an existing augmentation history creates positive
loss synergy beyond the same augmentation's singleton damage. A valid telescoping bound controls
long compositions when every prefix interaction is bounded.

This is only a closed augmentation-library result. It cannot cover unknown real corruptions without
a label-preserving augmentation-to-corruption coverage and loss-smoothness assumption. The local
behavior is surrounded by AugMix, AugMax, CoCor and representation straightening; communicating
class-by-augmentation interaction tables reduces to FedAvP-style shared augmentation policy. The
route also has no mechanism that increases training quality in the private weak class-environment
cells responsible for BER's WCCA/CFG gains.

Verdict:

```text
compound degradation as an evaluation extension: CONDITIONAL GO
compound degradation as a new problem claim:     NO-GO
FCIR closed-library mathematics:                  VALID BUT WEAK
FCIR as a standalone paper core:                  NO-GO
implementation / local / OpenI:                   NONE
```

Evidence:

```text
docs/archive/methods/COMPOUND_DEGRADATION_INVARIANT_KNOWLEDGE_AUDIT_2026_08_17_ZH.md
```

Do not implement FCIR, shared augmentation-interaction communication, or a renamed compound
AugMix module. If the user still rejects a taxonomy-assisted benchmark paper, stop the data
corruption x model-HFL method mainline and select a new topic with an observable target and a
short, existing-data experimental path.

## Latest Theory Audit: Latent Degradation Risk Identifiability Is Not a New Paper Core

The proposed paper route formalized class-conditional latent degradation risk as
`r_c = Pi_c rho_c`, constructed observationally equivalent worlds with different hidden
worst-cell risks, and derived the known-mixture rank condition, transcript invariance and the
additional confounding caused by model-specific risk vectors. These statements are mathematically
valid and explain why ordinary public-logit communication cannot replace missing environment side
information.

They do not pass the novelty gate. Unknown-group worst risk is already covered by fairness without
demographics and its federated version; aggregate-statistic bounds and partial identification have
direct precedents; multi-mixture component identifiability is covered by mutual-contamination theory.
The proposed heterogeneous shortcut-transfer estimand also collides with knowledge-distillation
mechanism-transfer work and AugHFL/RAHFL's corrupted-knowledge motivation.

Verdict:

```text
latent degradation risk as an internal diagnostic: VALID
P0 identifiability as a standalone paper core:      NO-GO
P1 shortcut transfer as a standalone paper core:    NO-GO
implementation / offline audit / experiment:        NONE
```

Evidence:

```text
docs/archive/methods/LATENT_DEGRADATION_RISK_IDENTIFIABILITY_AUDIT_2026_08_17_ZH.md
```

Do not implement identified-set optimization, communication difference-in-differences, or another
hidden-environment proxy. The next strategic choice must be a transparent PEW+BER empirical paper,
a real-metadata/observable-fault problem change, or leaving the data-corruption x model-HFL mainline.

## Latest Theory Audit: Safe Model-Heterogeneous FTTA Is Paper NO-GO

The proposed safe collaborative continual test-time adaptation setting was audited before any
implementation. With no target task labels, two worlds can share identical source data, target
images, public responses, model outputs and communication histories while reversing whether a
collaboration helps or harms. Therefore the sign of target collaboration harm is not identifiable
from the current observation set. Source audit certifies source behavior only.

The usual repairs do not pass the paper gate. Covariate shift plus overlap is mathematically
sufficient but untestable and implausible for arbitrary information-destroying corruptions. A
calibrated unlabeled loss proxy assumes the key risk relation and collides with AETTA and NeurIPS
2025 TTA risk monitoring. Collaborative and continual FTTA are already covered by FedTHE, ATP,
FedTSA, CoLA, FedCTTA and Latte; adding arbitrary backbones is an implementation intersection,
not yet a new identifiable object.

Verdict:

```text
fully-unlabeled safe collaborative MH-CTTA: PAPER NO-GO
implementation / local smoke / OpenI:       NONE
sparse unbiased delayed target labels:      CONDITIONAL REFRAME ONLY
```

Full report:

```text
docs/archive/methods/SAFE_MODEL_HETERO_FTTA_IDENTIFIABILITY_AUDIT_2026_08_17_ZH.md
```

The delayed-label route requires shadow candidates or randomized actions to estimate
counterfactual collaboration harm and changes the task to delayed-supervision online/continual
learning. Do not implement it unless the user explicitly accepts that problem change.

## Latest Candidate Audit: FCNT / FPER / FRT Do Not Enter Implementation

Three explicit side-information routes were formalized and checked against both frozen project
evidence and primary literature without changing training code or running experiments:

```text
FCNT: continuous nuisance coordinates + class-conditional federated OT
FPER: paired restoration intervention + degradation-effect risk
FRT:  public multi-view response tensor factorization
```

None passes the current core-method gate. FCNT is surrounded by CCDB/FG-CCDB,
class-conditioned Wasserstein DRO, FedWaD/FedDaDiL and SLOT-Align; a Wasserstein barycenter
also provides no lower mass bound for latent weak cells. FPER requires an unverifiable
label-preserving nuisance-removal oracle, does not prevent minority-cell dilution and collides with
counterfactual invariance/generation plus the frozen C3R/FedCISA reasoning. FRT lacks an identifiable
semantic/shortcut decomposition, cannot connect public responses to private weak-cell mass, and
repeats the public multi-view/shared-subspace risks already rejected by CCAD/IRD/FedCIS/EBST.

Verdict:

```text
FCNT current-protocol core:       NO-GO
FCNT with explicit real metadata: CONDITIONAL REFRAME ONLY
FPER observed-only core:          NO-GO; paired/clean ORACLE ONLY
FRT communication:               NO-GO
implementation / experiment:     NONE
```

Full report:

```text
docs/archive/methods/FCNT_FPER_FRT_THEORY_NOVELTY_AUDIT_2026_08_17_ZH.md
```

The next action is a strategic route choice, not a fourth taxonomy-free module: explicitly add a
realistically available side-information assumption, retain PEW+BER for a conservative empirical
paper, or stop CLE as the method-paper mainline. Do not implement or run any of these three candidates
before the user selects the route.

## Latest Paper-Claim Audit: PEW+BER Is Baseline GO, Core-Method NO-GO

The implementation, existing evidence and external literature were audited without
running experiments. The current exact method is a six-way public synthetic
corruption-family classifier followed by class x predicted-environment reweighted
ERM. It does not read private operator metadata for training, but it is not
taxonomy-free. BER is neither GroupDRO nor CVaR; it is a support-shrunk grouped
average risk and does not define a new robust-optimization principle.

External collision is material: Corrupted CIFAR-10 in Learning from Failure
(NeurIPS 2020) already couples labels with corruption types; SSA/BARACK already
use predicted spurious/group attributes for downstream robust training; CCDB and
FG-CCDB directly study class-conditional distribution balancing. CLE-HFL can be
positioned only as a controlled model-heterogeneous federated extension with
client-specific mappings and operator-cell evaluation, not as the first
class-corruption entanglement problem.

Verdict:

```text
PEW+BER empirical mechanism on fixed CLE:       GO
PEW+BER taxonomy-assisted diagnostic baseline:  GO
PEW+BER as the sole paper-level core method:     NO-GO
CLE-HFL as a federated benchmark extension:      CONDITIONAL GO
```

Do not spend the next stage merely adding exact PEW+BER seeds/rounds or renaming
the scenario. Preserve PEW+BER as the positive anchor; a new candidate must add
an FL-specific mathematical object and pass paper-level collision checks before
implementation. Full evidence:

```text
docs/research/status/PEW_BER_PAPER_CLAIM_AUDIT_2026_08_16_ZH.md
```

## Current Objective

The user has rejected all CLE-HFL/PEW+BER benchmark fallbacks and allowed the submission topic to
leave model-heterogeneous HFL while clarifying that heterogeneous models remain allowed and may be
desirable. Model heterogeneity is therefore a permitted protocol condition, not a required novelty
claim. The first broader FL screen and the subsequent Federated Ordinal Boundary Completion audit
have no paper-GO survivor. Preserve all prior assets and negative evidence, but do not force the
topic back into corruption, KD, public logits or architecture heterogeneity. There is currently no
active method candidate.

## Latest Theory Result: LCC - NO-GO Before Implementation

Latent Correction Conflict (LCC) was formalized as class-conditioned
per-sample last-layer gradient grouping followed by a minimum-norm common
descent update. It requires no environment labels and differs from the frozen
project methods, but it does not pass the external novelty gate:

```text
gradient clustering -> latent robust groups   GRASP collision
minimum-norm common descent                   MGDA/CAGrad collision
last-layer gradient KNN soft neighborhoods    GoG (KDD 2025) collision
```

Verdict: `THEORY NO-GO`. Do not implement LCC, change its clustering/graph, or
spend GPU/OpenI time on it. Evidence:

```text
docs/archive/methods/LCC_NOVELTY_AUDIT_ZH.md
```

## Taxonomy-Free Identifiability Boundary

Using client identity as an unlabeled mixture view was also checked before
turning it into a communication module. For class `c`, observable client risks
satisfy `r_c = Pi_c rho_c`; centered client contrasts can identify at most
`K-1` environment-risk directions. In the frozen four-client CLE mapping, the
effective family-contrast ranks by class are:

```text
class: 0 1 2 3 4 5 6 7 8 9
rank:  1 2 1 3 1 1 2 2 0 2
```

Only class 3 has full four-family contrast coverage; class 8 has none. Model
heterogeneity further confounds client-risk differences. Pure client-class
variance/DRO therefore cannot replace BER with a clean guarantee and must not
be promoted as the next communication innovation. Evidence:

```text
docs/research/status/TAXONOMY_FREE_IDENTIFIABILITY_2026_08_11_ZH.md
scripts/audit_mixture_contrast_identifiability.py
```

## Latest Result: CRSR Audit 0 - NO-GO

Class-conditional Residual Spectral Risk (CRSR) used only fit-internal labels
and predictions:

```text
r(x,c)   = softmax(f(x)) - one_hot(c)
Sigma_c  = Cov(r | y=c)
S_c      = sqrt(lambda_max(Sigma_c))
L_CRSR   = class-balanced CE + 2.0 * mean_c S_c
```

The frozen local Audit 0 completed on client 1/ResNet12 and client
3/MobileNetV2 without reading private audit or final test. Operator IDs were
used only for post-hoc cell evaluation. Independent recomputation matched the
script: G0--G3 passed; G4--G6 failed.

```text
median top share             0.752411  PASS
median direction cosine      0.975226  PASS
median transfer advantage    0.639379  PASS
median spectral cell rho     0.069658  FAIL (< 0.25)
median advantage vs baseline -0.903889 FAIL (< 0.02)
mean CE delta, clients 1/3   +0.006485 / +0.000360  FAIL
worst-cell CE delta          +0.101343 / -0.045068  FAIL
verdict                      NO-GO
```

Interpretation: the class-residual spectrum is active, stable across disjoint
splits, and nonredundant with sample CE/Brier, but it does not consistently
identify weak class-operator cells and its optimization is not mean-risk
noninferior. Freeze CRSR. Do not tune its weight, support thresholds, probe
size, power-iteration count, or gates; do not connect it to the runner or run
12/40 rounds.

Evidence and retained isolated implementation:

```text
docs/experiments/archive/CLASS_RESIDUAL_SPECTRAL_RISK_AUDIT_ZH.md
outputs/class_residual_spectral_risk_audit0/result.json
outputs/class_residual_spectral_risk_audit0/signals.npz
fedprime/methods/class_residual_spectral_risk.py
scripts/audit_class_residual_spectral_risk.py
tests/test_class_residual_spectral_risk.py
```

## Current Formal Positive Result

The selected local path remains calibrated hard PEW + hard BER; the legacy
strict three-seed positive package also included the then-active CDep term.
On fixed CLE-HFL v2 `seed0_split0`, that package's matched 12-round
training-seed 0/1/2 deltas versus AugMix/JSD/DCL control were:

```text
mean Avg +4.5880, Worst +4.2169, WCCA +5.5500, CFG -6.7150
```

The 40-round training-seed-0 durability result also passed all frozen gates.
These results establish the empirical target to preserve, not a defense of
PEW's five-family taxonomy.

## Other Frozen Recent Negatives

```text
Multi-label PEW + Soft-BER: NO-GO (0/4 matched last-five gates)
PIE/MPIE: NO-GO; do not implement PBR
C3R: NO-GO; do not implement its training loss
CRSR: NO-GO; stable geometry but invalid weak-cell surrogate
```

Also obey the permanent frozen-negative list in `AGENTS.md`; do not revive
FedCIS, continuous-witness, IRD/PCCD, or communication methods already archived
as negative. A new object must additionally be distinguished from
GroupDRO/CVaR and CCAD instead of merely renaming their objective.

## Next Action

Review and freeze the KT-pFL/FCCL four-arm protocol and its per-base Formal gates. If the user
authorizes the next platform step, run benchmark only to estimate runtime and cost. Do not treat
smoke/benchmark as evidence and do not start Formal, multi-seed, map2, or 40-round work without
separate explicit authorization.
## 2026-10-25 CIFAR-100入口恢复审计、结果留存与五图审计

已核实CLE-HFL核心正式证据的六个稳定deliverable目录均存在；解析报告/表格受Git保护，但
`outputs/`原始OpenI包仍需独立备份。RAHFL视觉对照表明五张正文图数量足够，当前真正缺口是
PEW+BER执行机制图；protocol map宜移附录，local-first图待seeds 1/2后改为seed-level证据图。

CIFAR-100第二private task仍是strong机制复现（alpha=.5、rho=1、gamma=0/.9），不是moderate
效用表。旧入口已补精确输入哈希、PEW前预审计、semantic pairing/public/initial-state/annotation
审计和per-seed checkpoint recovery-before-analysis；15/15聚焦测试与脚本编译通过。尚未跑新
benchmark/Formal。S1 training-time taxonomy stress会重训排除motion_blur的PEW；复用现有checkpoint
只能做更弱的evaluation-only compound coverage stress。详见：

```text
docs/research/status/CLE_HFL_RESULT_PRESERVATION_AUDIT_2026_10_25_ZH.md
docs/research/status/CLE_HFL_FIGURE_STYLE_AUDIT_RAHFL_2026_10_25_ZH.md
docs/research/status/CLE_CIFAR100_SECOND_DATASET_AUDIT_2026_10_25_ZH.md
```

实现提交`874fd80`（local-first seeds 1/2）与`a3b7841`（CIFAR-100恢复审计）已推送至
`origin/main`。用户已索取两账号local-first Formal和CIFAR-100 seed-0 benchmark启动卡；下载目录
已预建，但尚未确认三个OpenI任务已经启动。当前图形工作冻结为“先重构PEW+BER执行图，待
local-first seeds 1/2返回后再重构归因图”，不草率增加第六张图。
