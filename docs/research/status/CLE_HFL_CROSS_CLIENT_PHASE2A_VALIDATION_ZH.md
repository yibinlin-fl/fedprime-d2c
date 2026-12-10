# CLE-HFL Phase 2A · CPU 工程验收

**验收 PASS，具备提交 Phase 2B 评审的条件。训练启动保持 HOLD。** 八份缓存通过身份与数值验收，训练接入通过合成 CPU 集成测试。历史 A0 严格复用仍需裁决。正式候选缓存只覆盖 Partition Seed 0、γ=.9。Training Seed 0 是拟议主模型训练随机性，本阶段未运行该训练。γ=0 仅用已冻结 fit 描述符作配对评分。 [实现报告](CLE_HFL_CROSS_CLIENT_PHASE2A_IMPLEMENTATION_ZH.md) · [前半段验收](CLE_HFL_CROSS_CLIENT_SHORTCUT_PHASE2A_PROJECTION_ACCEPTANCE_ZH.md)

## 1. 资产、身份与测试

核对 Phase 1 全部资产指纹和 16 份 SSA 历史 OOF 精确复现回执。使用原冻 Seed 0 fit 像素的描述符，未改动原资产。继承 20 份旧原始投影，边 margin 与节点值在实测中逐位重现。以原 training-only split 的严格顺序、源 ID、任务标签、折身份和 SHA-256 复核八份缓存，确认两臂的支持与纯 CE 行逐一相同。没有访问内部 Dev、历史 sealed 或 CINIC-10。

测试 15 项通过，0 失败、0 错误。继承七项图论、浮点和数据隔离测试，再验证完全图与实际 Phase 1 T1 等价、类别重排等变、RMS 可行与确定性、身份错误拒绝、NaN/Inf 报错、PoE 梯度及原本地训练循环。先前独立测试有一处 PyTorch 张量转标量警告，改为 detach 读数后重跑通过。原始投影最大零和残差 1.07×10⁻¹⁴、正规方程残差 8.93×10⁻¹⁴、与独立增广约束最小二乘最大差 9.86×10⁻¹⁴。新 M1 在真实折图上从边差恢复中心化 evidence，逐折最大差保存在机器表。

合成集成使用参数化 logits 替身。普通 CE 与 M1/M2 的原本地训练循环均为 2 次前向、2 次反向、2 次优化器 step，第三批与 legacy 一致地拉取后舍弃。实际验收由适配器逐轮记录消费行、反向次数与曝光，并使用原前向计数器。正式 40 轮运行证据尚未产生。 [测试](../../../tests/test_cross_client_phase2a_completion.py) · [独立验证器](../../../experiments/tf_saci/cross_client_phase2a_validate.py)

## 2. 图结构、循环与覆盖

20 张折图全部连通。同端五折结构一致。下表内残差为逐折 RMS 的均值，条件数使用非零谱。三角闭合只对实际拥有三条边的环计算，图投影残差包含整个循环空间的不一致。

| 端 | 类别数，最大团 → 图 | 真类覆盖行，旧 → 新 | 每折边数 | λ₂ / 条件数 | 循环维数 / 三角数 | 边残差 RMS / 三角闭合 RMS | 最小度类别（度） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| C0 | 8 → 9 | 7,292 → 8,498 | 33 | 5 / 1.80 | 25 / 66 | 0.200 / 0.342 | 鸟（5） |
| C1 | 6 → 7 | 7,540 → 8,500 | 20 | 5 / 1.40 | 14 / 30 | 0.228 / 0.432 | 鸟、狗（5） |
| C2 | 8 → 9 | 8,243 → 8,484 | 33 | 5 / 1.80 | 25 / 66 | 0.189 / 0.341 | 狗（5） |
| C3 | 8 → 10 | 6,393 → 8,498 | 38 | 5 / 2.00 | 29 / 76 | 0.325 / 0.530 | 鸟、狗（5） |

覆盖总计从 29,468 / 33,995（86.68%）增至 33,980 / 33,995（99.96%）。C0 狗 3 行、C2 鸟 12 行缺少可靠真类支持，两臂均整行纯 CE，仍计入私有曝光。边残差相对原边信号的比例按端为约 18.7%、19.4%、9.2%、16.2%。完整逐折标签计数、节点、边、实际同行、谱及真实类别残差见 JSON。

## 3. RMS、梯度和 fit 信号回归

| 端 | 历史 A2、M1、M2 匹配 RMS | M1 / M2 限幅行 | M1 / M2 平均梯度改变量 L2，统一零 logits |
| --- | ---: | ---: | ---: |
| C0 | 0.935794 | 593 / 459 | 0.1311 / 0.1440 |
| C1 | 0.905996 | 1,270 / 889 | 0.1463 / 0.1393 |
| C2 | 1.149503 | 1,809 / 1,722 | 0.1737 / 0.1722 |
| C3 | 1.125580 | 1,857 / 1,712 | 0.1626 / 0.1697 |

最终偏置最大绝对值 ≤3，Float64 行和误差不超过 2.89×10⁻¹⁵，FP32 转换后不超过 9.54×10⁻⁷。λ=0 或整行偏置零与 CE 一致。偏置无梯度，主模型解析 logit 梯度与 autograd 一致。只把某列置零时，其他列仍可经 softmax 分母改变该列梯度。即使 RMS 相同，两臂的行饱和比例、梯度方向和 L2 也有可测差别。

下表 BA 指偏置向量的类别预测力，γ=0 是普通损坏，用的仍是 γ=.9 训练的探针。γ=.9 同源 win 是实际换算子的 Unbound 对中错误绑定类相对真类的 margin 上升比例，平手计半。AUROC 的 Bound/Unbound 分组仍受真类组成影响。

| 端 | Clean BA M1 → M2 | γ=0 损坏 BA M1 → M2 | γ=.9 AUROC M1 → M2 | γ=.9 同源 win M1 → M2（对数） |
| --- | ---: | ---: | ---: | ---: |
| C0 | 28.16% → 6.86% | 19.68% → 10.29% | .701 → .482 | 65.37% → 48.25%（257） |
| C1 | 39.20% → 19.85% | 28.43% → 16.59% | .640 → .508 | 68.90% → 71.29%（209） |
| C2 | 32.55% → 9.20% | 20.86% → 10.34% | .607 → .466 | 76.56% → 79.43%（209） |
| C3 | 24.86% → 5.41% | 18.39% → 8.78% | .649 → .587 | 70.28% → 66.08%（286） |

对原最大团的相同支持，使用同一 P1 evidence 做受控复算。完全图聚合 → 新图投影（未后处理）的 Clean BA 按端是 6.33→6.40%、24.61→23.97%、11.13→10.96%、7.33→6.71%。γ=.9 同源 win 是 65.09→65.09%、57.14→57.82%、79.89→79.31%、71.86→73.65%。原共同支持的方向响应未整体归零。新全支持上的最终 M1/M2 仍呈现客户端差异，尤其 C0 的 M2 win 点估计低于 50%。

C3 恢复鸟 1,393、狗 712 个 fit 源，两个类的图度均为 5。真类偏置均值 M1→M2，鸟 1.327→0.789、狗 0.913→0.212。620 张鸟×shot_noise 上偏置命中 72.26%→0.81%，349 张狗×frost 命中 46.99%→4.01%。错误绑定同源的 shot_noise win 为 95.45%→59.09%（22 对），frost 为 44.44%→46.67%（45 对）。相应 AUROC 为 .556→.510 和 .724→.511。覆盖增加同时伴随若干局部绑定读数变弱。当前偏置没有数值异常、整臂零信号或发现数据泄漏，工程验收通过；主模型优化收益、分类效用和定向信号的科学验证仍待评审及前瞻训练。

## 4. 复算与产物

机器目录在主工作区 `local_runs/tf_saci_cross_client_phase2a_20261210/full_acceptance_20261210/`。四份结构化交付为 `PHASE2A_VALIDATION_RESULTS.json`、`PHASE2A_BIAS_STATISTICS.json`、`PHASE2A_INPUT_FINGERPRINTS.json`、`PHASE2A_ARTIFACT_MANIFEST.json`。另含 `PHASE2A_CACHE_RECEIPT.json` 和 `m1/m2` 各四份缓存。文件和脚本哈希见清单。生成与统计约 4.6 秒。本阶段仅开放复算和评审。 [生成入口](../../../experiments/tf_saci/cross_client_phase2a_generate.py) · [Phase 2B 草案](CLE_HFL_CROSS_CLIENT_PHASE2B_PROTOCOL_DRAFT.md)

从当前工作树复算时，使用原 Phase 1 输出、原始投影和新的输出目录。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:CUDA_VISIBLE_DEVICES = '-1'
& 'D:/anaconda3/envs/pytorch/python.exe' -B -m experiments.tf_saci.cross_client_phase2a_generate --workspace $workspace --p1-output $p1Output --raw-projection $rawProjection --output $freshOutput
& 'D:/anaconda3/envs/pytorch/python.exe' -B -m experiments.tf_saci.cross_client_phase2a_validate --workspace $workspace --output $freshOutput
& 'D:/anaconda3/envs/pytorch/python.exe' -B -m experiments.tf_saci.cross_client_phase2a_validate --workspace $workspace --output $freshOutput --manifest-only
```
