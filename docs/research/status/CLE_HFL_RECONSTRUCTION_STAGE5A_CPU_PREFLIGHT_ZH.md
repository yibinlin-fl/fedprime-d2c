# CLE-HFL Stage 5A · Seed 1 CPU 配对预检与最终送审

2026-12-08（北京时间）。**HOLD_LAUNCH_FOR_REVIEW。** CPU 预检覆盖 A0、A1、A6、A8。启动计划分开记录每臂的实际训练、可在 CPU 预先复算的完整随机轨迹，以及正式回传后仍需核验的证据。 [冻结预注册](CLE_HFL_RECONSTRUCTION_STAGE5A_LAUNCH_PREP_ZH.md) · [Seed 0 Replay](CLE_HFL_RECONSTRUCTION_STAGE5A_SEED0_REPLAY_ZH.md) · [OpenI 启动卡](../../experiments/current/STAGE5A_OPENI_LAUNCH_CARD_ZH.md)

## 验收结果

| Seed 1 臂 | 检查通过 | 两轮实际 CPU 用时（秒） |
| --- | --- | --- |
| A0 ERM | 11/11 | 158.36 |
| A1 PEW+BER | 12/12 | 152.92 |
| A6 Naive | 11/11 | 158.73 |
| A8 Static-Prop | 11/11 | 152.60 |

四臂的初始化、私有图像和标签、样本行及源图身份、公共批次与 audit 批次输入一致。每臂实际每端曝光 256 次，四端 private/public/routing/other 前向为 16/64/48/0。A6 与 A8 各记录 16 次实际 MixStyle 抽样，与预演的对应子序列逐项一致。Seed 1 的公共批次流与 Seed 0 不同。A1 侧车缺包和哈希错误分别触发 `FileNotFoundError` 和 `ValueError`。统一机器判定为 **PASS**，冻结的 40×64 合同验证通过。CPU 短跑耗时受并行负载影响。

## 固定的输入

| 客户端 | 模型 | Seed 1 初始化张量 SHA-256 |
| --- | --- | --- |
| C0 | ResNet10 | `7abec25bdb450527c3fb75471bcef277b579f28706567f91481f5983d3b4048b` |
| C1 | ResNet12 | `491f80405ae02e1dcf4cd4cb6511cf0cba7c2486f85d2c7b430d5559b06cf943` |
| C2 | ShuffleNet | `e49fbe0a629b4dcef8d5b0a06401e5708b7a9cbd14343a31f5098ecb036fedd2` |
| C3 | MobileNetV2 | `8b762890a5aaa0be41a348e9ba70333342637f3b116d421b4bcf32cf060c31d9` |

四端共用 Seed 1 初始化侧车，同一份清单 SHA-256 为 `167ba62102101951b1f9a89692e4d307aedf373b6dc1122e989d0259b5338885`。公共 5,000 个成员的有序裸索引指纹为 `f714aa338b22ebc63b653c3b2c422581518ab1bdd5339c9fe6eadff0ce1b57ed`。原 Gate 1 的训练包、数据分区、原 OOF 缓存及 A1 learned PEW 均按历史清单逐件核验。A1 只使用冻结的 learned 环境 ID 和全 fit 计数。A6/A8 复用同一个接收者 SSA 偏置和 MixStyle 运算。

## 预检与判定覆盖

- 四臂真实模型 CPU 短跑各两轮，使用正式四架构、原 fit/audit、固定公共成员、每轮 4 个公共批次，每端每轮 2 个私有批次。比较实际加载初值、公共与 audit 批次、私有行与源 ID、增广图像和标签。实际 teacher 路由值可随方法变化。
- 40 轮预算的数据流预演用 64+1 次采样迭代复现原加载器行为。每端每轮训练 64 批，另取一批后丢弃。预演记 160 条实际可复算的首批，655,360 个计划曝光和 10,240 次候选 MixStyle 抽样。核对 CPU 短跑可覆盖的子序列。全预算模型运行留在批准后的正式任务。
- Seed 0 的 MixStyle 生成器状态和原实现一致。Seed 1 与 Seed 2 在相同端及轮使用各自的派生流。同种子 A6/A8 使用相同激活、供体和系数；预注册已规定 A9 获得追加资格后仍沿用该流。
- 7 项自动测试覆盖原 Gate A/C/F/G、等号、WCCA 工程优先级、独立统计非劣标签、150 格重算、技术与科学 HOLD、STOP 和追加规则。这些检查用合成输入，不需要任何真实评价集。

## 本地证据与命令

本轮从独立 worktree `C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_worktree` 的 `exp/tf-saci` 开始，初始 HEAD 为 `3157ce102e872c85556d41dd903aa3f1f4bca20a`，入口与冻结指纹提交为 `9d15794b12c92065750b370f966fc5646b464b96`。阶段结束核验的 `main` 参考提交为 `81d7a7854d7b92ed18bc6c25ba8fd4b0a5b93e87`。

```powershell
$root = 'C:/Users/asus/Desktop/FedPRIME-D2C'
$assets = Join-Path $root 'local_runs/tf_saci_stage5a_20261208'
$out = Join-Path $assets 'engineering_acceptance'
$python = 'D:/anaconda3/envs/pytorch/python.exe'
$env:CUDA_VISIBLE_DEVICES = '-1'
& $python -m experiments.tf_saci.stage5a_preflight --workspace $root --output $assets --phase prepare
& $python -m experiments.tf_saci.stage5a_preflight --workspace $root --output $assets --phase plan
foreach ($arm in @('erm', 'pew_ber', 'naive', 'static_prop')) {
    & $python -m experiments.tf_saci.stage5a_preflight --workspace $root --output $out --assets $assets --phase smoke --arm $arm
}
& $python -m experiments.tf_saci.stage5a_preflight --workspace $root --output $out --assets $assets --phase compare
& $python -m unittest discover -s tests -p test_stage5a_decision.py -v
```

新建输出目录可独立复跑，保留现有机器证据和失败尝试。正式协议参数、输入与源码锁可直接查阅仓库内机器文件。 [协议指纹](../../../experiments/tf_saci/STAGE5A_PROTOCOL.json) · [源码、输入及全路径随机流锁](../../../experiments/tf_saci/STAGE5A_ENGINEERING_LOCK.json)

| 路径，均相对本机 `local_runs/tf_saci_stage5a_20261208/` | 内容 |
| --- | --- |
| `ASSET_MANIFEST.json` | 原训练包、初始化、PEW 侧车、文件与张量指纹 |
| `cpu_full_dataflow_plan/` | 160 条首批与 10,240 条 MixStyle 记录、独立复算摘要 |
| `SIDECAR_VERIFICATION.json` | 两份上传归档及各 5 个成员的独立复算 |
| `engineering_acceptance/SEED1_CPU_PREFLIGHT.json` | 四臂受控 CPU 预检、源指纹和机器检查 |
| `engineering_acceptance/FROZEN_TRAINING_CONFIGS.json` | 四份正式配置，环境相关路径用占位符表示 |
| `engineering_acceptance/SEED0_REPLAY_*.json` | A0/A1 新旧入口逐项等价结果 |

统一机器回执 `SEED1_CPU_PREFLIGHT.json` 的 SHA-256 为 `e07b18d7adf93e2590529dbc698bf354fdcba3c0e9d6b1953e2820fc3a1972c1`。四份正式配置的合并清单 SHA-256 为 `14a01b6fa638f81b29ea902507fd2c5e3766c68e80a26548a03a8022470056fc`。

## 启动前待确认

1. GPT、Gemini 审查并由作者另行授权 GPU。记录最终训练版本，两 OpenI 项目同步后验 SHA-256。复用原 Gate 1 数据集，确认初始化侧车和 A1 专用 PEW 侧车的显示名、资源 ID 和跨账号访问。
2. 正式入口在本机使用的 CPU 环境为 PyTorch 2.8。正式 OpenI 目标为 PyTorch 2.1/CUDA 11.8/V100S。平台挂载及首轮轨迹实测、全预算实际公共流、实际前向与 checkpoint 验收留给正式回收。
3. 内部 Dev 保持 `HOLD_DEV_PROVENANCE`。本阶段没有产生 Seed 1 Dev 指标。A9 等待独立的晋级和作者决定，CINIC-10 与历史 sealed 继续封存。
