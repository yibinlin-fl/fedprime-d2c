# CLE-HFL Stage 3 OpenI 启动卡

日期 2026-12-03（北京时间）。两条 40 轮探索性训练任务的回传验收和本机八臂内部 Dev 评价已完成。实际结果见 [Stage 3 结果报告](../../research/status/CLE_HFL_RECONSTRUCTION_STAGE3_RESULTS_ZH.md)。两臂由同一个入口启动。

## 代码和数据

- GitHub 的 `exp/tf-saci` 已正常推送并核验至 `f3065a0a23d5a96fcb536ac0c0429832409043a7`，训练源码与 `c9edf53cfd01c126cb6d022ad00a0c8fefb95865` 一致。作者已批准 A6/A7。两边 OpenI 任务卡均选择 `f3065a0`。
- A6 首次挂载 `chujiu / SSA试验训练数据` 后，容器找不到训练包，在进入第 0 轮前退出。OpenI API 核验该条目只有 `openi_resource.version`，可见性为公开。`suying / SSA试验训练数据` 的同名历史条目包含正确文件名和 376349019 字节，API 标记为公开，远端文件 SHA-256 未由 API 提供。两条完整 ID 均为各自拥有者加 `/CLE_TF_SACI_Gate1_Pilot_Map2_S0_20261125`。
- 作者确认 `chujiu` 可以在「选择数据集」中跨账号搜索并挂载 `suying / SSA试验训练数据`。A6 重试与已启动的 A7 共用 `suying/CLE_TF_SACI_Gate1_Pilot_Map2_S0_20261125`，目录内 `tf_saci_gate1_pilot_training_input.tar.gz` 大小为 `376349019` 字节。入口在进入训练前校验归档和 manifest 的 SHA-256。若该条目以后无法挂载，再使用下方本机原包准备同哈希的私有副本。
- 本机文件 `C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_gate1_pilot_20261125/tf_saci_gate1_pilot_training_input.tar.gz`。
- 包 SHA-256 `226946dd70d5c0d71a6d1a135fe3b8c0267cab8e4775b2e77f6e80313b905351`。
- 里面的 `TRAINING_INPUT.json` SHA-256 `f3661a5f339158ed8a575471be56ef1e4b5e1e07cf50ca409d2fa79ff2321ae1`。
- `chujiu / CLE-HFL第二阶段训练数据` 对应 Stage 2 的 `tf_saci_cc_mix_stage2_training_only.tar.gz`。Stage 3 输入须包含四端冻结 SSA cache。内部 Dev 留在本机。

## 任务卡字段

| 字段 | A6 Naive | A7 Aligned |
| --- | --- | --- |
| 任务名 | `tf-saci-stage3-naive-s0-r1`（首次止于输入定位） | `tf-saci-stage3-aligned-s0` |
| 任务类型 | 训练任务 | 训练任务 |
| 项目 | 当前账户可见的 `fedprime-d2c` | 当前账户可见的 `fedprime-d2c` |
| 代码分支及版本 | `exp/tf-saci`，任务卡显示 `f3065a0` | 同左 |
| 启动文件 | `scripts/openi_tf_saci_ssa_mixstyle_entry.py` | 同左 |
| 镜像 | `ubuntu22.04-cuda11.8.0-py310-torch2.1.0-tf2.14.0` | 同左 |
| 计算资源 | 1×V100S 32GB，原 Stage 2 的同型号优先，沿用 8 CPU / 50GB 卡 | 同左 |
| 互联网 / 可视化 / 模型挂载 | 启用 / 无 / 留空 | 同左 |
| 数据集 | `suying / SSA试验训练数据`（从 `chujiu` 跨账号挂载） | `suying / SSA试验训练数据`（已启动） |
| `arm` | `ssa_mixstyle_naive` | `ssa_mixstyle_aligned` |
| `confirm_full` | `true` | `true` |
| `skip_install` | `false` | `false` |
| `input_sha256` | `226946dd70d5c0d71a6d1a135fe3b8c0267cab8e4775b2e77f6e80313b905351` | 同左 |
| `manifest_sha256` | `f3661a5f339158ed8a575471be56ef1e4b5e1e07cf50ca409d2fa79ff2321ae1` | 同左 |
| `data_source` | 省略，入口自动定位已挂载文件 | 同左 |

提交任务前确认两个项目使用同一版训练源码。两臂的设备型号、镜像和依赖版本应相同，回传评价会逐项核对。Stage 2 两条实测训练用时 2:40:42 和 2:45:06。Stage 3 可按每臂约 2–3 小时估算，给每条任务预留至少 4 小时，另计排队和传输。

等价的容器入口命令如下，两条命令分别在各自 OpenI 任务上下文运行。

```bash
python scripts/openi_tf_saci_ssa_mixstyle_entry.py --arm ssa_mixstyle_naive \
  --confirm_full true --skip_install false \
  --input_sha256 226946dd70d5c0d71a6d1a135fe3b8c0267cab8e4775b2e77f6e80313b905351 \
  --manifest_sha256 f3661a5f339158ed8a575471be56ef1e4b5e1e07cf50ca409d2fa79ff2321ae1

python scripts/openi_tf_saci_ssa_mixstyle_entry.py --arm ssa_mixstyle_aligned \
  --confirm_full true --skip_install false \
  --input_sha256 226946dd70d5c0d71a6d1a135fe3b8c0267cab8e4775b2e77f6e80313b905351 \
  --manifest_sha256 f3661a5f339158ed8a575471be56ef1e4b5e1e07cf50ca409d2fa79ff2321ae1
```

已批准且位于 V100 容器时，也可在仓库根目录用已通过校验的 training-only 解包目录启动同一训练模块。`TRAINING_INPUT` 和 `OUTPUT_ROOT` 是容器内绝对路径，输出目录须尚未存在。

```bash
python -m experiments.tf_saci.ssa_mixstyle_train --input "$TRAINING_INPUT" \
  --output "$OUTPUT_ROOT/ssa_mixstyle_naive" --arm ssa_mixstyle_naive --mode full --device cuda --confirm-full
python -m experiments.tf_saci.ssa_mixstyle_train --input "$TRAINING_INPUT" \
  --output "$OUTPUT_ROOT/ssa_mixstyle_aligned" --arm ssa_mixstyle_aligned --mode full --device cuda --confirm-full
```

## 回传和评价

| 臂 | 必须下载 | 本机接收目录 |
| --- | --- | --- |
| A6 | `tf_saci_stage3_ssa_mixstyle_naive_recovery_outputs.tar.gz`、`tf_saci_stage3_ssa_mixstyle_naive_STATUS.json`、`tf_saci_stage3_ssa_mixstyle_naive_TRAIN.log` | `C:/Users/asus/Desktop/FedPRIME-D2C/outputs/openi_downloads/tf_saci_stage3_20261203/ssa_mixstyle_naive` |
| A7 | `tf_saci_stage3_ssa_mixstyle_aligned_recovery_outputs.tar.gz`、`tf_saci_stage3_ssa_mixstyle_aligned_STATUS.json`、`tf_saci_stage3_ssa_mixstyle_aligned_TRAIN.log` | `C:/Users/asus/Desktop/FedPRIME-D2C/outputs/openi_downloads/tf_saci_stage3_20261203/ssa_mixstyle_aligned` |

第 20、30 轮会提前回传 `tf_saci_stage3_<arm>_round_020_weights.tar.gz` 和 `tf_saci_stage3_<arm>_round_030_weights.tar.gz`。最终恢复包含第 20、30、40 轮各四端权重，正常结束时只需要下载上表三件套。权重快照可用于恢复、核验和评价，继续训练还需要优化器和随机状态等信息。

验收须核对 40 轮记录、完整 resolved 配置和干预回执、24 份 checkpoint 的哈希和可加载性、共同 fit 首批及 Vanilla MixStyle 轨迹、偏置配对与实际前向数。两条都锁定之后，在冻结的 1,000 源内部 Dev 评价八臂。统一输出 DSA、Clean、Corrupted、Mixed、Grid、WCCA、CFG、逐端和逐类/算子指标、成本和配对区间。

- A 基础有效性：相对 ERM DSA ≤ −0.010、95% 区间上界 <0，Clean/Mixed 汇总损失各 ≤1.0 pp，逐端各 ≤3.0 pp。
- C 替代潜力：先过 A，相对 PEW+BER 的 DSA 区间上界 ≤0，Clean/Mixed 均保持，其中一项 ≥+0.5 pp。
- D 模块互补性：先过 A，相对 SSA-PoE DSA ≤−0.005、区间上界 <0、Mixed ≥+0.5 pp、Clean ≥−0.5 pp。
- E 风格同步：A7 先过 A，相对 A6 DSA ≤−0.005、区间上界 <0、Clean/Mixed 各 ≥−0.5 pp。

2×2 交互用 A6−A2−A4+A0，A7−A6 单列。两者以共享源图索引、2,000 次重采样与种子 `20261201` 估计区间。证据仅适用于固定 map2、单训练种子、有历史暴露的内部 Dev。执行细节和八臂评价命令见 [Stage 3 报告](../../research/status/CLE_HFL_RECONSTRUCTION_STAGE3_LAUNCH_ZH.md)。
