# CLE-HFL Stage 4B · OpenI 启动卡

2026-12-07（北京时间）。**READY_TO_LAUNCH。** A8 与 A9 已在本机验收，源码仍在本地。项目同步、任务创建和 GPU 使用等待作者授权。推送后须核验两个 OpenI 项目均可选择训练提交 `8405308e01d0e80e7bcb884fb336cd451db61cf9`，或选择源码指纹完全相同的后续文档提交。两臂都用 `exp/tf-saci`。 [冻结协议与本机证据](../../research/status/CLE_HFL_RECONSTRUCTION_STAGE4B_LAUNCH_ZH.md)

## 数据集

两条任务优先复用历史成功挂载的 **`suying / SSA试验训练数据`**。完整资源 ID 为 `suying/CLE_TF_SACI_Gate1_Pilot_Map2_S0_20261125`。从 `chujiu` 登录时，在「选择数据集」的「所有」中搜索 `SSA试验训练数据`，核对所有者为 `suying`。历史 Stage 3 已验证跨账号挂载。当前准备轮仅重新校验本地文件，没有创建或更改平台数据集。

| 字段 | 值 |
| --- | --- |
| 本机原包 | `C:/Users/asus/Desktop/FedPRIME-D2C/local_runs/tf_saci_gate1_pilot_20261125/tf_saci_gate1_pilot_training_input.tar.gz` |
| 文件名 / 大小 | `tf_saci_gate1_pilot_training_input.tar.gz` / 376,349,019 字节 |
| 包 SHA-256 | `226946dd70d5c0d71a6d1a135fe3b8c0267cab8e4775b2e77f6e80313b905351` |
| 包内根目录 | 归档成员直接位于包根，包含 `TRAINING_INPUT.json`、`private/`、`public/`、`splits/`、`initial_states/`、`cache/` |
| 包内清单 SHA-256 | `f3661a5f339158ed8a575471be56ef1e4b5e1e07cf50ca409d2fa79ff2321ae1` |
| 容器挂载 | c2net 的 dataset_path，入口识别唯一同名包并校验 SHA-256；网页参数 `data_source` 省略 |
| 历史可见性 | Stage 3 检查时，suying 原条目标为公开。若原条目无法挂载，另行授权后可用同哈希原包创建私有副本 |

同名 `chujiu / SSA试验训练数据` 曾导致 A6 首次挂载失败，历史条目仅见 `openi_resource.version`。`chujiu / CLE-HFL第二阶段训练数据` 对应旧 Stage 2 包。Stage 4B 只匹配上表指定的 Gate 1 训练包。内部 Dev 留在本机。 [历史挂载记录](STAGE3_OPENI_LAUNCH_CARD_ZH.md)

## 两张任务卡

| 网页字段 | A8 Static-Prop | A9 Mean-Match |
| --- | --- | --- |
| 任务名 | `tf-saci-stage4b-static-prop-s0` | `tf-saci-stage4b-mean-match-s0` |
| 类型 | 训练任务 | 训练任务 |
| 项目 | 建议在 `chujiu` 的已同步 `fedprime-d2c` 项目 | 建议在 `suying/fedprime-d2c` |
| 分支 / 训练源码 | `exp/tf-saci` / `8405308` | 同左 |
| 镜像 | `ubuntu22.04-cuda11.8.0-py310-torch2.1.0-tf2.14.0` | 同左 |
| 计算资源 | 1× Tesla V100S-PCIE-32GB，沿用 8 CPU / 50GB | 同一型号与配额 |
| 互联网 / 可视化 / 模型 | 启用 / 无 / 留空 | 同左 |
| 数据集 | `suying / SSA试验训练数据` | 同左 |
| 启动文件 | `scripts/openi_tf_saci_stage4b_entry.py` | 同左 |
| `arm` | `static_prop` | `mean_match` |
| `confirm_full` | `true` | `true` |
| `skip_install` | `false` | `false` |
| `input_sha256` | `226946dd70d5c0d71a6d1a135fe3b8c0267cab8e4775b2e77f6e80313b905351` | 同左 |
| `manifest_sha256` | `f3661a5f339158ed8a575471be56ef1e4b5e1e07cf50ca409d2fa79ff2321ae1` | 同左 |
| `freeze_sha256` | `5d7d2c8a29c43db796e83ea16bd2571e2b951fe2d04ed3bf7b7a9ac5d5949291` | 同左 |
| `data_source` | 省略，默认空字符串 | 同左 |

训练预算由配置固定，每臂 40 轮、每端每轮 64 个私有 64 样本批次、原 MixStyle 与 η=1。A8 的 C0–C3 λ 汇报为 0.598583、0.870051、0.844893、0.697250；A9 四端统一 0.7526940656615451。以冻结全精度值为准。网页无需填写 λ、seed、轮数或损坏参数。

用 Stage 3 同型号 V100S 正式训练实测 17,160 / 17,182 秒估计，每臂纯训练约 4 小时 46 分。Stage 4B 的平台安排建议每臂至少预留 6 小时计算时限，并另留排队和上传时间。当前账号余额与云端用时待启动后核对。 [Stage 3 计时记录](../../research/status/CLE_HFL_RECONSTRUCTION_STAGE3_RESULTS_ZH.md#6-训练成本与机器产物)

等价命令在各自已批准的 OpenI c2net 容器内执行：

```bash
python scripts/openi_tf_saci_stage4b_entry.py --arm static_prop \
  --confirm_full true --skip_install false \
  --input_sha256 226946dd70d5c0d71a6d1a135fe3b8c0267cab8e4775b2e77f6e80313b905351 \
  --manifest_sha256 f3661a5f339158ed8a575471be56ef1e4b5e1e07cf50ca409d2fa79ff2321ae1 \
  --freeze_sha256 5d7d2c8a29c43db796e83ea16bd2571e2b951fe2d04ed3bf7b7a9ac5d5949291

python scripts/openi_tf_saci_stage4b_entry.py --arm mean_match \
  --confirm_full true --skip_install false \
  --input_sha256 226946dd70d5c0d71a6d1a135fe3b8c0267cab8e4775b2e77f6e80313b905351 \
  --manifest_sha256 f3661a5f339158ed8a575471be56ef1e4b5e1e07cf50ca409d2fa79ff2321ae1 \
  --freeze_sha256 5d7d2c8a29c43db796e83ea16bd2571e2b951fe2d04ed3bf7b7a9ac5d5949291
```

## 产物、目录与回传

云端工作目录为仓库下 `local_runs/tf_saci_stage4b_<arm>/`，运行数据在其 `results/<arm>/`。产物发布至 c2net `output_path`。日志起始需显示对应 `[stage4b] <arm> frozen lambda_by_client=` 和四端初始化加载，之后应有 0–39 共 40 轮。

| 臂 | 正常完成后下载三件套 | 已建立的本机接收目录 |
| --- | --- | --- |
| A8 | `tf_saci_stage4b_static_prop_recovery_outputs.tar.gz`、`tf_saci_stage4b_static_prop_STATUS.json`、`tf_saci_stage4b_static_prop_TRAIN.log` | `C:/Users/asus/Desktop/FedPRIME-D2C/outputs/openi_downloads/tf_saci_stage4b_20261207/static_prop` |
| A9 | `tf_saci_stage4b_mean_match_recovery_outputs.tar.gz`、`tf_saci_stage4b_mean_match_STATUS.json`、`tf_saci_stage4b_mean_match_TRAIN.log` | `C:/Users/asus/Desktop/FedPRIME-D2C/outputs/openi_downloads/tf_saci_stage4b_20261207/mean_match` |

第 20/30 轮提前发布 `tf_saci_stage4b_<arm>_round_020_weights.tar.gz` 和 `tf_saci_stage4b_<arm>_round_030_weights.tar.gz`。最终 recovery 已包含 20/30/40 轮各四端权重，完整成功时只需下载三件套。回执含 `RUN_STARTED.json`、`TRAINING_COMPLETE.json`、resolved config、完整 metrics、首批、MixStyle、原偏置和实际曝光轨迹。失败后保留 STATUS、日志以及已有的 partial 或中途权重。中途权重可核验和评价，精确续训仍需要优化器和随机状态。

收齐两臂后先验收 24 份权重、160 条每臂首批、实际 λ 与每端曝光 `163840`、各阶段前向和回执，再统一评价十臂。评价范围为固定 1,000 源内部 Dev，报告 DSA、Clean、Balanced Corrupted、Mixed、Grid、WCCA、CFG 及源图配对区间。原 A/D/C 沿用，F 比较 A8/A9，G 分别比较 A8/A6 和 A9/A6。结果仅支持单种子探索性判断，正式原始证据和门槛见冻结协议。
