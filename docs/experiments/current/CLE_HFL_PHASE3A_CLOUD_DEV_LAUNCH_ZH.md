# Phase 3A · chujiu 单任务统一推理启动卡

2026-12-12 · 仅 Seed 1。三臂训练已验收，云端推理待作者提交。评价保持 TECHNICAL_HOLD，直至回收和技术验收通过。无需上传、重打包或另建桥接任务。

## 1. 同步并挂载

作者将 [GitHub exp/tf-saci](https://github.com/yibinlin-fl/fedprime-d2c/tree/exp/tf-saci) 同步至 `chujiu/fedprime-d2c`。核对分支包含评价提交 `f23b1f5164ad7a6acc8864e4a0a161c9f492bfec` 和[入口](../../../scripts/openi_phase3a_dev.py)。后续纯文档提交不改变评价指纹。旧训练提交 `22c502d`、旧桥接版 `d3f5e77` 及其参数不可沿用。

用 chujiu 先搜索并收藏 suying 的 Dev，打开「数据集文件」核对原包。新建任务时在「我收藏的」选 M0、M1、Dev，在「我拥有的」选 M2。作者确认四份资源均已登记，M0/M1 已收藏。逐一核实授权、实际资源 ID、版本、保存期限和四项同挂，最终以页面和运行回执为准。收藏本身无法证明挂载成功。

| 所有者 | 中文名 | 英文名 | 唯一匹配的文件 |
| --- | --- | --- | --- |
| yundan | CLE-HFL-复验M0 | `cle-p3a-m0-s1-export` | `tf_saci_phase3a_m0_s1_recovery_outputs.tar.gz` |
| suying | CLE-HFL-复验M1 | `cle-p3a-m1-s1-export` | `tf_saci_phase3a_m1_s1_recovery_outputs.tar.gz` |
| chujiu | CLE-HFL-复验M2 | `cle-p3a-m2-s1-export` | `tf_saci_phase3a_m2_s1_recovery_outputs.tar.gz` |
| suying | CLE-HFL-内部Dev1000 | `cle-hfl-internal-dev1000` | `phase3a_internal_dev.tar.gz`（77.19 MiB） |

Dev 为 80,937,382 字节，SHA-256 `f7c5f47c00c53c9a0347fe2a31edf91eaa8641e2c4d32a92b3cfc9731c64aebb`。原包及模型指纹见[验收清单](../../../experiments/tf_saci/phase3a_cloud_inputs.json)。只用四份现有资源，不选训练输入、偏置、初始化、20/30 轮独立包或本机断点。若文件或权限有误，先停止并核实。

## 2. 网页填写

| 字段 | 值 |
| --- | --- |
| 账号与项目 | `chujiu/fedprime-d2c` |
| 任务类型 | 计算任务 → 训练任务，使用 c2net 批处理环境，入口只推理 |
| 任务名称 | `tf-saci-p3a-dev-formal` |
| 描述 | Phase 3A Seed 1 M0 M1 M2 第40轮12模型统一内部Dev推理 |
| 智算中心、资源 | 启智混合智算集群，CPU/GPU，英伟达 GPU，单节点，页面 1×V100 32GB，8 CPU、50GB 内存，运行核验 V100S 32GB |
| 镜像 | `ubuntu22.04-cuda11.8.0-py310-torch2.1.0-tf2.14.0` |
| 时限 | 建议预留 1 小时，暂无云端耗时实测。若无时限项由作者看护，入口未设硬时限 |
| Internet、可视化、模型 | 否，TensorBoard 不勾选，模型留空，不安装依赖 |
| 代码分支 | `exp/tf-saci` |
| 启动文件 | `scripts/openi_phase3a_dev.py` |

只填以下三行，左列不带双横线。清除旧参数，包括 `bridge_env_sha256` 整行。

| 名称 | 值 |
| --- | --- |
| `mode` | `formal` |
| `weights` | `exports` |
| `code_sha256` | `b388a6836c1ab45fef28330b07d82777ed169c008e470a557f81bdaba60ca566` |

## 3. 启动与轻量回收

- 本机已只读核对源码锁、训练验收摘要、Dev、3 份原恢复包及 12 份终点哈希。模拟入口两项通过，未运行本机 GPU。平台环境与资源仍待实际启动验证。
- 先见 `[dev] verified formal V100S source, Dev and terminal hashes; env=…`，再查 M0/M1/M2 各 C0–C3 共 12 条 `round40 complete`，最后见 `[dev] predictions complete; CPU acceptance pending`。成功状态为 `predictions_pending_cpu`。失败先回收状态和日志，更新科研状态，不自动重试。
- 仅下载以下三件至 [D 盘回收目录](D:/ResearchProjects/FedPRIME-D2C/phase3a_cloud_eval_20261212/returns/formal/)。

```text
phase3a_dev_formal_predictions.tar.gz
phase3a_dev_formal_STATUS.json
phase3a_dev_formal_INFER.log
```

## 4. 科研边界

单任务统一环境，12 个第 40 轮模型，FP32、关闭 TF32、确定性、batch 64。固定 1,000 源图，每模型 Clean 1,000、Balanced Corrupted 15,000、Grid 15,000。按 STATUS 查包与日志哈希，再核对 INFERENCE_RUN.json 的环境、输入、12 个输出指纹及预测完整性，禁止混拼本地断点。仅在通过后用[原 CPU 统计入口](../../../experiments/tf_saci/cross_client_phase3a_evaluate.py) 的 `--cached-inference` 读取独立验收目录，禁用 CUDA。按[冻结协议](../../research/status/CLE_HFL_CROSS_CLIENT_PHASE3A_PROTOCOL_ZH.md)保留全部指标、2,000 次共享源图配对 Bootstrap（seed 20261201）、Gate A/B/C、技术 HOLD 优先、STOP 优先于诊断红旗及 HOLD_DEV_PROVENANCE。

本轮只判定 Seed 1 内部严格配对。Seed 0 历史结果与判定不变。未做 RTX 3050 与 V100S 设备桥接，不做精确跨种子汇总。Dev 只用于评价，CINIC-10 和历史 sealed 继续封存。
