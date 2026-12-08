# CLE-HFL Stage 5A · Seed 0 新旧入口等价性回放

2026-12-08（北京时间）。CPU 复核使用原 Moderate Map2 训练资产和冻结 Seed 0 初值。新旧路径逐臂各跑两轮，每端每轮用真实 fit 上的两批梯度更新，并保留原 4 批公共训练和完整 audit 路由。CPU 回放只用于检查工程等价性。

**A0 ERM 和 A1 PEW+BER 均通过。** 每臂比较 8 个公共批次、48 个 audit 批次、32 次实际教师选择、16 个私有批次和 40 次优化器更新，记录逐项一致。两臂的四端初值、各阶段 RNG 与终点 RNG 也一致。A1 的 16 次 BER 全 fit 计数、learned IDs、有效权重与损失比较全部一致。旧 fit 总数按 C0–C3 为 8,501、8,500、8,496、8,498。

## 路径与隔离

- A0 参照原 `AsymHFLExperiment` 配合 Moderate A0 配置。A1 参照原 `FedEASEExperiment` 配合 Moderate learned PEW 的 `ce_ber` 配置。旧路径的 12 份训练图像、标签和源 ID 逐份与冻结 Gate 1 包对齐。为降低回放内存，对旧路径的训练图像用写时复制内存映射，字节和增广逻辑沿用原实现。
- 旧 balanced 评价使用 15 个纯合成样本，旧扩展评价入口使用空测试替身。旧 balanced 评价的每模型迭代器 RNG 消耗保留。新入口训练时无测试 loader，只复现既有 CPU RNG 消耗。文件和归档成员守卫拦截真实测试读取，新入口另拦截真实损坏 ID 文件。
- 公共数据直接从原冻结 CIFAR-100 归档读取 `cifar-100-python/train`，保留原 5,000 个成员及同一 Seed 0 公共采样。通过原 factory 从 Seed 0 重建四份初值，再与历史四份初始化比较张量指纹。

首次回放捕获了模型工厂的导入副作用。旧入口在构造公共迭代器之后首次导入第三方模型工厂，该模块会将全局 RNG 重置为 0。同一进程内的初次隔离实现因模块已缓存而跳过重置，虽然初值张量、第一轮 audit 与全部私有样本一致，公共批次、梯度及参数更新出现差异。该次技术 HOLD 保存在 `engineering_seed0_replay/`。隔离入口现在在 Seed 0 的同一模型构建位置显式复现重置。Seed 1 及后续正整数种子先完成第三方导入，再按训练 seed 初始化 RNG，让首轮公共流随训练种子变化。

## 比较口径

| 证据 | 比较内容 |
| --- | --- |
| 初始化与 RNG | 四端加载后张量及 Python、NumPy、Torch CPU RNG，第 1/2 轮 audit、公共、私有阶段末状态，终点 RNG |
| 私有样本 | 每端每轮首批与全部实际训练批的增广图像、标签及采样行；包含 legacy 预取后丢弃边界 |
| 公共样本与路由 | 8 个公共批次、48 个 audit 批次的内容指纹、各轮 audit 准确率、真实 teacher ID 选择记录 |
| 参数与优化器 | 每实际 step 的梯度、更新后模型、Adam 状态与 BN 运行统计；多步分类损失与公共/私有阶段损失 |
| A1 hard BER | 原全 fit 的类别×伪环境计数，支持阈值、逐批 learned IDs、逐样本损失系数和 BER 损失 |

正式判定读各臂 JSON 回执的 `status`、`checks` 和 `trace_matches`。合成评价输出仅用于回放隔离。A0 回执的 SHA-256 为 `3e52bbf6a20f96df517869dc4836facaa72fd397b16533e0629703cbebfb3c76`，A1 回执为 `f5ba663f7d193a45bf85c26857d1c382c74f5db3b891a75a90e7348bb2dc3df7`。

## 复现位置

在 `local_runs/tf_saci_worktree` 中执行，设置 `CUDA_VISIBLE_DEVICES=-1`。Python 为 `D:/anaconda3/envs/pytorch/python.exe`。

```powershell
$root = 'C:/Users/asus/Desktop/FedPRIME-D2C'
$assets = Join-Path $root 'local_runs/tf_saci_stage5a_20261208'
$out = Join-Path $assets 'engineering_acceptance'
$python = 'D:/anaconda3/envs/pytorch/python.exe'
$env:CUDA_VISIBLE_DEVICES = '-1'
& $python -m experiments.tf_saci.stage5a_preflight --workspace $root --output $out --assets $assets --phase replay --arm erm
& $python -m experiments.tf_saci.stage5a_preflight --workspace $root --output $out --assets $assets --phase replay --arm pew_ber
```

回执为 `SEED0_REPLAY_ERM.json` 与 `SEED0_REPLAY_PEW_BER.json`。两条路径的原始观测分别在 `seed0_legacy_<arm>/` 和 `seed0_isolated_<arm>/`，包括 `probe_*.jsonl`、已解析配置和 CPU 端点。复跑时使用新的输出目录。
