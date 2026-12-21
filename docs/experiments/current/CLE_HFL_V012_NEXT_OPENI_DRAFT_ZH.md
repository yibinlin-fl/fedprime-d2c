# CLE-HFL V0.12｜OpenI 三臂草卡（禁止提交）

2026-12-21。账号分配、任务名、新资产名均为建议，未核实平台实时权限。当前分支仅本地准备。输入 Git 基线 1930ddfc7d7d404ac4f405b10e794ba6f403d502。准备提交见 D:/ResearchProjects/FedPRIME-D2C/cle_v012_next_20261221/JOINT_REVIEW.txt 首部。尚无执行提交。三把准备锁均为 false，严禁把准备指纹填成正式值。先联合评审、确认离线授权与实际资产、冻结协议，再由作者逐臂另行授权，核对新锁及远端完整提交后才可由作者操作。

候选机器协议 LF SHA-256 为 a55b222ae9645e2a7fd870f6030ffc7cd611e13ece699dc6124b36d797cf8a6d。各任务目的、单种子局限、评价与止损见[准备报告](../../research/status/CLE_HFL_V012_NEXT_PREP_2026_12_21_ZH.md)。共同规划上限 18 GPU 小时，按历史单价最多 108 积分，未获执行许可。

## A · ERM γ=0 · yundan

### 1. 输入数据集卡

yundan 登录，核对每个所属账号、英文名、版本、文件大小、ID、链接、授权与有效期。已有资源通过有权访问的搜索、收藏、选择数据集挂载。保留原始压缩文件及文件名，每包仅挂一份，顺序不限。平台信息待网页确认，无权或指纹不符即停。

- **chujiu / CLE-HFL-G0训练S1** · `cle-v012-g0-train`。拟新建一次。TRAINING_INPUT.json、private、public、splits。
  - 本地原件 `D:\ResearchProjects\FedPRIME-D2C\cle_v012_next_20261221\inputs\cle_v012_g0_train.tar.gz`（281,039,942 B）
  - SHA-256 `c2e200add95ffc48e05e187a3796db10ba2bf69337177d1aa78817c1ea941397`
- **chujiu / CLE-HFL-Stage5A-Seed1初始化** · `cle-hfl-stage5a-seed1-init`。复用。manifest.json 和 client_0.pt 至 client_3.pt。
  - 本地原件 `C:\Users\asus\Desktop\FedPRIME-D2C\local_runs\tf_saci_stage5a_20261208\tf_saci_stage5a_seed1_initialization.tar.gz`（89,897,296 B）
  - SHA-256 `644bad748fa439af6c32c5b1d3c1e80b25f1fa87e7b20c76079441cd923c3535`
- **suying / CLE-HFL-内部Dev1000** · `cle-hfl-internal-dev1000`。复用。internal_dev/manifest.json，仅末轮隔离推理。
  - 本地原件 `D:\ResearchProjects\FedPRIME-D2C\phase3a_cloud_eval_20261212\inputs\phase3a_internal_dev.tar.gz`（80,937,382 B）
  - SHA-256 `f7c5f47c00c53c9a0347fe2a31edf91eaa8641e2c4d32a92b3cfc9731c64aebb`

新增训练包拟由 chujiu 建为私有，计算机视觉 / 图像分类，标签 CLE-HFL、Map2、Seed1。简介可填「Moderate Map2 γ=0，保持损坏，训练与 audit 专用，匹配划分 0、独立 Seed 1 初始化」。不自行选择开放许可。仅传上述 G0 原包，授权 yundan 复用。若不支持私有跨号，暂停改排同一授权账号串行，禁止改公开。不可挂 SSA γ=.9 训练包。

### 2. 正式任务卡草稿

|网页字段|拟填写值|
|---|---|
|账号 / 项目|yundan / fedprime-d2c，先核项目所有者及同步提交|
|类型 / 智算中心|训练任务，启智混合智算集群，CPU/GPU，英伟达 GPU|
|资源规格|1 节点，1×V100 32 GB，8 CPU，50 GB 内存。运行时必须为 Tesla V100S-PCIE-32GB|
|访问 Internet / 可视化|否 / 不勾选 TensorBoard|
|时限与预计消耗|整任务最多 6 h，预留 36 积分。预计 2–3.5 GPU 小时（12–21 积分），网页复核单价|
|任务名称|tf-saci-erm-g0-s1|
|任务描述|CLE-HFL Moderate Map2 Seed 1 零绑定 ERM，40轮后先回传Recovery再评四端内部Dev|
|镜像|ubuntu22.04-cuda11.8.0-py310-torch2.1.0-tf2.14.0|
|数据集|CLE-HFL-G0训练S1、CLE-HFL-Stage5A-Seed1初始化、CLE-HFL-内部Dev1000|
|模型|留空|
|分支 / 执行 Commit|exp/tf-saci，待授权后绑定实际完整提交，当前无可执行版本|
|启动文件|scripts/openi_v012_next_s1.py|
|arm|erm_g0_s1|
|source_lock_sha256|待正式新锁 64 位值，当前留空，不能提交|
|confirm_full|正式授权后填 true，当前不填|

准备锁 `experiments/tf_saci/ERM_G0_S1_LOCK.json` 的 LF 指纹 `fb28321019b61fc59c72d7510884b00bea30970d58bf7d52874155e450f48bb2` 仅供审查。核对 Python 3.10.13、torch 2.1.0+cu118、torchvision 0.16.0+cu118、cuDNN 8700、NumPy 1.26.1、驱动 570.124.06 及包清单指纹。18600 秒训练段截止，21000 秒正常截止，21540 秒异常回传截止，均从入口起算，平台限时优先。

依次确认 `[erm_g0_s1] verified inputs, Seed 1 and V100S`、四端初态加载、`[heartbeat] round 000 start`、round 039 完成、`[erm_g0_s1] Recovery upload call returned; starting isolated Dev`、`[erm_g0_s1] predictions pending CPU verification`。最后一行仅表示待验收。出现 HOLD、超时或回传不全就保留日志、HOLD 和已有产物，禁止自行重启。

### 3. Recovery 云端归档卡

|字段|拟填写值|
|---|---|
|操作与所有者|yundan 从任务 tf-saci-erm-g0-s1 导出结果至数据集|
|中文名 / 英文名|CLE-HFL-零绑定ERM归档S1 / cle-v012-erm-g0-s1-export|
|权限 / 分类|私有，计算机视觉 / 图像分类，不自行开放授权|
|标签 / 简介|CLE-HFL、erm-g0-s1。A · ERM γ=0 四端 Seed 1 第 20、30、40 轮 Recovery，仅供授权复核与复用|
|导出文件|cle_erm_g0_s1_recovery_outputs.tar.gz|
|验证与复用|从 STATUS 取字节数和 SHA-256，对照数据集文件页，登记所有者、ID、链接、版本、来源提交、时间、期限、权限。未核实填待确认。按授权收藏挂载，独立完整性核验另记|

从任务输出 `/tmp/output` 下载以下四件到 `D:\ResearchProjects\FedPRIME-D2C\cle_v012_next_20261221\erm_g0_s1\returns`，不混入其他臂。

- cle_erm_g0_s1_TRAIN.log
- cle_erm_g0_s1_STATUS.json
- cle_erm_g0_s1_predictions.tar.gz
- cle_erm_g0_s1_INFER.json

云端模型默认不下载。缺严格加载或身份凭证才另取所需文件，导出成功不自动视为完整性验收。

## B · CCRD γ=0 · chujiu

### 1. 输入数据集卡

chujiu 登录，核对每个所属账号、英文名、版本、文件大小、ID、链接、授权与有效期。已有资源通过有权访问的搜索、收藏、选择数据集挂载。保留原始压缩文件及文件名，每包仅挂一份，顺序不限。平台信息待网页确认，无权或指纹不符即停。

- **chujiu / CLE-HFL-G0训练S1** · `cle-v012-g0-train`。拟新建一次。TRAINING_INPUT.json、private、public、splits。
  - 本地原件 `D:\ResearchProjects\FedPRIME-D2C\cle_v012_next_20261221\inputs\cle_v012_g0_train.tar.gz`（281,039,942 B）
  - SHA-256 `c2e200add95ffc48e05e187a3796db10ba2bf69337177d1aa78817c1ea941397`
- **chujiu / CLE-HFL-Stage5A-Seed1初始化** · `cle-hfl-stage5a-seed1-init`。复用。manifest.json 和 client_0.pt 至 client_3.pt。
  - 本地原件 `C:\Users\asus\Desktop\FedPRIME-D2C\local_runs\tf_saci_stage5a_20261208\tf_saci_stage5a_seed1_initialization.tar.gz`（89,897,296 B）
  - SHA-256 `644bad748fa439af6c32c5b1d3c1e80b25f1fa87e7b20c76079441cd923c3535`
- **suying / CLE-HFL-内部Dev1000** · `cle-hfl-internal-dev1000`。复用。internal_dev/manifest.json，仅末轮隔离推理。
  - 本地原件 `D:\ResearchProjects\FedPRIME-D2C\phase3a_cloud_eval_20261212\inputs\phase3a_internal_dev.tar.gz`（80,937,382 B）
  - SHA-256 `f7c5f47c00c53c9a0347fe2a31edf91eaa8641e2c4d32a92b3cfc9731c64aebb`

新增训练包拟由 chujiu 建为私有，计算机视觉 / 图像分类，标签 CLE-HFL、Map2、Seed1。简介可填「Moderate Map2 γ=0，保持损坏，训练与 audit 专用，匹配划分 0、独立 Seed 1 初始化」。不自行选择开放许可。仅传上述 G0 原包，授权 yundan 复用。若不支持私有跨号，暂停改排同一授权账号串行，禁止改公开。不可挂 SSA γ=.9 训练包。

**缺件，禁止提交**。拟新增 chujiu / CLE-HFL-CCRD零绑定偏置，英文名 cle-v012-ccrd-g0-bias。私有，计算机视觉 / 图像分类，标签 CCRD、G0。简介「仅限本次 γ=0 同源共享坐标 OOF 四端缓存，按 fit 身份读取」。预定 `D:\ResearchProjects\FedPRIME-D2C\cle_v012_next_20261221\inputs\cle_v012_ccrd_g0_bias.tar.gz`，根目录 client_0.npz 至 client_3.npz。尚未生成，字节数、四端摘要与整包 SHA-256 待独立授权拟合并验收。禁止挂 Phase2B 或 Phase3B 偏置。

### 2. 正式任务卡草稿

|网页字段|拟填写值|
|---|---|
|账号 / 项目|chujiu / fedprime-d2c，先核项目所有者及同步提交|
|类型 / 智算中心|训练任务，启智混合智算集群，CPU/GPU，英伟达 GPU|
|资源规格|1 节点，1×V100 32 GB，8 CPU，50 GB 内存。运行时必须为 Tesla V100S-PCIE-32GB|
|访问 Internet / 可视化|否 / 不勾选 TensorBoard|
|时限与预计消耗|整任务最多 6 h，预留 36 积分。预计 3–5 GPU 小时（18–30 积分），网页复核单价|
|任务名称|tf-saci-ccrd-g0-s1|
|任务描述|CLE-HFL Moderate Map2 Seed 1 零绑定 CCRD PoE，40轮后先回传Recovery再评四端内部Dev|
|镜像|ubuntu22.04-cuda11.8.0-py310-torch2.1.0-tf2.14.0|
|数据集|CLE-HFL-G0训练S1、CLE-HFL-Stage5A-Seed1初始化、CLE-HFL-内部Dev1000、CLE-HFL-CCRD零绑定偏置|
|模型|留空|
|分支 / 执行 Commit|exp/tf-saci，待授权后绑定实际完整提交，当前无可执行版本|
|启动文件|scripts/openi_v012_next_s1.py|
|arm|ccrd_g0_s1|
|source_lock_sha256|待正式新锁 64 位值，当前留空，不能提交|
|confirm_full|正式授权后填 true，当前不填|

准备锁 `experiments/tf_saci/CCRD_G0_S1_LOCK.json` 的 LF 指纹 `2e85b8a93aa80e6b55b5a62c5d1ee35b079de9dd7e2b918f85be5cabe4a43501` 仅供审查。核对 Python 3.10.13、torch 2.1.0+cu118、torchvision 0.16.0+cu118、cuDNN 8700、NumPy 1.26.1、驱动 570.124.06 及包清单指纹。18600 秒训练段截止，21000 秒正常截止，21540 秒异常回传截止，均从入口起算，平台限时优先。

依次确认 `[ccrd_g0_s1] verified inputs, Seed 1 and V100S`、四端初态加载、`[heartbeat] round 000 start`、round 039 完成、`[ccrd_g0_s1] Recovery upload call returned; starting isolated Dev`、`[ccrd_g0_s1] predictions pending CPU verification`。最后一行仅表示待验收。出现 HOLD、超时或回传不全就保留日志、HOLD 和已有产物，禁止自行重启。

### 3. Recovery 云端归档卡

|字段|拟填写值|
|---|---|
|操作与所有者|chujiu 从任务 tf-saci-ccrd-g0-s1 导出结果至数据集|
|中文名 / 英文名|CLE-HFL-零绑定CCRD归档S1 / cle-v012-ccrd-g0-s1-export|
|权限 / 分类|私有，计算机视觉 / 图像分类，不自行开放授权|
|标签 / 简介|CLE-HFL、ccrd-g0-s1。B · CCRD γ=0 四端 Seed 1 第 20、30、40 轮 Recovery，仅供授权复核与复用|
|导出文件|cle_ccrd_g0_s1_recovery_outputs.tar.gz|
|验证与复用|从 STATUS 取字节数和 SHA-256，对照数据集文件页，登记所有者、ID、链接、版本、来源提交、时间、期限、权限。未核实填待确认。按授权收藏挂载，独立完整性核验另记|

从任务输出 `/tmp/output` 下载以下四件到 `D:\ResearchProjects\FedPRIME-D2C\cle_v012_next_20261221\ccrd_g0_s1\returns`，不混入其他臂。

- cle_ccrd_g0_s1_TRAIN.log
- cle_ccrd_g0_s1_STATUS.json
- cle_ccrd_g0_s1_predictions.tar.gz
- cle_ccrd_g0_s1_INFER.json

云端模型默认不下载。缺严格加载或身份凭证才另取所需文件，导出成功不自动视为完整性验收。

## C · JTT-5 γ=.9 · suying

### 1. 输入数据集卡

suying 登录，核对每个所属账号、英文名、版本、文件大小、ID、链接、授权与有效期。已有资源通过有权访问的搜索、收藏、选择数据集挂载。保留原始压缩文件及文件名，每包仅挂一份，顺序不限。平台信息待网页确认，无权或指纹不符即停。

- **suying / SSA试验训练数据** · `CLE_TF_SACI_Gate1_Pilot_Map2_S0_20261125`。复用。TRAINING_INPUT.json、private、public、splits。Seed 1 初态另挂。
  - 本地原件 `C:\Users\asus\Desktop\FedPRIME-D2C\local_runs\tf_saci_gate1_pilot_20261125\tf_saci_gate1_pilot_training_input.tar.gz`（376,349,019 B）
  - SHA-256 `226946dd70d5c0d71a6d1a135fe3b8c0267cab8e4775b2e77f6e80313b905351`
- **chujiu / CLE-HFL-Stage5A-Seed1初始化** · `cle-hfl-stage5a-seed1-init`。复用。manifest.json 和 client_0.pt 至 client_3.pt。
  - 本地原件 `C:\Users\asus\Desktop\FedPRIME-D2C\local_runs\tf_saci_stage5a_20261208\tf_saci_stage5a_seed1_initialization.tar.gz`（89,897,296 B）
  - SHA-256 `644bad748fa439af6c32c5b1d3c1e80b25f1fa87e7b20c76079441cd923c3535`
- **suying / CLE-HFL-内部Dev1000** · `cle-hfl-internal-dev1000`。复用。internal_dev/manifest.json，仅末轮隔离推理。
  - 本地原件 `D:\ResearchProjects\FedPRIME-D2C\phase3a_cloud_eval_20261212\inputs\phase3a_internal_dev.tar.gz`（80,937,382 B）
  - SHA-256 `f7c5f47c00c53c9a0347fe2a31edf91eaa8641e2c4d32a92b3cfc9731c64aebb`
- **suying / CLE-HFL-JTT识错S1** · `cle-jtt-s1-m0-r20-mask`。复用。client_0.u8 至 client_3.u8 共 7,657 个错例位，无需 M0 权重。
  - 本地原件 `D:\ResearchProjects\FedPRIME-D2C\cle_v012_external_s1_20261219\inputs\cle_jtt_s1_m0_r20_mask.tar.gz`（4,674 B）
  - SHA-256 `22fbab661113138b587c2711987c6855ed8df8aeab009268d5cda4824ea87cf7`

### 2. 正式任务卡草稿

|网页字段|拟填写值|
|---|---|
|账号 / 项目|suying / fedprime-d2c，先核项目所有者及同步提交|
|类型 / 智算中心|训练任务，启智混合智算集群，CPU/GPU，英伟达 GPU|
|资源规格|1 节点，1×V100 32 GB，8 CPU，50 GB 内存。运行时必须为 Tesla V100S-PCIE-32GB|
|访问 Internet / 可视化|否 / 不勾选 TensorBoard|
|时限与预计消耗|整任务最多 6 h，预留 36 积分。预计 2.5–4 GPU 小时（15–24 积分），网页复核单价|
|任务名称|tf-saci-jtt5-s1|
|任务描述|CLE-HFL Moderate Map2 Seed 1 JTT错例5倍，第二阶段40轮后先回传Recovery再评四端内部Dev|
|镜像|ubuntu22.04-cuda11.8.0-py310-torch2.1.0-tf2.14.0|
|数据集|SSA试验训练数据、CLE-HFL-Stage5A-Seed1初始化、CLE-HFL-内部Dev1000、CLE-HFL-JTT识错S1|
|模型|留空|
|分支 / 执行 Commit|exp/tf-saci，待授权后绑定实际完整提交，当前无可执行版本|
|启动文件|scripts/openi_v012_next_s1.py|
|arm|jtt5_s1|
|source_lock_sha256|待正式新锁 64 位值，当前留空，不能提交|
|confirm_full|正式授权后填 true，当前不填|

准备锁 `experiments/tf_saci/JTT5_S1_LOCK.json` 的 LF 指纹 `04922d9a9b8f544f632156dd5ce2eaa12c1d585ccd117a220dbe31b1aaaa58c5` 仅供审查。核对 Python 3.10.13、torch 2.1.0+cu118、torchvision 0.16.0+cu118、cuDNN 8700、NumPy 1.26.1、驱动 570.124.06 及包清单指纹。18600 秒训练段截止，21000 秒正常截止，21540 秒异常回传截止，均从入口起算，平台限时优先。

依次确认 `[jtt5_s1] verified inputs, Seed 1 and V100S`、四端初态加载、`[heartbeat] round 000 start`、round 039 完成、`[jtt5_s1] Recovery upload call returned; starting isolated Dev`、`[jtt5_s1] predictions pending CPU verification`。最后一行仅表示待验收。出现 HOLD、超时或回传不全就保留日志、HOLD 和已有产物，禁止自行重启。

### 3. Recovery 云端归档卡

|字段|拟填写值|
|---|---|
|操作与所有者|suying 从任务 tf-saci-jtt5-s1 导出结果至数据集|
|中文名 / 英文名|CLE-HFL-JTT五倍归档S1 / cle-v012-jtt5-s1-export|
|权限 / 分类|私有，计算机视觉 / 图像分类，不自行开放授权|
|标签 / 简介|CLE-HFL、jtt5-s1。C · JTT-5 γ=.9 四端 Seed 1 第 20、30、40 轮 Recovery，仅供授权复核与复用|
|导出文件|cle_jtt5_s1_recovery_outputs.tar.gz|
|验证与复用|从 STATUS 取字节数和 SHA-256，对照数据集文件页，登记所有者、ID、链接、版本、来源提交、时间、期限、权限。未核实填待确认。按授权收藏挂载，独立完整性核验另记|

从任务输出 `/tmp/output` 下载以下四件到 `D:\ResearchProjects\FedPRIME-D2C\cle_v012_next_20261221\jtt5_s1\returns`，不混入其他臂。

- cle_jtt5_s1_TRAIN.log
- cle_jtt5_s1_STATUS.json
- cle_jtt5_s1_predictions.tar.gz
- cle_jtt5_s1_INFER.json

云端模型默认不下载。缺严格加载或身份凭证才另取所需文件，导出成功不自动视为完整性验收。
