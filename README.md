# CZ 门优化器

[下载 v0.7.1 Windows x64 便携版](https://github.com/GaryMiley/CZ-Gate-Optimizer/releases/tag/v0.7.1) · [使用说明与交互线路图](docs/使用说明.html) · [历史版本](https://github.com/GaryMiley/CZ-Gate-Optimizer/releases)

[CZ 优化器快速上手](docs/快速上手.pdf) · 完整解压后打开 `CZGateOptimizer.exe`。用浏览器打开同目录下的 `使用说明.html` 可查看设置、时序、统计口径、预计用时和续跑方法。公开包不含实验室配置、外部设备软件或实验数据。

## LabSuite 1.3.1 / 1.3.3 试用接入

[平台操作与配置说明 PDF](docs/LabSuite使用说明.pdf) · [HTML](docs/LabSuite使用说明.html) · 基础设置中接入文件留空继续使用旧版。新接口尚未通过现场硬件验证，需独立授权的客户端和设备配置。

## MODE 190 工作流

1. 预先核对 ARM 模板、通道和当天的共享变量表。先检查计数，在软件中从第 5 步开始。读出顺序为两次 5 ms 外态、五次 1 ms 内态和一次 5 ms 外态。
2. 第 5–8 步自动找 1013 右谷，拟合集体 Rabi，扫描频率与相位并复核脉宽。第 4 步内态读出校准安排在第 8 步之后。
3. 第 9 步测无 CZ 对照和初始点 A 的 1–5 块双 CZ 回波。第 10 步使用 1、3、5 块搜索频率、相位和脉宽，最后按 A、B、B、A 顺序各测 1–5 块。确认有改善才锁定候选 B，否则保留 A。
4. 第 11 步做全局相位诊断，第 12 步为锁定工作点标定全局 Z 补偿。第 13、14 步测 Bell 和全局对称随机线路，第 15 步归档。全程无需 A/B 单独寻址。MODE 999 另保留三次外态读出的兼容流程。

回波分数衡量含损失的返回表现。Bell 结果衡量制备态的保真度。五层 RB 显示固定随机线路集合上的短深度趋势，恢复用的 CZ 独立计数。这些结果均不能直接当作单个 CZ 的平均门保真度。

## 第 14 步的线路选择

- **独立验收**默认开启。在同一数据目录中，程序核对以前的 `rb-circuits.json`。只要有种子重叠，起点就增加 1000，直到所有深度的种子都未使用。历史线路表缺失或切换目录时无法跨目录去重。
- **A/B 对照**可点「读取 A 组种子」，选择 A 的 `rb-circuits.json`。B 将使用相同层数、每层线路数和种子。请单独核对装载轮数、角度标尺及各自的 Z 补偿。若根据结果再次调参，记得切回独立验收。
- 归档 `rb.seed_start` 为实际起点，`rb.seed_digest` 供比较层数和种子集合。条件返回率 `P(11|留存)` 继续存入 `conditional`。[Radnaev 等正式版式 (4)–(6)](https://journals.aps.org/prxquantum/pdf/10.1103/66s8-jj18#page=12) 的 Q 表示门操作未造成丢失或泄漏的平均概率，两者含义不同。

## 上机前

先在模拟模式核对流程。实机需配置 FPGA 控制、串口采集、数据分析软件、工程、共享变量表和设备连接。核对微波各转角时间、全局 Z 的角度标尺、触发首点和回绕。更换硬件或怀疑共振漂移时勾选一次「强制全范围搜索」。新版经离线测试，仍需在对应硬件上验收。

## 源码与检查

使用 Windows x64 和 Python 3.11 或更新版本，建议新建独立虚拟环境。

```powershell
python -m pip install -e '.[test,release]'
python -m cz_optimizer
python -m pytest -q
python docs/verify_rb5_design.py
python -m cz_optimizer --offline-check ./offline-run
python build_release.py
```

离线检查只运行模拟流程，输出目录须为新目录。缺少实验室 SDK 和示例工程时会跳过本地时序编译测试。实验室自用的便携包可指定 `--lab-profile`，目录应包含 `settings.json` 和 `lab-devices.json`，请勿提交本地配置。

[研究笔记](docs/cz-circuit-study.html)提供论文背景和线路推导。具体操作以随包说明书为准。
