# CZ 门优化器

Windows 实验台软件，控制中性原子 CZ 门校准和表征。支持 ARM MODE 190 的五短窗内态读出，以及 MODE 999 的三次外态读出兼容流程。

## 下载

- [v0.5.0 Windows x64 便携版](https://github.com/GaryMiley/CZ-Gate-Optimizer/releases/tag/v0.5.0)
- [v0.4.11 历史发布包](https://github.com/GaryMiley/CZ-Gate-Optimizer/releases/tag/v0.4.11)

完整解压后打开 `CZGateOptimizer.exe`。详细配置见包内的 `使用说明.html`，或在源码中查看 [MODE 190 流程与时序](docs/2026-12-04-CZ-单MODE标定流程与修改说明.md)。

## 从源码运行

使用 Windows x64 与 Python 3.11 或更新版本。

```powershell
python -m pip install -e .
python -m cz_optimizer
```

模拟模式可从界面切换。实际设备运行需要本实验台的 FPGA 控制、串口采集和数据分析软件，以及对应的工程和变量表。

## 研究学习

[CZ 门研究笔记](docs/cz-circuit-study.html)整理了 Bell 态保真度、论文的双 CZ 回波与贝叶斯优化、以及 MODE 190 的 RB 方案。下载 HTML 后用浏览器打开即可查看线路图和交互示例。

## 测试与打包

```powershell
python -m pip install -e '.[test,release]'
python -m pytest -q
python build_release.py
```

实验机预设可通过 `--lab-profile` 打进便携包。该参数指定包含 `settings.json` 和 `lab-devices.json` 的本地目录。
