# 2026-11-23 模型改进与实验结果

本目录保存已完成实验的汇总数据、逐种子指标及性能对比图。所有对比数字均来自本文复现或 AHS-KT 实验；尚未完成的三种子组合在 CSV 中使用 `-`，图中省略。qDKT-base 与完整 qDKT 分开标识。

## Junyi 已完成的结构实验

|配置|AUC ↑|ACC ↑|RMSE ↓|
|---|---:|---:|---:|
|预测端残差配置|0.7922±0.0003|0.8484±0.0005|0.3394±0.0001|
|AHS-KT-S：行为参与状态更新|0.7937±0.0007|0.8486±0.0001|0.3389±0.0005|
|AHS-KT-S2：dropout 0.1、学习率0.0015|0.7937±0.0013|0.8484±0.0002|0.3388±0.0003|
|LBKT 复现|0.7954±0.0003|0.8493±0.0002|0.3377±0.0000|

数字为种子 2024、2025、2026 的测试均值±样本标准差。AHS-KT-S 相对预测端残差配置改善了三个指标；S2 的 AUC 接近 S，RMSE 略低，ACC 略低，LBKT 仍有更好的三项均值。候选按验证集 AUC 选择，选定配置后补齐另外两个种子，再恢复最佳验证检查点进行测试。筛选分三轮进行，保留各轮记录。

`ahskt_per_seed.json` 包含已完成的逐种子测试与验证指标；`validation_runs.json` 单独保存验证筛选结果。每个 Junyi 正式测试种子包含 83,219 个有效预测位置。`independent_test_recalculation.json` 是从保存的逐位置预测独立复算 S 配置指标的记录。

## 性能图

统一沿用 LBKT 配色，AHS-KT 使用深蓝色；最优均值加粗并加深边框。条形自零起算，误差线表示样本标准差，数值标签保留四位小数。误差较小时可能不易在全量程中辨认。

### AS09

![AS09](figures/fig4-performance-as09.png)

### AS12

![AS12](figures/fig4-performance-as12.png)

### Junyi

![Junyi](figures/fig4-performance-junyi.png)

每张图均提供 PNG、SVG 和 PDF。`performance_comparison_data.json` 为作图输入；`benchmark_tables.csv` 为对照表，包含正式结果尚未补齐的组合。`baseline_per_seed.json` 保存本轮补充基线的原始精度指标；较早对照组在主表中的汇总保留四位小数。

## 模型代码与配置

新配置项：

- `behavior_state_fusion`: `none`、`add` 或 `gated`，控制行为表示是否进入循环状态更新。
- `behavior_state_scale`: 状态注入尺度，当前 S/S2 为 0.1。
- `behavior_residual_scale`: 单独控制预测端行为残差；省略时继承 `aux_residual_scale`。
- `behavior_attention_mode`: `feature_attention` 输出三路行为权重；早期整体拼接编码可显式设置 `stack`。
- 行为维度与难度维度不同时，门控融合前先进行线性对齐；相同维度时沿用原路径。

配置在 [`configs/research_20261123`](../../configs/research_20261123)。用于筛选的配置把 `test_path` 指向验证文件，验证运行会把最终评价项标记为 `validation_metrics_after_restore`；真实测试结果在本目录单独列出。数据文件需按配置路径自行准备，本仓库不包含学习者交互数据和模型权重。

```bash
# 仓库根目录；训练环境为 Python 3.8、TensorFlow 2.8.0
python scripts/train_ahskt_validation.py --config configs/research_20261123/junyi_state_add_s2024.json

# 如与其他训练并发，可限制显存，单位 MiB
AHSKT_GPU_LIMIT_MIB=4096 python scripts/train_ahskt_validation.py --config configs/research_20261123/junyi_p3_lr0015_s2024.json

# 在另一个安装 numpy、matplotlib 的环境中重绘
python scripts/plot_performance_comparison.py

# 不需要真实数据的 CPU 测试
CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=src python -m unittest discover -s tests -p 'test*.py'
```

训练保存最佳与最近检查点，并写入逐轮 `progress.json`；当前入口尚未提供自动续跑参数。`candidate_checks.json` 保存实验环境中旧路径输出一致性、梯度及未来行为不影响更早预测的检查。新增可移植测试见 `tests/test_behavior_state_fusion.py`。

GKT 的 AS09、Junyi 三种子已完成；AS12 在运行中，仍按未完成结果处理。SimpleKT 三个数据集的三种子均已完成。其他未完成基线已按当前实验优先级暂停。
