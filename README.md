# 2025 MCM Mathematical Modeling

2025年美赛（Mathematical Contest in Modeling）数学建模项目代码。

## 项目概述

本项目包含2025年美赛数学建模竞赛中使用的各种算法和模型实现，涵盖时间序列预测、机器学习分类、神经网络等方法。

## 文件说明

| 文件名 | 描述 |
|--------|------|
| `ARIMAdifficult.py` | ARIMA时间序列预测模型（复杂版本）- 用于供需数据预测 |
| `ARIMAeasy.py` | ARIMA时间序列预测模型（简单版本） |
| `LSTM.py` | LSTM神经网络预测模型 - 用于金牌数预测 |
| `LSTMkeshihua1.py` | LSTM模型可视化脚本 |
| `PCA.py` | 主成分分析（复杂版本） |
| `PCAEasy.py` | 主成分分析（简单版本） |
| `bp.py` | BP神经网络分类模型 - MLP分类器实现 |
| `sjslGSRF.py` | 随机森林模型实现 |
| `xg.py` | XGBoost模型实现 |

## 技术栈

- **Python 3.x**
- **数据处理**: pandas, numpy
- **机器学习**: scikit-learn, XGBoost
- **深度学习**: TensorFlow/Keras (LSTM)
- **时间序列**: statsmodels (ARIMA)
- **可视化**: matplotlib, seaborn
- **其他**: tqdm (进度条)

## 环境配置

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost tensorflow statsmodels tqdm
```

## 使用方法

1. 确保已安装所有依赖
2. 修改代码中的数据路径指向你的数据文件
3. 运行相应的Python脚本

```bash
python ARIMAdifficult.py
python LSTM.py
python bp.py
# ... 等等
```

## 注意事项

- 代码中的数据路径为本地路径，使用时需要修改为实际数据文件路径
- 部分脚本需要Excel格式的数据文件

## License

MIT License
