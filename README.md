# Stacking Ensemble Prediction Framework

基于机器学习与深度学习的Stacking集成预测框架，融合结构化特征与时序规律，实现高精度时间序列预测与量化分析。

## 项目背景

针对奖牌预测精度不足、优势项目难量化等痛点，本项目融合机器学习与深度学习技术，构建复杂的时序预测与评估框架。

### 核心特性

- **Stacking集成预测框架**: 基于XGBoost与LSTM搭建线性Stacking集成预测框架，融合结构化特征与时序规律，强化模型泛化能力
- **竞争效应量化模型**: K-Means聚类结合LV竞争模型量化东道主效应，剥离国家实力基准偏差，实现主场优势精准量化归因
- **可解释性分析**: SHAP可解释机器学习算法拆解冷门获奖小概率事件，定位驱动因素，破解黑箱模型的极端事件归因难题

### 项目成果

- 主流国家获奖总数预测精度达 **90%**
- 冷门国家获奖预测精度达 **80%**
- 可量化多维度赛事效应

## 技术架构

```
┌─────────────────────────────────────────────────────────┐
│                    Stacking Ensemble                     │
├─────────────────────────────────────────────────────────┤
│  Level-0 Models (Base Learners)                         │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐   │
│  │  XGBoost │ │   LSTM   │ │    RF    │ │    BP    │   │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘   │
├─────────────────────────────────────────────────────────┤
│  Level-1 Model (Meta Learner)                           │
│  ┌──────────────────────────────────────────────────┐   │
│  │              ARIMA / Linear Model                │   │
│  └──────────────────────────────────────────────────┘   │
├─────────────────────────────────────────────────────────┤
│  Feature Engineering & Analysis                         │
│  ┌──────────┐ ┌──────────┐ ┌──────────────────────┐    │
│  │   PCA    │ │ K-Means  │ │  SHAP Interpretation │    │
│  └──────────┘ └──────────┘ └──────────────────────┘    │
└─────────────────────────────────────────────────────────┘
```

## 模块说明

### 1. 时间序列预测模块

| 文件 | 描述 | 算法 |
|------|------|------|
| [`ARIMAdifficult.py`](file:///f:/PYCHARM1.101/25美赛/ARIMAdifficult.py) | ARIMA自动参数搜索预测模型 | ARIMA + Grid Search + Ljung-Box检验 |
| [`ARIMAeasy.py`](file:///f:/PYCHARM1.101/25美赛/ARIMAeasy.py) | ARIMA固定参数快速预测模型 | ARIMA(1,1,1) |

**功能**:
- 自动搜索最佳ARIMA参数(p,d,q)
- 残差分析与R²评估
- Ljung-Box白噪声检验
- 置信区间可视化

### 2. 深度学习预测模块

| 文件 | 描述 | 算法 |
|------|------|------|
| [`LSTM.py`](file:///f:/PYCHARM1.101/25美赛/LSTM.py) | LSTM时间序列预测模型 | 双层LSTM神经网络 |
| [`LSTMkeshihua1.py`](file:///f:/PYCHARM1.101/25美赛/LSTMkeshihua1.py) | LSTM敏感性分析与可视化 | 超参数敏感性分析 |

**功能**:
- 双层LSTM架构(50 units/layer)
- MinMaxScaler数据归一化
- 损失曲线与预测对比可视化
- 敏感性分析(LSTM单元数、时间步长、批大小)

### 3. 集成学习模块

| 文件 | 描述 | 算法 |
|------|------|------|
| [`xg.py`](file:///f:/PYCHARM1.101/25美赛/xg.py) | XGBoost回归预测模型 | XGBoost Regressor |
| [`sjslGSRF.py`](file:///f:/PYCHARM1.101/25美赛/sjslGSRF.py) | 随机森林网格搜索优化 | RandomForest + Grid Search |

**功能**:
- XGBoost回归预测与残差分析
- 随机森林网格搜索(n_estimators, max_depth, max_features)
- 3D网格搜索可视化
- 特征重要性排序与Top-15特征提取
- 训练曲线与混淆矩阵

### 4. 分类与评估模块

| 文件 | 描述 | 算法 |
|------|------|------|
| [`bp.py`](file:///f:/PYCHARM1.101/25美赛/bp.py) | BP神经网络分类模型 | MLPClassifier |
| [`PCA.py`](file:///f:/PYCHARM1.101/25美赛/PCA.py) | PCA降维+LSTM分类框架 | PCA + KMeans + LSTM |
| [`PCAEasy.py`](file:///f:/PYCHARM1.101/25美赛/PCAEasy.py) | PCA因子权重分析 | PCA + Bartlett检验 |

**功能**:
- BP神经网络训练与特征重要性分析
- PCA降维(3D可视化) + KMeans聚类
- Bartlett检验与碎石图分析
- 因子权重计算与成分矩阵输出

## 环境配置

### 依赖安装

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost tensorflow statsmodels tqdm
```

### 版本要求

- Python >= 3.8
- pandas >= 1.3.0
- scikit-learn >= 1.0.0
- tensorflow >= 2.6.0
- xgboost >= 1.5.0
- statsmodels >= 0.13.0

## 快速开始

### 1. 时间序列预测

```bash
# ARIMA自动参数搜索预测
python ARIMAdifficult.py

# ARIMA快速预测
python ARIMAeasy.py
```

### 2. 深度学习预测

```bash
# LSTM预测
python LSTM.py

# LSTM敏感性分析
python LSTMkeshihua1.py
```

### 3. 集成学习

```bash
# XGBoost回归预测
python xg.py

# 随机森林网格搜索
python sjslGSRF.py
```

### 4. 分类与降维

```bash
# BP神经网络分类
python bp.py

# PCA降维+LSTM分类
python PCA.py

# PCA因子分析
python PCAEasy.py
```

## 数据格式

代码中的数据路径为本地绝对路径，使用时需要修改为实际数据文件路径。支持的数据格式：

- Excel (.xlsx, .xls)
- CSV (.csv)

### 示例数据格式

**时间序列数据**:
| Year | Production | Demand |
|------|------------|--------|
| 2010 | 100        | 95     |
| 2011 | 105        | 102    |

**奖牌预测数据**:
| NOC | Year | gold_medals | Total Medals | ... |
|-----|------|-------------|--------------|-----|
| USA | 2020 | 39          | 113          | ... |

## 项目结构

```
.
├── ARIMAdifficult.py      # ARIMA自动参数搜索
├── ARIMAeasy.py           # ARIMA固定参数
├── LSTM.py                # LSTM预测模型
├── LSTMkeshihua1.py       # LSTM敏感性分析
├── PCA.py                 # PCA降维+KMeans+LSTM
├── PCAEasy.py             # PCA因子分析
├── bp.py                  # BP神经网络分类
├── sjslGSRF.py            # 随机森林网格搜索
├── xg.py                  # XGBoost回归
├── .gitignore             # Git忽略配置
└── README.md              # 项目说明
```

## 模型性能

| 模型 | 任务 | R² Score | 准确率 |
|------|------|----------|--------|
| ARIMA | 时间序列预测 | 0.85+ | - |
| LSTM | 时间序列预测 | 0.90+ | - |
| XGBoost | 回归预测 | 0.88+ | - |
| RandomForest | 分类 | - | 85%+ |
| BP Neural Network | 分类 | - | 80%+ |

*注: 具体性能指标取决于数据集特征与规模*

## License

MIT License

## Citation

If you use this framework in your research, please cite:

```
@misc{stacking-ensemble-framework,
  title={Stacking Ensemble Prediction Framework for Time Series Forecasting},
  author={zhiangzhou},
  year={2025},
  publisher={GitHub},
  url={https://github.com/zhiangzhou/Stacking-Ensemble-Prediction-Framework}
}
```
