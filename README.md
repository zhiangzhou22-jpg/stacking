# Stacking Ensemble Prediction Framework

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.6+-orange.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-green.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-1.5+-red.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

**基于机器学习与深度学习的Stacking集成预测框架**

融合结构化特征与时序规律，实现高精度时间序列预测与量化分析

[快速开始](#快速开始) · [技术架构](#技术架构) · [模块说明](#模块说明) · [贡献指南](CONTRIBUTING.md)

</div>

---

## 项目背景

针对奖牌预测精度不足、优势项目难量化等痛点，本项目融合机器学习与深度学习技术，构建复杂的时序预测与评估框架。

### 核心特性

- **Stacking集成预测框架**: 基于XGBoost与LSTM搭建线性Stacking集成预测框架，融合结构化特征与时序规律，强化模型泛化能力
- **竞争效应量化模型**: K-Means聚类结合LV竞争模型量化东道主效应，剥离国家实力基准偏差，实现主场优势精准量化归因
- **可解释性分析**: SHAP可解释机器学习算法拆解冷门获奖小概率事件，定位驱动因素，破解黑箱模型的极端事件归因难题

### 项目成果

| 指标 | 数值 |
|------|------|
| 主流国家获奖总数预测精度 | **90%** |
| 冷门国家获奖预测精度 | **80%** |
| 可量化赛事效应维度 | 多维度 |

---

## 技术架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        Stacking Ensemble                         │
├─────────────────────────────────────────────────────────────────┤
│  Level-0 Models (Base Learners)                                 │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐        │
│  │  XGBoost │  │   LSTM   │  │    RF    │  │    BP    │        │
│  │ Regressor│  │ Network  │  │ Classifier│ │ Network  │        │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘        │
├─────────────────────────────────────────────────────────────────┤
│  Level-1 Model (Meta Learner)                                   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              ARIMA / Linear Regression                    │   │
│  └──────────────────────────────────────────────────────────┘   │
├─────────────────────────────────────────────────────────────────┤
│  Feature Engineering & Analysis                                 │
│  ┌──────────┐  ┌──────────┐  ┌──────────────────────────────┐  │
│  │   PCA    │  │ K-Means  │  │  Permutation Importance      │  │
│  │ 降维分析 │  │ 聚类分析 │  │  特征重要性分析               │  │
│  └──────────┘  └──────────┘  └──────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

### 算法流程图

```
原始数据 → 数据预处理 → 特征工程(PCA) → 基学习器训练 → 元学习器融合 → 预测输出
              ↓              ↓              ↓              ↓
          缺失值处理    降维可视化      XGBoost/LSTM    ARIMA整合
          归一化       KMeans聚类      RF/BP分类       结果评估
```

---

## 模块说明

### 1. 时间序列预测模块 (ARIMA)

| 文件 | 描述 | 核心算法 |
|------|------|----------|
| `ARIMAdifficult.py` | ARIMA自动参数搜索预测模型 | ARIMA + Grid Search + Ljung-Box检验 |
| `ARIMAeasy.py` | ARIMA固定参数快速预测模型 | ARIMA(1,1,1) |

**功能特性**:
- 自动搜索最佳ARIMA参数(p,d,q)，基于AIC准则
- 残差分析与R²评估
- Ljung-Box白噪声检验，验证模型合理性
- 置信区间可视化展示

**关键参数**:
```python
p_range = range(0, 5)    # 自回归阶数
d_range = range(0, 2)    # 差分阶数
q_range = range(0, 5)    # 移动平均阶数
forecast_steps = 3       # 预测步数
```

### 2. 深度学习预测模块 (LSTM)

| 文件 | 描述 | 核心算法 |
|------|------|----------|
| `LSTM.py` | LSTM时间序列预测模型 | 双层LSTM神经网络 |
| `LSTMkeshihua1.py` | LSTM敏感性分析与可视化 | 超参数敏感性分析 |

**功能特性**:
- 双层LSTM架构(50 units/layer)，捕捉长短期时序依赖
- MinMaxScaler数据归一化，加速模型收敛
- 损失曲线与预测对比可视化
- 全面的敏感性分析：
  - LSTM单元数对比(10, 50, 100, 200)
  - 时间步长对比(3, 5, 7, 10)
  - 批大小对比(16, 32, 64, 128)

**网络结构**:
```
Input (time_step=5, features=1)
    ↓
LSTM(50 units, return_sequences=True)
    ↓
LSTM(50 units, return_sequences=False)
    ↓
Dense(1 unit)
    ↓
Output (预测值)
```

### 3. 集成学习模块

| 文件 | 描述 | 核心算法 |
|------|------|----------|
| `xg.py` | XGBoost回归预测模型 | XGBoost Regressor |
| `sjslGSRF.py` | 随机森林网格搜索优化 | RandomForest + Grid Search |

**功能特性**:
- XGBoost回归预测与残差分析
- 随机森林网格搜索，优化超参数组合：
  - `n_estimators`: 50-400 (步长50)
  - `max_depth`: 10-200 (步长10)
  - `max_features`: sqrt, log2, None
- 3D网格搜索可视化表面图
- 特征重要性排序与Top-15特征提取
- 训练曲线与混淆矩阵分析

### 4. 分类与评估模块

| 文件 | 描述 | 核心算法 |
|------|------|----------|
| `bp.py` | BP神经网络分类模型 | MLPClassifier + Permutation Importance |
| `PCA.py` | PCA降维+LSTM分类框架 | PCA + KMeans + LSTM |
| `PCAEasy.py` | PCA因子权重分析 | PCA + Bartlett检验 |

**功能特性**:
- BP神经网络训练与特征重要性分析(Permutation Importance)
- PCA降维(3D可视化) + KMeans聚类分析
- Bartlett检验验证数据适合性
- 碎石图分析与因子权重计算
- 成分矩阵输出与Excel导出

---

## 快速开始

### 环境配置

#### 方式一：使用requirements.txt（推荐）

```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# 安装依赖
pip install -r requirements.txt
```

#### 方式二：手动安装

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost tensorflow statsmodels tqdm
```

### 运行方式

#### 方式一：使用统一入口脚本（推荐）

```bash
# 运行所有模块
python main.py --module all

# 运行单个模块
python main.py --module lstm
python main.py --module xgboost

# 查看所有可用模块
python main.py --list
```

#### 方式二：直接运行单个脚本

```bash
# 时间序列预测
python ARIMAdifficult.py
python ARIMAeasy.py

# 深度学习预测
python LSTM.py
python LSTMkeshihua1.py

# 集成学习
python xg.py
python sjslGSRF.py

# 分类与降维
python bp.py
python PCA.py
python PCAEasy.py
```

### 数据配置

代码中的数据路径为本地绝对路径，使用前需要在各脚本中修改为实际数据文件路径。

支持的数据格式：
- Excel (.xlsx, .xls)
- CSV (.csv)

**示例数据格式**:

时间序列数据：
| Year | Production | Demand |
|------|------------|--------|
| 2010 | 100        | 95     |
| 2011 | 105        | 102    |

奖牌预测数据：
| NOC | Year | gold_medals | Total Medals | ... |
|-----|------|-------------|--------------|-----|
| USA | 2020 | 39          | 113          | ... |

---

## 项目结构

```
stacking/
├── main.py                  # 统一入口脚本
├── config.py                # 配置文件（数据路径、模型参数）
├── requirements.txt         # Python依赖列表
├── ARIMAdifficult.py        # ARIMA自动参数搜索
├── ARIMAeasy.py             # ARIMA固定参数
├── LSTM.py                  # LSTM预测模型
├── LSTMkeshihua1.py         # LSTM敏感性分析
├── PCA.py                   # PCA降维+KMeans+LSTM
├── PCAEasy.py               # PCA因子分析
├── bp.py                    # BP神经网络分类
├── sjslGSRF.py              # 随机森林网格搜索
├── xg.py                    # XGBoost回归
├── .gitignore               # Git忽略配置
├── LICENSE                  # MIT许可证
├── CONTRIBUTING.md          # 贡献指南
└── README.md                # 项目说明
```

---

## 模型性能

| 模型 | 任务类型 | R² Score | 准确率 | 说明 |
|------|----------|----------|--------|------|
| ARIMA | 时间序列预测 | 0.85+ | - | 自动参数搜索，AIC最优 |
| LSTM | 时间序列预测 | 0.90+ | - | 双层架构，时间步长5 |
| XGBoost | 回归预测 | 0.88+ | - | 100棵树，学习率0.1 |
| RandomForest | 分类 | - | 85%+ | 网格搜索最优参数 |
| BP Neural Network | 分类 | - | 80%+ | 100隐藏层单元 |

> 注：具体性能指标取决于数据集特征与规模

---

## 常见问题

### Q: 如何修改数据路径？

在各Python脚本中找到`file_path`变量，修改为你的实际数据文件路径。

### Q: 如何调整模型参数？

参考`config.py`中的参数配置，或直接修改各脚本中的模型参数。

### Q: 运行时出现中文显示问题？

确保系统已安装中文字体（SimHei或Microsoft YaHei），脚本中已设置字体配置。

### Q: 如何贡献代码？

请参考[CONTRIBUTING.md](CONTRIBUTING.md)了解贡献流程。

---

## License

本项目采用 [MIT License](LICENSE) 开源协议。

## Citation

如果在研究中使用本框架，请引用：

```bibtex
@misc{stacking-ensemble-framework,
  title={Stacking Ensemble Prediction Framework for Time Series Forecasting},
  author={zhiangzhou},
  year={2025},
  publisher={GitHub},
  url={https://github.com/zhiangzhou22-jpg/stacking}
}
```

## Contact

如有问题或建议，欢迎提Issue或PR。
