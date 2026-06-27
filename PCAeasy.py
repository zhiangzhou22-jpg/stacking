# 重新加载必要的模块
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from scipy.stats import bartlett
from sklearn.decomposition import PCA
import matplotlib

matplotlib.rcParams['font.family'] = 'SimHei'  # 确保系统中已安装 SimHei 字体
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号 '-' 显示为方块的问题

# 重新加载数据
file_path = r"C:\Users\ZHOUZHIANG\Desktop\好图片\重要指标.xlsx"
data = pd.read_excel(file_path)

# 数据预处理
data = data.dropna()  # 删除缺失值
data_std = (data - data.mean()) / data.std()  # 标准化

# 重新进行 Bartlett 检验，返回具体值
chi_square_value, p_value = bartlett(*[data_std[col] for col in data_std.columns])

# 输出 Bartlett 检验的卡方值和 p 值
print(f"Bartlett 检验结果：卡方值 = {chi_square_value:.6f}, p值 = {p_value:.6f}")

# PCA 降维
pca = PCA()
pca.fit(data_std)
explained_variance_ratio = pca.explained_variance_ratio_
cumulative_variance_ratio = np.cumsum(explained_variance_ratio)

# 绘制碎石图
plt.figure(figsize=(10, 6))
plt.plot(range(1, len(explained_variance_ratio) + 1), explained_variance_ratio, marker='o', label='单个成分的方差解释率')
plt.plot(range(1, len(cumulative_variance_ratio) + 1), cumulative_variance_ratio, marker='x', linestyle='--', label='累计方差解释率')
plt.axhline(y=0.85, color='r', linestyle='--', label='85% 累计方差解释率')
plt.title('碎石图')
plt.xlabel('主成分数')
plt.ylabel('方差解释率')
plt.legend()
plt.grid()
plt.show()

# 人为确定最佳降维数目
optimal_components = int(input("请输入人为确定的最佳降维数目："))

# 重新进行 PCA，保留最佳主成分
pca_optimal = PCA(n_components=optimal_components)
pca_optimal.fit(data_std)
components = pca_optimal.components_
explained_variance = pca_optimal.explained_variance_ratio_

# 成分矩阵表
component_matrix = pd.DataFrame(components.T, columns=[f"主成分{i+1}" for i in range(optimal_components)], index=data_std.columns)

# 因子权重分析结果表
factor_analysis_result = pd.DataFrame({
    '名称': [f"主成分{i+1}" for i in range(optimal_components)],
    '方差解释率': explained_variance,
    '累计方差解释率': cumulative_variance_ratio[:optimal_components],
    '权重': [f"{ratio * 100:.3f}%" for ratio in explained_variance]
})

# 输出结果
print("成分矩阵表：")
print(component_matrix)

# 输出因子权重分析结果
print("因子权重分析结果：")
print(factor_analysis_result)


# 保存成分矩阵表为 Excel 文件
component_matrix.to_excel(r"C:\Users\ZHOUZHIANG\Desktop\好图片\成分矩阵表.xlsx", sheet_name="成分矩阵", index=True)

# 保存因子权重分析结果为 Excel 文件
factor_analysis_result.to_excel(r"C:\Users\ZHOUZHIANG\Desktop\好图片\因子权重分析结果.xlsx", index=False)

print("成分矩阵表和因子权重分析表已成功保存至指定路径：C:\\Users\\ZHOUZHIANG\\Desktop\\好图片")

