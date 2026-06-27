from sklearn.model_selection import ParameterGrid
from tqdm import tqdm
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler  # 新增归一化
from sklearn.metrics import classification_report, accuracy_score
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

# 设置中文字体
import matplotlib
matplotlib.rcParams['font.family'] = 'SimHei'
matplotlib.rcParams['axes.unicode_minus'] = False

# 1. 加载数据
print("加载数据中...")
file_path = r"C:\Users\ZHOUZHIANG\Downloads\美赛评价数据(2).xlsx"
data = pd.read_excel(file_path)

# 2. 数据预处理
print("数据预处理...")
data = data.dropna()  # 删除含有缺失值的行
X = data.iloc[:, 1:]  # 选择所有特征列（从第二列开始）
y = data.iloc[:, 0]  # 第一列是标签：获胜者信息

# 对类别数据进行编码
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

# 数据归一化（新增步骤）
scaler = StandardScaler()
X = scaler.fit_transform(X)  # 归一化特征数据

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. 定义参数网格
param_grid = {
    'n_estimators': list(range(50, 400, 50)),
    'max_depth': list(range(10, 200, 10)),
    'min_samples_split': [5],
    'min_samples_leaf': [5],
    'max_features': ['sqrt', 'log2', None]
}
grid = list(ParameterGrid(param_grid))  # 手动创建参数网格

# 4. 手动实现网格搜索并动态更新进度条
print("执行网格搜索...")
best_model = None
best_score = 0
best_params = None
results = []

with tqdm(total=len(grid)) as pbar:  # 初始化进度条
    for params in grid:
        model = RandomForestClassifier(**params, random_state=42)
        model.fit(X_train, y_train)  # 训练模型
        score = model.score(X_test, y_test)  # 计算测试集分数
        results.append({'params': params, 'score': score})  # 保存结果

        if score > best_score:  # 更新最佳结果
            best_score = score
            best_model = model
            best_params = params

        pbar.update(1)  # 更新进度条

# 转换结果为 DataFrame
results_df = pd.DataFrame(results)

# 5. 输出最佳参数和得分
print(f"最佳参数: {best_params}")
print(f"最佳得分: {best_score:.2f}")

# 6. 在测试集上评估最佳模型
print("评估模型...")
y_pred = best_model.predict(X_test)
print("分类报告:")
print(classification_report(y_test, y_pred))
print(f"测试集准确率: {accuracy_score(y_test, y_pred):.2f}")

# 7. 可视化搜索结果
print("绘制网格搜索结果...")

# 提取关键参数对得分的影响
pivot_table = results_df.pivot_table(
    index=results_df['params'].apply(lambda x: x['n_estimators']),
    columns=results_df['params'].apply(lambda x: x['max_depth']),
    values='score'
)

# 将数据转换为网格形式
n_estimators = pivot_table.index.values
max_depth = pivot_table.columns.values
scores_matrix = pivot_table.values

# 创建网格
n_estimators_grid, max_depth_grid = np.meshgrid(n_estimators, max_depth)
scores_grid = scores_matrix.T  # 转置矩阵以匹配网格

# 创建三维图形
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# 绘制表面图
surf = ax.plot_surface(
    n_estimators_grid, max_depth_grid, scores_grid,
    cmap='YlGnBu', edgecolor='k', alpha=0.8
)

# 添加色阶条
fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label="模型得分")

# 设置轴标签
ax.set_title("网格搜索三维可视化 (n_estimators vs max_depth)", fontsize=14)
ax.set_xlabel("n_estimators", fontsize=12)
ax.set_ylabel("max_depth", fontsize=12)
ax.set_zlabel("得分", fontsize=12)

# 显示图形
plt.tight_layout()
plt.show()

print("网格搜索完成！")

# 8. 使用最佳参数训练随机森林模型
print("使用最佳参数训练随机森林模型...")
best_rf = RandomForestClassifier(**best_params)
best_rf.fit(X_train, y_train)

# 9. 模型评估
print("评估最佳模型...")
y_pred = best_rf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("分类报告:")
print(classification_report(y_test, y_pred))
print(f"测试集准确率: {accuracy:.2f}")

# 10. 可视化部分

# 混淆矩阵
print("绘制混淆矩阵...")
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_encoder.classes_)
disp.plot(cmap=plt.cm.Blues)
plt.title("混淆矩阵")
plt.show()

# 绘制训练曲线
print("绘制训练曲线...")
train_accuracies = []
test_accuracies = []
n_estimators_range = range(10, 201, 10)

for n in n_estimators_range:
    temp_rf = RandomForestClassifier(
        n_estimators=n,
        max_depth=best_params['max_depth'],
        min_samples_split=best_params['min_samples_split'],
        min_samples_leaf=best_params['min_samples_leaf'],
        max_features=best_params['max_features'],
        random_state=42
    )
    temp_rf.fit(X_train, y_train)
    train_accuracies.append(temp_rf.score(X_train, y_train))
    test_accuracies.append(temp_rf.score(X_test, y_test))

plt.figure(figsize=(10, 6))
plt.plot(n_estimators_range, train_accuracies, label="训练集准确率", marker='o')
plt.plot(n_estimators_range, test_accuracies, label="测试集准确率", marker='s')
plt.xlabel("n_estimators")
plt.ylabel("准确率")
plt.title("训练曲线")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

# 特征重要性
print("绘制特征重要性图...")
importances = best_rf.feature_importances_
indices = np.argsort(importances)[::-1]
features = data.columns[1:]

plt.figure(figsize=(10, 6))
plt.title("特征重要性", fontsize=16)
plt.bar(range(len(features)), importances[indices], align="center")
plt.xticks(range(len(features)), [features[i] for i in indices], rotation=45, fontsize=12)
plt.xlabel("特征", fontsize=14)
plt.ylabel("重要性", fontsize=14)
plt.tight_layout()
plt.show()

print("所有可视化完成！")

# 筛选特征重要性排名前15的特征
top_15_indices = indices[:15]
top_15_features = [features[i] for i in top_15_indices]
top_15_importances = importances[top_15_indices]

# 输出排名前15的特征及其重要性
top_15_data = pd.DataFrame({
    "Feature": top_15_features,
    "Importance": top_15_importances
}).sort_values(by="Importance", ascending=False)

# 打印排名前15的特征
print("排名前15的特征及其重要性:")
print(top_15_data)

# 从原始数据中挑选出这15列
selected_columns = [data.columns[0]] + top_15_features  # 包括标签列
new_data = data[selected_columns]

# 保存为新的Excel文件
output_path = r"C:\Users\ZHOUZHIANG\Desktop\好图片\重要指标.xlsx"  # 修改输出路径
new_data.to_excel(output_path, index=False)
print(f"排名前15的特征已保存到文件: {output_path}")