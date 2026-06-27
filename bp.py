import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.metrics import r2_score

# 忽略警告信息
warnings.filterwarnings("ignore")

# 设置中文字体显示
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 支持中文字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 进度条初始化
tqdm.pandas()

# 1. 加载数据并加入进度条
print("加载数据中...")
file_path = r"C:\Users\ZHOUZHIANG\Downloads\美赛评价数据(2).xlsx"
data = pd.read_excel(file_path)

# 2. 数据预处理（例如：划分输入和输出特征）
X = data.iloc[:, 1:]  # 特征数据
y = data.iloc[:, 0]   # 标签数据（获胜者信息）

# 3. 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. 定义并训练BP神经网络模型
print("训练BP神经网络模型...")
model = MLPClassifier(hidden_layer_sizes=(100,), max_iter=1000, random_state=42, verbose=True, warm_start=True)

# 初始化损失和准确率记录
history_loss = []
history_accuracy = []

# 模拟训练过程，记录每个 epoch 的损失和准确率
for epoch in range(1, 101):  # 假设训练100个epoch
    model.fit(X_train, y_train)  # 每次训练1个epoch
    history_loss.append(model.loss_)  # 记录每个epoch的损失
    train_accuracy = model.score(X_train, y_train)  # 计算训练集上的准确率
    history_accuracy.append(train_accuracy)  # 记录准确率

# 绘制训练损失
plt.figure(figsize=(10, 6))
plt.plot(history_loss, label='训练损失')
plt.title('训练损失')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()

# 绘制训练准确率
plt.figure(figsize=(10, 6))
plt.plot(history_accuracy, label='训练准确率')
plt.title('训练准确率')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

# 6. 预测并评估
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"预测准确率：{accuracy:.4f}")

# 7. 可视化预测结果：实际标签与预测标签的对比
plt.figure(figsize=(10, 6))
plt.plot(y_test[:50].values, label='真实标签', marker='o', linestyle='dashed', color='blue')
plt.plot(y_pred[:50], label='预测标签', marker='x', linestyle='-', color='red')
plt.title('实际标签与预测标签对比')
plt.xlabel('样本')
plt.ylabel('获胜者')
plt.legend()
plt.show()

# 8. 混淆矩阵的可视化
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["预测1", "预测2"], yticklabels=["真实1", "真实2"])
plt.title('混淆矩阵')
plt.xlabel('预测标签')
plt.ylabel('真实标签')
plt.show()

# 9. 特征重要性排序
print("计算特征重要性...")
result = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42)
importance = result.importances_mean  # 平均重要性
indices = np.argsort(importance)[::-1]  # 根据重要性排序

# 可视化特征重要性
plt.figure(figsize=(10, 6))
sns.barplot(x=importance[indices], y=X.columns[indices], color='skyblue')
plt.title("特征重要性排序")
plt.xlabel("重要性")
plt.ylabel("特征")
plt.show()

# 10. 输出训练后的模型的关键参数
print("训练后的模型的关键参数:")

# 10.1 输出模型的层级结构和参数
print("模型的层级结构：")
print(model)  # 这里没有类似tensorflow的summary()方法，直接输出模型信息

# 10.3 获取训练集和测试集的最终评估结果
train_accuracy = model.score(X_train, y_train)
test_accuracy = model.score(X_test, y_test)
print(f"训练集最终评估 - Accuracy: {train_accuracy:.4f}")
print(f"测试集最终评估 - Accuracy: {test_accuracy:.4f}")

# 10.4 获取训练集和测试集的 R² 值
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

r2_train = r2_score(y_train, y_train_pred)
r2_test = r2_score(y_test, y_test_pred)

print(f"训练集 R²: {r2_train:.4f}")
print(f"测试集 R²: {r2_test:.4f}")
