import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping
from matplotlib.colors import ListedColormap
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score

# 设置中文字体，解决中文显示问题
import matplotlib

matplotlib.rcParams['font.family'] = 'SimHei'  # 确保系统中已安装 SimHei 字体
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号 '-' 显示为方块的问题

# 1. 加载数据
file_path = r"C:\Users\ZHOUZHIANG\WPSDrive\792859116_1\WPS云盘\第一场比赛.xlsx"
data = pd.read_excel(file_path)

# 2. 数据预处理
# 假设数据的第一列为局数，第二列为获胜者，第三列为时间序列数据，后续列为相关因数
X = data.iloc[:, 3:].values  # 获取第4列到最后一列作为因数
y = data.iloc[:, 1].values   # 获取第2列作为目标变量（获胜者）
time_series = data.iloc[:, 2].values  # 获取时间序列数据（假设是第3列）

# 归一化数据（使用MinMaxScaler）
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# 3. PCA降维（将特征降到3维）
pca = PCA(n_components=3)
X_pca = pca.fit_transform(X_scaled)

# 4. 可视化PCA降维后的3D数据
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], X_pca[:, 2], c=y, cmap=ListedColormap(["red", "blue"]))
ax.set_xlabel('PCA 1')
ax.set_ylabel('PCA 2')
ax.set_zlabel('PCA 3')
plt.title('PCA 3D Visualization of Features')
plt.colorbar(scatter)
plt.show()

# 5. KMeans聚类
kmeans = KMeans(n_clusters=3, random_state=42)
y_kmeans = kmeans.fit_predict(X_pca)

# 6. 可视化KMeans聚类结果
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], X_pca[:, 2], c=y_kmeans, cmap=ListedColormap(["green", "orange", "purple"]))
ax.set_xlabel('PCA 1')
ax.set_ylabel('PCA 2')
ax.set_zlabel('PCA 3')
plt.title('KMeans Clustering on PCA Features')
plt.colorbar(scatter)
plt.show()

# 7. 准备训练LSTM模型
# 将时间序列数据处理为适合LSTM输入的格式，假设每个样本需要多个时间步
# 数据重塑为 [samples, time steps, features]
X_lstm = np.reshape(X_scaled, (X_scaled.shape[0], 1, X_scaled.shape[1]))  # 这里只是简单的假设每个样本只有一个时间步

# 8. 切分数据集为训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X_lstm, y, test_size=0.2, random_state=42)

# 9. 构建LSTM模型
model = Sequential()
model.add(LSTM(50, activation='relu', input_shape=(X_train.shape[1], X_train.shape[2])))
model.add(Dense(1, activation='sigmoid'))  # 使用sigmoid激活函数进行二分类

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# 10. 使用EarlyStopping防止过拟合
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

# 11. 训练模型
history = model.fit(X_train, y_train, epochs=100, batch_size=32, validation_data=(X_test, y_test), callbacks=[early_stopping])

# 12. 评估模型
y_pred = model.predict(X_test)
y_pred_class = (y_pred > 0.5).astype(int)  # 通过阈值0.5进行二分类

# 输出模型精度
accuracy = accuracy_score(y_test, y_pred_class)
print(f'LSTM模型精度: {accuracy * 100:.2f}%')

# 13. 可视化训练过程
# 6. 可视化：训练过程
# 绘制训练和验证的损失曲线
plt.figure(figsize=(10, 6))
plt.plot(history.history['loss'], label='训练损失')
plt.plot(history.history['val_loss'], label='验证损失', linestyle='dashed')
plt.title('训练与验证损失')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()

# 绘制训练和验证的准确率曲线
plt.figure(figsize=(10, 6))
plt.plot(history.history['accuracy'], label='训练准确率')
plt.plot(history.history['val_accuracy'], label='验证准确率', linestyle='dashed')
plt.title('训练与验证准确率')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

# 14. 可视化预测结果
# 转换预测为二分类标签
y_pred_class = (y_pred > 0.5).astype(int)

# 绘制实际标签与预测标签的对比
plt.figure(figsize=(10, 6))
plt.plot(y_test[:50], label='真实标签', marker='o')
plt.plot(y_pred_class[:50], label='预测标签', marker='x')
plt.title('实际标签与预测标签对比')
plt.xlabel('样本')
plt.ylabel('获胜者')
plt.legend()
plt.show()

# 计算均方误差
mse = mean_squared_error(y_test, y_pred_class)  # 使用二分类的预测标签
print(f'LSTM模型均方误差: {mse:.4f}')


# 9. 输出训练后的模型的关键参数
print("训练后的模型的关键参数:")

# 9.1 输出模型的层级结构和参数
print("模型的层级结构：")
model.summary()  # 输出模型的层级结构信息

# 获取训练集和测试集的最终评估结果
train_loss, train_accuracy = model.evaluate(X_train, y_train, verbose=0)
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)

print(f"训练集最终评估 - Loss: {train_loss:.4f} - Accuracy: {train_accuracy:.4f}")
print(f"测试集最终评估 - Loss: {test_loss:.4f} - Accuracy: {test_accuracy:.4f}")

# 9.4 获取训练集和测试集的 R² 值
y_train_pred = (model.predict(X_train) > 0.5).astype(int)
y_test_pred = (model.predict(X_test) > 0.5).astype(int)

r2_train = r2_score(y_train, y_train_pred)
r2_test = r2_score(y_test, y_test_pred)

print(f"训练集 R²: {r2_train:.4f}")
print(f"测试集 R²: {r2_test:.4f}")
