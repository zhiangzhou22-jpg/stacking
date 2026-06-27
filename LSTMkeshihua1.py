import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.metrics import r2_score

# 设置中文字体
import matplotlib
matplotlib.rcParams['font.family'] = 'SimHei'
matplotlib.rcParams['axes.unicode_minus'] = False

# 1. 读取数据集并筛选出NOC为USA的部分
df = pd.read_excel(r"C:\Users\ZHOUZHIANG\WPSDrive\792859116_1\WPS云盘\男女xgboost.xlsx")
usa_df = df[df['NOC'] == 'USA']

# 2. 提取时间序列和目标列（年份和金牌数）
data = usa_df[['Year', 'gold_medals']].dropna()

# 3. 数据归一化
scaler = MinMaxScaler(feature_range=(0, 1))
data_scaled = scaler.fit_transform(data[['gold_medals']])

# 4. 准备训练数据，利用过去的年份预测未来的金牌数
def create_dataset(dataset, time_step=1):
    X, y = [], []
    for i in range(len(dataset)-time_step-1):
        X.append(dataset[i:(i+time_step), 0])
        y.append(dataset[i + time_step, 0])
    return np.array(X), np.array(y)

# 5. 选择时间步长
time_step = 5
X, y = create_dataset(data_scaled, time_step)

# 6. 将数据转换为LSTM所需的格式：样本数，时间步长，特征数
X = X.reshape(X.shape[0], X.shape[1], 1)

# 7. 构建LSTM模型
model = Sequential()
model.add(LSTM(units=50, return_sequences=True, input_shape=(X.shape[1], 1)))
model.add(LSTM(units=50, return_sequences=False))
model.add(Dense(units=1))

model.compile(optimizer='adam', loss='mean_squared_error')

# 8. 训练模型
history = model.fit(X, y, epochs=50, batch_size=32, verbose=1)

# 9. 做出2028年（假设是未来的一年）的预测
last_data = data_scaled[-time_step:].reshape(1, time_step, 1)
predicted_gold = model.predict(last_data)

# 10. 反归一化得到实际的金牌数
predicted_gold = scaler.inverse_transform(predicted_gold)

# 打印预测结果
print(f"预测2028年USA的金牌数为：{predicted_gold[0][0]}")

# 可视化部分：
# 训练过程中的损失变化
plt.figure(figsize=(10, 6))
plt.plot(history.history['loss'], label='训练损失')
plt.title('训练损失曲线')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()

# 可视化：预测结果与实际数据的对比
plt.figure(figsize=(10, 6))
plt.plot(data['Year'], data['gold_medals'], label='真实数据')
plt.plot(2028, predicted_gold[0][0], marker='o', color='red', label='2028预测值')
plt.xlabel('年份')
plt.ylabel('金牌数')
plt.legend()
plt.title('真实金牌数与2028年预测值对比')
plt.show()

# 评估模型：训练集和测试集的最终损失和准确率

# 预测训练数据
y_train_pred = model.predict(X)

# 计算 R² 值
r2 = r2_score(y, y_train_pred)
print(f"训练集 R² 值: {r2:.4f}")

# 计算相对误差
relative_error = np.abs(y - y_train_pred.flatten()) / np.abs(y)

# 打印训练集的平均相对误差
print(f"训练集的平均相对误差: {np.mean(relative_error):.4f}")

# 可选：绘制相对误差图
plt.figure(figsize=(10, 6))
plt.plot(relative_error, label='相对误差')
plt.title('训练集的相对误差')
plt.xlabel('样本')
plt.ylabel('相对误差')
plt.legend()
plt.show()

# 1. 灵敏性分析：调整LSTM层的单元数
def train_model_with_units(units=50):
    model = Sequential()
    model.add(LSTM(units=units, return_sequences=True, input_shape=(X.shape[1], 1)))
    model.add(LSTM(units=units, return_sequences=False))
    model.add(Dense(units=1))
    model.compile(optimizer='adam', loss='mean_squared_error')
    history = model.fit(X, y, epochs=50, batch_size=32, verbose=0)
    return model, history

# 灵敏性分析：不同LSTM单元数对训练损失的影响
unit_values = [10, 50, 100, 200]
history_dict = {}

for units in unit_values:
    model, history = train_model_with_units(units)
    history_dict[units] = history.history['loss']

# 可视化不同LSTM单元数的训练损失
plt.figure(figsize=(10, 6))
for units, loss in history_dict.items():
    plt.plot(loss, label=f'LSTM单元数={units}')
plt.title('LSTM单元数对训练损失的影响')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()

# 2. 灵敏性分析：不同时间步长的影响
def create_dataset_with_different_time_step(dataset, time_step):
    X, y = [], []
    for i in range(len(dataset)-time_step-1):
        X.append(dataset[i:(i+time_step), 0])
        y.append(dataset[i + time_step, 0])
    return np.array(X), np.array(y)

time_step_values = [3, 5, 7, 10]
history_dict_time_step = {}

for time_step in time_step_values:
    X, y = create_dataset_with_different_time_step(data_scaled, time_step)
    X = X.reshape(X.shape[0], X.shape[1], 1)
    model = Sequential()
    model.add(LSTM(units=50, return_sequences=True, input_shape=(X.shape[1], 1)))
    model.add(LSTM(units=50, return_sequences=False))
    model.add(Dense(units=1))
    model.compile(optimizer='adam', loss='mean_squared_error')
    history = model.fit(X, y, epochs=50, batch_size=32, verbose=0)
    history_dict_time_step[time_step] = history.history['loss']

# 可视化不同时间步长对训练损失的影响
plt.figure(figsize=(10, 6))
for time_step, loss in history_dict_time_step.items():
    plt.plot(loss, label=f'时间步长={time_step}')
plt.title('时间步长对训练损失的影响')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()

# 3. 灵敏性分析：不同批大小对训练结果的影响
batch_size_values = [16, 32, 64, 128]
history_dict_batch_size = {}

for batch_size in batch_size_values:
    model = Sequential()
    model.add(LSTM(units=50, return_sequences=True, input_shape=(X.shape[1], 1)))
    model.add(LSTM(units=50, return_sequences=False))
    model.add(Dense(units=1))
    model.compile(optimizer='adam', loss='mean_squared_error')
    history = model.fit(X, y, epochs=50, batch_size=batch_size, verbose=0)
    history_dict_batch_size[batch_size] = history.history['loss']

# 可视化不同批大小对训练损失的影响
plt.figure(figsize=(10, 6))
for batch_size, loss in history_dict_batch_size.items():
    plt.plot(loss, label=f'批大小={batch_size}')
plt.title('批大小对训练损失的影响')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()
