import pandas as pd
from sklearn.model_selection import train_test_split
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# 定义文件路径
file_path_new = r"C:\Users\ZHOUZHIANG\WPSDrive\792859116_1\WPS云盘\美赛评价数据2.0.xlsx"

# 加载数据
df = pd.read_excel(file_path_new, sheet_name='C:\Users\ZHOUZHIANG\WPSDrive\792859116_1\WPS云盘\美赛评价数据2.0.xlsx')

# 过滤出NOC为USA的国家
usa_data = df[df['NOC'] == 'USA']

# 使用 .loc 处理缺失值
usa_data.loc[:, 'GoldF'] = usa_data['GoldF'].fillna(0)
usa_data.loc[:, 'SilverF'] = usa_data['SilverF'].fillna(0)
usa_data.loc[:, 'BronzeF'] = usa_data['BronzeF'].fillna(0)
usa_data.loc[:, 'Total AthletesF'] = usa_data['Total AthletesF'].fillna(0)

# 定义特征和目标
features = ['GoldM', 'SilverM', 'BronzeM', 'Total AthletesM', 'GoldF', 'SilverF', 'BronzeF', 'Total AthletesF']
target = 'Total Medals'

# 提取特征和目标变量
X_usa = usa_data[features]
Y_usa = usa_data[target]

# 获取最近的奥运年份（例如2028年）
prediction_year = 2028

# 计算男运动员和女运动员的数据年份
male_years = [year for year in range(prediction_year - 4 * 4, prediction_year + 1, 4) if year in usa_data['Year'].values]
female_years = [year for year in range(prediction_year - 4 * 3, prediction_year + 1, 4) if year in usa_data['Year'].values]

# 过滤出对应年份的数据
usa_male_data = usa_data[usa_data['Year'].isin(male_years)]
usa_female_data = usa_data[usa_data['Year'].isin(female_years)]

# 合并男性和女性运动员的数据
usa_selected_data = pd.concat([usa_male_data, usa_female_data])

# 重新提取特征和目标变量
X_selected = usa_selected_data[features]
Y_selected = usa_selected_data[target]

# 将数据集划分为训练集和测试集
X_train, X_test, Y_train, Y_test = train_test_split(X_selected, Y_selected, test_size=0.2, random_state=42)

# 创建并训练XGBoost回归模型
model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100, learning_rate=0.1)
model.fit(X_train, Y_train)

# 预测并评估模型
y_pred = model.predict(X_test)

# 计算均方误差和R²
mse = mean_squared_error(Y_test, y_pred)
r2 = r2_score(Y_test, y_pred)

print(f"Mean Squared Error: {mse}")
print(f"R-squared: {r2}")

# 显示预测结果与实际值的对比
results = pd.DataFrame({'Actual': Y_test, 'Predicted': y_pred})
print(results.head())  # 显示前几行预测结果

# 可视化真实值与预测值的对比
plt.figure(figsize=(10, 6))
plt.scatter(Y_test, y_pred, color='blue', alpha=0.6)
plt.plot([min(Y_test), max(Y_test)], [min(Y_test), max(Y_test)], color='red', linestyle='--')
plt.title('True vs Predicted Total Medals')
plt.xlabel('True Total Medals')
plt.ylabel('Predicted Total Medals')
plt.show()

# 可视化残差
residuals = Y_test - y_pred
plt.figure(figsize=(10, 6))
plt.scatter(y_pred, residuals, color='green', alpha=0.6)
plt.axhline(y=0, color='red', linestyle='--')
plt.title('Residuals vs Predicted')
plt.xlabel('Predicted Total Medals')
plt.ylabel('Residuals')
plt.show()
