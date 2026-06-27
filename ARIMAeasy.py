import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import r2_score
import warnings
import numpy as np
from statsmodels.stats.diagnostic import acorr_ljungbox

# 忽略警告信息
warnings.filterwarnings("ignore")

# 1. 加载数据
file_path = r"C:\Users\ZHOUZHIANG\WPSDrive\792859116_1\WPS云盘\中国市场.xlsx"
data = pd.read_excel(file_path)

# 假设数据包含三列：年份、产量、需求量
data.columns = ["Year", "Production", "Demand"]

# 设置年份为索引
data.set_index("Year", inplace=True)

# 2. 定义预测函数(steps= n )
def forecast_arima(series, steps=1):
    # 拟合 ARIMA 模型
    model = ARIMA(series, order=(1, 1, 1))
    model_fit = model.fit()
    # 进行预测
    forecast = model_fit.forecast(steps=steps)
    # 返回模型和预测值
    return model_fit, forecast

# 预测产量
prod_model, prod_forecast = forecast_arima(data["Production"])
# 预测需求量
dem_model, dem_forecast = forecast_arima(data["Demand"])

# 3. 将预测值合并到数据中+1,+(1+N)
future_years = range(data.index[-1] + 1, data.index[-1] + 2)
forecast_data = pd.DataFrame({
    "Year": future_years,
    "Production": prod_forecast,
    "Demand": dem_forecast
}).set_index("Year")

full_data = pd.concat([data, forecast_data])

# 4. 模型检验：残差分析和 R² 指标
def residual_analysis(model, series_name):
    fitted_values = model.fittedvalues  # 模型拟合值
    r2 = r2_score(series_name, fitted_values)  # 计算 R²
    print(f"{series_name.name} - R² Score: {r2}")
    residuals = model.resid
    plt.figure(figsize=(10, 5))
    plt.plot(residuals, label="Residuals", marker="o")
    plt.axhline(0, color="red", linestyle="--")
    plt.title(f"{series_name.name} Residual Analysis")
    plt.xlabel("Year")
    plt.ylabel("Residuals")
    plt.legend()
    plt.grid()
    plt.show()

residual_analysis(prod_model, data["Production"])
residual_analysis(dem_model, data["Demand"])

# 5. 可视化
plt.figure(figsize=(14, 9))
plt.plot(full_data.index, full_data["Production"], label="Production", marker="o", linestyle="-", color="#0072B5", linewidth=2)
plt.plot(full_data.index, full_data["Demand"], label="Demand", marker="o", linestyle="-", color="#59BCEB", linewidth=2)
plt.axvline(data.index[-1], color="red", linestyle="--", label="Forecast Start")

# 调整置信区间
prod_std = np.std(prod_forecast) * 2  # 放大置信区间范围
dem_std = np.std(dem_forecast) * 2

plt.fill_between(future_years, prod_forecast - prod_std, prod_forecast + prod_std, alpha=0.3, color="#0072B5", label="Production Confidence Interval")
plt.fill_between(future_years, dem_forecast - dem_std, dem_forecast + dem_std, alpha=0.3, color="#59BCEB", label="Demand Confidence Interval")

plt.title("Global DMSO Production and Demand Forecast", fontsize=14)
plt.xlabel("Year", fontsize=12)
plt.ylabel("Value", fontsize=12)
plt.legend(fontsize=10)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# 直接返回预测值
print("Future Production Predictions:")
print(prod_forecast)
print("Future Demand Predictions:")
print(dem_forecast)

# 修改 Ljung-Box 检验函数，自动调整滞后阶数
def ljung_box_test(model, series_name, max_lags=10, alpha=0.05):
    residuals = model.resid
    lags = min(max_lags, len(residuals) - 1)  # 确保滞后阶数不会超过残差长度
    if lags < 1:
        print(f"Insufficient residuals for Ljung-Box Test on {series_name.name}.")
        return
    lb_test = acorr_ljungbox(residuals, lags=lags, return_df=True)  # Ljung-Box 检验
    lb_test["Significant"] = lb_test["lb_pvalue"] < alpha  # 判断是否显著
    print(f"{series_name.name} - Ljung-Box Test Results:")
    print(lb_test)
    if lb_test["Significant"].any():
        print(f"Residuals of {series_name.name} are NOT white noise (reject null hypothesis at {alpha} level).")
    else:
        print(f"Residuals of {series_name.name} are white noise (fail to reject null hypothesis at {alpha} level).")

# 调用 Ljung-Box 检验
ljung_box_test(prod_model, data["Production"])
ljung_box_test(dem_model, data["Demand"])
#残差均未通过显著性检验，即残差被判定为白噪声序列（残差不具有显著的时间相关性），拟合效果在统计学上是合理的