import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import r2_score
import itertools
import warnings
import numpy as np
from statsmodels.stats.diagnostic import acorr_ljungbox

# 忽略警告信息
warnings.filterwarnings("ignore")

# 1. 加载数据
file_path = r"C:\Users\ZHOUZHIANG\Downloads\供给需求.xlsx"
data = pd.read_excel(file_path)

# 假设数据包含三列：年份、产量、需求量
data.columns = ["Year", "Production", "Demand"]

# 设置年份为索引
data.set_index("Year", inplace=True)

# 2. 搜索最佳 ARIMA 参数
def search_best_arima(series):
    p = range(0, 5)  # p 的搜索范围
    d = range(0, 2)  # d 的搜索范围
    q = range(0, 5)  # q 的搜索范围

    best_aic = float("inf")
    best_order = None
    best_model = None

    for order in itertools.product(p, d, q):
        try:
            model = ARIMA(series, order=order).fit()
            if model.aic < best_aic:
                best_aic = model.aic
                best_order = order
                best_model = model
        except:
            continue

    print(f"Best ARIMA Parameters: {best_order} with AIC: {best_aic}")
    return best_model, best_order

# 3. 定义预测函数
def forecast_arima(series, steps=3):
    best_model, best_order = search_best_arima(series)
    print(f"Using ARIMA{best_order} for prediction")
    forecast = best_model.forecast(steps=steps)
    return best_model, forecast

# 预测产量
prod_model, prod_forecast = forecast_arima(data["Production"])
# 预测需求量
dem_model, dem_forecast = forecast_arima(data["Demand"])

# 4. 将预测值合并到数据中
future_years = range(data.index[-1] + 1, data.index[-1] + 4)
forecast_data = pd.DataFrame({
    "Year": future_years,
    "Production": prod_forecast,
    "Demand": dem_forecast
}).set_index("Year")

full_data = pd.concat([data, forecast_data])

# 5. 模型检验：残差分析和 R² 指标
def residual_analysis(model, series_name):
    fitted_values = model.fittedvalues
    r2 = r2_score(series_name, fitted_values)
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

# 6. 可视化
plt.figure(figsize=(12, 8))
plt.plot(full_data.index, full_data["Production"], label="Production", marker="o", linestyle="-", color="#0072B5")
plt.plot(full_data.index, full_data["Demand"], label="Demand", marker="o", linestyle="-", color="#A2C8EC")
plt.axvline(data.index[-1], color="red", linestyle="--", label="Forecast Start")
plt.fill_between(future_years, prod_forecast - np.std(prod_forecast), prod_forecast + np.std(prod_forecast), alpha=0.2, color="#0072B5", label="Production Confidence Interval")
plt.fill_between(future_years, dem_forecast - np.std(dem_forecast), dem_forecast + np.std(dem_forecast), alpha=0.2, color="#A2C8EC", label="Demand Confidence Interval")
plt.title("Global DMSO Production and Demand Forecast")
plt.xlabel("Year")
plt.ylabel("Value")
plt.legend()
plt.grid()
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