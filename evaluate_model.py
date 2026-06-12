import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
import os

# ---------------------------------------------------------
# 1. 导入类定义 (不会再触发训练，因为已加 __name__ 保护)
# ---------------------------------------------------------
from generate_model import MyLinearRegression

current_dir = os.path.dirname(os.path.abspath(__file__))

# 确保输出目录存在
output_dir = os.path.join(current_dir, 'predict_result')
os.makedirs(output_dir, exist_ok=True)

# -----------------------------
# 2. 加载测试数据
# -----------------------------
print("正在加载测试数据...")
try:
    X_test = pd.read_csv(os.path.join(current_dir, 'splited_data', 'sX_test.csv'))
    y_test = pd.read_csv(os.path.join(current_dir, 'splited_data', 'sy_test.csv'))
except FileNotFoundError:
    print("错误：找不到测试数据文件，请检查 'splited_data' 文件夹路径。")
    exit()

y_test_values = y_test.values.ravel()

# -----------------------------
# 3. 加载已训练的模型
# -----------------------------
print("正在加载已训练的模型 'my_custom_model.pkl'...")
try:
    training_stats = joblib.load(os.path.join(current_dir, 'my_custom_model.pkl'))
    model = training_stats['model']  # 修复: 从字典中取出模型对象
    mean = training_stats['mean']    # 取出训练时的均值
    std = training_stats['std']      # 取出训练时的标准差
    print("模型加载成功！")
except FileNotFoundError:
    print("错误：找不到模型文件，请先运行 generate_model.py 进行训练。")
    exit()

# -----------------------------
# 4. 对测试数据做标准化 (用训练集的 mean 和 std)
# -----------------------------
X_test_values = X_test.values
X_test_scaled = (X_test_values - mean) / std  # 修复: 测试集必须用同样的参数标准化

# -----------------------------
# 5. 进行预测
# -----------------------------
print("正在进行预测...")
y_pred = model.predict(X_test_scaled)

# 如果 y_pred 是二维的 (n, 1)，压成一维
y_pred = y_pred.ravel()

# -----------------------------
# 6. 保存预测结果 (sy_pred.csv)
# -----------------------------
pred_df = pd.DataFrame(y_pred, columns=['MEDV'])
pred_path = os.path.join(output_dir, 'sy_pred.csv')
pred_df.to_csv(pred_path, index=False)
print(f"预测结果已保存至: {pred_path}")

# -----------------------------
# 7. 计算并保存精度指标 (precision.csv)
# -----------------------------
mse = mean_squared_error(y_test_values, y_pred)
r2 = r2_score(y_test_values, y_pred)

print("-" * 30)
print("模型评估结果:")
print(f"均方误差 (MSE): {mse:.4f}")
print(f"决定系数 (R^2): {r2:.4f}")
print("-" * 30)

precision_data = {'Metric': ['MSE', 'R2'], 'Value': [mse, r2]}
precision_df = pd.DataFrame(precision_data)
precision_path = os.path.join(output_dir, 'precision.csv')
precision_df.to_csv(precision_path, index=False)
print(f"精度指标已保存至: {precision_path}")

# -----------------------------
# 8. 可视化结果
# -----------------------------
plt.figure(figsize=(10, 6))
plt.scatter(y_test_values, y_pred, color='blue', alpha=0.6, label='Predicted vs Actual')
plt.plot([y_test_values.min(), y_test_values.max()], [y_test_values.min(), y_test_values.max()], 'r--', lw=2, label='Ideal Fit')
plt.xlabel('Actual MEDV')
plt.ylabel('Predicted MEDV')
plt.title('Actual vs Predicted House Prices')
plt.legend()
plt.grid(True)
plt.show()
