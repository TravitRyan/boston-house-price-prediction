import pandas as pd
import numpy as np
import joblib
import os


# -----------------------------
# 核心算法：线性回归模型（梯度下降法）
# -----------------------------
class MyLinearRegression:
    def __init__(self, learning_rate=0.05, n_iterations=1000):
        self.learning_rate = learning_rate  # 学习率 (步长)
        self.n_iterations = n_iterations    # 迭代次数
        self.w = None  # 权重
        self.b = None  # 偏置
        self.loss_history = [] # 记录每次迭代的损失，用来画图

    def fit(self, X, y):
        # 获取样本数(n)和特征数(m)
        n_samples, n_features = X.shape

        # 初始化参数 w 和 b
        self.w = np.zeros((n_features, 1)) # 权重初始化为0
        self.b = 0                         # 偏置初始化为0

        # 开始迭代训练
        print(f"开始训练，共 {self.n_iterations} 轮...")
        for i in range(self.n_iterations):
            # --- 步骤A：前向传播 (计算预测值) ---
            y_pred = np.dot(X, self.w) + self.b

            # --- 步骤B：计算损失 (均方误差) ---
            loss = (1 / n_samples) * np.sum((y - y_pred) ** 2)
            self.loss_history.append(loss)

            # --- 步骤C：计算梯度 ---
            dw = -(2 / n_samples) * np.dot(X.T, (y - y_pred))
            db = -(2 / n_samples) * np.sum(y - y_pred)

            # --- 步骤D：更新参数 ---
            self.w = self.w - self.learning_rate * dw
            self.b = self.b - self.learning_rate * db

            # 每100轮打印一次损失
            if i % 100 == 0:
                print(f"第 {i} 轮, 损失: {loss:.4f}")

        print("训练完成！")

    def predict(self, X):
        return np.dot(X, self.w) + self.b


# 训练和保存逻辑放在 __name__ 保护下，
# 这样 evaluate_model.py 导入类时不会重复执行训练
if __name__ == '__main__':
    current_dir = os.path.dirname(os.path.abspath(__file__))

    # -----------------------------
    # 1. 加载数据
    # -----------------------------
    print("正在加载训练数据...")
    X_train = pd.read_csv(os.path.join(current_dir, 'splited_data', 'sX_train.csv')).values
    y_train = pd.read_csv(os.path.join(current_dir, 'splited_data', 'sy_train.csv')).values.reshape(-1, 1)

    # 数据标准化 (非常重要！手写梯度下降时，数据必须归一化，否则很难收敛)
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    X_train = (X_train - mean) / std

    # -----------------------------
    # 2. 执行训练
    # -----------------------------
    model = MyLinearRegression(learning_rate=0.1, n_iterations=1000)
    model.fit(X_train, y_train)

    # -----------------------------
    # 3. 保存模型 (连同标准化参数)
    # -----------------------------
    training_stats = {
        'model': model,
        'mean': mean,
        'std': std
    }

    model_path = os.path.join(current_dir, 'my_custom_model.pkl')
    joblib.dump(training_stats, model_path)
    print(f"自定义模型已保存为 '{model_path}'")
