import pandas as pd
import os
from sklearn.model_selection import train_test_split

current_dir = os.path.dirname(os.path.abspath(__file__))

# 1. 读取清洗好的完整数据
input_file = os.path.join(current_dir, 'Housing Source', 'boston_housing_cleaned.csv')
df = pd.read_csv(input_file)

# 2. 【核心步骤】先切分完整的 DataFrame
df_train, df_test = train_test_split(df, test_size=0.2, random_state=42)

# 3. 在训练集中拆分特征(X)和目标(y)
X_train = df_train.drop('MEDV', axis=1)
y_train = df_train['MEDV']

# 4. 在测试集中拆分特征(X)和目标(y)
X_test = df_test.drop('MEDV', axis=1)
y_test = df_test['MEDV']

# 5. 保存到 splited_data 目录
output_dir = os.path.join(current_dir, 'splited_data')
os.makedirs(output_dir, exist_ok=True)

X_train.to_csv(os.path.join(output_dir, 'sX_train.csv'), index=False)
y_train.to_csv(os.path.join(output_dir, 'sy_train.csv'), index=False)
X_test.to_csv(os.path.join(output_dir, 'sX_test.csv'), index=False)
y_test.to_csv(os.path.join(output_dir, 'sy_test.csv'), index=False)  # 修复: 原来写成了 'split_data/sy_test.csv'

print("数据划分完成！")
print(f"训练集特征形状: {X_train.shape}")
print(f"训练集标签形状: {y_train.shape}")
print(f"测试集特征形状: {X_test.shape}")
print(f"测试集标签形状: {y_test.shape}")
