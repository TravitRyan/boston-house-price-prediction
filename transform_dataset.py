import pandas as pd
import os

# 1. 定义列名 (波士顿房价数据集的标准列名)
column_names = [
    'CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT', 'MEDV'
]

# 2. 读取原始数据 (注意: header=None 表示原始数据没有表头, sep='\s+' 表示用空格分割)
current_dir = os.path.dirname(os.path.abspath(__file__))
input_file = os.path.join(current_dir, 'Housing Source', 'housing.csv')
df = pd.read_csv(input_file, header=None, sep='\s+', names=column_names)

# 3. 进行简单的数据检查 
print(df.head())

# 4. 保存为新的 CSV 文件 (这会自动创建文件)
output_file = os.path.join(current_dir, 'Housing Source', 'boston_housing_cleaned.csv')
df.to_csv(output_file, index=False)

print("清洗完成,新文件已保存为: Housing Source/boston_housing_cleaned.csv")
