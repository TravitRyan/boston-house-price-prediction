import pandas as pd
import numpy as np
import joblib

# -----------------------------
# 1. 加载数据
# -----------------------------
print("正在加载训练数据...")
xtrain = pd.read_csv('splited_data/sX_train.csv').values  
print(xtrain)
