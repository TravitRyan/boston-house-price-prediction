# 波士顿房价预测系统

基于线性回归（手写梯度下降）的房价预测，含 Web 前后端系统与端侧部署。

## 目录结构
- `transform_dataset.py`  原始数据格式转换
- `split_data.py`         训练/测试集划分（8:2）
- `generate_model.py`     手写线性回归 + 梯度下降训练，保存 my_custom_model.pkl
- `evaluate_model.py`     测试集评估，输出指标与图表
- `app.py`                Flask Web 系统（前端表单 + 后台推理，端侧部署）
- `my_custom_model.pkl`   训练好的模型（含标准化参数）

## 运行步骤
```bash
pip install pandas numpy scikit-learn joblib matplotlib flask
python transform_dataset.py     # 1. 数据清洗
python split_data.py            # 2. 划分数据
python generate_model.py        # 3. 训练并保存模型
python evaluate_model.py        # 4. 评估
python app.py                   # 5. 启动系统，浏览器打开 http://127.0.0.1:5000
```

## 待你自己完成的两项（报告要求）
1. **GitHub 仓库**：把本目录 push 到 GitHub，并把链接填入报告 / 邮件。
   ```bash
   git init && git add . && git commit -m "房价预测系统"
   git remote add origin <你的仓库地址> && git push -u origin main
   ```
2. **DEMO 视频**：运行 `python app.py`，录屏演示在网页输入特征 → 得到预测房价的过程。
