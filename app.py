"""
波士顿房价预测系统 —— Web 前后端（Flask）
功能：加载已训练好的自定义线性回归模型 (my_custom_model.pkl)，
     通过浏览器表单输入 13 个特征，后台完成标准化与推理，返回预测房价。
运行：python app.py  然后浏览器打开 http://127.0.0.1:5000
"""
import os
import joblib
import numpy as np
from flask import Flask, request, jsonify, render_template_string

# 必须导入类定义，joblib 反序列化模型时需要
from generate_model import MyLinearRegression

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'my_custom_model.pkl')

# ---- 启动时加载一次模型（连同训练阶段的标准化参数） ----
_stats = joblib.load(MODEL_PATH)
MODEL = _stats['model']
MEAN = _stats['mean']
STD = _stats['std']

# 13 个特征：名称、含义、示例默认值（取数据集中位附近的典型值）
FEATURES = [
    ('CRIM', '城镇人均犯罪率', 0.26),
    ('ZN', '住宅用地比例(>25000尺)', 0.0),
    ('INDUS', '非零售商业用地比例', 9.69),
    ('CHAS', '是否临查尔斯河(0/1)', 0.0),
    ('NOX', '一氧化氮浓度', 0.538),
    ('RM', '每户平均房间数', 6.21),
    ('AGE', '1940年前自建房比例', 77.5),
    ('DIS', '到就业中心加权距离', 3.21),
    ('RAD', '高速公路可达性指数', 5.0),
    ('TAX', '每万元房产税率', 330.0),
    ('PTRATIO', '城镇师生比', 19.05),
    ('B', '黑人比例衍生指标', 391.44),
    ('LSTAT', '低收入人群比例', 11.36),
]

app = Flask(__name__)

PAGE = """
<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>波士顿房价预测系统</title>
<style>
 body{font-family:-apple-system,"Segoe UI",sans-serif;background:#f3f4f6;margin:0;padding:24px;color:#111}
 .card{max-width:760px;margin:0 auto;background:#fff;border-radius:14px;box-shadow:0 4px 18px rgba(0,0,0,.07);padding:28px}
 h1{font-size:20px;margin:0 0 4px} p.sub{color:#6b7280;margin:0 0 20px;font-size:13px}
 .grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}
 .f label{display:block;font-size:12px;color:#374151;margin-bottom:3px}
 .f input{width:100%;box-sizing:border-box;padding:7px 9px;border:1px solid #d1d5db;border-radius:7px;font-size:13px}
 button{margin-top:18px;width:100%;padding:11px;background:#2563eb;color:#fff;border:0;border-radius:8px;font-size:15px;cursor:pointer}
 button:hover{background:#1d4ed8}
 #out{margin-top:18px;padding:16px;border-radius:9px;background:#eff6ff;text-align:center;display:none}
 #out .v{font-size:30px;font-weight:700;color:#1d4ed8}
</style></head><body>
<div class="card">
 <h1>🏠 波士顿房价预测系统</h1>
 <p class="sub">基于自定义线性回归模型（梯度下降）· 输入13个特征预测房价中位数 MEDV（单位：千美元）</p>
 <div class="grid">
 {% for k,desc,dv in features %}
   <div class="f"><label>{{k}} · {{desc}}</label><input id="{{k}}" type="number" step="any" value="{{dv}}"></div>
 {% endfor %}
 </div>
 <button onclick="predict()">预测房价</button>
 <div id="out"><div>预测房价中位数</div><div class="v" id="val">—</div><div>千美元</div></div>
</div>
<script>
const KEYS={{keys|tojson}};
async function predict(){
  const feats=KEYS.map(k=>parseFloat(document.getElementById(k).value)||0);
  const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({features:feats})});
  const d=await r.json();
  document.getElementById('out').style.display='block';
  document.getElementById('val').textContent='$'+d.prediction.toFixed(2)+'k';
}
</script></body></html>
"""

@app.route('/')
def index():
    return render_template_string(
        PAGE, features=FEATURES, keys=[f[0] for f in FEATURES]
    )

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    x = np.array(data['features'], dtype=float).reshape(1, -1)
    x_scaled = (x - MEAN) / STD          # 用训练阶段的均值/方差标准化
    y = float(MODEL.predict(x_scaled).ravel()[0])
    return jsonify({'prediction': y})

if __name__ == '__main__':
    print("房价预测系统已启动 -> http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)
