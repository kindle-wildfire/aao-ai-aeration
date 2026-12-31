import os
import random
import tomllib
import torch
import mlflow
from mlflow.pyfunc import PyFuncModel
with open("config.toml", "rb") as f:
    cfg = tomllib.load(f)
# model单元测试

# Load configuration
with open("config.toml", "rb") as f:
    cfg = tomllib.load(f)

# Configure MLflow
tracking_uri = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://localhost:5000"
)

mlflow.set_tracking_uri(tracking_uri)


# model的指针加载
model = mlflow.pyfunc.load_model(cfg["app"]["ALIAS"])
assert isinstance(model, PyFuncModel),  "Loaded model must be a PyFuncModel"

# model的形状 
col_dic = cfg["col_dic"]
input_1_size = len(col_dic["State"] + col_dic["Disturbance"])
input_2_size = len(col_dic["Control"])
output_size = len(col_dic["Controlled"])
window_size = cfg["input_par"]
input_1_dim = (input_1_size, window_size["l"])
input_2_dim = (input_2_size, window_size["h"])
output_dim = (output_size, window_size["h"])
# 模型的输出输入审查
test_x = torch.randn(input_1_dim)
test_u = torch.randn(input_2_dim)
test_y = torch.randn(output_dim)
pre_y = model(test_x, test_u)
assert pre_y.shape == output_dim, "Output size not de definition"

# app单元测试
import src.app.app as app
REQUIRED = cfg["app"]["REQUIRED"]
dic_test = {}
for i in REQUIRED:
    dic_test[i] = random.randint(1, 100)
app_ru = app.predict(dic_test)
assert isinstance(app_ru, list), "app pre err"
hea = app.health()
assert hea == {"status": "ok"}, "app health err"
