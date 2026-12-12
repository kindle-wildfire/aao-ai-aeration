from datetime import timedelta
import pandas as pd
import json
import os

# 修复导入
from feast.on_demand_feature_view import on_demand_feature_view
from feast import Entity, FeatureView, Field, FileSource, Project
from feast.types import Float32, Float64, Int64
from feast.value_type import ValueType  # 👈 解决警告

# 如果文件不存在，先给个空字典防止报错
params_path = os.path.join(os.path.dirname(__file__), "x_scaler_params.json")
x_params = {}
if os.path.exists(params_path):
    with open(params_path, "r") as f:
        x_params = json.load(f)

project = Project(name="aao_bsm2", description="BSM2 MPC Feature Store")

# 👈 修复了警告：显式指定 value_type
plant = Entity(name="plant", join_keys=["plant_id"], value_type=ValueType.INT64)

# 原始离线数据源
bsm2_source = FileSource(
    name="bsm2_raw_source",
    path="data/bsm2_raw_features.parquet",
    timestamp_field="event_timestamp",
)

# 原始特征视图
bsm2_raw_fv = FeatureView(
    name="bsm2_raw_features",
    entities=[plant],
    ttl=timedelta(days=30),
    schema=[
        Field(name="s_nh_eff", dtype=Float32), Field(name="s_o1", dtype=Float32), Field(name="s_nh1", dtype=Float32), Field(name="s_no1", dtype=Float32),
        Field(name="s_o2", dtype=Float32), Field(name="s_nh2", dtype=Float32), Field(name="s_no2", dtype=Float32),
        Field(name="s_o3", dtype=Float32), Field(name="s_nh3", dtype=Float32), Field(name="s_no3", dtype=Float32),
        Field(name="s_o4", dtype=Float32), Field(name="s_nh4", dtype=Float32), Field(name="s_no4", dtype=Float32),
        Field(name="s_o5", dtype=Float32), Field(name="s_nh5", dtype=Float32), Field(name="s_no5", dtype=Float32),
        Field(name="el_price", dtype=Float32),
    ],
    source=bsm2_source,
)

# 👈 核心修复：将 schema 里的 Float32 全部改为 Float64
@on_demand_feature_view(
    sources=[bsm2_raw_fv],
    schema=[
        Field(name="scaled_s_nh_eff", dtype=Float64), Field(name="scaled_s_o1", dtype=Float64), Field(name="scaled_s_nh1", dtype=Float64), Field(name="scaled_s_no1", dtype=Float64),
        Field(name="scaled_s_o2", dtype=Float64), Field(name="scaled_s_nh2", dtype=Float64), Field(name="scaled_s_no2", dtype=Float64),
        Field(name="scaled_s_o3", dtype=Float64), Field(name="scaled_s_nh3", dtype=Float64), Field(name="scaled_s_no3", dtype=Float64),
        Field(name="scaled_s_o4", dtype=Float64), Field(name="scaled_s_nh4", dtype=Float64), Field(name="scaled_s_no4", dtype=Float64),
        Field(name="scaled_s_o5", dtype=Float64), Field(name="scaled_s_nh5", dtype=Float64), Field(name="scaled_s_no5", dtype=Float64),
        Field(name="scaled_el_price", dtype=Float64),
    ]
)
def scaled_state_features(inputs: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame()
    cols = ["s_nh_eff", "s_o1", "s_nh1", "s_no1", "s_o2", "s_nh2", "s_no2", "s_o3", "s_nh3", "s_no3", "s_o4", "s_nh4", "s_no4", "s_o5", "s_nh5", "s_no5", "el_price"]
    for col in cols:
        if col in x_params:
            df[f"scaled_{col}"] = (inputs[col] - x_params[col]["mean"]) / x_params[col]["scale"]
        else:
            df[f"scaled_{col}"] = inputs[col]
    return df