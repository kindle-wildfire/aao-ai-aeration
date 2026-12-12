import great_expectations as gx
from great_expectations.core import ExpectationSuiteValidationResult
import pandas as pd
import sys
import json
col_max_list = []
kla_max = 360
kla_num = 5
not_ne = ["s_nh_eff","s_o1","s_nh1"
          ,"s_no1","s_o2","s_nh2","s_no2",
          "s_o3","s_nh3","s_no3","s_o4","s_nh4",
          "s_no4","s_o5","s_nh5","s_no5","kla3",
          "kla4","kla5"]
with open("reports/model.json") as f:
    ml_inif = json.load(f)
plant_id = ml_inif["run_id"]
df_path = f"data/pending/simulation_data_{plant_id}.csv"
df_train = "data/processed/train_data.csv"
# 创建数据上下文--GX的主要对象

context = gx.get_context()

# 链接到数据因为使用本地存储所以使用pd

df = pd.read_csv(df_path)
df_train = pd.read_csv(df_train)

## 一步一步的进行加载context=>source=>asset=>batch(使用这个加载)
data_source = context.data_sources.add_pandas("pandas_source")
data_asset = data_source.add_dataframe_asset(name="gym_data")
batch_def = data_asset.add_batch_definition_whole_dataframe("whole_df")

# 添加检验
## 检验清单
suite = context.suites.add(
    gx.core.expectation_suite.ExpectationSuite(name="expectations")
)
## 范围检验(kla物理约束)
for i in range(kla_num):
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeBetween(
            column=f"kla{i + 1}", min_value=0, max_value=kla_max, severity="critical"
        )
    )
## 下限约束（不可为负数)
for i in not_ne:
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeBetween(
            column=i, min_value=0, severity="critical"
        )
    )
## 上界约束(防止夸张的值)
for i, n in col_max_list:
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeBetween(
            column=i, max_value=n, severity="warning"
        )
    )

# 绑定数据 + 规则
vd = context.validation_definitions.add_or_update(
    gx.ValidationDefinition(
        name="energy_vd",
        data=batch_def,
        suite=suite,
    )
)

# Checkpoint
checkpoint = context.checkpoints.add_or_update(
    gx.Checkpoint(
        name="energy_ckpt",
        validation_definitions=[vd],
        result_format="COMPLETE", 
    )
)
result = checkpoint.run(
    batch_parameters={"dataframe": df},
)
import json
import os
import time
# 按 severity 决策（先打印看看结构，不同 GX 版本字段略有差异）
result_json = result.describe()
result_dic = json.loads(result_json)

stat = result_dic["statistics"]
val = result_dic["validation_results"]
expe = val[0]["expectations"]
val_list = []

with open("reports/data_validation.json", "w") as f:
    if result_dic["success"]:
        json_out = json.dump({
        "success":result_dic["success"],
        "time":time.time(),
        "success_percent":stat["success_percent"],
        "evaluated_expectations":val[0]["statistics"]["evaluated_expectations"],
        "successful_expectations":val[0]["statistics"]["successful_expectations"],
        "batch_id":expe[0]["kwargs"]["batch_id"]
        }, fp=f)
        merged_df = pd.concat(
            [df, df_train],
            ignore_index=True
        )
        merged_df.to_csv(
            "data/processed/train_data.csv",
            index=False
        )

    else:
        for i in expe:
            if i["success"]:
                continue

            kwargs = i["kwargs"]
            result = i["result"]

            val_list.append({
                "expectation_type": i["expectation_type"],
                "column": kwargs.get("column"),
                "constraint": {
                    "min_value": kwargs.get("min_value"),
                    "max_value": kwargs.get("max_value")
                },
                "unexpected_count": result.get("unexpected_count"),
                "unexpected_percent": result.get("unexpected_percent"),
                "missing_count": result.get("missing_count"),
                "sample_violations": result.get("partial_unexpected_list", [])
            })

        json.dump({
        "success":result_dic["success"],
        "time":time.time(),
        "success_percent":stat["success_percent"],
        "evaluated_expectations":val[0]["statistics"]["evaluated_expectations"],
        "successful_expectations":val[0]["statistics"]["successful_expectations"],
        "batch_id":expe[0]["kwargs"]["batch_id"],
        "failures":val_list
        }, fp=f)