import great_expectations as gx
from great_expectations.core import ExpectationSuiteValidationResult
import pandas as pd
col_max_list = [("cooler_heat", 500),("biogas_vol", 1500),("heat_temp", 120)]
kla_max = 180
kla_num = 5
not_ne = ["cooler_heat", "biogas_vol", "heat_temp", "iqi", "eqi"]
df_path = "/home/kindle/project/PYTHON/aao-ai-aeration/data/raw/olem_run.csv"
# 创建数据上下文--GX的主要对象

context = gx.get_context()

# 链接到数据因为使用本地存储所以使用pd

df = pd.read_csv(df_path)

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

# 4. 绑定数据 + 规则
vd = context.validation_definitions.add_or_update(
    gx.ValidationDefinition(
        name="energy_vd",
        data=batch_def,
        suite=suite,
    )
)

# 5. Checkpoint
checkpoint = context.checkpoints.add_or_update(
    gx.Checkpoint(
        name="energy_ckpt",
        validation_definitions=[vd],
    )
)
result = checkpoint.run(batch_parameters={"dataframe": df})

# 6. 按 severity 决策（先打印看看结构，不同 GX 版本字段略有差异）
print(result.describe())

for vres in result.run_results.values():
    severity = ExpectationSuiteValidationResult.get_max_severity_failure(vres)
    print("最高失败级别:", severity)
    if severity == "critical":
        raise RuntimeError("数据质量 critical 失败，终止下游")