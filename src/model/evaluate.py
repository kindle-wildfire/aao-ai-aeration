from re import S

import pandas as pd
import json
from mlflow import MlflowClient
import sqlite3
import tomllib
import sqlite3
with open("config.toml", "rb") as f:
    cfg = tomllib.load(f)
s_nh_eff_max = cfg["max_nf_eff"]

# 连接数据库（文件不存在会自动创建）
con = sqlite3.connect("models/useder.db")
cur = con.cursor()

client = MlflowClient()

# 创建表
cur.execute('''
    CREATE TABLE IF NOT EXISTS stocks (
        id    INTEGER PRIMARY KEY,
        name TEXT,
        version TEXT,
        run_id TEXT,
        simulate_version TEXT,
        nh_EXR REAL，
        aeration_energy REAL,
        loss REAL
    )
''')
con.commit()

name = "aao_model"
with open("reports/registered_version.json") as f:
    ml_inif = json.load(f)
with open("reports/simulate.json") as f:
    simulate_inif = json.load(f)

df = pd.read_csv(f"data/pending/simulation_data_{ml_inif["run_id"]}.csv")


df_s_nh_out = df.loc[df["s_nh_eff"] > s_nh_eff_max]
nh_EXR = len(df_s_nh_out) / len(df)
with open("reports/evaluate.json", "w") as f:
    if nh_EXR < 0.1:
        client.set_registered_model_alias(name, "deployment", simulate_inif["model_version"])
        print("氨氮超标率达标")
        cur.execute(f'''
                    INSERT INTO stocks (name, version, run_id, simulate_version, nh_EXR,  aeration_energy, loss)
                    VALUES (?,?,?,?,?,?,?)
                    ''', (name, simulate_inif["model_version"],ml_inif["run_id"],simulate_inif["simulate_data_version"],nh_EXR,simulate_inif["aeration_energy"],ml_inif["loss"]))
        print("已记录在数据库中")
        con.commit()
        cur.close()
        con.close()
    else:
        json.dump({"su":0}, f)
        print("氨氮超标率高")
