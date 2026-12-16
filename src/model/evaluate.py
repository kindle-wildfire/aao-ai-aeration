import pandas as pd
import json
from mlflow import MlflowClient
import sqlite3
import tomllib
with open("config.toml", "rb") as f:
    cfg = tomllib.load(f)
s_nh_eff_max = cfg["s_nh_eff_max"]

# 连接数据库（文件不存在会自动创建）
con = sqlite3.connect("models/useder.db")
cur = con.cursor()

client = MlflowClient()

# 创建表
cur.execute('''
    CREATE TABLE IF NOT EXISTS stocks (
        id    INTEGER PRIMARY KEY,
        name TEXT,
        version TEXT
    )
''')
con.commit()

name = "aao_model"
with open("reports/model.json") as f:
    ml_inif = json.load(f)
with open("reports/registered_version.json") as f:
    simulate_inif = json.load(f)

df = pd.read_csv(f"data/pending/simulation_data_{ml_inif["run_id"]}.csv")

# 氨氮超标率 s_nh_eff,s_o1,s_nh1,s_no1,s_o2,s_nh2,s_no2,s_o3,s_nh3,s_no3,s_o4,s_nh4,s_no4,s_o5,
# s_nh5,s_no5,kla1,kla2,kla3,kla4,kla5,el_price,chp1_el_kW,chp2_el_kW,event_timestamp,plant_id

df_s_nh_out = df.loc[df["s_nh_eff"] > s_nh_eff_max]
nh_EXR = len(df_s_nh_out) / len(df)

if nh_EXR < 0.1:
    client.set_registered_model_alias(name, "deployment", simulate_inif["model_version"])
    print("氨氮超标率达标")
    cur.execute(f'''
                INSERT INTO stocks (name, version)
                VALUES (?,?)
                ''', (name, simulate_inif["model_version"]))
    print("已记录在数据库中")
    con.commit()
    cur.close()
    con.close()
else:
    print("氨氮超标率高")
