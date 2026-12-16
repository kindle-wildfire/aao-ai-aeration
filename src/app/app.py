from pathlib import Path
import time
import pandas as pd
import torch
from fastapi import FastAPI

from src.controller.mpc import MPCDeployment
from rich.console import Console
import sqlite3
import tomllib

with open("config.toml", "rb") as f:
    cfg = tomllib.load(f)
ALIAS = cfg["app"]["ALIAS"]
DEVICE = torch.device(cfg["DEVICE"])
PATH = Path(cfg["app"]["PATH"])
# 连接数据库（文件不存在会自动创建)
con = sqlite3.connect(PATH)
cur = con.cursor()

def info(msg):  console.print(f"[blue][INFO][/blue] {msg}")
def warn(msg):  console.print(f"[yellow][WARN][/yellow] {msg}")
# 创建表
cur.execute('''
    CREATE TABLE IF NOT EXISTS stocks (
        s_o3 REAL,s_nh3 REAL,s_no3 REAL,s_o4 REAL,s_nh4 REAL,s_no4 REAL,s_o5 REAL,s_nh5 REAL,
        s_no5 REAL,kla1 REAL,kla2 REAL,kla3 REAL,kla4 REAL,kla5 REAL,el_price REAL,chp1_el_kW REAL,chp2_el_kW REAL, event_timestamp REAL
    )
''')
con.commit()
console = Console()
sql = f"""
INSERT INTO stocks (s_nh_eff,s_o1,s_nh1,s_no1,s_o2,s_nh2,s_no2,s_o3,s_nh3,s_no3,s_o4,s_nh4,s_no4,s_o5,s_nh5,s_no5,kla1,kla2,kla3,kla4,kla5,el_price,chp1_el_kW,chp2_el_kW,event_timestamp)
VALUES (:s_nh_eff,:s_o1,:s_nh1,:s_no1,:s_o2,:s_nh2,:s_no2,:s_o3,:s_nh3,:s_no3,:s_o4,:s_nh4,:s_no4,:s_o5,:s_nh5,:s_no5,:kla1,:kla2,:kla3,:kla4,:kla5,:el_price,:chp1_el_kW,:chp2_el_kW,:event_timestamp)
"""


controller = MPCDeployment(ALIAS, device=DEVICE, eqo=10)
app = FastAPI()
d_row = {}
kla_row = {}
@app.post("/predict")
def predicr(data: dict):
    global df
    result = controller.get_klas(data)
    for i in range(5):
        d_row[f"kla{i-1}"] = kla_row[f"kla{i-1}"] - result[i-2] if kla_row[f"kla{i-1}"]  and i-2 >= 0 else 0
    kla_row["kla1"] = 0
    kla_row["kla2"] = 0
    kla_row["kla3"] = result[0]
    kla_row["kla4"] = result[1]
    kla_row["kla5"] = result[2]
    info(f"当前的水质是{data},kla控制变化量是：{d_row}") if data["s_nh_eff"] <= 4.0 else warn(f"水池内部氨氮超标,当前的水质是{data},kla控制变化量是：{d_row}")
    row = {**kla_row, **data, "event_timestamp":time.time}
    cur.execute(sql, row)
    con.commit()
    info("数据已入库")
    return kla_row
@app.get("/health")
def health():
    return {"status": "ok"}