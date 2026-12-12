from unittest import result

from src.controller.mpc import MPCDeployment
from fastapi import FastAPI
import torch
import pandas as pd
import os
alias = "models:/aao_model@deployment"
device = torch.device("cuda:0")

path = "data/pred_data/pred.csv"


controller = MPCDeployment(alias, device=device, eqo=10)

app = FastAPI()

@app.post("/predict")
def predicr(data:dict):
    global df
    df = pd.read_csv(path)
    result = controller.get_klas(data)
    data["kla1"] = result[0]
    data["kla2"] = result[1]
    data["kla3"] = result[2]
    data["kla4"] = result[3]
    data["kla5"] = result[4]
    df_data = pd.DataFrame([data])
    df = pd.concat([df, df_data], axis=0, ignore_index=True)
    df.to_csv(
    path,
    mode="a",                                  # 追加而不是覆盖
    header=not os.path.exists(path),           # 文件已存在就不再写表头
    index=False,
    encoding="utf-8-sig",
    )
    return result

@app.get("/health")
def health():
    return {"status": "ok"}
