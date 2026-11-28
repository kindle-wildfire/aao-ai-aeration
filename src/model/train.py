import os
import json
import re
import joblib
import mlflow.pytorch
from narwhals import col
import pandas as pd
import mlflow
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd 
import os
import numpy as np
from mlflow.models import ModelSignature
from mlflow.types import Schema, TensorSpec
col_dic = {
"State": [
    # 生化反应过程状态
    "s_nh_eff",
    "s_o1", "s_nh1", "s_no1",
    "s_o2", "s_nh2", "s_no2",
    "s_o3", "s_nh3", "s_no3",
    "s_o4", "s_nh4", "s_no4",
    "s_o5", "s_nh5", "s_no5",

],

"Control": [
    # 三个独立控制量
    "kla3", "kla4", "kla5"
],

"Disturbance": [
    # 外部扰动或已知外生变量
    "el_price"
],

"Controlled": [
    # 出水水质
    "s_nh_eff",

    # 能耗目标（需要确认具体能耗指标）
    "chp1_el_kW",
    "chp2_el_kW"
]

}
params = {
    "state_size":len(col_dic["State"]) + len(col_dic["Disturbance"]), 
    "control_size":len(col_dic["Control"]), 
    "controlled_size":len(col_dic["Controlled"]), 
    "hidden_size":10
    }
opt_par = {"lr":1e-4,"weight_decay":1e-3}
input_par = {"l":10, "h":10}
class SW(Dataset):
    def __init__(self, data, h, l, col_dic, device):
        self.h = h
        self.l = l
        self.device = device

        self.State = torch.tensor(
            data[col_dic["State"] + col_dic["Disturbance"]].to_numpy(),
            dtype=torch.float32
        ).to(self.device)

        self.Control = torch.tensor(
            data[col_dic["Control"]].to_numpy(),
            dtype=torch.float32
        ).to(self.device)

        self.Controlled = torch.tensor(
                    data[col_dic["Controlled"]].to_numpy(),
                    dtype=torch.float32
                ).to(self.device)


    def __len__(self):
        return len(self.State) - self.h - self.l + 1

    def __getitem__(self, index):

        State = self.State[index:index + self.l]

        Control =self.Control[
            index + self.l - 1:index + self.l + self.h - 1
        ] 

        Controlled = self.Controlled[
                    index + self.l:index + self.l + self.h
        ] 
        
        return State, Control, Controlled


class LSTMModel(nn.Module):
    def __init__(self, state_size, hidden_size, control_size, controlled_size):
        super().__init__()
#self.model(State, Control)
        self.encoder = nn.LSTM(
    input_size=state_size,
    hidden_size=hidden_size,
    batch_first=True
    )
        self.decoder = nn.LSTM(
    input_size=control_size,
    hidden_size=hidden_size,
    batch_first=True
    )
        self.fc_out = nn.Linear(hidden_size, controlled_size)
        

    def forward(self, State, Control):
        _, (h_n, c_n) = self.encoder(State)
        output, (h_n, c_n) = self.decoder(Control,(h_n, c_n))
        y_hat = self.fc_out(output)

        return y_hat

class model_fit():
    def __init__(self, dataloader, model, device):
        self.data = dataloader
        self.device = device
        self.model = model.to(self.device)
        print(
            "Model device:",
            next(self.model.parameters()).device
        )


    def fit(self, epo, loss, opt):
        print("#"*25, "train start", "#"*25)
        for epoch in range(epo):
            loss_s = 0
            self.model.train()
            total_samples = 0
            for batch in self.data:
                State, Control, Controlled = batch
                opt.zero_grad()
                y_hat = self.model(State, Control)
                loss_re = loss(y_hat, Controlled)
                loss_re.backward()
                opt.step()
                batch_size = State.size(0)
                loss_s += loss_re.item()
                total_samples += batch_size

            loss_m = loss_s/total_samples

            print(f"epoch {epoch}, loss={loss_m}")
            mlflow.log_metric("loss", loss_m, step=epoch)
        X_example, _, _ = next(iter(self.data))
        input_example = X_example[:1].detach().cpu()

        mlflow.pytorch.log_model(
            self.model,
            name="model",
            input_example=input_example,
            serialization_format="pickle"
        )
        print("#"*25, "train final", "#"*25)
        return loss_m
        
        

def main():
    # 读 .dvc 指针拿数据版本
    with open("/home/kindle/project/PYTHON/aao-ai-aeration/data/raw/olem_run.csv.dvc") as f:
        content = f.read()
    data_md5 = re.search(r"md5:\s*([a-f0-9]+)", content).group(1)

    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    os.environ["no_proxy"] = "127.0.0.1,localhost"

    # 定义mlflow服务
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("aao")

    loss = nn.MSELoss()
    df = pd.read_csv("/home/kindle/project/PYTHON/aao-ai-aeration/data/raw/olem_run.csv")
    device = torch.device("cuda:0")
    dataset = SW(df, input_par["h"], input_par["l"], col_dic, device)
    dataloader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,       # 训练集打乱，验证/测试集设 False
    num_workers=0,      # Windows 建议 0，Linux 可设 4
    drop_last=False,    # 是否丢弃最后一个不满的 batch
        )
    print("Using device:", device)
    print("GPU:", torch.cuda.get_device_name(0))

    with mlflow.start_run() as run:
        mlflow.set_tag("data_version", f"dvc:{data_md5}")
        mlflow.log_params(input_par)
        mlflow.log_params(params)
        model = LSTMModel(**params)
        mlflow.log_params(opt_par)
        opt = optim.AdamW(model.parameters(), **opt_par)
        model_user = model_fit(dataloader, model, device)
        loss = model_user.fit(20, loss, opt)

    joblib.dump(model, "models/model.pkl")
    print("saved models/model.pkl")

    preprocessing = {
    "run_id": run.info.run_id,
    "loss":loss,
    "input":{
        "l":dataset.l,
        "h":dataset.h,
    }

}
    mlflow.log_dict(
    preprocessing,
    "preprocessing/preprocessing.json"
)
    with open("reports/model.json", "w") as f:
        json.dump(preprocessing,f)

if __name__ == "__main__":
    main()