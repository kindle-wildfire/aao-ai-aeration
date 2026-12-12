import os
import pandas as pd
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import mlflow
import mlflow.pytorch
import joblib
from src.model.network import SW, LSTMModel
# 🌟 彻底绕过 Feast 的 Dask 引擎，直接读取它底层的 Parquet 文件
FEAST_PARQUET_PATH = "data/raw/open_loop_data.csv"
MODEL_DIR = "models/data_pro"

input_par = {"l": 10, "h": 10}
params = {"state_size": 17, "control_size": 3, "controlled_size": 3, "hidden_size": 10}
opt_par = {"lr": 1e-4, "weight_decay": 1e-3}

col_dic = {
    "State": ["s_nh_eff", "s_o1", "s_nh1", "s_no1", "s_o2", "s_nh2", "s_no2", "s_o3", "s_nh3", "s_no3", "s_o4", "s_nh4", "s_no4", "s_o5", "s_nh5", "s_no5"],
    "Control": ["kla3", "kla4", "kla5"],
    "Disturbance": ["el_price"],
    "Controlled": ["s_nh_eff", "chp1_el_kW", "chp2_el_kW"]
}
os.environ["NO_PROXY"] = "127.0.0.1,localhost"
os.environ["no_proxy"] = "127.0.0.1,localhost"
import yaml

with open("data/raw/open_loop_data.csv.dvc") as f:
    metadata = yaml.safe_load(f)["outs"][-1]["md5"]

def main():
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("aao_feast")
    

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. 读取数据
    print(f"正在读取底层特征文件: {FEAST_PARQUET_PATH}")
    df = pd.read_csv(FEAST_PARQUET_PATH)
    
    state_cols = col_dic["State"] + col_dic["Disturbance"]
    control_cols = col_dic["Control"]
    target_cols = col_dic["Controlled"]

    # 2. 归一化并保存 Scaler
    os.makedirs(MODEL_DIR, exist_ok=True)
    scaler_X, scaler_U, scaler_Y = StandardScaler(), StandardScaler(), StandardScaler()
    
    scaler_X.fit(df[state_cols])
    scaler_U.fit(df[control_cols])
    scaler_Y.fit(df[target_cols])
    
    joblib.dump(scaler_X, os.path.join(MODEL_DIR, f"scaler_X_{metadata}.pkl"))
    joblib.dump(scaler_U, os.path.join(MODEL_DIR, f"scaler_U_{metadata}.pkl"))
    joblib.dump(scaler_Y, os.path.join(MODEL_DIR, f"scaler_Y_{metadata}.pkl"))
    print("Scaler 已保存到 models/pro 目录")

    # 3. 应用归一化
    df_train = df.copy()
    df_train[state_cols] = scaler_X.transform(df[state_cols])
    df_train[control_cols] = scaler_U.transform(df[control_cols])
    df_train[target_cols] = scaler_Y.transform(df[target_cols])

    # 4. 切分训练集和验证集 (80% / 20%)
    # shuffle=False 保证时间序列的连续性不被打乱
    train_df, val_df = train_test_split(df_train, test_size=0.2, shuffle=False)
    

    train_set = SW(train_df, h=input_par["h"], l=input_par["l"], col_dic=col_dic, device=device)
    val_set = SW(val_df, h=input_par["h"], l=input_par["l"], col_dic=col_dic, device=device)
    
    train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=64, shuffle=False)

    # 5. 开始训练并记录 MLflow
    with mlflow.start_run() as run:
        mlflow.log_param("data_version", metadata)
        mlflow.log_params(input_par)
        mlflow.log_params(params)
        mlflow.log_params(opt_par)

        model = LSTMModel(**params).to(device)
        opt = optim.AdamW(model.parameters(), **opt_par)
        loss_fn = nn.MSELoss()
        
        best_val_loss = float("inf")
        patience, patience_counter = 10, 0

        for epoch in range(100):
            # 训练
            model.train()
            train_loss = 0.0
            for State, Control, Target in train_loader:
                opt.zero_grad()
                y_hat = model(State, Control)
                loss = loss_fn(y_hat, Target)
                loss.backward()
                opt.step()
                train_loss += loss.item() * State.size(0)
            train_loss /= len(train_set)

            # 验证
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for State, Control, Target in val_loader:
                    y_hat = model(State, Control)
                    val_loss += loss_fn(y_hat, Target).item() * State.size(0)
            val_loss /= len(val_set)

            print(f"Epoch {epoch:02d} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
            mlflow.log_metrics({"train_loss": train_loss, "val_loss": val_loss}, step=epoch)

            # 早停
            if val_loss < best_val_loss - 1e-5:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(model.state_dict(), f"/tmp/best_model.pth")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"触发早停，在 Epoch {epoch} 处结束训练。")
                    break

        # 6. 加载最优模型并注册到 MLflow
        model.load_state_dict(torch.load(f"/tmp/best_model.pth"))
        State_ex, Control_ex, _ = next(iter(train_loader))
        mlflow.pytorch.log_model(
            model, 
            name="model", 
            input_example=(State_ex[:1].cpu(), Control_ex[:1].cpu()),
            serialization_format="pickle"
        )
        print("训练完成，最优模型已保存至 MLflow。")

    # 方便dvc书写json
    with open("reports/model.json", "w") as f:
        json.dump({"run_id":run.info.run_id, "loss": val_loss}, f)

if __name__ == "__main__":
    main()
   