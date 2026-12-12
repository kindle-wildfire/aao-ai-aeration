from dataclasses import dataclass
import torch.optim as optim
import numpy as np
from bsm2_python.controller_em import ControllerEM
import os
import torch
import joblib
import mlflow
import mlflow.pytorch
from mlflow.models import Model
from collections import deque
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
mlflow.set_tracking_uri("http://127.0.0.1:5000")
max_nf_eff = 4.0  # 出水氨氮控制阈值
col_dic = {
    "State": ["s_nh_eff", "s_o1", "s_nh1", "s_no1", "s_o2", "s_nh2", "s_no2", "s_o3", "s_nh3", "s_no3", "s_o4", "s_nh4", "s_no4", "s_o5", "s_nh5", "s_no5"],
    "Control": ["kla3", "kla4", "kla5"],
    "Disturbance": ["el_price"],
    "Controlled": ["s_nh_eff", "chp1_el_kW", "chp2_el_kW"]
}
state_cols = col_dic["State"] + col_dic["Disturbance"]

@dataclass
class envi:
    y_eff: list
    y_out1: list
    y_out2: list
    y_out3: list
    y_out4: list
    y_out5: list
    klas_all: list
    el_price: list

def get_env(d: dict) -> envi:
    return envi(
        y_eff=d["y_eff"],
        y_out1=d["y_out1"],
        y_out2=d["y_out2"],
        y_out3=d["y_out3"],
        y_out4=d["y_out4"],
        y_out5=d["y_out5"],
        klas_all=d["klas_all"],
        el_price=d["el_price"]
    )

def loss_func(data_real, current_price, max_nf_eff=4.0):
    """
    data_real: (1, h, 3) 反归一化后的真实物理量
    current_price: 真实电价 (float)
    """
    s_nh = data_real[..., 0]                       
    energy = data_real[..., 1] + data_real[..., 2]  # CHP 发电量
    
    # 能耗成本 (如果是发电，这里应该是负成本，用 - 号；如果是耗电则是正)
    # 假设 chp 是发电，发电越多越能抵扣电费，这里用减法
    energy_cost = -(energy * current_price).mean() 
    
    # 水质硬约束：超过 4.0 就重罚
    violation = torch.relu(s_nh - max_nf_eff)      
    quality_penalty = violation.pow(2).mean()
    
    # 软约束：接近 3.6 时轻微预警
    soft_penalty = torch.relu(s_nh - 0.9 * max_nf_eff).pow(2).mean()
    
    # 权重可根据实际情况微调
    return energy_cost + 10.0 * quality_penalty + 1.0 * soft_penalty

class MPCController(ControllerEM):
    def __init__(self, price_percentile, klas_init, kla_reduction, s_nh_threshold, biogas,
                o2, ch4, mlflow_model_url, device, initial_control=[50.0, 50.0, 50.0], eqo=1, *args, **kwargs):
        super().__init__(
            price_percentile=price_percentile,
            klas_init=klas_init,
            kla_reduction=kla_reduction,
            s_nh_threshold=s_nh_threshold,
            biogas=biogas, o2=o2, ch4=ch4,
            *args, **kwargs
        )
        self.device = device
        
        # 1. 从 MLflow 加载模型
        local_path = mlflow.artifacts.download_artifacts(mlflow_model_url)
        meta = Model.load(os.path.join(local_path, "MLmodel"))
        run_id = meta.run_id or mlflow.tracking.MlflowClient().get_logged_model(meta.model_uuid).source_run_id
        params = mlflow.tracking.MlflowClient().get_run(run_id).data.params
        
        self.l = int(params.get("l", 10))
        self.h = int(params.get("h", 10))
        
        self.model = mlflow.pytorch.load_model(local_path).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.eqo = eqo
        
        # 2. 加载本地 Scaler
        self.scaler_X = joblib.load(f"models/data_pro/scaler_X_{params.get("data_version")}.pkl")
        self.scaler_U = joblib.load(f"models/data_pro/scaler_U_{params.get("data_version")}.pkl")
        self.scaler_Y = joblib.load(f"models/data_pro/scaler_Y_{params.get("data_version")}.pkl")
        
        # 将均值/方差转为 Tensor 以便在优化器中计算
        self.u_mean = torch.tensor(self.scaler_U.mean_, dtype=torch.float32, device=self.device)
        self.u_scale = torch.tensor(self.scaler_U.scale_, dtype=torch.float32, device=self.device)
        self.y_mean = torch.tensor(self.scaler_Y.mean_, dtype=torch.float32, device=self.device)
        self.y_scale = torch.tensor(self.scaler_Y.scale_, dtype=torch.float32, device=self.device)
        self.x_mean = torch.tensor(self.scaler_X.mean_, dtype=torch.float32, device=self.device)
        self.x_scale = torch.tensor(self.scaler_X.scale_, dtype=torch.float32, device=self.device)


        # 3. 初始化优化变量 U (必须是 nn.Parameter)
        self.U = torch.nn.Parameter(
            torch.tensor(initial_control, dtype=torch.float32, device= self.device)
            .unsqueeze(0)
            .repeat(self.h, 1)
        )
        
        self.opt = optim.Adam([self.U], lr=0.5)  # 学习率可以稍微调低一点防止震荡
        
        # 4. 初始化历史队列（用 0 填充对应归一化后的均值）
        self.state_history = deque(maxlen=self.l)
        for _ in range(self.l):
            self.state_history.append(
                torch.zeros(17, dtype=torch.float32, device=self.device)
            )



    def get_state(self, env, i):
        state = [
            env.y_eff[9],
            env.y_out1[7], env.y_out1[9], env.y_out1[8],
            env.y_out2[7], env.y_out2[9], env.y_out2[8],
            env.y_out3[7], env.y_out3[9], env.y_out3[8],
            env.y_out4[7], env.y_out4[9], env.y_out4[8],
            env.y_out5[7], env.y_out5[9], env.y_out5[8],
            float(env.el_price[int(i), 0])
        ]

        state_tensor = torch.tensor(
            state,
            dtype=torch.float32,
            device=self.device
        )

        return (state_tensor - self.x_mean) / self.x_scale

    def fit(self, State_scaled):
        # 1. 存入历史队列
        self.state_history.append(State_scaled)
        State_3d = torch.stack(
            list(self.state_history), dim=0
            ).unsqueeze(0)

        # 从归一化状态中还原真实电价 (el_price 是第 17 个特征，索引 16)
        current_price = (
    State_scaled[-1] * self.x_scale[-1] + self.x_mean[-1]
)

        self.model.eval()
        with torch.backends.cudnn.flags(enabled=False):
            for i in range(self.eqo):
                self.opt.zero_grad(set_to_none=True)
                
                # 归一化 U (因为模型是用归一化的 U 训练的)
                U_scaled = (self.U - self.u_mean) / self.u_scale
                U_input = U_scaled.unsqueeze(0)
                
                # 模型预测 (输出是归一化的)
                y_hat_scaled = self.model(State_3d, U_input) 
                
                # 反归一化预测结果，变回真实物理量
                y_hat_real = y_hat_scaled * self.y_scale + self.y_mean
                
                # 使用真实物理量计算 Loss
                loss_re = loss_func(y_hat_real, current_price)
                
                loss_re.backward()
                self.opt.step()

                # 强制物理限制（KLa 不能断电，也不能无限大）
                with torch.no_grad():
                    self.U.clamp_(min=10.0, max=360.0)
                    
        self.model.eval()
        return self.U.detach()

    def get_klas(self, step_simtime, data):
        # BSM2 内部调用（传入 float），直接返回优化后的 U
        if not isinstance(data, dict):
            return [0.0, 0.0] + self.U[0].detach().cpu().tolist()

        env = get_env(data)
        state_scaled = self.get_state(env, step_simtime)
        self.fit(state_scaled)
        with torch.no_grad():
            new_u = torch.roll(self.U, shifts=-1, dims=0)
            new_u[-1] = 1.0
            result = self.U[0]
            self.U.copy_(new_u)
        # 返回 5 个反应池的 KLa，其中前两个固定为 0
        return [0.0, 0.0] + result.detach().cpu().tolist()

    
class MPCDeployment():
    def __init__(self, mlflow_model_url, device, initial_control=[50.0, 50.0, 50.0], eqo=1, *args, **kwargs):
        self.device = device

        local_path = mlflow.artifacts.download_artifacts(mlflow_model_url)
        meta = Model.load(os.path.join(local_path, "MLmodel"))
        run_id = meta.run_id or mlflow.tracking.MlflowClient().get_logged_model(meta.model_uuid).source_run_id
        params = mlflow.tracking.MlflowClient().get_run(run_id).data.params
        
        self.l = int(params.get("l", 10))
        self.h = int(params.get("h", 10))
        
        self.model = mlflow.pytorch.load_model(local_path).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.eqo = eqo
        
        # 2. 加载本地 Scaler
        self.scaler_X = joblib.load(f"models/data_pro/scaler_X_{params.get("data_version")}.pkl")
        self.scaler_U = joblib.load(f"models/data_pro/scaler_U_{params.get("data_version")}.pkl")
        self.scaler_Y = joblib.load(f"models/data_pro/scaler_Y_{params.get("data_version")}.pkl")
        
        # 将均值/方差转为 Tensor 以便在优化器中计算
        self.u_mean = torch.tensor(self.scaler_U.mean_, dtype=torch.float32, device=self.device)
        self.u_scale = torch.tensor(self.scaler_U.scale_, dtype=torch.float32, device=self.device)
        self.y_mean = torch.tensor(self.scaler_Y.mean_, dtype=torch.float32, device=self.device)
        self.y_scale = torch.tensor(self.scaler_Y.scale_, dtype=torch.float32, device=self.device)
        self.x_mean = torch.tensor(self.scaler_X.mean_, dtype=torch.float32, device=self.device)
        self.x_scale = torch.tensor(self.scaler_X.scale_, dtype=torch.float32, device=self.device)


        # 3. 初始化优化变量 U (必须是 nn.Parameter)
        self.U = torch.nn.Parameter(
            torch.tensor(initial_control, dtype=torch.float32, device=self.device)
            .unsqueeze(0)
            .repeat(self.h, 1)
        )

        self.opt = optim.Adam([self.U], lr=0.5)  # 学习率可以稍微调低一点防止震荡
        
        # 4. 初始化历史队列（用 0 填充对应归一化后的均值）
        self.state_history = deque(maxlen=self.l)
        for _ in range(self.l):
            self.state_history.append(
                torch.zeros(17, dtype=torch.float32, device=self.device)
            )

    def fit(self, State_scaled):
            # 1. 存入历史队列
            self.state_history.append(State_scaled)
            State_3d = torch.stack(
                list(self.state_history), dim=0
                ).unsqueeze(0)
    
            # 从归一化状态中还原真实电价 (el_price 是第 17 个特征，索引 16)
            current_price = (
        State_scaled[-1] * self.x_scale[-1] + self.x_mean[-1]
    )
    
            self.model.eval()
            self.opt.state.clear() 
            with torch.backends.cudnn.flags(enabled=False):   
                for i in range(self.eqo):
                    self.opt.zero_grad(set_to_none=True)
                    U_scaled = (self.U - self.u_mean) / self.u_scale
                    U_input = U_scaled.unsqueeze(0)
                    
                    # 模型预测 (输出是归一化的)
                    y_hat_scaled = self.model(State_3d, U_input) 
                    
                    # 反归一化预测结果，变回真实物理量
                    y_hat_real = y_hat_scaled * self.y_scale + self.y_mean
                    
                    # 使用真实物理量计算 Loss
                    loss_re = loss_func(y_hat_real, current_price)
                    
                    loss_re.backward()
                    self.opt.step()
    
                    # 强制物理限制（KLa 不能断电，也不能无限大）
                    with torch.no_grad():
                        self.U.clamp_(min=10.0, max=360.0)      
            self.model.eval()
            return self.U.detach()
    def get_state(self, data):
            state = [data[c] for c in state_cols]
    
            state_tensor = torch.tensor(
                state,
                dtype=torch.float32,
                device=self.device
            )
    
            return (state_tensor - self.x_mean) / self.x_scale
    def get_klas(self, data):
        # BSM2 内部调用（传入 float），直接返回优化后的 U
        if not isinstance(data, dict):
            return [0.0, 0.0] + self.U[0].detach().cpu().tolist()
        stata = self.get_state(data)
        self.fit(stata)
        with torch.no_grad():
            new_u = torch.roll(self.U, shifts=-1, dims=0)
            new_u[-1] = 1.0
            result = self.U[0]
            self.U.copy_(new_u)
        
        # 返回 5 个反应池的 KLa，其中前两个固定为 0
        return [0.0, 0.0] + result.detach().cpu().tolist()