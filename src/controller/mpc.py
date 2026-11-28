from dataclasses import dataclass
from typing import TypedDict
import torch.optim as optim
import numpy as np
from bsm2_python.controller_em import ControllerEM
import os
import torch
import mlflow.pytorch
from mlflow.models import Model
from bsm2_python.gases.gases import BIOGAS, CH4, H2O, O2

SI, SS, XI, XS, XBH, XBA, XP, SO, SNO, SNH, SND, XND, SALK, TSS, Q, TEMP, SD1, SD2, SD3, XD4, XD5 = np.arange(21)
import mlflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
max_nf_eff = 150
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

def loss(data, max_nf_eff=max_nf_eff):
    # data: (1, h, 3) = [s_nh_eff, chp1_el_kW, chp2_el_kW]
    s_nh   = data[..., 0]                       # (1, h)
    energy = data[..., 1] + data[..., 2]        # (1, h) 总电功率

    # ① 能耗成本：电价已在外面乘，或这里用归一化
    energy_cost = energy.mean()

    # ② 水质硬约束：超标才罚，达标不罚
    violation = torch.relu(s_nh - max_nf_eff)      # 超标量
    quality_penalty = violation.pow(2).mean()

    # ③ 软约束（可选）：接近阈值时轻微加罚，避免贴着边界跑
    soft = torch.relu(s_nh - 0.9 * max_nf_eff).pow(2).mean()

    return energy_cost + 10.0 * quality_penalty + 1.0 * soft

class MPCController(ControllerEM):
    def __init__(self,price_percentile,klas_init,kla_reduction,s_nh_threshold,biogas,
                o2,ch4,mlflow_model_url,device,loss=loss,initial_control=[1,1,1],eqo = 1,*args,**kwargs):
        local_path = mlflow.artifacts.download_artifacts(mlflow_model_url)
        self.device = device
        # 2) 从本地 MLmodel 拿 run_id（MLmodel 里就有 run_id / model_uuid 字段）
        meta = Model.load(os.path.join(local_path, "MLmodel"))
        run_id = meta.run_id or mlflow.tracking.MlflowClient().get_logged_model(meta.model_uuid).source_run_id

        # 3) 从 run 拿 l/h
        params = mlflow.tracking.MlflowClient().get_run(run_id).data.params
        self.l = int(params.get("l", 10))
        self.h = int(params.get("h", 10))

        # 4) 从本地路径加载模型（避免二次下载）
        self.model = mlflow.pytorch.load_model(local_path).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.eqo = eqo
        self.U =  torch.tensor(
            initial_control,
            dtype=torch.float32
            ).to(self.device)
        self.U.requires_grad = True 
        self.opt = optim.Adam([self.U], lr=1e-3)
        self.loss = loss 
        super().__init__(
                    price_percentile,
                    klas_init,
                    kla_reduction,
                    s_nh_threshold,
                    biogas,
                    o2,
                    ch4,
                    *args,
                    **kwargs
                )


    def get_state(self, env, i):
        """
        从 BSM2 仿真环境提取当前状态。

        Returns:
            State: (19,)
        """

        # 生化过程状态
        state = [
            env.y_eff[9],  # s_nh_eff

            env.y_out1[7], env.y_out1[9], env.y_out1[8],
            env.y_out2[7], env.y_out2[9], env.y_out2[8],
            env.y_out3[7], env.y_out3[9], env.y_out3[8],
            env.y_out4[7], env.y_out4[9], env.y_out4[8],
            env.y_out5[7], env.y_out5[9], env.y_out5[8],
            float(env.el_price[i,0])
        ]
        return torch.tensor(
            np.asarray(state, dtype=np.float32),
            dtype=torch.float32,
            device=self.device
        )

        
    def fit(self, State):
        # State: (17,) numpy/list
        State = torch.as_tensor(State, dtype=torch.float32, device=self.device) \
                    .reshape(1, 1, -1).expand(1, self.l, -1)     # (1, l, 17)
        with torch.backends.cudnn.flags(enabled=False):
            for i in range(self.eqo):
                self.opt.zero_grad(set_to_none=True)                   # 用 __init__ 建好的 opt
                U = self.U.reshape(1, 1, -1).expand(1, self.h, -1)     # 局部变量，不改 self.U
                y_hat  = self.model(State, U)                          # (1, h, 3)
                loss_re = self.loss(y_hat)                             # 标量 tensor
                loss_re.backward()
                self.opt.step()

            return self.U.detach()
    def get_klas(self, step_simtime, data):
        if not isinstance(data, dict):
            return [0.0, 0.0] + self.U.detach().cpu().clamp(min=0.0).tolist()

        env = get_env(data)
        state = self.get_state(env, step_simtime)
        self.fit(state)
        return [0.0, 0.0] + self.U.detach().cpu().clamp(min=0.0).tolist()


