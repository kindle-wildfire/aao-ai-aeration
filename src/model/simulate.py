import json
from turtle import back
import torch
import src.controller.mpc_train as mpc_train
import src.refactoring.refa_bsm2 as refa_bsm2
import numpy as np
from bsm2_python.gases.gases import BIOGAS, O2, CH4
import os
import tomllib
import yaml
path_name = os.path.dirname(__file__)
with open("config.toml", "rb") as f:
    cfg = tomllib.load(f)
torch.autograd.set_detect_anomaly(True)
os.environ["NO_PROXY"] = "127.0.0.1,localhost"
os.environ["no_proxy"] = "127.0.0.1,localhost"
with open("reports/registered_version.json") as f:
    ml_inif = json.load(f)
plant_id = ml_inif["run_id"]
simulate_data_path = cfg["simulate_data_path"]

class test_bsm2(refa_bsm2):
    def __init__(
            self,
            data_in: np.ndarray | str | None = None,
            timestep: float | None = None,
            endtime: float | None = None,
            evaltime: int | np.ndarray | None = None,
            data_out: str | None = None,
            *,
            tempmodel: bool = False,
            activate: bool = False,
        ):
        super().__init__(
                    data_in=data_in,timestep=timestep,endtime=endtime,evaltime=evaltime,
                    tempmodel=tempmodel,activate=activate,data_out=data_out,)

    def _update_klas(self, i: int) -> None:
        data = {
            "y_eff":self.y_eff,
            "y_out1":self.y_out1,
            "y_out2":self.y_out2,
            "y_out3":self.y_out3,
            "y_out4":self.y_out4,
            "y_out5":self.y_out5,
            "klas_all":self.klas_all,
            "el_price":self.prices_all
        }

        kla = self.controller.get_klas(i, data)
        self.klas = kla


print("simulate init")
device = torch.device("cuda:0")
bsm = test_bsm2()
bsm.controller = mpc_train.MPCController(price_percentile=0.75, klas_init=[0, 0, 1, 1, 1],
        kla_reduction=0.5, s_nh_threshold=4,
        biogas=BIOGAS, o2=O2, ch4=CH4, device=device, mlflow_model_url="models:/aao_model/latest")
n_steps = len(bsm.simtime)
price_len = len(bsm.controller.electricity_prices)
if simulate_data_path != "None":
    bsm.data_in = simulate_data_path
    with open(simulate_data_path + ".dvc") as f:
        metadata = yaml.safe_load(f)["outs"][-1]["md5"]
else:
    simulate_data_path = "0"
    print("simulate init final")
def main():
    if price_len < n_steps:
        print(f"检测到电价越界：仿真长度 {n_steps}，电价长度 {price_len}，正在自动延拓...")
        # 1. 把电价循环平铺，强行拉长到匹配仿真步数
        reps = int(np.ceil(n_steps / price_len))
        bsm.controller.electricity_prices = np.tile(bsm.controller.electricity_prices, reps)[:n_steps]
        
        # 2. 重新生成价格时间戳（保证和仿真时间完全对齐）
        # 原电价如果是 15min 一个点，步长就是 15/1440 天
        dt = 15.0 / 1440.0
        bsm.controller.price_times = np.arange(n_steps) * dt
        print("电价延拓完成！")

    print("simulate start")
    bsm.simulate()
    print("simulate final")
    performance = bsm.get_final_performance()

    print("wit json")
    import pandas as pd
    simulation_df = pd.DataFrame({
        "s_nh_eff": bsm.s_nh_eff_all,

        "s_o1": bsm.y_out1_all[:, 7],
        "s_nh1": bsm.y_out1_all[:, 9],
        "s_no1": bsm.y_out1_all[:, 8],

        "s_o2": bsm.y_out2_all[:, 7],
        "s_nh2": bsm.y_out2_all[:, 9],
        "s_no2": bsm.y_out2_all[:, 8],

        "s_o3": bsm.y_out3_all[:, 7],
        "s_nh3": bsm.y_out3_all[:, 9],
        "s_no3": bsm.y_out3_all[:, 8],

        "s_o4": bsm.y_out4_all[:, 7],
        "s_nh4": bsm.y_out4_all[:, 9],
        "s_no4": bsm.y_out4_all[:, 8],

        "s_o5": bsm.y_out5_all[:, 7],
        "s_nh5": bsm.y_out5_all[:, 9],
        "s_no5": bsm.y_out5_all[:, 8],
        "kla1":0,
        "kla2":0,
        "kla3": bsm.klas_all[:, 2],
        "kla4": bsm.klas_all[:, 3],
        "kla5": bsm.klas_all[:, 4],

        "el_price": bsm.prices_all[:, 0],

        "chp1_el_kW": bsm.chps_electricity_all[:, 0],
        "chp2_el_kW": bsm.chps_electricity_all[:, 1],

        "event_timestamp": bsm.simtime,
        "plant_id": plant_id,
    })

    simulation_df.to_csv(
        f"data/pending/simulation_data_{plant_id}.csv",
        index=False
    )

    performance_dict = {
        "simulate_data_version":metadata,
        "iqi": performance[0],
        "eqi": performance[1],
        "total_sludge_prod": performance[2],
        "total_tss_mass": performance[3],
        "carbon_mass": performance[4],
        "ch4_prod": performance[5],
        "h2_prod": performance[6],
        "co2_prod": performance[7],
        "gas_prod": performance[8],
        "heat_demand": performance[9],
        "mixing_energy": performance[10],
        "pumping_energy": performance[11],
        "aeration_energy": performance[12],
        "oci": performance[13],
    }

    with open("reports/simulate.json", "w") as f:
        json.dump(performance_dict, f)
    print("wit json fin")

if __name__ == "__main__":
    main()