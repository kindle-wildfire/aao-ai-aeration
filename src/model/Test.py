import torch

import src.controller.mpc as mpc
import src.refactoring.refa_bsm2 as refa_bsm2
import numpy as np
from bsm2_python.gases.gases import BIOGAS, O2, CH4
import torch.optim.adam as adam
import torch.nn as nn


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
device = torch.device("cuda:0")
bsm = test_bsm2()
bsm.controller = mpc.MPCController(price_percentile=0.75, klas_init=[0, 0, 1, 1, 1],
        kla_reduction=0.5, s_nh_threshold=4,
        biogas=BIOGAS, o2=O2, ch4=CH4, device=device, mlflow_model_url="models:/aao_model/latest")
bsm.simulate()