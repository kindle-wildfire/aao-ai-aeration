"""基于溶解氧（DO）的 PID 曝气控制器。

用法见 run_pid.py。
只重写 ControllerEM.get_klas（曝气 KLa 决策），
control_gas_management / 经济性 / 气量管理等沿用 ControllerEM。
"""

from __future__ import annotations

import numpy as np

from bsm2_python.controller_em import ControllerEM
from bsm2_python.gases.gases import BIOGAS, CH4, H2O, O2  # noqa: F401

# BSM2 状态向量索引：SO = 7
SO_IDX = 7


class PIDController(ControllerEM):
    """5 个曝气池独立 DO-PID 控制。

    控制律（每个曝气池 k）：
        e_k    = DO_set - DO_k
        I_k   += e_k * dt                (anti-windup：只在未饱和时累加)
        D_k    = (e_k - e_k_prev) / dt
        u_k    = Kp*e_k + Ki*I_k + Kd*D_k
        KLa_k  = clip(KLa0_k + u_k, 0, KLa_max_k)

    缺氧反应器（KLa0_k == 0）强制 KLa = 0。
    单位：KLa [1/d]，DO [g/m³]，dt [d]，
          Kp [1/d per (g/m³)]，Ki [1/d per (g/m³) per d]。
    """

    def __init__(
        self,
        price_percentile,
        klas_init,
        kla_reduction,
        s_nh_threshold,
        biogas=BIOGAS,      # ← 默认值
        o2=O2,              # ← 默认值
        ch4=CH4,
        *args,
        model=None,
        do_setpoint: float = 2.0,
        kp: float = 200.0,
        ki: float = 1000.0,
        kd: float = 0.0,
        klas_max_factor: float = 2.0,
        **kwargs,
    ):
        super().__init__(
            price_percentile,
            klas_init,
            kla_reduction,
            s_nh_threshold,
            biogas,
            o2,
            ch4,
            *args,
            **kwargs,
        )

        if model is None:
            raise ValueError("PIDController 需要 model=plant，用于读取 DO")
        self.model = model

        # ---- 控制参数 ----
        self.do_setpoint = float(do_setpoint)
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)

        # ---- 基线：独立副本，避免 model.klas[:] = kla 污染 ----
        self.klas_init_baseline = np.array(klas_init, dtype=float, copy=True)
        self.klas_max = np.maximum(
            self.klas_init_baseline * float(klas_max_factor), 1e-6
        )
        self.reactor_mask = self.klas_init_baseline > 0.0

        # ---- PID 内部状态 ----
        n = self.klas_init_baseline.size
        self.integral = np.zeros(n, dtype=float)
        self.prev_error = np.zeros(n, dtype=float)
        self._dt: float | None = None
        self._first_call = True

    # ---------- 工具 ----------

    def _get_dt(self) -> float:
        """仿真步长（单位：天）。优先 model.timestep，回退 simtime 差分。"""
        if self._dt is not None:
            return self._dt

        m = self.model

        if hasattr(m, "timestep"):
            try:
                v = float(getattr(m, "timestep"))
                if v > 0:
                    self._dt = v
                    return v
            except (TypeError, ValueError):
                pass

        simtime = getattr(m, "simtime", None)
        if simtime is not None and len(simtime) >= 2:
            v = float(simtime[1] - simtime[0])
            if v > 0:
                self._dt = v
                return v

        raise RuntimeError("PIDController 无法确定仿真步长 dt")

    def _read_do(self) -> np.ndarray:
        """5 个反应器出口 DO（上一步结束时的值）。"""
        m = self.model
        return np.array(
            [
                m.y_out1[SO_IDX],
                m.y_out2[SO_IDX],
                m.y_out3[SO_IDX],
                m.y_out4[SO_IDX],
                m.y_out5[SO_IDX],
            ],
            dtype=float,
        )

    # ---------- 主接口 ----------

    def get_klas(self, step_simtime: float, s_nh_eff: np.ndarray) -> np.ndarray:
        """返回本步 KLa 数组（长度 5，单位 1/d）。"""
        dt = self._get_dt()

        do = self._read_do()
        error = self.do_setpoint - do  # DO 偏低 → error > 0 → 加曝气

        if self._first_call:
            derivative = np.zeros_like(error)
            self._first_call = False
        else:
            derivative = (error - self.prev_error) / dt
        self.prev_error = error.copy()

        integral_trial = self.integral + error * dt
        u_trial = (
            self.kp * error
            + self.ki * integral_trial
            + self.kd * derivative
        )
        klas_trial = self.klas_init_baseline + u_trial

        below_max = klas_trial < self.klas_max
        above_min = klas_trial > 0.0
        self.integral = np.where(below_max & above_min, integral_trial, self.integral)

        klas = np.clip(klas_trial, 0.0, self.klas_max)
        klas = np.where(self.reactor_mask, klas, 0.0)
        return np.maximum(klas, 0.0)
"""
1 min 步长仿真，跳过 stabilize，记录所有 MPC 需要的量。
"""
import os
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
import src.refactoring.refa_bsm2 as rb
from bsm2_python.gases.gases import BIOGAS, O2, CH4
from bsm2_python.bsm2_olem import SO, SNH, SNO

CSV         = "nb/synthetic_influent_1min.csv"
OUT         = "data/raw/olem_run.csv"
DAYS        = 365
WARMUP_DAYS = 2
KP          = 30.0
KI_15MIN    = 50.0
KD          = 0.0
STEP_MIN    = 1.0


# ============ 1. 长度对齐 ============
def align_lengths(plant, verbose=True):
    n = len(plant.simtime)
    ts = getattr(plant, "timesteps", None)
    if ts is None or len(ts) != n:
        if ts is not None and len(ts) == n - 1:
            new_ts = np.append(ts, ts[-1])
        else:
            new_ts = np.full(n, STEP_MIN / 1440.0)
        plant.timesteps = new_ts
        if verbose:
            print(f"[align] timesteps → {len(new_ts)}")
    plant.timestep_hour = plant.timesteps * 24
    aligned = []
    for name in dir(plant):
        if name.startswith("_") or not name.endswith("_all"):
            continue
        try:
            v = getattr(plant, name)
        except Exception:
            continue
        if isinstance(v, np.ndarray) and v.shape[0] != n:
            setattr(plant, name, np.zeros((n,) + v.shape[1:], dtype=v.dtype))
            aligned.append(name)
    if verbose:
        print(f"[align] simtime={n}, timesteps={len(plant.timesteps)}, "
              f"重建 {len(aligned)} 个 *_all")
    assert len(plant.timesteps) == n


# ============ 2. 记录补丁 ============
def patch_recording(plant):
    n = len(plant.simtime)
    plant.s_nh_eff_all  = np.full(n, np.nan)
    plant.s_o_all       = np.full((n, 5), np.nan)
    plant.s_nh_pool_all = np.full((n, 5), np.nan)
    plant.s_no_pool_all = np.full((n, 5), np.nan)
    original_step = plant.step

    def recorded_step(i):
        original_step(i)
        plant.s_nh_eff_all[i] = plant.y_eff[SNH]
        pools = [plant.y_out1, plant.y_out2, plant.y_out3,
                 plant.y_out4, plant.y_out5]
        for j, y in enumerate(pools):
            plant.s_o_all[i, j]       = y[SO]
            plant.s_nh_pool_all[i, j] = y[SNH]
            plant.s_no_pool_all[i, j] = y[SNO]

    plant.step = recorded_step
    print(f"[patch] 记录数组长度 {n}")


# ============ 3. 构造 ============
def build_plant(data_in):
    t0 = time.time()
    try:
        plant = rb(data_in=data_in, timestep=STEP_MIN / 1440)
        print(f"[build] 直接传参 {time.time()-t0:.2f}s")
    except TypeError:
        tiny = np.zeros((2, 22))
        tiny[1, 0] = STEP_MIN / 1440
        tiny[:, 10], tiny[:, 14], tiny[:, 15] = 30.0, 18446.0, 15.0
        plant = rb(data_in=tiny, timestep=STEP_MIN / 1440)
        plant.data_in = data_in
        t0_, t1_ = float(data_in[0, 0]), float(data_in[-1, 0])
        new_n = int(round((t1_ - t0_) * 1440 / STEP_MIN)) + 1
        plant.simtime = t0_ + np.arange(new_n) * (STEP_MIN / 1440)
        print(f"[build] tiny + rebuild {time.time()-t0:.2f}s")

    align_lengths(plant)
    print(f"[build] simtime={len(plant.simtime)}, "
          f"步长={np.median(np.diff(plant.simtime))*1440:.6f} min")
    return plant


# ============ 4. 控制器 ============
def attach_controller(plant):
    plant.controller = PIDController(
        price_percentile=0.75, klas_init=plant.klas.copy(),
        kla_reduction=0.5, s_nh_threshold=4,
        biogas=BIOGAS, o2=O2, ch4=CH4, model=plant,
        do_setpoint=2.0, kp=KP, ki=KI_15MIN/15.0, kd=KD,
        klas_max_factor=1.5,
    )
    print(f"[ctrl] kp={KP}, ki={KI_15MIN/15.0:.3f}, kd={KD}")


# ============ 5. 跳过 stabilize ============
def simulate_no_stabilize(plant):
    plant.stabilized = True
    n = min(len(plant.simtime), len(plant.timesteps))
    t0 = time.time()
    for i in tqdm(range(n), desc="simulate"):
        plant.step(i)
    elapsed = time.time() - t0
    print(f"[simulate] {n} 步, {elapsed:.1f}s, {n/elapsed:.0f} 步/s")


# ============ 6. 导出全列 ============
def export(plant, out_path, warmup_days=0):
    t_start = plant.simtime[0] + warmup_days
    mask = plant.simtime >= t_start
    print(f"[export] 保留 {mask.sum()} 步（丢前 {warmup_days} 天）")

    df = pd.DataFrame({"time_d": plant.simtime[mask]})

    # 工艺量
    df["s_nh_eff"] = plant.s_nh_eff_all[mask]
    for j in range(5):
        df[f"s_o{j+1}"]  = plant.s_o_all[mask, j]
        df[f"s_nh{j+1}"] = plant.s_nh_pool_all[mask, j]
        df[f"s_no{j+1}"] = plant.s_no_pool_all[mask, j]
        df[f"kla{j+1}"]  = plant.klas_all[mask, j]

    # 能源
    for j in range(plant.chps_electricity_all.shape[1]):
        df[f"chp{j+1}_el_kW"]   = plant.chps_electricity_all[mask, j]
        df[f"chp{j+1}_heat_kW"] = plant.chps_heat_all[mask, j]
    for j in range(plant.boilers_heat_all.shape[1]):
        df[f"boiler{j+1}_heat_kW"] = plant.boilers_heat_all[mask, j]
    df["flare_gas"]   = plant.flare_gas_all[mask, 0]
    df["cooler_heat"] = plant.cooler_cool_all[mask, 0]
    df["biogas_vol"]  = plant.biogas_vol_all[mask, 0]
    df["heat_temp"]   = plant.heat_net_temp_all[mask, 0]
    df["el_price"]    = plant.prices_all[mask, 0]
    df["oci_dyn"]     = plant.oci_all[mask]
    df["iqi"]         = plant.iqi_all[mask]
    df["eqi"]         = plant.eqi_all[mask]

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False, float_format="%.10f")
    print(f"[export] {len(df)} 行 × {df.shape[1]} 列 → {out_path}")
    print(f"[export] 列: {list(df.columns)}")
    return df


# ============ 主流程 ============
if __name__ == "__main__":
    data_in = np.loadtxt(CSV, delimiter=",")
    data_in = data_in[: DAYS * 1440 + 1].copy()
    print(f"[data] {len(data_in)} 行, "
          f"步长 {np.median(np.diff(data_in[:,0]))*1440:.3f} min")

    plant = build_plant(data_in)
    patch_recording(plant)                     # ← 关键：挂记录
    attach_controller(plant)
    simulate_no_stabilize(plant)
    df = export(plant, OUT, warmup_days=WARMUP_DAYS)

    # 自检
    print("\n[check] 核心指标:")
    for c in ["s_nh_eff", "s_o5", "kla3", "kla4", "kla5"]:
        v = df[c]
        print(f"  {c:10s}: min={v.min():8.3f}  "
              f"mean={v.mean():8.3f}  max={v.max():8.3f}  "
              f"nan={v.isna().sum()}")