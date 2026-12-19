from pathlib import Path
import time, threading, sqlite3, tomllib
import torch
from fastapi import FastAPI, HTTPException
from rich.console import Console
from controller.mpc_deployment import MPCDeployment

console = Console()
def info(m): console.print(f"[blue][INFO][/blue] {m}")
def warn(m): console.print(f"[yellow][WARN][/yellow] {m}")

# 用 __file__ 定位配置，避免依赖 cwd
BASE = Path(__file__).resolve().parent
with open(BASE.parent / "config.toml", "rb") as f:
    cfg = tomllib.load(f)

ALIAS  = cfg["app"]["ALIAS"]
DEVICE = torch.device(cfg["DEVICE"])
DB_PATH = BASE.parent / cfg["app"]["PATH"]
NH_LIMIT = cfg["app"].get("NH_EFF_LIMIT", 4.0)

_lock = threading.Lock()
con = sqlite3.connect(DB_PATH, check_same_thread=False)
con.execute("PRAGMA journal_mode=WAL")
cur = con.cursor()
cur.execute("""
CREATE TABLE IF NOT EXISTS stocks (
    s_nh_eff REAL, s_o1 REAL, s_nh1 REAL, s_no1 REAL,
    s_o2 REAL, s_nh2 REAL, s_no2 REAL,
    s_o3 REAL, s_nh3 REAL, s_no3 REAL,
    s_o4 REAL, s_nh4 REAL, s_no4 REAL,
    s_o5 REAL, s_nh5 REAL, s_no5 REAL,
    kla1 REAL, kla2 REAL, kla3 REAL, kla4 REAL, kla5 REAL,
    el_price REAL, chp1_el_kW REAL, chp2_el_kW REAL,
    event_timestamp REAL
)
""")
con.commit()

INSERT_SQL = """
INSERT INTO stocks (s_nh_eff,s_o1,s_nh1,s_no1,s_o2,s_nh2,s_no2,
                    s_o3,s_nh3,s_no3,s_o4,s_nh4,s_no4,
                    s_o5,s_nh5,s_no5,
                    kla1,kla2,kla3,kla4,kla5,
                    el_price,chp1_el_kW,chp2_el_kW,event_timestamp)
VALUES (:s_nh_eff,:s_o1,:s_nh1,:s_no1,:s_o2,:s_nh2,:s_no2,
        :s_o3,:s_nh3,:s_no3,:s_o4,:s_nh4,:s_no4,
        :s_o5,:s_nh5,:s_no5,
        :kla1,:kla2,:kla3,:kla4,:kla5,
        :el_price,:chp1_el_kW,:chp2_el_kW,:event_timestamp)
"""

REQUIRED = {"s_nh_eff","s_o1","s_nh1","s_no1","s_o2","s_nh2","s_no2",
            "s_o3","s_nh3","s_no3","s_o4","s_nh4","s_no4",
            "s_o5","s_nh5","s_no5",
            "el_price","chp1_el_kW","chp2_el_kW"}

# 启动时等待 MLflow 就绪
controller = None
for attempt in range(30):
    try:
        controller = MPCDeployment(ALIAS, device=DEVICE, eqo=10)
        info(f"MLflow 模型加载成功 (attempt {attempt+1})")
        break
    except Exception as e:
        warn(f"等待 MLflow/模型就绪: {e}")
        time.sleep(2)
if controller is None:
    raise RuntimeError("无法加载 MPC 模型，放弃启动")

app = FastAPI()

@app.post("/predict")
def predict(data: dict):
    missing = REQUIRED - data.keys()
    if missing:
        raise HTTPException(400, f"缺少字段: {sorted(missing)}")

    try:
        result = controller.get_klas(data)          # 返回 3 个 kla 值
    except Exception as e:
        warn(f"MPC 推理失败: {e}")
        raise HTTPException(500, "controller error")

    kla_row = {"kla1": 0.0, "kla2": 0.0,
               "kla3": float(result[0]),
               "kla4": float(result[1]),
               "kla5": float(result[2])}

    if data["s_nh_eff"] <= NH_LIMIT:
        info(f"水质 OK: {data} → kla={kla_row}")
    else:
        warn(f"氨氮超标: nh_eff={data['s_nh_eff']} → kla={kla_row}")

    row = {**kla_row, **data, "event_timestamp": time.time()}
    with _lock:                                     # 串行写库
        cur.execute(INSERT_SQL, row)
        con.commit()

    return kla_row

@app.get("/health")
def health():
    return {"status": "ok"}