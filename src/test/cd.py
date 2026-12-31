import math
import random
import tomllib
import requests 
with open("config.toml", "rb") as f:
    cfg = tomllib.load(f)
BASE_URL = "http://localhost:8000"
TIMEOUT = 10
def check_health():
    response = requests.get(f"{BASE_URL}/health", timeout=TIMEOUT)
    assert response.json()["health"] == "ok"

def check_readiness():
    response = requests.get(f"{BASE_URL}/ready", timeout=TIMEOUT)
    assert response.json()["ready"] == "ready"

def check_prediction():
    REQUIRED = cfg["app"]["REQUIRED"]
    dic_test = {}
    for i in REQUIRED:
        dic_test[i] = random.randint(1, 100)
    response = requests.get(f"{BASE_URL}/predict", timeout=TIMEOUT, json=dic_test)
    assert response is not None, "response not have response"
    values = (
        response
        if isinstance(response, list)
        else [response]
    )

    assert all(
        math.isfinite(float(x))
        for x in values
    )


def main():
    checks = [
        ("Health", check_health),
        ("Readiness", check_readiness),
        ("Prediction", check_prediction),
    ]

    for name, check in checks:
        try:
            check()
            print(f"[PASS] {name}")

        except Exception as exc:
            print(f"[FAIL] {name}: {exc}")
            return 1

    print("Deployment verification passed.")
    return 0