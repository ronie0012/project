import os
import threading
import time
from datetime import datetime

from flask import Flask, jsonify, render_template
from flask_cors import CORS

from live_monitor import (
    DEFAULT_COINS,
    analyze_coin,
    load_trained_models,
)


app = Flask(__name__)
CORS(app)

SCAN_INTERVAL_SECONDS = max(15, int(os.getenv("SCAN_INTERVAL_SECONDS", "60")))
COIN_PAUSE_SECONDS = float(os.getenv("COIN_PAUSE_SECONDS", "0.35"))

state_lock = threading.Lock()
scanner_lock = threading.Lock()
scanner_thread = None
models = None

latest_results = {
    "last_updated": None,
    "status": "initializing",
    "scan_interval_seconds": SCAN_INTERVAL_SECONDS,
    "scan_count": 0,
    "is_scanning": False,
    "error_message": None,
    "results": [],
    "summary": {
        "alerts": 0,
        "elevated": 0,
        "normal": 0,
        "total": 0,
    },
}


def now_string():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def to_builtin(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass

    if isinstance(value, dict):
        return {key: to_builtin(val) for key, val in value.items()}

    if isinstance(value, (list, tuple)):
        return [to_builtin(item) for item in value]

    if hasattr(value, "strftime"):
        try:
            return value.strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            pass

    return str(value)


def serialize_result(result):
    serialized = to_builtin(result)
    for key in (
        "current_price",
        "price_change_24h",
        "volume_ratio",
        "rsi",
        "ensemble_score",
        "if_score",
        "ae_score",
        "rf_score",
    ):
        value = serialized.get(key)
        serialized[key] = None if value is None else float(value)

    for key in ("ensemble_pred", "if_pred", "ae_pred", "rf_pred", "alerts_in_window"):
        value = serialized.get(key)
        serialized[key] = 0 if value is None else int(value)

    return serialized


def compute_summary(results):
    alerts = sum(1 for item in results if item["ensemble_score"] >= 0.5)
    elevated = sum(1 for item in results if 0.3 <= item["ensemble_score"] < 0.5)
    normal = sum(1 for item in results if item["ensemble_score"] < 0.3)
    return {
        "alerts": alerts,
        "elevated": elevated,
        "normal": normal,
        "total": len(results),
    }


def update_state(**changes):
    with state_lock:
        latest_results.update(changes)


def snapshot_state():
    with state_lock:
        return {
            "last_updated": latest_results["last_updated"],
            "status": latest_results["status"],
            "scan_interval_seconds": latest_results["scan_interval_seconds"],
            "scan_count": latest_results["scan_count"],
            "is_scanning": latest_results["is_scanning"],
            "error_message": latest_results["error_message"],
            "results": [dict(item) for item in latest_results["results"]],
            "summary": dict(latest_results["summary"]),
        }


def next_scan_count():
    with state_lock:
        latest_results["scan_count"] += 1
        return latest_results["scan_count"]


def run_scan_cycle():
    current_results = []
    for ticker in DEFAULT_COINS:
        result = analyze_coin(ticker, models)
        if result:
            current_results.append(serialize_result(result))
        time.sleep(COIN_PAUSE_SECONDS)

    current_results.sort(key=lambda item: item["ensemble_score"], reverse=True)
    return current_results


def background_scan_loop():
    global models

    try:
        models = load_trained_models()
    except Exception as exc:
        update_state(
            status="error",
            is_scanning=False,
            error_message=str(exc),
        )
        return

    update_state(status="running", error_message=None)

    while True:
        cycle_started = time.time()
        update_state(status="scanning", is_scanning=True, error_message=None)

        try:
            results = run_scan_cycle()
            update_state(
                results=results,
                last_updated=now_string(),
                summary=compute_summary(results),
                scan_count=next_scan_count(),
                status="running",
                is_scanning=False,
                error_message=None,
            )
        except Exception as exc:
            update_state(
                status="error",
                is_scanning=False,
                error_message=str(exc),
            )

        elapsed = time.time() - cycle_started
        sleep_time = max(5, SCAN_INTERVAL_SECONDS - elapsed)
        time.sleep(sleep_time)


def ensure_scanner_running():
    global scanner_thread

    with scanner_lock:
        if scanner_thread and scanner_thread.is_alive():
            return

        scanner_thread = threading.Thread(
            target=background_scan_loop,
            name="live-monitor-scanner",
            daemon=True,
        )
        scanner_thread.start()


@app.route("/")
def index():
    ensure_scanner_running()
    return render_template("index.html")


@app.route("/api/scan")
@app.route("/api/data")
def get_data():
    ensure_scanner_running()
    return jsonify(snapshot_state())


if __name__ == "__main__":
    ensure_scanner_running()
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)
