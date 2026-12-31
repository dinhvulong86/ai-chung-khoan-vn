import streamlit as st
import v10_07_11_core as v10_core
import v11_digital_twin as v11_twin
import pandas as pd
import numpy as np
import requests    
import yfinance as yf
from datetime import datetime, timedelta, timezone
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import accuracy_score, brier_score_loss, precision_score
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from concurrent.futures import ThreadPoolExecutor, as_completed
import xml.etree.ElementTree as ET
import random
import json
import base64
import io


# V10.0.7–V10.0.11 governed core integration
from v10_07_11_core import (
    BUILD as V10_BUILD, parse_timestamp as v10_parse_timestamp,
    validate_prediction_timestamps as v10_validate_prediction_timestamps,
    horizon_probability as v10_horizon_probability, master_gate as v10_master_gate,
    walk_forward_top15 as v10_walk_forward_top15, calibration_5_bands as v10_calibration_5_bands,
    snapshot_contract as v10_snapshot_contract, paper_transition as v10_paper_transition,
    decision_audit as v10_decision_audit, release_acceptance as v10_release_acceptance,
    brier_by_horizon as v10_brier_by_horizon,
    exchange_as_of as v10_exchange_as_of, price_band_pct as v10_price_band_pct,
    geopolitical_risk_score as v10_geopolitical_risk_score,
    unified_decision_gate as v10_unified_decision_gate,
    exchange_continuity as v10_exchange_continuity,
    historical_price_band as v10_historical_price_band,
    normalize_paper_order as v10_normalize_paper_order,
    paper_order_transition as v10_paper_order_transition,
    paper_nav_audit as v10_paper_nav_audit,
    verify_geopolitical_events as v10_verify_geopolitical_events,
    decision_audit_strict as v10_decision_audit_strict,
    ledger_integrity_audit as v10_ledger_integrity_audit,
    drift_monitor as v10_drift_monitor,
    eod_reconciliation as v10_eod_reconciliation,
    ApiCircuitBreaker as V10ApiCircuitBreaker,
    github_retry_plan as v10_github_retry_plan
)

# Single version source: imported from the governed core before any helper uses it.
MODEL_VERSION = V10_BUILD
V10_API_BREAKER = V10ApiCircuitBreaker(threshold=3, cooldown_seconds=300)

# ================= V10.0.8 INTEGRATED ENGINE LAYER =================
# Pure helpers are deliberately isolated so they can be unit-tested without Streamlit UI.

import uuid
import hashlib
from datetime import date

LEDGER_FINAL_STATES_V108 = {
    "WIN", "LOSS", "NO_VALID_PRICE", "LEGACY_INCOMPLETE",
    "INVALID_COST_DATA", "EXPIRED_NO_DATA", "CLOSED_CORPORATE_ACTION", "INVALID_DATE"
}
LEDGER_RETRY_STATES_V108 = {"NO_VOLUME_DATA", "BAR_NOT_YET_AVAILABLE", "EVALUATION_PENDING"}

def v108_create_prediction_id() -> str:
    return str(uuid.uuid4())

def v108_cost_bucket(roundtrip_cost_pct: float) -> str:
    value = round(float(roundtrip_cost_pct), 4)
    return f"COST_{value:.4f}"

def v108_dedupe_key(data_timestamp, symbol, horizon, roundtrip_cost_pct, model_version) -> str:
    parts = [
        str(data_timestamp or "").strip()[:10],
        str(symbol or "").strip().upper(),
        str(horizon or "").strip().upper(),
        v108_cost_bucket(roundtrip_cost_pct),
        str(model_version or "").strip()
    ]
    if not all(parts):
        raise ValueError("Không thể tạo Dedupe_Key khi thiếu trường bắt buộc.")
    return "|".join(parts)

def v108_prepare_ledger_record(record: dict) -> dict:
    """Add immutable identity/audit fields without rewriting historical cost values."""
    row = dict(record or {})
    row.setdefault("Prediction_ID", v108_create_prediction_id())
    row.setdefault("Retry_Count", 0)
    row.setdefault("Last_Retry_Timestamp", "")
    row.setdefault("Outcome", "PENDING")
    cost = row.get("roundtrip_cost_pct")
    if cost not in (None, "") and pd.notna(cost):
        row.setdefault("Cost_Bucket", v108_cost_bucket(float(str(cost).replace("%", ""))))
        row.setdefault("Dedupe_Key", v108_dedupe_key(
            row.get("Data_Timestamp"), row.get("Mã CP", row.get("Symbol")),
            row.get("Khung", row.get("Horizon")), float(str(cost).replace("%", "")),
            row.get("Model_Version", MODEL_VERSION)
        ))
    return row

def v108_pending_trading_age(data_timestamp, now=None) -> int:
    """Count elapsed sessions with the app's VN holiday calendar; unknown age fails closed."""
    try:
        start = pd.to_datetime(str(data_timestamp)[:10], errors="raise").date()
        end = (now or datetime.now()).date()
        if end <= start: return 0
        days = pd.date_range(start=start + timedelta(days=1), end=end, freq="D")
        return sum(1 for ts in days if is_vn_trading_day(ts.date()))
    except Exception:
        return -1

def v108_retry_transition(record: dict, now=None, max_retries=3, expiry_trading_days=10) -> dict:
    """Pure retry-state transition. Caller supplies trading-day age."""
    row = dict(record or {})
    state = str(row.get("Outcome", "PENDING")).upper()
    if state in LEDGER_FINAL_STATES_V108:
        return row
    if state in {"NO_VALID_PRICE", "SYMBOL_HALTED_OR_DELISTED"}:
        row["Outcome"] = "NO_VALID_PRICE" if state == "NO_VALID_PRICE" else "CLOSED_CORPORATE_ACTION"
        return row
    age_raw = row.get("Pending_Trading_Days", 0)
    try:
        age = int(age_raw) if age_raw not in (None, "") else 0
    except (TypeError, ValueError):
        age = -1
    if age < 0:
        row["Outcome"] = "INVALID_DATE"
        row["Retry_Error"] = "PENDING_AGE_COULD_NOT_BE_CALCULATED"
        return row
    retry_count = int(row.get("Retry_Count") or 0)
    row["Retry_Count"] = retry_count + 1
    row["Last_Retry_Timestamp"] = (now or datetime.now(timezone.utc)).isoformat()
    if age >= expiry_trading_days or row["Retry_Count"] > max_retries:
        row["Outcome"] = "EXPIRED_NO_DATA"
    else:
        row["Outcome"] = "EVALUATION_PENDING"
    return row

def v108_deterministic_top_k(df, score_col="prob", secondary_col="Mom_Quality",
                             liquidity_col="GTGD TB20 (Tỷ)", symbol_col="Symbol",
                             fraction=0.15, min_samples=10):
    """Strict Top-k; ties: Score -> Mom_Quality -> liquidity -> Symbol."""
    if df is None or len(df) == 0:
        return df.copy() if isinstance(df, pd.DataFrame) else pd.DataFrame()
    out = df.copy()
    n = len(out)
    if n < int(min_samples):
        out["Ranking_Status"] = "INSUFFICIENT_REGIME_SAMPLE"
        return out.iloc[0:0].copy()
    for col in (score_col, secondary_col, liquidity_col, symbol_col):
        if col not in out.columns:
            out[col] = "" if col == symbol_col else -np.inf
    for col in (score_col, secondary_col, liquidity_col):
        out[col] = pd.to_numeric(out[col], errors="coerce").replace([np.inf], np.nan).fillna(-np.inf)
    out[symbol_col] = out[symbol_col].astype(str).str.strip().str.upper()
    out = out.sort_values(
        [score_col, secondary_col, liquidity_col, symbol_col],
        ascending=[False, False, False, True], kind="mergesort"
    )
    k = max(1, int(np.floor(float(fraction) * n)))
    return out.head(k).copy()

def v108_fibonacci_levels(swing_low: float, swing_high: float) -> dict:
    lo, hi = float(swing_low), float(swing_high)
    if not np.isfinite(lo) or not np.isfinite(hi) or lo <= 0 or hi <= lo:
        return {}
    span = hi - lo
    return {
        "fib_0.236": hi - span * 0.236,
        "fib_0.382": hi - span * 0.382,
        "fib_0.500": hi - span * 0.500,
        "fib_0.618": hi - span * 0.618,
        "fib_0.786": hi - span * 0.786,
        "fib_ext_1.272": lo + span * 1.272,
        "fib_ext_1.618": lo + span * 1.618,
    }

def v108_session_bar_close_state(now_vn=None, data_timestamp=None):
    """Return whether the daily bar can be treated as closed; never infer from RT payload presence."""
    try:
        now_local = now_vn or (datetime.now(timezone.utc) + timedelta(hours=7)).replace(tzinfo=None)
        if getattr(now_local, "tzinfo", None) is not None:
            now_local = now_local.replace(tzinfo=None)
        minute_of_day = int(now_local.hour) * 60 + int(now_local.minute)
        is_weekday = int(now_local.weekday()) < 5
        # During the regular weekday session (including lunch break), today's daily bar is provisional.
        if is_weekday and 540 <= minute_of_day < 900:
            return {"bar_close_lock": False, "state": "INTRADAY_PROVISIONAL"}
        # Outside the session, accept only the most recent expected VN trading date.
        # This prevents an old provider bar from being treated as a fresh closed session.
        if data_timestamp is None:
            return {"bar_close_lock": False, "state": "STALE_OR_UNVERIFIED"}
        dt_bar = pd.to_datetime(data_timestamp, errors="coerce")
        if pd.isna(dt_bar):
            return {"bar_close_lock": False, "state": "STALE_OR_UNVERIFIED"}
        expected_date = get_last_vn_trading_date(now_local)
        if expected_date is None or dt_bar.date() != expected_date:
            return {"bar_close_lock": False, "state": "STALE_OR_UNVERIFIED"}
        return {"bar_close_lock": True, "state": "SESSION_CLOSED_CANDIDATE"}
    except Exception:
        return {"bar_close_lock": False, "state": "STALE_OR_UNVERIFIED"}

def v108_signal_integrity(df: pd.DataFrame, data_timestamp, prediction_timestamp,
                          bar_close_lock=True, require_closed_bar=False) -> dict:
    """Validate causal timestamps separately from bar finality.

    Intraday bars can pass timestamp/look-ahead checks while remaining provisional.
    EOD consumers must explicitly set require_closed_bar=True.
    """
    result = {"status": "FAIL", "reasons": [], "Data_Timestamp": str(data_timestamp or ""),
              "Prediction_Timestamp": str(prediction_timestamp or ""),
              "integrity_state": "UNTRUSTED", "bar_state": "UNKNOWN"}
    try:
        dt_data = pd.to_datetime(data_timestamp, errors="raise")
        dt_pred = pd.to_datetime(prediction_timestamp, errors="raise")
        if dt_data > dt_pred:
            result["reasons"].append("DATA_AFTER_PREDICTION")
        if df is None or df.empty:
            result["reasons"].append("EMPTY_FEATURE_DATA")
        elif "time" in df.columns:
            feature_times = pd.to_datetime(df["time"], errors="coerce").dropna()
            if feature_times.empty:
                result["reasons"].append("INVALID_FEATURE_TIMESTAMP")
            elif feature_times.max() > dt_data:
                result["reasons"].append("LOOKAHEAD_RISK")
        else:
            result["reasons"].append("MISSING_FEATURE_TIMESTAMP_COLUMN")
        if not bar_close_lock:
            result["bar_state"] = "INTRADAY_BAR"
            if require_closed_bar:
                result["reasons"].append("EOD_REQUIRES_CLOSED_BAR")
            else:
                result["integrity_state"] = "INTRADAY_PROVISIONAL"
        else:
            result["bar_state"] = "CLOSED_BAR"
            result["integrity_state"] = "EOD_VERIFIED"
    except Exception:
        result["reasons"].append("INVALID_TIMESTAMP")
    result["status"] = "PASS" if not result["reasons"] else "FAIL"
    if result["status"] == "FAIL":
        result["integrity_state"] = "UNTRUSTED"
    result["integrity_audit"] = ("INTEGRITY_VERIFIED" if result["status"] == "PASS" else "INTEGRITY_REJECTED")
    return result

def v108_market_internal_strength(frames_by_symbol, index_frame=None) -> dict:
    """Breadth from validated bars or precomputed scanned rows; never imply full-market coverage."""
    if isinstance(frames_by_symbol, pd.DataFrame):
        frame = frames_by_symbol.copy()
        required = {"Above_MA20", "Above_MA50", "Advance", "Decline"}
        if not required.issubset(frame.columns):
            return {"valid_symbols": 0, "pct_above_ma20": None, "pct_above_ma50": None,
                    "advance_decline_ratio": None, "coverage_status": "INSUFFICIENT_DATA"}
        valid = frame[list(required)].notna().all(axis=1)
        sub = frame.loc[valid]
        n = len(sub)
        adv = int(sub["Advance"].astype(bool).sum())
        dec = int(sub["Decline"].astype(bool).sum())
        return {
            "valid_symbols": n,
            "pct_above_ma20": round(100 * sub["Above_MA20"].astype(bool).mean(), 2) if n else None,
            "pct_above_ma50": round(100 * sub["Above_MA50"].astype(bool).mean(), 2) if n else None,
            "advance_decline_ratio": round(adv / max(dec, 1), 3) if n else None,
            "coverage_status": "SCANNED_UNIVERSE_SUBSET" if n else "INSUFFICIENT_DATA"
        }
    valid, above20, above50, advances, declines = 0, 0, 0, 0, 0
    for _, frame in (frames_by_symbol or {}).items():
        if not isinstance(frame, pd.DataFrame) or len(frame) < 51:
            continue
        if not {"close", "time"}.issubset(frame.columns):
            continue
        close = pd.to_numeric(frame["close"], errors="coerce").dropna()
        if len(close) < 51 or close.iloc[-1] <= 0:
            continue
        valid += 1
        above20 += int(close.iloc[-1] > close.tail(20).mean())
        above50 += int(close.iloc[-1] > close.tail(50).mean())
        if len(close) >= 2:
            advances += int(close.iloc[-1] > close.iloc[-2])
            declines += int(close.iloc[-1] < close.iloc[-2])
    return {
        "valid_symbols": valid,
        "pct_above_ma20": round(100 * above20 / valid, 2) if valid else None,
        "pct_above_ma50": round(100 * above50 / valid, 2) if valid else None,
        "advance_decline_ratio": round(advances / max(declines, 1), 3) if valid else None,
        "coverage_status": "VALID" if valid else "INSUFFICIENT_DATA"
    }

def v108_price_structure(df: pd.DataFrame, lookback: int = 20) -> dict:
    """Causal BOS/CHoCH proxy using prior completed swing range; no future bars."""
    out = {"structure": "INSUFFICIENT_DATA", "swing_high": None, "swing_low": None, "fib": {}}
    if df is None or len(df) < max(lookback + 2, 30):
        return out
    prior = df.iloc[-(lookback + 1):-1]
    last = df.iloc[-1]
    hi = float(pd.to_numeric(prior["high"], errors="coerce").max())
    lo = float(pd.to_numeric(prior["low"], errors="coerce").min())
    close = float(last["close"])
    prev_close = float(df["close"].iloc[-2])
    if not np.isfinite(hi) or not np.isfinite(lo) or hi <= lo:
        return out
    prior_close = pd.to_numeric(prior["close"], errors="coerce").dropna()
    trend_up = bool(len(prior_close) >= 10 and prior_close.iloc[-1] > prior_close.iloc[-10])
    trend_down = bool(len(prior_close) >= 10 and prior_close.iloc[-1] < prior_close.iloc[-10])
    if close > hi:
        tag = "CHOCH_BULLISH" if trend_down else "BOS_BULLISH"
    elif close < lo:
        tag = "CHOCH_BEARISH" if trend_up else "BOS_BEARISH"
    else:
        tag = "RANGE_NO_BREAK"
    return {"structure": tag, "swing_high": hi, "swing_low": lo,
            "fib": v108_fibonacci_levels(lo, hi)}

def v108_anomaly_alerts(data_flags=None, market_flags=None, model_flags=None) -> dict:
    """Keep data, market and model alerts separate; no blended risk score."""
    return {
        "DATA_ALERT": list(data_flags or []),
        "MARKET_ALERT": list(market_flags or []),
        "MODEL_ALERT": list(model_flags or [])
    }

def _v108_merge_csv_rows(server_rows, local_rows, key_fields, terminal_field="Outcome"):
    """Idempotent merge; preserve terminal outcomes and the freshest update timestamp."""
    merged = {}
    def key_for(row):
        for field in key_fields:
            value = row.get(field)
            if value not in (None, "") and pd.notna(value):
                return f"{field}:{value}"
        # Stable fallback for legacy rows; do not collapse unrelated rows.
        payload = json.dumps(row, sort_keys=True, ensure_ascii=False, default=str)
        return "LEGACY:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()
    terminal = LEDGER_FINAL_STATES_V108 | {"WIN", "LOSS", "FILLED", "CLOSED"}
    for row in list(server_rows or []) + list(local_rows or []):
        clean = {k: (None if pd.isna(v) else v) for k, v in dict(row).items()}
        key = key_for(clean)
        old = merged.get(key)
        if old is None:
            merged[key] = clean
            continue
        old_state = str(old.get(terminal_field, "")).upper()
        new_state = str(clean.get(terminal_field, "")).upper()
        old_final = old_state in terminal
        new_final = new_state in terminal
        old_ts = str(old.get("Updated_Timestamp", old.get("Last_Retry_Timestamp", "")))
        new_ts = str(clean.get("Updated_Timestamp", clean.get("Last_Retry_Timestamp", "")))
        if new_final and not old_final:
            merged[key] = {**old, **clean}
        elif old_final and not new_final:
            merged[key] = {**clean, **old}
        elif new_ts >= old_ts:
            merged[key] = {**old, **clean}
        else:
            merged[key] = {**clean, **old}
    return list(merged.values())

def _v108_atomic_github_csv_sync(file_path, local_rows, key_fields, commit_message,
                                  terminal_field="Outcome", max_conflict_retries=2):
    """GitHub Contents API GET->MERGE->PUT with bounded conflict/network retries."""
    token = st.secrets.get("GITHUB_TOKEN", "")
    if not token:
        return False
    api_url = "https://api.github.com/repos/" + f"{JOURNAL_GH_REPO}/contents/{file_path}"
    headers = {"Authorization": f"token {token}", "Accept": "application/vnd.github.v3+json"}
    local = [dict(x) for x in (local_rows or [])]
    for attempt in range(max_conflict_retries + 1):
        try:
            get_r = requests.get(api_url, headers=headers, timeout=12)
            sha, server_rows = None, []
            if get_r.status_code == 200:
                doc = get_r.json()
                sha = doc.get("sha")
                raw_csv = base64.b64decode(doc.get("content", "")).decode("utf-8-sig")
                if raw_csv.strip():
                    server_rows = pd.read_csv(io.StringIO(raw_csv)).to_dict("records")
            elif get_r.status_code != 404:
                if get_r.status_code >= 500 and attempt < max_conflict_retries:
                    time.sleep(0.35 * (attempt + 1) + random.random() * 0.25)
                    continue
                return False
            merged = _v108_merge_csv_rows(server_rows, local, key_fields, terminal_field)
            csv_text = pd.DataFrame(merged).to_csv(index=False)
            payload = {
                "message": f"{commit_message} ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')})",
                "content": base64.b64encode(csv_text.encode("utf-8-sig")).decode("utf-8")
            }
            if sha:
                payload["sha"] = sha
            put_r = requests.put(api_url, json=payload, headers=headers, timeout=15)
            if put_r.status_code in (200, 201):
                return True
            if put_r.status_code in (409, 422) or put_r.status_code >= 500:
                if attempt < max_conflict_retries:
                    time.sleep(0.35 * (attempt + 1) + random.random() * 0.25)
                    continue
            return False
        except requests.RequestException:
            if attempt >= max_conflict_retries:
                return False
            time.sleep(0.35 * (attempt + 1) + random.random() * 0.25)
        except Exception:
            return False
    return False
# ================= END V10.0.8 INTEGRATED ENGINE LAYER =================




# ================= V10.0.10 MULTI-SOURCE + BEHAVIORAL MARKET DYNAMICS =================
V1010_VERSION = "V10.0.10"
V1010_TCBS_403_COOLDOWN_MIN = 15


def v1010_provider_is_in_cooldown(provider_key: str) -> tuple:
    """Session-local circuit breaker: avoid repeatedly hitting providers that returned 403."""
    state = st.session_state.setdefault("v1010_provider_circuit", {})
    item = state.get(provider_key, {})
    until = item.get("cooldown_until")
    if not until:
        return False, ""
    try:
        until_dt = datetime.fromisoformat(until)
        now_dt = datetime.now(timezone.utc) + timedelta(hours=7)
        if now_dt < until_dt:
            return True, until_dt.strftime("%H:%M:%S")
        state.pop(provider_key, None)
    except Exception:
        state.pop(provider_key, None)
    return False, ""


def v1010_provider_set_cooldown(provider_key: str, minutes: int, reason: str):
    state = st.session_state.setdefault("v1010_provider_circuit", {})
    now_dt = datetime.now(timezone.utc) + timedelta(hours=7)
    until_dt = now_dt + timedelta(minutes=int(minutes))
    state[provider_key] = {
        "cooldown_until": until_dt.isoformat(timespec="seconds"),
        "reason": str(reason)[:180],
        "set_at": now_dt.isoformat(timespec="seconds")
    }


def v1010_behavioral_market_dynamics(snapshot: dict) -> dict:
    """
    Research-only cross-sectional behavior indicators.
    Does not create buy/sell signals and must never modify Master Gate.
    """
    rows = []
    if not isinstance(snapshot, dict):
        snapshot = {}
    for ticker, item in snapshot.items():
        if not isinstance(item, dict):
            continue
        symbol = str(ticker).strip().upper()
        if len(symbol) != 3 or classify_asset_type(symbol) != "STOCK":
            continue
        try:
            price = float(item.get("close") or item.get("Gia") or 0)
            ref = float(item.get("tc") or item.get("refPrice") or price)
            volume = float(item.get("volume") or item.get("TongKL") or 0)
            foreign_net = float(item.get("nn_net") or 0)
            if price <= 0 or ref <= 0:
                continue
            rows.append({
                "ticker": symbol,
                "exchange": str(item.get("exchange") or "UNKNOWN").upper(),
                "return_pct": (price / ref - 1.0) * 100.0,
                "volume": max(volume, 0.0),
                "foreign_net": foreign_net
            })
        except (TypeError, ValueError):
            continue

    if not rows:
        return {"status": "INSUFFICIENT_DATA", "sample_size": 0}

    frame = pd.DataFrame(rows)
    advances = int((frame["return_pct"] > 0.05).sum())
    declines = int((frame["return_pct"] < -0.05).sum())
    unchanged = int(len(frame) - advances - declines)
    total_volume = float(frame["volume"].sum())
    top10_volume = float(frame.nlargest(min(10, len(frame)), "volume")["volume"].sum())
    foreign_net_total = float(frame["foreign_net"].sum())
    positive_foreign = int((frame["foreign_net"] > 0).sum())
    negative_foreign = int((frame["foreign_net"] < 0).sum())
    dispersion = float(frame["return_pct"].std(ddof=0)) if len(frame) > 1 else 0.0

    exchange_rows = {}
    for exchange in ("HOSE", "HNX", "UPCOM", "UNKNOWN"):
        sub = frame[frame["exchange"] == exchange]
        if not sub.empty:
            exchange_rows[exchange] = {
                "sample": int(len(sub)),
                "advances": int((sub["return_pct"] > 0.05).sum()),
                "declines": int((sub["return_pct"] < -0.05).sum()),
                "unchanged": int(((sub["return_pct"] >= -0.05) & (sub["return_pct"] <= 0.05)).sum())
            }

    breadth = (advances - declines) / max(len(frame), 1) * 100.0
    concentration = top10_volume / total_volume * 100.0 if total_volume > 0 else np.nan
    # These are descriptive proxies, not inferred investor psychology or causal claims.
    return {
        "status": "RESEARCH_ONLY",
        "sample_size": int(len(frame)),
        "advances": advances,
        "declines": declines,
        "unchanged": unchanged,
        "breadth_balance_pct": round(breadth, 2),
        "return_dispersion_pct": round(dispersion, 3),
        "top10_volume_concentration_pct": round(concentration, 2) if np.isfinite(concentration) else np.nan,
        "foreign_net_total": round(foreign_net_total, 2),
        "foreign_buying_symbols": positive_foreign,
        "foreign_selling_symbols": negative_foreign,
        "exchange_breakdown": exchange_rows,
        "gate_effect": "NONE_RESEARCH_ONLY"
    }



# ================= V10.0.10 FULL ROADMAP COMPLETION LAYER =================
# All research outputs below are advisory/research-only. They cannot mutate Master Gate,
# candidate eligibility, production model weights, or trading state.

V1010_ROADMAP_MODULES = {
    "10.1": "Multi-Agent Intelligence",
    "10.2": "Causal, Geopolitical & Event Impact Intelligence",
    "10.3": "Autonomous Research",
    "10.4": "Error Diagnosis",
    "10.5": "Drift Monitoring",
    "10.6": "Model Governance & Rollback",
    "10.7": "Behavioral Market Intelligence",
    "10.8": "Market Interaction & Emergence Intelligence",
}


def v1010_safe_float(value, default=np.nan):
    try:
        if value is None or value == "":
            return default
        result = float(str(value).replace(",", "").replace("%", "").strip())
        return result if np.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def v1010_error_diagnosis(snapshot_meta=None, provider_attempts=None, snapshot=None):
    """Explain observable data-quality failures; never repairs or promotes bad data."""
    meta = snapshot_meta if isinstance(snapshot_meta, dict) else {}
    attempts = provider_attempts if isinstance(provider_attempts, list) else []
    snap = snapshot if isinstance(snapshot, dict) else {}
    coverage = _snapshot_exchange_coverage(snap) if snap else {
        "coverage_complete": False, "coverage_status": "NO_VALID_DATA",
        "exchange_counts": {"HOSE": 0, "HNX": 0, "UPCOM": 0}
    }
    issues = []
    freshness_code = str(meta.get("freshness_code", "")).upper()
    validation_status = str(meta.get("snapshot_validation_status", "")).upper()
    validation_issues = [str(x).upper() for x in (meta.get("snapshot_validation_issues") or [])]
    explicit_empty = (
        validation_status == "FAIL" and any("EMPTY_SNAPSHOT" in x for x in validation_issues)
    ) or str(meta.get("err", "")).upper().find("RỖNG") >= 0

    if not snap:
        if explicit_empty:
            issues.append({"severity": "CRITICAL", "domain": "DATA", "cause": "EMPTY_SNAPSHOT",
                           "evidence": "Nguồn xác nhận file/snapshot thực sự rỗng."})
        elif freshness_code in {"STALE", "STALE_DATA"}:
            issues.append({"severity": "HIGH", "domain": "FRESHNESS", "cause": "STALE_SNAPSHOT",
                           "evidence": "Có thể có dữ liệu nguồn nhưng không đủ điều kiện freshness; không đồng nhất với file rỗng."})
        elif freshness_code in {"SESSION_PAUSED", "LAST_SESSION_DATA"}:
            issues.append({"severity": "LOW", "domain": "SESSION", "cause": freshness_code,
                           "evidence": str(meta.get("freshness_desc", meta.get("freshness_reason", "Snapshot được giữ theo trạng thái phiên.")))})
        else:
            issues.append({"severity": "CRITICAL", "domain": "DATA", "cause": "NO_USABLE_SNAPSHOT",
                           "evidence": str(meta.get("err", "Không có snapshot hợp lệ được cấp cho ứng dụng."))[:220]})
    elif not coverage.get("coverage_complete", False):
        missing = [ex for ex, count in coverage.get("exchange_counts", {}).items() if int(count or 0) == 0]
        issues.append({"severity": "HIGH", "domain": "COVERAGE", "cause": "PARTIAL_UNIVERSE",
                       "evidence": "Thiếu sàn: " + ", ".join(missing or ["chưa xác định"])})
    for item in attempts:
        if not isinstance(item, dict):
            continue
        provider = str(item.get("provider", "UNKNOWN"))
        status = str(item.get("status", "UNKNOWN")).upper()
        reason = str(item.get("reason", "") or "")
        if "403" in reason or "FORBIDDEN" in reason.upper():
            issues.append({"severity": "MEDIUM", "domain": "PROVIDER_ACCESS",
                           "cause": "HTTP_403", "evidence": f"{provider}: {reason[:220]}"})
        elif status in {"UNAVAILABLE", "UNAVAILABLE_OR_PARTIAL", "ERROR", "FAILED"}:
            issues.append({"severity": "MEDIUM", "domain": "PROVIDER",
                           "cause": status, "evidence": f"{provider}: {reason[:220]}"})
        elif status == "PARTIAL_COVERAGE":
            issues.append({"severity": "HIGH", "domain": "COVERAGE",
                           "cause": "PROVIDER_PARTIAL", "evidence": provider})
    if freshness_code in {"STALE", "STALE_DATA"} and snap:
        issues.append({"severity": "HIGH", "domain": "FRESHNESS", "cause": "STALE_DATA",
                       "evidence": str(meta.get("freshness_desc", freshness_code))})
    return {
        "status": "ISSUES_FOUND" if issues else "NO_OBSERVED_ISSUES",
        "coverage": coverage,
        "issues": issues,
        "diagnosis_scope": "OBSERVABILITY_ONLY",
        "gate_effect": "NONE"
    }


def v1010_multi_agent_consensus(snapshot, macro_context=None, news_context=None):
    """
    Transparent deterministic specialist agents. These are not external LLM agents.
    Each agent uses observable inputs and exposes its evidence and limitations.
    """
    behavior = v1010_behavioral_market_dynamics(snapshot)
    agents = []
    breadth = v1010_safe_float(behavior.get("breadth_balance_pct"), 0.0)
    dispersion = v1010_safe_float(behavior.get("return_dispersion_pct"), 0.0)
    foreign = v1010_safe_float(behavior.get("foreign_net_total"), 0.0)
    if behavior.get("status") == "RESEARCH_ONLY":
        vote = "POSITIVE" if breadth > 5 else ("NEGATIVE" if breadth < -5 else "NEUTRAL")
        agents.append({"agent": "Market Breadth Agent", "vote": vote,
                       "confidence": min(0.85, 0.50 + abs(breadth) / 100),
                       "evidence": f"Breadth Balance {breadth:+.2f}%",
                       "limitation": "Breadth mô tả snapshot, không dự báo độc lập."})
        vol_vote = "CAUTION" if dispersion >= 2.5 else "NEUTRAL"
        agents.append({"agent": "Volatility Agent", "vote": vol_vote,
                       "confidence": 0.60 if dispersion >= 2.5 else 0.50,
                       "evidence": f"Return dispersion {dispersion:.3f}%",
                       "limitation": "Không thay thế volatility regime từ chuỗi lịch sử."})
        f_vote = "POSITIVE" if foreign > 0 else ("NEGATIVE" if foreign < 0 else "NEUTRAL")
        agents.append({"agent": "Foreign Flow Agent", "vote": f_vote,
                       "confidence": 0.55, "evidence": f"Foreign net {foreign:,.2f}",
                       "limitation": "Đơn vị và phạm vi phụ thuộc nguồn snapshot."})
    macro = macro_context if isinstance(macro_context, dict) else {}
    macro_score = v1010_safe_float(macro.get("Macro_Risk_Score", macro.get("macro_risk_score")))
    if np.isfinite(macro_score):
        vote = "NEGATIVE" if macro_score <= -20 else ("POSITIVE" if macro_score >= 20 else "NEUTRAL")
        agents.append({"agent": "Macro Risk Agent", "vote": vote, "confidence": 0.65,
                       "evidence": f"Macro_Risk_Score={macro_score:.1f}",
                       "limitation": "Không gộp News Risk vào Macro Risk."})
    news = news_context if isinstance(news_context, dict) else {}
    news_score = v1010_safe_float(news.get("News_Risk_Score", news.get("news_risk_score")))
    if np.isfinite(news_score):
        vote = "NEGATIVE" if news_score <= -20 else ("POSITIVE" if news_score >= 20 else "NEUTRAL")
        agents.append({"agent": "News Risk Agent", "vote": vote, "confidence": 0.60,
                       "evidence": f"News_Risk_Score={news_score:.1f}",
                       "limitation": "Chỉ có ý nghĩa khi tin đã được xác minh nguồn."})
    directional = [a["vote"] for a in agents if a["vote"] in {"POSITIVE", "NEGATIVE"}]
    pos, neg = directional.count("POSITIVE"), directional.count("NEGATIVE")
    consensus = "POSITIVE" if pos > neg else ("NEGATIVE" if neg > pos else "MIXED_OR_NEUTRAL")
    return {"status": "RESEARCH_ONLY" if agents else "INSUFFICIENT_DATA",
            "agents": agents, "positive_votes": pos, "negative_votes": neg,
            "consensus": consensus, "disagreement": bool(pos and neg),
            "gate_effect": "NONE", "agent_type": "DETERMINISTIC_SPECIALIST_RULES",
            "external_llm_calls": False}


def v1010_event_intelligence(events):
    """Classify supplied events and source completeness; no unsupported causal claims."""
    rows = []
    high_terms = ("sanction", "war", "cấm vận", "xung đột", "khẩn cấp", "vỡ nợ", "default")
    medium_terms = ("lãi suất", "fed", "tỷ giá", "thuế", "điều tra", "quy định", "bão", "lũ")
    for event in (events or []):
        if isinstance(event, str):
            item = {"title": event}
        elif isinstance(event, dict):
            item = dict(event)
        else:
            continue
        title = str(item.get("title", item.get("headline", item.get("text", ""))))[:500]
        source = str(item.get("source", item.get("domain", "")))[:160]
        published = str(item.get("published_at", item.get("timestamp", "")))[:80]
        text_blob = (title + " " + str(item.get("summary", ""))).lower()
        severity = "HIGH" if any(t in text_blob for t in high_terms) else (
            "MEDIUM" if any(t in text_blob for t in medium_terms) else "UNCLASSIFIED")
        verified = bool(source and published and title)
        rows.append({"title": title, "source": source or "UNKNOWN",
                     "published_at": published or "UNKNOWN",
                     "severity": severity,
                     "verification": "METADATA_PRESENT_NOT_FACT_VERIFIED" if verified else "UNVERIFIED",
                     "causal_status": "NOT_ESTABLISHED",
                     "market_impact_status": "PENDING_OBSERVATION"})
    return {"status": "RESEARCH_ONLY" if rows else "NO_EVENTS",
            "events": rows, "count": len(rows),
            "warning": "Severity là phân loại từ khóa; không phải đánh giá chuyên gia hay kết luận nhân quả.",
            "gate_effect": "NONE"}


def v1010_autonomous_research(snapshot, historical_returns=None):
    """
    Generate research hypotheses from observable cross-section.
    Does not claim OOS validation unless a supplied historical return panel exists.
    """
    behavior = v1010_behavioral_market_dynamics(snapshot)
    hypotheses = [
        {"id": "H_BREADTH_MOMENTUM", "name": "Breadth và momentum đồng thuận",
         "test": "Kiểm tra nhóm cổ phiếu có lợi suất dương và breadth ngành mạnh có outperform OOS không."},
        {"id": "H_LIQUIDITY_CONCENTRATION", "name": "Tập trung thanh khoản",
         "test": "Kiểm tra thay đổi concentration Top 10 có dự báo biến động breadth phiên sau không."},
        {"id": "H_FOREIGN_FLOW", "name": "Dòng tiền ngoại",
         "test": "Kiểm tra foreign net flow có gia tăng thông tin dự báo sau khi kiểm soát momentum không."}
    ]
    panel_ok = isinstance(historical_returns, pd.DataFrame) and historical_returns.shape[0] >= 60
    return {"status": "HYPOTHESES_GENERATED" if behavior.get("status") == "RESEARCH_ONLY" else "INSUFFICIENT_DATA",
            "hypotheses": hypotheses, "historical_panel_available": panel_ok,
            "validation_status": "READY_FOR_WALK_FORWARD" if panel_ok else "NOT_VALIDATED_NEEDS_HISTORICAL_PANEL",
            "production_eligible": False, "gate_effect": "NONE"}


def v1010_oos_sample_counts(events=None, model_version=MODEL_VERSION):
    """Count completed OOS outcomes for the requested model version only."""
    from v10_07_11_core import oos_sample_counts
    return oos_sample_counts(events, model_version=model_version)


def v1010_drift_monitor(metrics_by_horizon=None):
    """Read-only drift summary; caller supplies timestamped OOS metrics."""
    data = metrics_by_horizon if isinstance(metrics_by_horizon, dict) else {}
    output = []
    for horizon in ("T+2", "T+3", "T+10"):
        item = data.get(horizon, {}) if isinstance(data.get(horizon, {}), dict) else {}
        current = v1010_safe_float(item.get("current_brier"))
        baseline = v1010_safe_float(item.get("baseline_brier"))
        n = int(item.get("sample_size", 0) or 0)
        if np.isfinite(current) and np.isfinite(baseline) and n >= 30:
            delta = current - baseline
            status = "DRIFT_WARNING" if delta >= 0.03 else "STABLE"
        else:
            delta, status = np.nan, "INSUFFICIENT_SAMPLE_OR_METRICS"
        output.append({"horizon": horizon, "current_brier": current,
                       "baseline_brier": baseline, "delta": delta,
                       "sample_size": n, "status": status})
    return {"status": "MONITORED" if any(x["status"] != "INSUFFICIENT_SAMPLE_OR_METRICS" for x in output) else "INSUFFICIENT_DATA",
            "horizons": output, "gate_effect": "NONE"}


def v1010_model_governance(champion_metrics=None, challenger_metrics=None, min_samples=100):
    """Produce a promotion/rollback recommendation only; never swaps production models."""
    champ = champion_metrics if isinstance(champion_metrics, dict) else {}
    chall = challenger_metrics if isinstance(challenger_metrics, dict) else {}
    cb, nb = v1010_safe_float(champ.get("brier")), v1010_safe_float(chall.get("brier"))
    cn, nn = int(champ.get("sample_size", 0) or 0), int(chall.get("sample_size", 0) or 0)
    if not np.isfinite(cb) or not np.isfinite(nb) or min(cn, nn) < int(min_samples):
        decision = "HOLD_INSUFFICIENT_EVIDENCE"
    elif nb < cb:
        decision = "CHALLENGER_RECOMMENDED_FOR_REVIEW"
    else:
        decision = "KEEP_CHAMPION"
    return {"decision": decision, "champion_brier": cb, "challenger_brier": nb,
            "champion_n": cn, "challenger_n": nn,
            "automatic_promotion": False, "automatic_rollback": False,
            "gate_effect": "NONE"}


def v1010_market_interaction(snapshot, returns_panel=None):
    """Sector cross-section + optional historical co-movement; correlation is not causation."""
    rows = []
    snap = snapshot if isinstance(snapshot, dict) else {}
    for ticker, item in snap.items():
        if not isinstance(item, dict) or len(str(ticker)) != 3:
            continue
        price = v1010_safe_float(item.get("close", item.get("Gia")))
        ref = v1010_safe_float(item.get("tc", item.get("refPrice", price)))
        volume = v1010_safe_float(item.get("volume", item.get("TongKL")), 0.0)
        if np.isfinite(price) and np.isfinite(ref) and price > 0 and ref > 0:
            rows.append({"ticker": str(ticker).upper(), "return_pct": (price/ref-1)*100,
                         "volume": max(0.0, volume)})
    frame = pd.DataFrame(rows)
    sector_summary = pd.DataFrame()
    if not frame.empty:
        try:
            frame["sector"] = frame["ticker"].apply(get_stock_sector)
            sector_summary = frame.groupby("sector", dropna=False).agg(
                sample=("ticker", "count"), mean_return_pct=("return_pct", "mean"),
                total_volume=("volume", "sum")).reset_index().sort_values("mean_return_pct", ascending=False)
        except Exception:
            sector_summary = pd.DataFrame()
    correlations = None
    if isinstance(returns_panel, pd.DataFrame) and returns_panel.shape[0] >= 60 and returns_panel.shape[1] >= 2:
        correlations = returns_panel.corr(min_periods=40)
    return {"status": "RESEARCH_ONLY" if not frame.empty else "INSUFFICIENT_DATA",
            "sector_summary": sector_summary, "correlation_available": correlations is not None,
            "correlation_matrix": correlations,
            "limitations": "Snapshot chỉ cho tương quan cắt ngang; cross-stock influence và liquidity migration cần chuỗi thời gian.",
            "gate_effect": "NONE"}


# ================= END V10.0.10 FULL ROADMAP COMPLETION LAYER =================



# ================= V10.0.9 FUTURE SIMULATION & OPPORTUNITY INTELLIGENCE (PRESERVED) =================
V109_HORIZONS = {"T+2": ("AI_Prob_T2", 2), "T+3": ("AI_Prob_T3", 3), "T+10": ("AI_Prob_T10", 10)}

def v109_num(value, default=np.nan):
    try:
        x = float(value)
        return x if np.isfinite(x) else default
    except Exception:
        return default

def v109_opportunity_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Rank observable candidates independently of Master Gate; never upgrades data validity."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame()
    out = df.copy()
    for c in ("AI_Prob_T2", "AI_Prob_T3", "AI_Prob_T10", "Score_Short", "Score_Swing", "Mom_Quality", "T2_Composite", "GTGD TB20 (Tỷ)"):
        if c not in out: out[c] = np.nan
        out[c] = pd.to_numeric(out[c], errors="coerce")
    prob_cols = [c for c in ("AI_Prob_T2", "AI_Prob_T3", "AI_Prob_T10") if c in out]
    out["Opportunity_Prob"] = out[prob_cols].mean(axis=1) if prob_cols else np.nan
    out["Opportunity_Score"] = (
        out["Opportunity_Prob"].fillna(0) * 0.40
        + out["Score_Short"].fillna(0).clip(0,100) * 0.20
        + out["Score_Swing"].fillna(0).clip(0,100) * 0.15
        + out["Mom_Quality"].fillna(0).clip(0,100) * 0.15
        + out["T2_Composite"].fillna(0).clip(0,100) * 0.10
    ).clip(0,100)
    integrity = out.get("Integrity_Status", pd.Series("UNKNOWN", index=out.index)).astype(str).str.upper()
    integrity_state = out.get("Integrity_State", integrity).astype(str).str.upper()
    tradable = out.get("SM_Tradable", pd.Series(False, index=out.index)).fillna(False).astype(bool)
    verified_states = integrity.isin(["INTEGRITY_VERIFIED", "INTRADAY_VERIFIED", "INTRADAY_PROVISIONAL", "EOD_VERIFIED"])
    verified_states |= integrity_state.isin(["INTRADAY_VERIFIED", "INTRADAY_PROVISIONAL", "EOD_VERIFIED"])
    out["Opportunity_Data_Status"] = np.where(verified_states, "DATA_VERIFIED", "DATA_UNVERIFIED")
    out["Opportunity_Rank_Status"] = np.where(integrity_state.eq("INTRADAY_PROVISIONAL"), "INTRADAY_CONDITIONAL", np.where(verified_states, "RANKABLE", "OBSERVE_ONLY_NOT_RANKED"))
    out["Opportunity_Recommendation"] = "THEO DÕI"
    out.loc[(out["Opportunity_Score"] >= 70) & verified_states & tradable, "Opportunity_Recommendation"] = "ỨNG VIÊN MẠNH (MÔ PHỎNG)"
    out.loc[~verified_states, "Opportunity_Recommendation"] = "CHƯA ĐỦ DỮ LIỆU"
    out["Opportunity_Lifecycle"] = np.where(verified_states, "DETECTED", "UNVERIFIED")
    out["Opportunity_Bar_State"] = np.where(integrity_state.eq("INTRADAY_PROVISIONAL"), "INTRADAY_BAR", np.where(integrity_state.eq("EOD_VERIFIED"), "CLOSED_BAR", "UNKNOWN"))
    for h, (pc, _) in V109_HORIZONS.items():
        gate = out.get(f"Master Gate ({h})", pd.Series("UNKNOWN", index=out.index)).astype(str)
        out[f"Opportunity_Gate_{h}"] = gate
        out[f"Opportunity_State_{h}"] = np.where(gate.isin(["APPROVED", "WARNING"]), "ELIGIBLE_FOR_SIMULATION", np.where(gate.eq("REJECTED"), "GATE_REJECTED", "GATE_UNKNOWN"))
    return out.sort_values(["Opportunity_Score", "Opportunity_Prob", "Mã CP"], ascending=[False,False,True], kind="mergesort")

def v109_monte_carlo(price, atr_pct, ai_prob, horizon, seed=0, paths=1000):
    """Illustrative regime-conditioned return distribution; not a calibrated forecast."""
    price, atr_pct, ai_prob = v109_num(price), v109_num(atr_pct), v109_num(ai_prob)
    if not np.isfinite(price) or price <= 0 or not np.isfinite(atr_pct) or not np.isfinite(ai_prob):
        return {"status":"INSUFFICIENT_INPUT", "p10":np.nan,"p50":np.nan,"p75":np.nan,"p90":np.nan,"prob_up":np.nan}
    rng=np.random.default_rng(int(seed) % (2**32-1))
    n=max(1,int(horizon)); vol=max(0.005,min(abs(atr_pct)/100,0.15))
    drift=(max(0,min(ai_prob,100))-50)/1000.0
    shocks=rng.normal(drift, vol*np.sqrt(n), int(paths))
    rets=np.clip(shocks,-0.75,1.5)*100
    q=np.percentile(rets,[10,50,75,90])
    return {"status":"ILLUSTRATIVE_NOT_CALIBRATED","p10":float(q[0]),"p50":float(q[1]),"p75":float(q[2]),"p90":float(q[3]),"prob_up":float((rets>0).mean()*100)}

def v109_scenario_tree(ai_prob, macro_risk=np.nan, news_risk=np.nan):
    p=v109_num(ai_prob)
    if not np.isfinite(p): return {"status":"INSUFFICIENT_INPUT","bull":np.nan,"neutral":np.nan,"bear":np.nan}
    adj=0.0
    if np.isfinite(v109_num(macro_risk)): adj += max(-20,min(20,v109_num(macro_risk)))*0.25
    if np.isfinite(v109_num(news_risk)): adj += max(-20,min(20,v109_num(news_risk)))*0.25
    directional=max(-50,min(50,(p-50)+adj))
    neutral=max(15.0, 40.0-abs(directional)*0.5)
    remaining=100.0-neutral
    bull=remaining*(0.5+directional/100.0)
    bear=remaining-bull
    return {"status":"MODEL_DERIVED_SCENARIOS_NOT_FACTS","bull":bull,"neutral":neutral,"bear":bear}

def v109_stress_test(price, atr_pct):
    p, a=v109_num(price), v109_num(atr_pct)
    if not np.isfinite(p) or p<=0 or not np.isfinite(a): return {"status":"INSUFFICIENT_INPUT"}
    return {"status":"MECHANICAL_SHOCKS_NOT_PROBABILITIES", "shock_2pct":p*0.98,"shock_4pct":p*0.96,"shock_6pct":p*0.94,"atr_pct":abs(a)}
# ================= END V10.0.9 ENGINE =================

st.set_page_config(page_title=f"Hệ Thống AI Chứng Khoán VN ({MODEL_VERSION} + V11.0)", layout="wide")
st.title(f"🚀 AI Stock Market Simulator — {MODEL_VERSION} + V11.0 Digital Twin")
st.markdown(f"Lõi vận hành **{MODEL_VERSION}**; lớp nghiên cứu **V11.0 Integrated Digital Market Twin**. V11 không thay đổi Master Gate của V10. Phiên bản V10:  **Market Coverage • Simulation • Uncertainty • Opportunity Ranking • Outcome Audit**.")
def http_request_with_retry(method: str, url: str, max_retries: int = 2, base_delay: float = 0.35, **kwargs):
    last_exc = None
    for attempt in range(max_retries + 1):
        try:
            if method.upper() == "POST":
                resp = requests.post(url, **kwargs)
            else:
                resp = requests.get(url, **kwargs)
            if resp.status_code == 200:
                return resp
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                sleep_s = base_delay * (2 ** attempt) + random.uniform(0.05, 0.25)
                time.sleep(sleep_s)
                continue
            return resp
        except requests.exceptions.RequestException as e:
            last_exc = e
            if attempt < max_retries:
                sleep_s = base_delay * (2 ** attempt) + random.uniform(0.05, 0.25)
                time.sleep(sleep_s)
                continue
            raise last_exc
    return None
cost_col1, cost_col2 = st.columns((1.6, 3.4))
ROUNDTRIP_COST_PCT = cost_col1.selectbox(
    "⚙️ Chi phí khứ hồi giả định (Phí mua + Bán/Thuế + Trượt giá):",
    options=[0.30, 0.60, 0.90, 1.20],
    index=1,
    format_func=lambda x: f"{x:.2f}% (Mua {x*0.25:.2f}% + Bán/Thuế {x*0.50:.2f}% + Trượt giá {x*0.25:.2f}%)"
)
cost_col2.caption("📌 **Đồng bộ toàn hệ thống:** Mức chi phí này được áp dụng nhất quán cho nhãn huấn luyện AI, kiểm định OOS, mô phỏng Monte Carlo T+2, Historical Analogs và đóng băng theo từng bản ghi Event Ledger.")
if st.button("🔄 Làm mới dữ liệu trực tiếp (Xóa Cache & Cập nhật giá mới nhất)"):
    st.cache_data.clear()
    st.cache_resource.clear()
    st.session_state.pop("scan_kq", None)
    st.rerun()
GLOBAL_SYS_WARNINGS = []
GLOBAL_API_HEALTH = {}
if "sys_warnings" not in st.session_state:
    st.session_state.sys_warnings = GLOBAL_SYS_WARNINGS
if "api_health" not in st.session_state:
    st.session_state.api_health = GLOBAL_API_HEALTH
def record_api_status(provider: str, ok: bool, detail: str = ""):
    try:
        h = GLOBAL_API_HEALTH.setdefault(provider, {"ok": 0, "fail": 0, "last_status": "INIT", "last_time": "", "last_err": ""})
        now_t = (datetime.utcnow() + timedelta(hours=7)).strftime("%H:%M:%S")
        if ok:
            h["ok"] += 1
            h["last_status"] = "OK"
            h["last_time"] = now_t
        else:
            h["fail"] += 1
            h["last_status"] = "ERROR"
            h["last_time"] = now_t
            h["last_err"] = detail[:120]
            warn_msg = f"[{now_t}] {provider}: {detail[:100]}"
            if warn_msg not in GLOBAL_SYS_WARNINGS:
                GLOBAL_SYS_WARNINGS.append(warn_msg)
    except Exception:
        pass
import base64, io
JOURNAL_GH_REPO = "dinhvulong86/ai-stock-data-private"
JOURNAL_GH_FILE = "nhat_ky_giao_dich.csv"
def load_journal_from_github() -> tuple:
    try:
        token = st.secrets.get("GITHUB_TOKEN", "")
        if not token:
            record_api_status("GitHub_Journal", False, "Thiếu GITHUB_TOKEN trong Secrets")
            return [], "MISSING_TOKEN", "Chưa cấu hình GITHUB_TOKEN — Sổ cái chỉ lưu tạm trong phiên."
        api_url = "https://api." + "github.com" + f"/repos/{JOURNAL_GH_REPO}/contents/{JOURNAL_GH_FILE}"
        headers = {"Authorization": f"token {token}", "Accept": "application/vnd.github.v3+json"}
        r = requests.get(api_url, headers=headers, timeout=6)
        if r.status_code == 200:
            raw_csv = base64.b64decode(r.json()["content"]).decode("utf-8-sig")
            df_j = pd.read_csv(io.StringIO(raw_csv))
            record_api_status("GitHub_Journal", True)
            if df_j.empty:
                return [], "EMPTY", "Sổ cái trên GitHub hiện đang trống (0 lệnh)."
            df_j["Ngày đóng"] = df_j["Ngày đóng"].fillna("").astype(str)
            df_j["Ghi chú"] = df_j["Ghi chú"].fillna("").astype(str)
            return df_j.to_dict("records"), "OK", f"Đã đồng bộ {len(df_j)} lệnh từ GitHub."
        elif r.status_code == 404:
            record_api_status("GitHub_Journal", True)
            return [], "EMPTY", "Chưa có file sổ cái trên GitHub (sẽ tự tạo khi lưu lệnh đầu tiên)."
        else:
            err_txt = f"HTTP {r.status_code}"
            record_api_status("GitHub_Journal", False, err_txt)
            return [], "ERROR", f"Lỗi tải sổ cái từ GitHub ({err_txt}) — Đã khóa ghi đè để bảo vệ dữ liệu gốc!"
    except Exception as e:
        record_api_status("GitHub_Journal", False, str(e))
        return [], "ERROR", f"Mất kết nối GitHub ({e}) — Đã khóa ghi đè để bảo vệ dữ liệu gốc!"
def save_journal_to_github(records: list) -> bool:
    if st.session_state.get("journal_status") == "ERROR":
        st.error("Không thể lưu vì lần tải sổ cái trước bị lỗi; giữ nguyên dữ liệu để tránh ghi đè.")
        return False
    ok = _v108_atomic_github_csv_sync(
        JOURNAL_GH_FILE, records,
        ["Trade_ID", "TradeID", "key"],
        "V10.0.8 Atomic Sync journal",
        terminal_field="Trạng thái"
    )
    st.session_state.journal_status = "OK" if ok else "ERROR"
    if not ok:
        st.error("GitHub Sync thất bại sau các lần thử có giới hạn; dữ liệu cục bộ được giữ nguyên.")
    return ok
EVENT_LEDGER_FILE = "event_ledger.csv"
def load_event_ledger_from_github() -> tuple:
    try:
        token = st.secrets.get("GITHUB_TOKEN", "")
        if not token:
            return list(), "SYNC_ERROR", "Thiếu GITHUB_TOKEN"
        api_url = "https://api." + "github.com" + f"/repos/{JOURNAL_GH_REPO}/contents/{EVENT_LEDGER_FILE}"
        headers = {"Authorization": f"token {token}", "Accept": "application/vnd.github.v3+json"}
        r = requests.get(api_url, headers=headers, timeout=6)
        if r.status_code == 200:
            raw_csv = base64.b64decode(r.json()["content"]).decode("utf-8-sig")
            df_ev = pd.read_csv(io.StringIO(raw_csv))
            record_api_status("GitHub_EventLedger", True)
            if df_ev.empty:
                return list(), "SYNCED", "Event Ledger trên GitHub hiện trống."
            return df_ev.to_dict("records"), "SYNCED", f"Đã đồng bộ {len(df_ev)} sự kiện đối chứng từ GitHub."
        elif r.status_code == 404:
            record_api_status("GitHub_EventLedger", True)
            return list(), "SYNCED", "Sẵn sàng tạo mới event_ledger.csv trên GitHub."
        else:
            record_api_status("GitHub_EventLedger", False, f"HTTP {r.status_code}")
            return list(), "SYNC_ERROR", f"Lỗi tải Event Ledger (HTTP {r.status_code})"
    except Exception as e:
        record_api_status("GitHub_EventLedger", False, str(e)[:80])
        return list(), "SYNC_ERROR", f"Mất kết nối Event Ledger ({str(e)[:60]})"
def save_event_ledger_to_github(events: list) -> bool:
    if not events:
        return True
    prepared = []
    for event in events:
        row = dict(event)
        # Legacy records remain readable; do not invent immutable historical cost/timestamps.
        if row.get("roundtrip_cost_pct") not in (None, "") and row.get("Data_Timestamp") and row.get("Mã CP", row.get("Symbol")):
            try:
                row = v108_prepare_ledger_record(row)
            except Exception:
                pass
        prepared.append(row)
    ok = _v108_atomic_github_csv_sync(
        EVENT_LEDGER_FILE, prepared,
        ["Dedupe_Key", "key", "Prediction_ID"],
        "V10.0.8 Atomic Sync event ledger",
        terminal_field="Outcome"
    )
    st.session_state.ledger_status = "SYNCED" if ok else "SYNC_ERROR"
    if ok:
        st.session_state.ledger_msg = f"Đã đồng bộ an toàn {len(prepared)} sự kiện."
    else:
        st.session_state.ledger_msg = "Đồng bộ thất bại; giữ nguyên dữ liệu trong phiên để thử lại."
        st.error(st.session_state.ledger_msg)
    return ok
if "nhat_ky_lenh" not in st.session_state:
    j_rows, j_stat, j_msg = load_journal_from_github()
    st.session_state.nhat_ky_lenh = j_rows
    st.session_state.journal_status = j_stat
    st.session_state.journal_msg = j_msg
if "event_ledger" not in st.session_state:
    ev_rows, ev_stat, ev_msg = load_event_ledger_from_github()
    st.session_state.event_ledger = ev_rows
    st.session_state.ledger_status = ev_stat
    st.session_state.ledger_msg = ev_msg
def evaluate_pending_ledger_outcomes(events: list) -> tuple:
    # Bo tu dong doi chieu ket qua thuc te (Chong cham 2 lan theo cap Prediction_ID+Horizon, xac thuc ngay, khong fallback chi phi, tach SUSPENDED vs NO_VALID_PRICE)
    if not events:
        return events, 0
    updated_cnt = 0
    final_states = {"WIN", "LOSS", "NO_VALID_PRICE", "SUSPENDED", "LEGACY_INCOMPLETE", "INVALID_COST_DATA", "EXPIRED_NO_DATA", "CLOSED_CORPORATE_ACTION"}
    evaluated_pairs = set()
    for ev in events:
        ev_type = str(ev.get("Loại sự kiện", ""))
        if not ev_type.startswith("SIGNAL_"):
            continue
        pid_raw = str(ev.get("Prediction_ID", ev.get("key", ""))).strip()
        horizon = str(ev.get("Khung", "")).upper().strip()
        pair_key = (pid_raw, horizon) if pid_raw else None
        curr_out = str(ev.get("Outcome", "PENDING")).strip().upper()
        if curr_out in final_states:
            if pair_key:
                evaluated_pairs.add(pair_key)
            continue
        if pair_key and pair_key in evaluated_pairs:
            continue
        sym = str(ev.get("Mã CP", "")).upper().strip()
        try:
            entry_p = float(ev.get("Giá", ev.get("Giá lúc phát tín hiệu", 0)) or 0)
        except Exception:
            entry_p = 0.0
        if not sym or entry_p <= 0 or horizon not in ("T2", "T3", "T10"):
            ev["Outcome"] = "LEGACY_INCOMPLETE"
            updated_cnt += 1
            if pair_key: evaluated_pairs.add(pair_key)
            continue
        # 1. Bat buoc ca Data_Timestamp lan Prediction_Timestamp ton tai, parse hop le va dt_data <= dt_pred
        raw_data_ts = ev.get("Data_Timestamp")
        data_ts = str(raw_data_ts).strip()[:10] if (raw_data_ts is not None and pd.notna(raw_data_ts) and str(raw_data_ts).strip().lower() not in ("", "nan", "none")) else ""
        raw_pred_ts = ev.get("Prediction_Timestamp")
        pred_ts = str(raw_pred_ts).strip()[:10] if (raw_pred_ts is not None and pd.notna(raw_pred_ts) and str(raw_pred_ts).strip().lower() not in ("", "nan", "none")) else ""
        try:
            if len(data_ts) != 10 or len(pred_ts) != 10:
                raise ValueError("Missing Data_Timestamp or Prediction_Timestamp")
            dt_data = datetime.strptime(data_ts, "%Y-%m-%d").date()
            dt_pred = datetime.strptime(pred_ts, "%Y-%m-%d").date()
            if dt_data > dt_pred:
                raise ValueError("Data_Timestamp > Prediction_Timestamp")
        except Exception:
            ev["Outcome"] = "LEGACY_INCOMPLETE"
            updated_cnt += 1
            if pair_key: evaluated_pairs.add(pair_key)
            continue
        # 2. Xac thuc roundtrip_cost_pct (%) bat bien — chi doc duy nhat roundtrip_cost_pct, thieu la LEGACY_INCOMPLETE
        raw_cost = ev.get("roundtrip_cost_pct")
        if raw_cost is None or (isinstance(raw_cost, float) and np.isnan(raw_cost)) or str(raw_cost).strip().lower() in ("", "nan", "none"):
            ev["Outcome"] = "LEGACY_INCOMPLETE"
            updated_cnt += 1
            if pair_key: evaluated_pairs.add(pair_key)
            continue
        try:
            frozen_cost_pct = float(str(raw_cost).replace("%", "").strip())
        except Exception:
            ev["Outcome"] = "INVALID_COST_DATA"
            updated_cnt += 1
            if pair_key: evaluated_pairs.add(pair_key)
            continue
        if not (0.0 < frozen_cost_pct <= 5.0):
            ev["Outcome"] = "INVALID_COST_DATA"
            updated_cnt += 1
            if pair_key: evaluated_pairs.add(pair_key)
            continue
        cost_dec = frozen_cost_pct / 100.0
        req_bars = 2 if horizon == "T2" else (5 if horizon == "T3" else 10)
        try:
            sm_state = get_security_master(sym)
            if str(sm_state.get("Trading_Status", "")).upper() in ("OFFICIAL_HALTED", "HALTED_OR_DELISTED"):
                ev["Outcome"] = "CLOSED_CORPORATE_ACTION"
                ev["Realized_Return"] = "N/A"
                updated_cnt += 1
                if pair_key: evaluated_pairs.add(pair_key)
                continue
            df_h = get_stock_data(sym, days=60)
            if df_h.empty:
                ev["Outcome"] = "BAR_NOT_YET_AVAILABLE"
                ev["Pending_Trading_Days"] = v108_pending_trading_age(data_ts) if v108_pending_trading_age(data_ts) < 0 else max(int(ev.get("Pending_Trading_Days") or 0), v108_pending_trading_age(data_ts))
                ev["Retry_Age_Method"] = "WEEKDAY_APPROX_EXCLUDES_WEEKENDS"
                transitioned = v108_retry_transition(ev, max_retries=3, expiry_trading_days=10)
                ev.update(transitioned)
                updated_cnt += 1
                continue
            df_after = df_h[df_h["time"] > data_ts].reset_index(drop=True)
            if len(df_after) < req_bars:
                ev["Outcome"] = "BAR_NOT_YET_AVAILABLE"
                ev["Pending_Trading_Days"] = v108_pending_trading_age(data_ts) if v108_pending_trading_age(data_ts) < 0 else max(int(ev.get("Pending_Trading_Days") or 0), len(df_after), v108_pending_trading_age(data_ts))
                ev["Retry_Age_Method"] = "OBSERVED_BARS_OR_WEEKDAY_APPROX"
                ev.update(v108_retry_transition(ev, max_retries=3, expiry_trading_days=10))
                updated_cnt += 1
                continue
            sub_w = df_after.iloc[:req_bars]
            ev_date = str(sub_w["time"].iloc[-1])
            ev["Evaluation_Date"] = ev_date
            # 3. Validate OHLC structure before volume/outcome calculations.
            # Invalid prices are terminal data-quality failures, not WIN/LOSS.
            required_price_cols = ["open", "high", "low", "close"]
            if not set(required_price_cols).issubset(sub_w.columns):
                ev["Realized_Return"] = "N/A"
                ev["Outcome"] = "NO_VALID_PRICE"
                updated_cnt += 1
                if pair_key: evaluated_pairs.add(pair_key)
                continue
            px = sub_w[required_price_cols].apply(pd.to_numeric, errors="coerce")
            invalid_price_mask = (
                ~np.isfinite(px).all(axis=1)
                | (px <= 0).any(axis=1)
                | (px["high"] < px["low"])
                | (px["high"] < px["open"])
                | (px["high"] < px["close"])
                | (px["low"] > px["open"])
                | (px["low"] > px["close"])
            )
            if invalid_price_mask.any():
                ev["Realized_Return"] = "N/A"
                ev["Outcome"] = "NO_VALID_PRICE"
                ev["Price_Validation_Error"] = "INVALID_OHLC"
                updated_cnt += 1
                if pair_key: evaluated_pairs.add(pair_key)
                continue
            # 4. Gan nhan retry NO_VOLUME_DATA neu gia hop le nhung volume khong co.
            if (sub_w["volume"] <= 0).any():
                ev["Realized_Return"] = "N/A"
                ev["Outcome"] = "NO_VOLUME_DATA"
                ev["Pending_Trading_Days"] = v108_pending_trading_age(data_ts) if v108_pending_trading_age(data_ts) < 0 else max(int(ev.get("Pending_Trading_Days") or 0), len(df_after), v108_pending_trading_age(data_ts))
                ev["Retry_Age_Method"] = "OBSERVED_BARS_OR_WEEKDAY_APPROX"
                ev.update(v108_retry_transition(ev, max_retries=3, expiry_trading_days=10))
                updated_cnt += 1
                continue
            # 4. Tinh ket qua khop 100% quy uoc phien cua nhan huan luyen (T+2, T+3, T+10)
            if horizon == "T2":
                c_t2 = float(sub_w["close"].iloc[1])
                m_t2 = (float(sub_w["open"].iloc[1]) + c_t2) * 0.5
                exec_p = min(c_t2, m_t2)
                min_low = float(sub_w["low"].min())
                ret_net = ((exec_p - entry_p) / entry_p) - cost_dec
                is_win = (ret_net >= 0.010) and (((min_low - entry_p) / entry_p) > -0.045)
            elif horizon == "T3":
                max_h = float(sub_w["high"].iloc[1:5].max())
                min_low = float(sub_w["low"].min())
                ret_net = ((max_h - entry_p) / entry_p) - cost_dec
                is_win = (ret_net >= 0.022) and (((min_low - entry_p) / entry_p) > -0.045)
            else:
                max_h = float(sub_w["high"].iloc[2:10].max())
                min_low = float(sub_w["low"].min())
                ret_net = ((max_h - entry_p) / entry_p) - cost_dec
                is_win = (ret_net >= 0.055) and (((min_low - entry_p) / entry_p) > -0.060)
            ev["Realized_Return"] = round(ret_net * 100.0, 2)
            ev["Outcome"] = "WIN" if is_win else "LOSS"
            updated_cnt += 1
            if pair_key: evaluated_pairs.add(pair_key)
        except Exception:
            if curr_out != "EVALUATION_PENDING":
                ev["Outcome"] = "EVALUATION_PENDING"
                updated_cnt += 1
    return events, updated_cnt
def round_vn_tick(price: float, exchange: str = "HOSE") -> float:
    if price <= 0:
        return 0.0
    ex = exchange.upper()
    if ex in ["HNX", "UPCOM"]:
        tick = 100.0
    else:
        if price < 10000:
            tick = 10.0
        elif price < 50000:
            tick = 50.0
        else:
            tick = 100.0
    return round(round(price / tick) * tick, 0)
def parse_ssi_iboard_csv(uploaded_files) -> dict:
    iboard_map = {}
    if not uploaded_files:
        return iboard_map
    for f in uploaded_files:
        try:
            f.seek(0)
            df_raw = pd.read_csv(f, skiprows=1)
            for _, r in df_raw.iterrows():
                ck_raw = str(r.get("CK", "")).strip()
                if not ck_raw or ck_raw == "nan":
                    continue
                sym = ck_raw.split()[0].strip().upper()
                if len(sym) != 3:
                    continue
                gia_khop = pd.to_numeric(r.get("Giá"), errors="coerce")
                tc_val = pd.to_numeric(r.get("TC"), errors="coerce")
                gia_tt = float(gia_khop) if pd.notna(gia_khop) and gia_khop > 0 else (float(tc_val) if pd.notna(tc_val) else 0.0)
                if gia_tt <= 0:
                    continue
                cao_v = pd.to_numeric(r.get("Cao"), errors="coerce")
                thap_v = pd.to_numeric(r.get("Thấp"), errors="coerce")
                tkl_v = pd.to_numeric(r.get("Tổng KL"), errors="coerce")
                nn_mua = pd.to_numeric(r.get("NN mua"), errors="coerce")
                nn_ban = pd.to_numeric(r.get("NN bán"), errors="coerce")
                nn_net = (float(nn_mua) if pd.notna(nn_mua) else 0.0) - (float(nn_ban) if pd.notna(nn_ban) else 0.0)
                bid_vol = sum(float(pd.to_numeric(r.get(c), errors="coerce") or 0) for c in ("KL 1", "KL 2", "KL 3"))
                ask_vol = sum(float(pd.to_numeric(r.get(c), errors="coerce") or 0) for c in ("KL 1.1", "KL 2.1", "KL 3.1"))
                iboard_map[sym] = {
                    "close": gia_tt,
                    "tc": float(tc_val) if pd.notna(tc_val) else gia_tt,
                    "high": float(cao_v) if pd.notna(cao_v) and cao_v > 0 else gia_tt,
                    "low": float(thap_v) if pd.notna(thap_v) and thap_v > 0 else gia_tt,
                    "volume": float(tkl_v) if pd.notna(tkl_v) else 0.0,
                    "nn_mua": float(nn_mua) if pd.notna(nn_mua) else 0.0,
                    "nn_ban": float(nn_ban) if pd.notna(nn_ban) else 0.0,
                    "nn_net": nn_net,
                    "bid_ask_ratio": round(bid_vol / max(ask_vol, 1.0), 2),
                    "status": str(r.get("Phiên", "LO")).strip(),
                    "source": "CSV"
                }
        except Exception:
            pass
    return iboard_map
VN_EXTRA_HOLIDAYS = {
    "2025-01-01", "2025-01-27", "2025-01-28", "2025-01-29", "2025-01-30", "2025-01-31",
    "2025-04-07", "2025-04-30", "2025-05-01", "2025-05-02", "2025-09-01", "2025-09-02",
    "2026-01-01", "2026-01-02", "2026-02-16", "2026-02-17", "2026-02-18", "2026-02-19", "2026-02-20",
    "2026-04-26", "2026-04-27", "2026-04-30", "2026-05-01", "2026-09-02"
}
def is_vn_trading_day(d_obj) -> bool:
    if d_obj.weekday() >= 5:
        return False
    md = (d_obj.month, d_obj.day)
    if md in ((1, 1), (4, 30), (5, 1), (9, 2)):
        return False
    if d_obj.strftime("%Y-%m-%d") in VN_EXTRA_HOLIDAYS:
        return False
    return True
def get_last_vn_trading_date(ref_dt: datetime):
    cur_d = ref_dt.date()
    mins = ref_dt.hour * 60 + ref_dt.minute
    if not is_vn_trading_day(cur_d) or mins < 540:
        cur_d = cur_d - timedelta(days=1)
    for _ in range(15):
        if is_vn_trading_day(cur_d):
            return cur_d
        cur_d = cur_d - timedelta(days=1)
    return None
def get_vn_market_session_state(now_vn: datetime) -> str:
    """Vietnam cash-equity session state; all times are Vietnam local time."""
    if not is_vn_trading_day(now_vn.date()):
        return "HOLIDAY"
    n_mins = now_vn.hour * 60 + now_vn.minute
    if n_mins < 540:
        return "PRE_OPEN"
    if 540 <= n_mins < 690:
        return "MORNING_SESSION"
    if 690 <= n_mins < 780:
        return "LUNCH_BREAK"
    if 780 <= n_mins < 900:
        return "AFTERNOON_SESSION"
    return "MARKET_CLOSED"


def classify_ssi_freshness(commit_dt_vn: datetime, now_vn: datetime) -> tuple:
    """
    Session-aware freshness:
    - 09:00-11:30 and 13:00-15:00: require a recent update (15m).
    - 11:30-13:00: preserve a valid morning snapshot as SESSION_PAUSED.
    - Outside sessions: accept only a confirmed 15:00 close snapshot from the
      latest completed trading day. Never turn stale intraday data into fresh data.
    """
    if commit_dt_vn is None:
        return "DATA_UNAVAILABLE", "Không xác định được thời gian cập nhật", False

    last_tr_date = get_last_vn_trading_date(now_vn)
    if last_tr_date is None:
        return "STALE_DATA", "Không xác định được phiên giao dịch gần nhất", False

    # Reject impossible future timestamps rather than silently treating them as age zero.
    age_seconds = (now_vn - commit_dt_vn).total_seconds()
    if age_seconds < -120:
        return "INVALID_TIMESTAMP", "Timestamp snapshot nằm trong tương lai so với giờ hệ thống", False

    age_min = max(age_seconds / 60.0, 0.0)
    c_date = commit_dt_vn.date()
    c_mins = commit_dt_vn.hour * 60 + commit_dt_vn.minute
    session = get_vn_market_session_state(now_vn)

    if session == "LUNCH_BREAK":
        if c_date == now_vn.date() and 540 <= c_mins <= 690 and commit_dt_vn <= now_vn:
            return "SESSION_PAUSED", (
                f"Nghỉ trưa 11:30–13:00; giữ snapshot phiên sáng lúc "
                f"{commit_dt_vn.strftime('%H:%M')} ({int(age_min)} phút trước)"
            ), True
        return "STALE_DATA", "Không có snapshot hợp lệ của phiên sáng hôm nay trong giờ nghỉ trưa", False

    if session in {"MORNING_SESSION", "AFTERNOON_SESSION"}:
        if c_date == now_vn.date() and age_min <= 15.0:
            return "REALTIME", f"Đang cập nhật trong phiên ({int(age_min)} phút trước)", True
        if c_date == now_vn.date():
            return "STALE_DATA", f"Trễ dữ liệu trong phiên ({int(age_min)} phút trước > 15p)", False
        return "STALE_DATA", f"Dữ liệu phiên cũ ({commit_dt_vn.strftime('%Y-%m-%d %H:%M')})", False

    # Before open, after close, weekends and holidays: use last completed close only.
    if c_date == last_tr_date and c_mins >= 885:
        label = "trước giờ mở cửa" if session == "PRE_OPEN" else (
            "sau giờ đóng cửa" if session == "MARKET_CLOSED" else "ngoài phiên"
        )
        return "LAST_SESSION_DATA", (
            f"{label}; sử dụng snapshot đóng cửa ATC từ 14:45 phiên gần nhất "
            f"({last_tr_date.strftime('%d/%m')})"
        ), True

    if c_date == last_tr_date and 540 <= c_mins < 885:
        return "STALE_DATA", (
            f"Snapshot phiên {last_tr_date.strftime('%d/%m')} chưa xác nhận giá đóng cửa ATC từ 14:45"
        ), False

    return "STALE_DATA", f"Quá hạn so với phiên gần nhất ({last_tr_date.strftime('%d/%m')})", False
def v1092_validate_ssi_snapshot_frame(df: pd.DataFrame) -> dict:
    """Validate snapshot identity; report partial exchange coverage without mislabeling it as stale."""
    result = {"status": "FAIL", "issues": [], "row_count": 0, "unique_symbols": 0,
              "duplicate_symbols": 0, "exchange_counts": {}, "coverage_status": "UNKNOWN"}
    if not isinstance(df, pd.DataFrame) or df.empty:
        result["issues"].append("EMPTY_SNAPSHOT")
        return result
    result["row_count"] = int(len(df))
    if "CK" not in df.columns:
        result["issues"].append("MISSING_SYMBOL_COLUMN")
        return result
    symbols = df["CK"].astype(str).str.strip().str.upper()
    symbols = symbols[symbols.ne("") & symbols.ne("NAN")]
    result["unique_symbols"] = int(symbols.nunique())
    result["duplicate_symbols"] = int(symbols.duplicated(keep=False).sum())
    if result["duplicate_symbols"]:
        result["issues"].append("DUPLICATE_SYMBOLS")
    if "Exchange" in df.columns:
        exchanges = df["Exchange"].astype(str).str.strip().str.upper()
        exchanges = exchanges[exchanges.isin(["HOSE", "HNX", "UPCOM"])]
        result["exchange_counts"] = {k: int((exchanges == k).sum()) for k in ("HOSE", "HNX", "UPCOM")}
        missing = [k for k in ("HOSE", "UPCOM") if result["exchange_counts"].get(k, 0) == 0]
        result["coverage_status"] = "FULL_ACTIVE_EQUITY_COVERAGE" if not missing else "PARTIAL_UNIVERSE:" + ",".join(missing)
        result["hnx_equity_status"] = "HISTORICAL_ONLY_NOT_REQUIRED"
    else:
        result["coverage_status"] = "EXCHANGE_FIELD_MISSING"
        result["issues"].append("MISSING_EXCHANGE_COLUMN")
    if "sequence_id" in df.columns:
        seq = pd.to_numeric(df["sequence_id"], errors="coerce").dropna().unique()
        if len(seq) != 1:
            result["issues"].append("INCONSISTENT_SEQUENCE_ID")
    if "generated_at" in df.columns:
        ts = df["generated_at"].dropna().astype(str).str.strip().unique()
        if len(ts) != 1:
            result["issues"].append("INCONSISTENT_GENERATED_AT")
    if "last_updated" in df.columns:
        ts2 = df["last_updated"].dropna().astype(str).str.strip().unique()
        if len(ts2) > 1:
            result["issues"].append("INCONSISTENT_LAST_UPDATED")
    hard = {"EMPTY_SNAPSHOT", "MISSING_SYMBOL_COLUMN", "DUPLICATE_SYMBOLS",
            "INCONSISTENT_SEQUENCE_ID", "INCONSISTENT_GENERATED_AT", "INCONSISTENT_LAST_UPDATED"}
    result["status"] = "FAIL" if any(x in hard for x in result["issues"]) else "PASS"
    return result


@st.cache_data(ttl=45, show_spinner=False)
def _fetch_tier1_ssi_local_snapshot() -> tuple:
    now_vn = (datetime.now(timezone.utc) + timedelta(hours=7)).replace(tzinfo=None)
    commit_dt_vn = None
    commit_time_str = "N/A"
    try:
        gh_tok_m = st.secrets.get("GITHUB_TOKEN", "")
        hdr_meta = {'User-Agent': 'Mozilla/5.0', 'Accept': 'application/vnd.github.v3+json'}
        if gh_tok_m:
            hdr_meta['Authorization'] = f"token {gh_tok_m}"
        meta_url = "https://api." + "github.com" + "/repos/dinhvulong86/ai-stock-data-private/commits?path=realtime_ssi.csv&page=1&per_page=1"
        r_m = http_request_with_retry("GET", meta_url, max_retries=1, headers=hdr_meta, timeout=5)
        if r_m is not None and r_m.status_code == 200:
            meta_res = r_m.json()
            if isinstance(meta_res, list) and len(meta_res) > 0:
                commit_date_str = meta_res[0]["commit"]["committer"]["date"]
                commit_dt_utc = datetime.strptime(commit_date_str, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
                commit_dt_vn = (commit_dt_utc + timedelta(hours=7)).replace(tzinfo=None)
                commit_time_str = commit_dt_vn.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        pass
    try:
        gh_tok = st.secrets.get("GITHUB_TOKEN", "")
        hdr_gh = {'User-Agent': 'Mozilla/5.0', 'Accept': 'application/vnd.github.v3+json'}
        if gh_tok:
            hdr_gh['Authorization'] = f"token {gh_tok}"
        url_gh = "https://api." + "github.com" + "/repos/dinhvulong86/ai-stock-data-private/contents/realtime_ssi.csv"
        r_csv = http_request_with_retry("GET", url_gh, max_retries=2, headers=hdr_gh, timeout=6)
        if r_csv is None or r_csv.status_code != 200:
            code_e = r_csv.status_code if r_csv is not None else "CONN_ERR"
            return {}, {"ok": False, "err": f"GitHub CSV HTTP {code_e}", "freshness_code": "DATA_UNAVAILABLE", "is_fresh": False}
        raw_ssi_txt = base64.b64decode(r_csv.json()["content"]).decode("utf-8-sig")
        df_gh = pd.read_csv(io.StringIO(raw_ssi_txt))
        if df_gh.empty or len(df_gh) < 20:
            return {}, {"ok": False, "err": "File realtime_ssi.csv rỗng (< 20 mã)", "freshness_code": "DATA_UNAVAILABLE", "is_fresh": False}
        snapshot_check = v1092_validate_ssi_snapshot_frame(df_gh)
        if snapshot_check["status"] != "PASS":
            return {}, {"ok": False, "err": "SSI snapshot integrity failed: " + ",".join(snapshot_check["issues"]),
                        "freshness_code": "DATA_UNAVAILABLE", "is_fresh": False,
                        "snapshot_validation_status": "FAIL", "snapshot_validation_issues": snapshot_check["issues"],
                        "coverage_status": snapshot_check["coverage_status"]}
        has_row_ts = ("last_updated" in df_gh.columns) and ("generated_at" in df_gh.columns)
        seq_id_val = int(pd.to_numeric(df_gh["sequence_id"], errors="coerce").dropna().max()) if "sequence_id" in df_gh.columns and pd.to_numeric(df_gh["sequence_id"], errors="coerce").notna().any() else 0
        gen_at_str = str(df_gh["generated_at"].dropna().iloc[0]).strip() if "generated_at" in df_gh.columns and df_gh["generated_at"].notna().any() else commit_time_str
        last_upd_str = str(df_gh["last_updated"].dropna().iloc[0]).strip() if "last_updated" in df_gh.columns and df_gh["last_updated"].notna().any() else gen_at_str
        sess_date_str = str(df_gh["session_date"].dropna().iloc[0]).strip() if "session_date" in df_gh.columns and df_gh["session_date"].notna().any() else last_upd_str[:10]
        eval_dt = None
        for cand_ts in (last_upd_str, gen_at_str):
            try:
                eval_dt = datetime.strptime(cand_ts[:19], "%Y-%m-%d %H:%M:%S")
                break
            except Exception:
                pass
        if eval_dt is None:
            eval_dt = commit_dt_vn
        f_code, f_desc, f_usable = classify_ssi_freshness(eval_dt, now_vn)
        if not has_row_ts:
            f_desc = f"{f_desc} [Thiếu cột timestamp nội bộ CSV — Dùng GitHub commit]"
        snap_map = {}
        for _, r_gh in df_gh.iterrows():
            sym_gh = str(r_gh.get('CK', '')).strip().upper()
            if not sym_gh or sym_gh == "NAN":
                continue
            if len(sym_gh) != 3 and sym_gh not in ("VNINDEX", "HNXINDEX", "HNXUPCOMINDEX"):
                continue
            gia_gh = float(r_gh.get('Gia') or 0)
            if gia_gh <= 0:
                continue
            nn_buy_gh = float(r_gh.get('NNMua') or 0)
            nn_sell_gh = float(r_gh.get('NNBan') or 0)
            bid_v_gh = float(r_gh.get('BidVol') or 0)
            ask_v_gh = float(r_gh.get('AskVol') or 0)
            row_upd = str(r_gh.get('last_updated') or last_upd_str).strip()
            row_gen = str(r_gh.get('generated_at') or gen_at_str).strip()
            ex_gh = str(r_gh.get('Exchange') or '').strip().upper()
            if sym_gh in HNX_MIGRATED_TO_HOSE:
                ex_gh = "HOSE"
            elif ex_gh not in ("HOSE", "HNX", "UPCOM"):
                ex_gh = "HOSE" if sym_gh in HOSE_KNOWN else ("UPCOM" if sym_gh in UPCOM_KNOWN else "UNKNOWN")
            snap_map[sym_gh] = {
                "exchange": ex_gh,
                "bid_volume": bid_v_gh, "ask_volume": ask_v_gh,
                "close": gia_gh, "tc": float(r_gh.get('TC') or gia_gh),
                "high": float(r_gh.get('Cao') or gia_gh), "low": float(r_gh.get('Thap') or gia_gh),
                "volume": float(r_gh.get('TongKL') or 0),
                "nn_mua": nn_buy_gh, "nn_ban": nn_sell_gh, "nn_net": nn_buy_gh - nn_sell_gh,
                "bid_ask_ratio": round(bid_v_gh / max(ask_v_gh, 1.0), 2),
                "status": str(r_gh.get('Phien', 'LO')),
                "source": "SSI_LOCAL_PRIMARY",
                "generated_at": row_gen,
                "last_updated": row_upd,
                "commit_time": commit_time_str,
                "session_date": sess_date_str,
                "sequence_id": seq_id_val,
                "freshness_code": f_code
            }
        return snap_map, {
            "ok": len(snap_map) >= 20,
            "tier": "TIER_1_SSI_LOCAL",
            "source": "SSI_LOCAL_PRIMARY",
            "generated_at": gen_at_str,
            "last_updated": last_upd_str,
            "commit_time": commit_time_str,
            "session_date": sess_date_str,
            "sequence_id": seq_id_val,
            "has_row_ts": has_row_ts,
            "snapshot_validation_status": snapshot_check["status"],
            "snapshot_validation_issues": snapshot_check["issues"],
            "coverage_status": snapshot_check["coverage_status"],
            "exchange_counts": snapshot_check["exchange_counts"],
            "duplicate_symbols": snapshot_check["duplicate_symbols"],
            "freshness_code": f_code,
            "freshness": f"{f_code} ({f_desc})",
            "is_fresh": f_usable,
            "count": len(snap_map),
            "err": ""
        }
    except Exception as e:
        return {}, {"ok": False, "err": str(e)[:80], "freshness_code": "DATA_UNAVAILABLE", "is_fresh": False}
def _market_exchange_for_symbol(symbol: str, item: dict = None) -> str:
    """Infer exchange only from explicit provider metadata or an unambiguous Security Master."""
    item = item if isinstance(item, dict) else {}
    sym = str(symbol or "").strip().upper()
    if sym in HNX_MIGRATED_TO_HOSE:
        return "HOSE"
    for key in ("exchange", "market", "board", "floor", "exchangeCode", "marketCode"):
        value = str(item.get(key) or "").strip().upper()
        aliases = {"HSX": "HOSE", "HOSE": "HOSE", "HNX": "HNX", "UPCOM": "UPCOM"}
        if value in aliases:
            return aliases[value]
    memberships = []
    for ex_name, known_set in (
        ("HOSE", HOSE_KNOWN), ("UPCOM", UPCOM_KNOWN)
    ):
        if sym in known_set:
            memberships.append(ex_name)
    # Ambiguous overlaps are not guessed; Security Master must resolve them.
    return memberships[0] if len(memberships) == 1 else "UNKNOWN"


def _snapshot_exchange_coverage(snapshot: dict) -> dict:
    counts = {"HOSE": 0, "HNX": 0, "UPCOM": 0, "UNKNOWN": 0}
    for row in (snapshot or {}).values():
        ex = str(row.get("exchange", "UNKNOWN")).upper()
        counts[ex if ex in counts else "UNKNOWN"] += 1
    # Current listed-equity universe after the 2026-12-28 restructuring:
    # HOSE (Prime + Standard) and UPCoM. HNX-listed equities are historical.
    active_counts = {"HOSE": counts["HOSE"], "UPCOM": counts["UPCOM"]}
    missing = [ex for ex in ("HOSE", "UPCOM") if active_counts[ex] == 0]
    return {
        "exchange_counts": {"HOSE": counts["HOSE"], "HNX": counts["HNX"], "UPCOM": counts["UPCOM"]},
        "exchange_roles": {"HNX": "HISTORICAL_EQUITY_ONLY; NOT_REQUIRED_FOR_CURRENT_COVERAGE"},
        "unknown_exchange_count": counts["UNKNOWN"],
        "not_applicable": {"HNX_LISTED_EQUITY": "NOT_APPLICABLE_AFTER_2026-12-28"},
        "coverage_status": "FULL_ACTIVE_EQUITY_COVERAGE" if not missing
                           else "PARTIAL_UNIVERSE:" + ",".join(missing),
        "coverage_complete": not missing
    }


def _provider_snapshot_is_usable(snapshot: dict, meta: dict) -> bool:
    """A fallback is eligible only as a complete, fresh, single-provider snapshot."""
    if not isinstance(snapshot, dict) or len(snapshot) < 50:
        return False
    if not meta.get("is_fresh", False):
        return False
    coverage = _snapshot_exchange_coverage(snapshot)
    return bool(coverage["coverage_complete"])


@st.cache_data(ttl=45, show_spinner=False)
def _fetch_tier2_ssi_public_snapshot() -> tuple:
    # Tang 2 Failover: SSI iBoard Public API (Snapshot doc lap, khong tron voi Tier 1)
    now_vn = datetime.now(timezone.utc) + timedelta(hours=7)
    now_ts = now_vn.strftime("%Y-%m-%d %H:%M:%S")
    sess_date = now_vn.strftime("%Y-%m-%d")
    headers_ssi = {'User-Agent': 'Mozilla/5.0', 'Accept': 'application/json', 'Origin': 'https://ssi.com.vn', 'Referer': 'https://ssi.com.vn'}
    snap_map = {}
    errs = []
    for fl_s in ("hose", "upcom"):
        try:
            url_s = "https://iboard-query." + f"ssi.com.vn/stock/exchange/{fl_s}"
            r_s = http_request_with_retry("GET", url_s, max_retries=1, headers=headers_ssi, timeout=5)
            if r_s is None or r_s.status_code != 200:
                errs.append(f"{fl_s.upper()}:HTTP {r_s.status_code if r_s is not None else 'CONN_ERR'}")
                time.sleep(random.uniform(0.6, 1.2))
                continue
            for it_s in r_s.json().get("data", []):
                sym_s = str(it_s.get("stockSymbol") or it_s.get("code") or "").strip().upper()
                if not sym_s or classify_asset_type(sym_s) != "STOCK":
                    continue
                gia_s = float(it_s.get("matchedPrice") or it_s.get("refPrice") or 0)
                if gia_s <= 0:
                    continue
                nn_b_s = float(it_s.get("buyForeignQtty") or 0)
                nn_s_s = float(it_s.get("sellForeignQtty") or 0)
                ex_s = _market_exchange_for_symbol(sym_s, it_s)
                snap_map[sym_s] = {
                    "exchange": ex_s,
                    "close": gia_s, "tc": float(it_s.get("refPrice") or gia_s),
                    "high": float(it_s.get("highest") or gia_s), "low": float(it_s.get("lowest") or gia_s),
                    "volume": float(it_s.get("nmTotalTradedQty") or 0),
                    "nn_mua": nn_b_s, "nn_ban": nn_s_s, "nn_net": nn_b_s - nn_s_s,
                    "bid_ask_ratio": 1.0,
                    "status": str(it_s.get("tradingSessionId") or "LO"),
                    "source": "SSI_PUBLIC_API",
                    "generated_at": now_ts,
                    "last_updated": now_ts,
                    "session_date": sess_date,
                    "sequence_id": 0,
                    "freshness_code": "REALTIME"
                }
        except Exception as e:
            errs.append(f"{fl_s.upper()}:{str(e)[:35]}")
    in_sess = is_vn_trading_day(now_vn.date()) and (540 <= (now_vn.hour * 60 + now_vn.minute) <= 900)
    f_code = "REALTIME" if in_sess else "LAST_SESSION_DATA"
    cov_s = _snapshot_exchange_coverage(snap_map)
    ok_s = len(snap_map) >= 50 and cov_s["coverage_complete"]
    tier2_reason = "" if ok_s else ("PARTIAL_COVERAGE:" + cov_s["coverage_status"] if len(snap_map) >= 50 else "SSI trả về dưới 50 mã")
    record_api_status("Realtime_Tier2_SSIPublic", ok_s, tier2_reason or " | ".join(errs))
    return snap_map, {
        "ok": ok_s,
        "tier": "TIER_2_SSI_PUBLIC",
        "source": "SSI_PUBLIC_API",
        "generated_at": now_ts,
        "last_updated": now_ts,
        "session_date": sess_date,
        "sequence_id": 0,
        "has_row_ts": True,
        "freshness_code": f_code if ok_s else "DATA_UNAVAILABLE",
        "freshness": f"{f_code} (SSI Public API Failover)" if ok_s else "DATA_UNAVAILABLE",
        "is_fresh": ok_s,
        "count": len(snap_map),
        "exchange_counts": cov_s["exchange_counts"],
        "unknown_exchange_count": cov_s["unknown_exchange_count"],
        "coverage_status": cov_s["coverage_status"],
        "coverage_complete": cov_s["coverage_complete"],
        "provider_independence": "SAME_PROVIDER_AS_TIER_1_SSI",
        "err": tier2_reason or " | ".join(errs)
    }
@st.cache_data(ttl=45, show_spinner=False)
def _fetch_tier3_tcbs_fallback_snapshot() -> tuple:
    # Tang 3 Failover: TCBS Public API (Snapshot doc lap, khong tron voi Tier 1/2)
    now_vn = datetime.now(timezone.utc) + timedelta(hours=7)
    now_ts = now_vn.strftime("%Y-%m-%d %H:%M:%S")
    sess_date = now_vn.strftime("%Y-%m-%d")
    headers_tcbs = {'User-Agent': 'Mozilla/5.0', 'Accept': 'application/json'}
    snap_map = {}
    request_started = time.time()
    try:
        url_tcbs = "https://apipubaws." + "tcbs.com.vn/stock-insight/v1/stock/second-tc-price"
        response_tcbs = requests.get(url_tcbs, headers=headers_tcbs, timeout=8)
        if response_tcbs.status_code == 403:
            err_403 = "HTTP_403_FORBIDDEN"
            record_api_status("Realtime_Tier3_TCBS", False, err_403)
            return {}, {
                "ok": False, "tier": "TIER_3_TCBS_FALLBACK",
                "source": "TCBS_FALLBACK_API",
                "freshness_code": "DATA_UNAVAILABLE", "is_fresh": False,
                "count": 0, "err": err_403
            }
        response_tcbs.raise_for_status()
        res_tcbs = response_tcbs.json()
        tcbs_items = res_tcbs.get("data", []) if isinstance(res_tcbs, dict) else []
        for item_tcbs in tcbs_items:
            sym_tcbs = str(item_tcbs.get("ticker", "")).strip().upper()
            if not sym_tcbs or classify_asset_type(sym_tcbs) != "STOCK":
                continue
            gia_tcbs = float(item_tcbs.get("cp") or item_tcbs.get("rp") or 0)
            if gia_tcbs <= 0:
                continue
            nn_b_tcbs = float(item_tcbs.get("fbv") or 0)
            nn_s_tcbs = float(item_tcbs.get("fsv") or 0)
            ex_tcbs = _market_exchange_for_symbol(sym_tcbs, item_tcbs)
            snap_map[sym_tcbs] = {
                "exchange": ex_tcbs,
                "close": gia_tcbs, "tc": float(item_tcbs.get("rp") or gia_tcbs),
                "high": float(item_tcbs.get("hp") or gia_tcbs), "low": float(item_tcbs.get("lp") or gia_tcbs),
                "volume": float(item_tcbs.get("tv") or 0),
                "nn_mua": nn_b_tcbs, "nn_ban": nn_s_tcbs, "nn_net": nn_b_tcbs - nn_s_tcbs,
                "bid_ask_ratio": 1.0,
                "status": "LO",
                "source": "TCBS_FALLBACK_API",
                "generated_at": now_ts,
                "last_updated": now_ts,
                "session_date": sess_date,
                "sequence_id": 0,
                "freshness_code": "REALTIME"
            }
        in_sess = is_vn_trading_day(now_vn.date()) and (540 <= (now_vn.hour * 60 + now_vn.minute) <= 885)
        f_code = "REALTIME" if in_sess else "LAST_SESSION_DATA"
        cov_t = _snapshot_exchange_coverage(snap_map)
        latency_ms = int((time.time() - request_started) * 1000)
        # Legacy public TCBS endpoint is best-effort only; it is not the current authenticated iFlash API.
        ok_t = len(snap_map) >= 50 and cov_t["coverage_complete"] and f_code == "REALTIME"
        tcbs_reason = "" if ok_t else (
            "PARTIAL_COVERAGE:" + cov_t["coverage_status"] if len(snap_map) >= 50 and not cov_t["coverage_complete"]
            else ("NOT_REALTIME_SESSION" if f_code != "REALTIME" else "TCBS trả về dưới 50 mã")
        )
        record_api_status("Realtime_Tier3_TCBS", ok_t, tcbs_reason)
        return snap_map, {
            "ok": ok_t,
            "tier": "TIER_3_TCBS_FALLBACK",
            "source": "TCBS_FALLBACK_API",
            "generated_at": now_ts,
            "last_updated": now_ts,
            "session_date": sess_date,
            "sequence_id": 0,
            "has_row_ts": True,
            "freshness_code": f_code if ok_t else "DATA_UNAVAILABLE",
            "freshness": f"{f_code} (TCBS Failover API)" if ok_t else "DATA_UNAVAILABLE",
            "is_fresh": ok_t,
            "count": len(snap_map),
            "exchange_counts": cov_t["exchange_counts"],
            "unknown_exchange_count": cov_t["unknown_exchange_count"],
            "coverage_status": cov_t["coverage_status"],
            "coverage_complete": cov_t["coverage_complete"],
            "provider_independence": "INDEPENDENT_PROVIDER_BEST_EFFORT_PUBLIC_ENDPOINT",
            "source_access_mode": "LEGACY_PUBLIC_UNAUTHENTICATED_NOT_GUARANTEED",
            "source_latency_ms": latency_ms,
            "err": tcbs_reason
        }
    except Exception as e:
        record_api_status("Realtime_Tier3_TCBS", False, str(e)[:80])
        return {}, {"ok": False, "tier": "TIER_3_TCBS_FALLBACK", "source": "TCBS_FALLBACK_API", "freshness_code": "DATA_UNAVAILABLE", "is_fresh": False, "err": str(e)[:80]}
def get_auto_realtime_iboard() -> dict:
    """
    Multi-source market-data failover.
    Important invariant: never merge rows from different providers into one snapshot.
    SSI local -> SSI public (same provider, alternate endpoint) -> TCBS public best-effort
    -> last-known snapshot explicitly marked stale/partial -> SAFE_DATA_MODE.
    """
    now_vn = datetime.now(timezone.utc) + timedelta(hours=7)
    now_ts = now_vn.strftime("%Y-%m-%d %H:%M:%S")
    fo_state = st.session_state.setdefault("rt_failover_state", {
        "active_tier": "TIER_1_SSI_LOCAL",
        "consecutive_failures": 0,
        "consecutive_recoveries": 0,
        "last_heartbeat_ts": "N/A",
        "last_sequence_id": 0,
        "failover_reason": "NONE",
        "provider_attempts": []
    })
    attempts = []

    t1_map, t1_meta = _fetch_tier1_ssi_local_snapshot()
    t1_coverage = _snapshot_exchange_coverage(t1_map)
    t1_valid = bool(t1_meta.get("ok", False) and t1_meta.get("is_fresh", False))
    t1_full = t1_valid and t1_coverage["coverage_complete"]

    if t1_full:
        prev_seq = int(fo_state.get("last_sequence_id") or 0)
        cur_seq = int(t1_meta.get("sequence_id") or 0)
        fo_state["consecutive_failures"] = 0
        fo_state["consecutive_recoveries"] = int(fo_state.get("consecutive_recoveries") or 0) + 1
        fo_state["last_heartbeat_ts"] = now_ts
        if cur_seq > 0:
            fo_state["last_sequence_id"] = cur_seq
        fo_state["active_tier"] = "TIER_1_SSI_LOCAL"
        fo_state["failover_reason"] = "NONE"
        attempts.append({"provider": "SSI_LOCAL_GITHUB", "status": "PASS", "count": len(t1_map),
                         "coverage": t1_coverage["coverage_status"]})
        meta_out = dict(t1_meta)
        meta_out.update(t1_coverage)
        meta_out.update({
            "provider_attempts": attempts,
            "source_provider": "SSI",
            "source_access_mode": "LOCAL_GITHUB_SNAPSHOT",
            "snapshot_integrity": "SINGLE_SOURCE_PURE (SSI_LOCAL_PRIMARY)"
        })
        meta_out["failover_state"] = dict(fo_state)
        st.session_state["ssi_meta"] = meta_out
        st.session_state["rt_last_good_snapshot"] = t1_map
        st.session_state["rt_last_good_meta"] = meta_out
        record_api_status("Realtime_Primary_SSILocal", True)
        return t1_map

    # A partial but fresh SSI snapshot is a coverage failure, not a network failure.
    # Do not silently accept it as a complete market-wide universe.
    if t1_valid:
        attempts.append({"provider": "SSI_LOCAL_GITHUB", "status": "PARTIAL_COVERAGE",
                         "count": len(t1_map), "coverage": t1_coverage["coverage_status"]})
        fo_state["failover_reason"] = "PARTIAL_COVERAGE:" + t1_coverage["coverage_status"]
    else:
        attempts.append({"provider": "SSI_LOCAL_GITHUB", "status": "UNAVAILABLE",
                         "reason": str(t1_meta.get("err") or t1_meta.get("freshness") or "not fresh")[:120]})
        fo_state["failover_reason"] = str(t1_meta.get("err") or t1_meta.get("freshness") or "SSI unavailable")[:160]
        fo_state["consecutive_failures"] = int(fo_state.get("consecutive_failures") or 0) + 1
        fo_state["consecutive_recoveries"] = 0
        record_api_status("Realtime_Primary_SSILocal", False, fo_state["failover_reason"])

    # Tier 2 uses SSI's public iBoard endpoints. This is a different endpoint,
    # but not an independent provider; require complete coverage before accepting.
    t2_map, t2_meta = _fetch_tier2_ssi_public_snapshot()
    t2_cov = _snapshot_exchange_coverage(t2_map)
    if t2_meta.get("ok", False) and t2_meta.get("is_fresh", False) and t2_cov["coverage_complete"]:
        attempts.append({"provider": "SSI_PUBLIC", "status": "PASS", "count": len(t2_map),
                         "coverage": t2_cov["coverage_status"]})
        fo_state["active_tier"] = "TIER_2_SSI_PUBLIC"
        meta_out = dict(t2_meta)
        meta_out.update(t2_cov)
        meta_out.update({"provider_attempts": attempts, "source_provider": "SSI",
                         "snapshot_integrity": "SINGLE_SOURCE_PURE (SSI_PUBLIC_API)"})
        meta_out["failover_state"] = dict(fo_state)
        st.session_state["ssi_meta"] = meta_out
        st.session_state["rt_last_good_snapshot"] = t2_map
        st.session_state["rt_last_good_meta"] = meta_out
        return t2_map
    attempts.append({"provider": "SSI_PUBLIC", "status": "UNAVAILABLE_OR_PARTIAL",
                     "count": len(t2_map), "coverage": t2_cov["coverage_status"],
                     "reason": str(t2_meta.get("err", ""))[:120]})

    # Tier 3 is a best-effort public legacy TCBS endpoint already used by this app.
    # It is not the current authenticated TCBS iFlash OpenAPI; never imply SLA or guaranteed access.
    tcbs_cooling, tcbs_until = v1010_provider_is_in_cooldown("TCBS_PUBLIC_LEGACY")
    if tcbs_cooling:
        t3_map, t3_meta = {}, {
            "ok": False, "tier": "TIER_3_TCBS_FALLBACK",
            "source": "TCBS_FALLBACK_API", "freshness_code": "COOLDOWN",
            "is_fresh": False, "err": f"HTTP_403_COOLDOWN_UNTIL_{tcbs_until}"
        }
    else:
        t3_map, t3_meta = _fetch_tier3_tcbs_fallback_snapshot()
        if "403" in str(t3_meta.get("err", "")):
            v1010_provider_set_cooldown(
                "TCBS_PUBLIC_LEGACY", V1010_TCBS_403_COOLDOWN_MIN,
                str(t3_meta.get("err", "HTTP 403"))
            )
    t3_cov = _snapshot_exchange_coverage(t3_map)
    if t3_meta.get("ok", False) and t3_meta.get("is_fresh", False) and t3_cov["coverage_complete"]:
        attempts.append({"provider": "TCBS_PUBLIC_LEGACY", "status": "PASS", "count": len(t3_map),
                         "coverage": t3_cov["coverage_status"]})
        fo_state["active_tier"] = "TIER_3_TCBS_FALLBACK"
        fo_state["last_heartbeat_ts"] = now_ts
        meta_out = dict(t3_meta)
        meta_out.update(t3_cov)
        meta_out.update({"provider_attempts": attempts, "source_provider": "TCBS",
                         "snapshot_integrity": "SINGLE_SOURCE_PURE (TCBS_PUBLIC_LEGACY)"})
        meta_out["failover_state"] = dict(fo_state)
        st.session_state["ssi_meta"] = meta_out
        st.session_state["rt_last_good_snapshot"] = t3_map
        st.session_state["rt_last_good_meta"] = meta_out
        return t3_map
    attempts.append({"provider": "TCBS_PUBLIC_LEGACY", "status": "UNAVAILABLE_OR_PARTIAL",
                     "count": len(t3_map), "coverage": t3_cov["coverage_status"],
                     "reason": str(t3_meta.get("err", ""))[:120]})

    # Preserve a fresh SSI partial snapshot for visibility, but explicitly mark it
    # PARTIAL_UNIVERSE. Downstream market-wide decisions must respect this flag.
    if t1_valid:
        partial_meta = dict(t1_meta)
        partial_meta.update(t1_coverage)
        partial_meta.update({
            "ok": False,
            "tier": "TIER_1_SSI_LOCAL_PARTIAL",
            "source_provider": "SSI",
            "freshness_code": "PARTIAL_UNIVERSE",
            "freshness": "PARTIAL_UNIVERSE — nguồn SSI mới nhưng thiếu độ phủ sàn; không được coi là toàn thị trường",
            "is_fresh": True,
            "provider_attempts": attempts,
            "fallback_reason": fo_state["failover_reason"],
            "snapshot_integrity": "SINGLE_SOURCE_PURE_PARTIAL (SSI_LOCAL_PRIMARY)"
        })
        partial_meta["failover_state"] = dict(fo_state)
        fo_state["active_tier"] = "TIER_1_SSI_LOCAL_PARTIAL"
        st.session_state["ssi_meta"] = partial_meta
        st.session_state["rt_last_good_snapshot"] = t1_map
        st.session_state["rt_last_good_meta"] = partial_meta
        return t1_map

    # Last known snapshot is explicitly stale; never relabel as real-time.
    cached_rt = st.session_state.get("rt_last_good_snapshot")
    cached_meta = st.session_state.get("rt_last_good_meta")
    if isinstance(cached_rt, dict) and len(cached_rt) >= 20:
        stale_meta = dict(cached_meta) if isinstance(cached_meta, dict) else {}
        stale_meta.update({
            "ok": False,
            "tier": "TIER_4_STALE_CACHE",
            "source": f"STALE_CACHE ({stale_meta.get('source', 'UNKNOWN')})",
            "freshness_code": "STALE_DATA",
            "freshness": f"STALE_DATA — bản chụp gần nhất lúc {stale_meta.get('last_updated', 'N/A')}",
            "is_fresh": False,
            "provider_attempts": attempts,
            "snapshot_integrity": "STALE_SNAPSHOT_CACHE"
        })
        stale_meta["failover_state"] = dict(fo_state)
        fo_state["active_tier"] = "TIER_4_STALE_CACHE"
        st.session_state["ssi_meta"] = stale_meta
        return cached_rt

    fo_state["active_tier"] = "SAFE_DATA_MODE"
    st.session_state["ssi_meta"] = {
        "ok": False, "tier": "SAFE_DATA_MODE", "source": "NONE",
        "source_provider": "NONE", "generated_at": "N/A", "last_updated": "N/A",
        "session_date": "N/A", "sequence_id": 0, "freshness_code": "DATA_UNAVAILABLE",
        "freshness": "DATA_UNAVAILABLE (SAFE DATA MODE — khóa chức năng phụ thuộc dữ liệu)",
        "is_fresh": False, "count": 0, "provider_attempts": attempts,
        "failover_state": dict(fo_state), "snapshot_integrity": "NO_SNAPSHOT_SAFE_MODE"
    }
    return {}

import time
@st.cache_data(ttl=300, show_spinner=False)
def _cached_fetch_ohlc(sym: str, orig_sym: str, is_index: bool, days: int, end_ts: int, start_ts: int, today_str: str) -> tuple:
    time.sleep(0.05)
    df = pd.DataFrame()
    errs = []
    def _has_dividend_anomaly(df_check: pd.DataFrame) -> bool:
        if df_check.empty or len(df_check) < 5 or is_index:
            return False
        rets = df_check['close'].pct_change().abs().dropna()
        return bool((rets > 0.165).any())
    try:
        url_vci = "https://trading." + "vietcap.com.vn/api/chart/OHLCChart/gap"
        vci_symbol = "UPINDEX" if orig_sym == "HNXUPCOMINDEX" else sym
        payload_vci = {"timeFrame": "ONE_DAY", "symbols": [vci_symbol], "to": end_ts, "countBack": min(int(days * 0.75), 1000)}
        headers_vci = {'User-Agent': 'Mozilla/5.0', 'Content-Type': 'application/json', 'Origin': 'https://vietcap.com.vn', 'Referer': 'https://vietcap.com.vn'}
        r_vci = http_request_with_retry("POST", url_vci, max_retries=2, json=payload_vci, headers=headers_vci, timeout=8)
        res_vci = r_vci.json() if (r_vci is not None and r_vci.status_code == 200) else None
        if isinstance(res_vci, list) and len(res_vci) > 0:
            d = res_vci[0]
            if isinstance(d, dict) and d.get('t') and len(d.get('t')) >= 30:
                df_tmp = pd.DataFrame({
                    'time': pd.to_datetime(pd.to_numeric(d.get('t')), unit='s').strftime('%Y-%m-%d'),
                    'open': pd.to_numeric(d.get('o'), errors='coerce'),
                    'high': pd.to_numeric(d.get('h'), errors='coerce'),
                    'low': pd.to_numeric(d.get('l'), errors='coerce'),
                    'close': pd.to_numeric(d.get('c'), errors='coerce'),
                    'volume': pd.to_numeric(d.get('v'), errors='coerce')
                })
                if not is_index:
                    for col in ['open', 'high', 'low', 'close']:
                        if df_tmp[col].iloc[-1] < 1000:
                            df_tmp[col] = df_tmp[col] * 1000
                df_tmp = df_tmp.dropna().sort_values('time').reset_index(drop=True)
                if not _has_dividend_anomaly(df_tmp):
                    df = df_tmp
    except Exception as e:
        errs.append(f"VCI:{str(e)[:40]}")
    if df.empty:
        try:
            ep_dnse = "/chart-api/v2/ohlcs/index" if is_index else "/chart-api/v2/ohlcs/stock"
            url_dnse = "https://services." + "entrade.com.vn" + ep_dnse
            params_dnse = {"symbol": sym, "resolution": "1D", "from": start_ts, "to": end_ts}
            r_dnse = http_request_with_retry("GET", url_dnse, max_retries=2, params=params_dnse, headers={'User-Agent': 'Mozilla/5.0'}, timeout=8)
            res_dnse = r_dnse.json() if (r_dnse is not None and r_dnse.status_code == 200) else None
            if isinstance(res_dnse, dict) and res_dnse.get('t') and len(res_dnse.get('t')) >= 30:
                df_tmp = pd.DataFrame({
                    'time': pd.to_datetime(pd.to_numeric(res_dnse.get('t')), unit='s').strftime('%Y-%m-%d'),
                    'open': pd.to_numeric(res_dnse.get('o'), errors='coerce'),
                    'high': pd.to_numeric(res_dnse.get('h'), errors='coerce'),
                    'low': pd.to_numeric(res_dnse.get('l'), errors='coerce'),
                    'close': pd.to_numeric(res_dnse.get('c'), errors='coerce'),
                    'volume': pd.to_numeric(res_dnse.get('v'), errors='coerce')
                })
                if not is_index:
                    for col in ['open', 'high', 'low', 'close']:
                        if df_tmp[col].iloc[-1] < 1000:
                            df_tmp[col] = df_tmp[col] * 1000
                df_tmp = df_tmp.dropna().sort_values('time').reset_index(drop=True)
                if not _has_dividend_anomaly(df_tmp):
                    df = df_tmp
        except Exception as e:
            errs.append(f"DNSE:{str(e)[:40]}")
    if df.empty and not is_index:
        try:
            url_sim = "https://api." + f"simplize.vn/api/historical/quote/prices/{sym}?page=0&size={min(int(days * 0.75), 1000)}"
            r_sim = http_request_with_retry("GET", url_sim, max_retries=2, headers={'User-Agent': 'Mozilla/5.0'}, timeout=8)
            res_sim = r_sim.json() if (r_sim is not None and r_sim.status_code == 200) else {}
            items = res_sim.get('data', [])
            if isinstance(items, list) and len(items) >= 30:
                raw_df = pd.DataFrame(items)
                df_tmp = pd.DataFrame({
                    'time': pd.to_datetime(raw_df.get('date'), unit='s').dt.strftime('%Y-%m-%d'),
                    'open': pd.to_numeric(raw_df.get('priceOpen'), errors='coerce'),
                    'high': pd.to_numeric(raw_df.get('priceHigh'), errors='coerce'),
                    'low': pd.to_numeric(raw_df.get('priceLow'), errors='coerce'),
                    'close': pd.to_numeric(raw_df.get('priceClose'), errors='coerce'),
                    'volume': pd.to_numeric(raw_df.get('totalVolume'), errors='coerce')
                })
                for col in ['open', 'high', 'low', 'close']:
                    if df_tmp[col].iloc[-1] < 1000:
                        df_tmp[col] = df_tmp[col] * 1000
                df_tmp = df_tmp.dropna().sort_values('time').reset_index(drop=True)
                df = df_tmp
        except Exception as e:
            errs.append(f"SIM:{str(e)[:40]}")
    if df.empty and not is_index:
        try:
            start_date = (datetime.strptime(today_str, '%Y-%m-%d') - timedelta(days=days)).strftime('%Y-%m-%d')
            url_vnd = "https://finfo-api." + f"vndirect.com.vn/v4/stock_prices?sort=date&q=code:{sym}~date:gte:{start_date}&size={min(int(days * 0.75), 1000)}"
            r_vnd = http_request_with_retry("GET", url_vnd, max_retries=2, headers={'User-Agent': 'Mozilla/5.0'}, timeout=8)
            res_vnd = r_vnd.json() if (r_vnd is not None and r_vnd.status_code == 200) else {}
            items = res_vnd.get('data', [])
            if isinstance(items, list) and len(items) >= 30:
                raw_df = pd.DataFrame(items)
                df_tmp = pd.DataFrame({
                    'time': raw_df['date'].astype(str).str[:10],
                    'open': pd.to_numeric(raw_df['open'], errors='coerce'),
                    'high': pd.to_numeric(raw_df['high'], errors='coerce'),
                    'low': pd.to_numeric(raw_df['low'], errors='coerce'),
                    'close': pd.to_numeric(raw_df['close'], errors='coerce'),
                    'volume': pd.to_numeric(raw_df['nmVolume'], errors='coerce')
                })
                for col in ['open', 'high', 'low', 'close']:
                    if df_tmp[col].iloc[-1] < 1000:
                        df_tmp[col] = df_tmp[col] * 1000
                df = df_tmp.dropna().sort_values('time').reset_index(drop=True)
        except Exception as e:
            errs.append(f"VND:{str(e)[:40]}")
    if df.empty and is_index:
        try:
            start_date = (datetime.strptime(today_str, '%Y-%m-%d') - timedelta(days=days)).strftime('%Y-%m-%d')
            end_date = (datetime.strptime(today_str, '%Y-%m-%d') + timedelta(days=1)).strftime('%Y-%m-%d')
            ticker_vn = "^VNINDEX" if orig_sym == "VNINDEX" else ("^HNX" if orig_sym == "HNXINDEX" else None)
            if ticker_vn is None:
                raise ValueError("Yahoo Finance không có mã fallback đáng tin cậy cho HNXUPCOMINDEX; giữ DATA_UNAVAILABLE thay vì dùng nhầm ^HNX.")
            df_yf = yf.download(ticker_vn, start=start_date, end=end_date, progress=False, auto_adjust=True)
            if df_yf is not None and not df_yf.empty:
                if isinstance(df_yf.columns, pd.MultiIndex):
                    df_yf.columns = df_yf.columns.get_level_values(0)
                df_yf = df_yf.reset_index()
                df_yf = df_yf.loc[:, ('Date', 'Open', 'High', 'Low', 'Close', 'Volume')].copy()
                df_yf.columns = ['time', 'open', 'high', 'low', 'close', 'volume']
                df_yf['time'] = pd.to_datetime(df_yf['time']).dt.strftime('%Y-%m-%d')
                for col in ['open', 'high', 'low', 'close', 'volume']:
                    df_yf[col] = pd.to_numeric(df_yf[col], errors='coerce')
                df = df_yf.dropna().sort_values('time').reset_index(drop=True)
        except Exception as e:
            errs.append(f"YF:{str(e)[:40]}")
    return df, " | ".join(errs)
def get_stock_data(symbol: str, days: int = 550) -> pd.DataFrame:
    now_vn = datetime.now(timezone.utc) + timedelta(hours=7)
    today_str = now_vn.strftime('%Y-%m-%d')
    end_ts = int(now_vn.timestamp())
    start_ts = int((now_vn - timedelta(days=days)).timestamp())
    sym = symbol.upper().strip()
    orig_sym = sym
    is_index = sym in ["VNINDEX", "HNXINDEX", "HNXUPCOMINDEX", "HNX", "VN30", "HNX30"]
    if sym == "HNXINDEX": sym = "HNX"
    df, err_detail = _cached_fetch_ohlc(sym, orig_sym, is_index, days, end_ts, start_ts, today_str)
    if df.empty:
        record_api_status("Historical_OHLC", False, f"{orig_sym}: {err_detail or 'Trống dữ liệu'}")
        return df
    df = df.drop_duplicates(subset=['time'], keep='last').sort_values('time').reset_index(drop=True)
    df = df[(df['close'] > 0) & (df['high'] >= df['low'])].reset_index(drop=True)
    record_api_status("Historical_OHLC", True)
    return df
def get_stock_data_checked(symbol: str, days: int = 550, min_bars: int = 55) -> dict:
    df = get_stock_data(symbol, days=days)
    if df.empty:
        return {"df": df, "status": "DATA_UNAVAILABLE", "legacy_status": "UNTRUSTED", "data_score": 0, "data_issues": ["EMPTY_DATA"], "reason": f"Không có dữ liệu lịch sử cho {symbol}", "last_time": None, "age_days": 999, "bars": 0}
    last_t = str(df['time'].iloc[-1])
    now_vn = datetime.now(timezone.utc) + timedelta(hours=7)
    try:
        dt_last = datetime.strptime(last_t, "%Y-%m-%d")
        age_days = max((now_vn.date() - dt_last.date()).days, 0)
    except Exception as e:
        record_api_status("Data_Integrity", False, f"{symbol} sai định dạng ngày {last_t}: {e}")
        return {"df": df, "status": "DATA_UNAVAILABLE", "legacy_status": "UNTRUSTED", "data_score": 0, "data_issues": ["INVALID_DATE"], "reason": f"Sai định dạng thời gian phiên cuối ({last_t})", "last_time": last_t, "age_days": 999, "bars": len(df)}
    if len(df) < min_bars:
        return {"df": df, "status": "DATA_UNAVAILABLE", "legacy_status": "UNTRUSTED", "data_score": 0, "data_issues": [f"INSUFFICIENT_BARS({len(df)}/{min_bars})"], "reason": f"Thiếu số phiên tối thiểu ({len(df)}/{min_bars} phiên)", "last_time": last_t, "age_days": age_days, "bars": len(df)}
    invalid_ohlc = int(((df['close'] <= 0) | (df['high'] < df['low']) | (df['volume'] < 0)).sum())
    if invalid_ohlc > 0:
        record_api_status("Data_Integrity", False, f"{symbol} có {invalid_ohlc} nến OHLCV bất thường")
        return {"df": df, "status": "DATA_UNAVAILABLE", "legacy_status": "UNTRUSTED", "data_score": 0, "data_issues": [f"INVALID_OHLCV({invalid_ohlc})"], "reason": f"Phát hiện {invalid_ohlc} phiên lỗi cấu trúc giá/khối lượng", "last_time": last_t, "age_days": age_days, "bars": len(df)}
    issues = []
    score = 100
    zero_vol_cnt = int((df['volume'].tail(30) == 0).sum())
    if zero_vol_cnt >= 5:
        issues.append(f"LOW_LIQ_BARS({zero_vol_cnt}/30)")
        score -= 10
    if age_days > 5:
        issues.append(f"STALE_DATA({age_days}d)")
        score = max(40, score - min(45, (age_days - 5) * 8))
        return {"df": df, "status": "DATA_WARNING", "legacy_status": "DEGRADED", "data_score": score, "data_issues": issues, "reason": f"Dữ liệu lịch sử trễ {age_days} ngày (Phiên cuối: {last_t})", "last_time": last_t, "age_days": age_days, "bars": len(df)}
    if age_days >= 3 and now_vn.weekday() < 5:
        issues.append(f"MINOR_LAG({age_days}d)")
        score -= 5
    return {"df": df, "status": "DATA_OK", "legacy_status": "TRUSTED", "data_score": max(score, 60), "data_issues": issues, "reason": "OK", "last_time": last_t, "age_days": age_days, "bars": len(df)}
def get_intraday_vol_multiplier() -> float:
    # Tinh he so phong dai khoi luong du phong ca ngay theo dung gio khop lenh HOSE/HNX/KRX (240 phut: 09:15-11:30 & 13:00-14:45)
    now_vn = datetime.now(timezone.utc) + timedelta(hours=7)
    if now_vn.weekday() >= 5:
        return 1.0
    mins_from_midnight = now_vn.hour * 60 + now_vn.minute
    if mins_from_midnight < 555 or mins_from_midnight >= 885:
        return 1.0
    elif 555 <= mins_from_midnight <= 690:
        elapsed = max(mins_from_midnight - 555, 10)
    elif 690 < mins_from_midnight < 780:
        elapsed = 135
    else:
        elapsed = 135 + (mins_from_midnight - 780)
    raw_mult = 240.0 / float(elapsed)
    return round(min(raw_mult * 0.85, 3.5), 2) if elapsed < 60 else round(min(raw_mult, 3.0), 2)
@st.cache_data(ttl=300, show_spinner=False)
def merge_realtime_iboard(df_hist: pd.DataFrame, symbol: str, iboard_data: dict) -> tuple:
    """
    Add a clearly identifiable same-day realtime observation to daily OHLC.
    The realtime row is an in-progress daily bar, not a completed EOD candle.
    Never fabricate it when the ticker or price is missing.
    """
    if not isinstance(df_hist, pd.DataFrame) or df_hist.empty:
        return df_hist, None
    if not isinstance(iboard_data, dict) or not iboard_data:
        return df_hist, None

    sym_key = str(symbol or "").strip().upper()
    # Normalize ticker lookup so lower/mixed-case keys cannot silently suppress overlay.
    rt_source = None
    for key, value in iboard_data.items():
        if str(key).strip().upper() == sym_key and isinstance(value, dict):
            rt_source = value
            break
    if rt_source is None:
        return df_hist, None

    rt = dict(rt_source)
    def _rt_num(*keys, default=0.0):
        for key in keys:
            try:
                value = pd.to_numeric(rt.get(key), errors="coerce")
                if pd.notna(value) and np.isfinite(float(value)):
                    return float(value)
            except (TypeError, ValueError):
                continue
        return float(default)

    df = df_hist.copy()
    today_str = (datetime.now(timezone.utc) + timedelta(hours=7)).strftime('%Y-%m-%d')
    is_idx_sym = sym_key in ("VNINDEX", "HNXINDEX", "HNXUPCOMINDEX", "VN30", "HNX30")
    gia_tt = _rt_num("close", "Gia", "price")
    if gia_tt <= 0:
        return df_hist, None

    rt["close"] = gia_tt
    rt["tc"] = _rt_num("tc", "refPrice", "ThamChieu", default=float(df["close"].iloc[-1]))
    rt["open"] = _rt_num("open", "GiaMoCua")
    rt["high"] = _rt_num("high", "GiaCaoNhat", default=gia_tt)
    rt["low"] = _rt_num("low", "GiaThapNhat", default=gia_tt)
    rt["volume"] = _rt_num("volume", "TongKL", "totalVolume")

    # Normalize VND/thousand-VND scale consistently with historical OHLC.
    if not is_idx_sym and gia_tt < 1000.0 and float(df['close'].iloc[-1]) >= 1000.0:
        for k_p in ("close", "tc", "high", "low", "open"):
            if float(rt.get(k_p, 0) or 0) > 0:
                rt[k_p] = float(rt[k_p]) * 1000.0
        gia_tt = float(rt["close"])

    tc_tt = float(rt["tc"]) if float(rt["tc"]) > 0 else float(df['close'].iloc[-1])
    open_tt = float(rt["open"])
    if open_tt <= 0:
        open_tt = float(df['open'].iloc[-1]) if str(df['time'].iloc[-1]) == today_str else tc_tt
    cao_tt = max(float(rt["high"]), gia_tt, open_tt)
    thap_raw = float(rt["low"]) if float(rt["low"]) > 0 else gia_tt
    thap_tt = min(thap_raw, gia_tt, open_tt)
    vol_tt = max(float(rt["volume"]), 0.0)

    if str(df['time'].iloc[-1]) == today_str:
        df.loc[df.index[-1], 'open'] = open_tt
        df.loc[df.index[-1], 'close'] = gia_tt
        df.loc[df.index[-1], 'high'] = max(float(df['high'].iloc[-1]), cao_tt)
        df.loc[df.index[-1], 'low'] = min(float(df['low'].iloc[-1]), thap_tt)
        if vol_tt > 0:
            df.loc[df.index[-1], 'volume'] = max(float(df['volume'].iloc[-1]), vol_tt)
    else:
        new_row = pd.DataFrame([{
            'time': today_str, 'open': open_tt, 'high': cao_tt,
            'low': thap_tt, 'close': gia_tt, 'volume': vol_tt
        }])
        df = pd.concat([df, new_row], ignore_index=True)

    rt["overlay_date"] = today_str
    rt["overlay_type"] = "INTRADAY_PARTIAL_BAR"
    return df, rt
HOSE_KNOWN = {'AAA','AAM','AAT','ABR','ABS','ABT','ACB','ACC','ACG','ACL','ADG','ADP','ADS','AGG','AGM','AGR','ANV','APG','APH','ASG','ASM','ASP','AST','BAF','BBC','BCE','BCG','BCM','BFC','BHN','BIC','BID','BKG','BMC','BMI','BMP','BRC','BSI','BTP','BTT','BVH','BWE','C32','C47','CCI','CCL','CDC','CHP','CIG','CII','CKG','CLC','CLL','CLW','CMG','CMV','CMX','CNG','COM','CRC','CRE','CSM','CSV','CTD','CTF','CTG','CTI','CTR','CTS','CVT','D2D','DAH','DAT','DBC','DBD','DBT','DC4','DCL','DCM','DGC','DGW','DHA','DHC','DHG','DHM','DIG','DLG','DMC','DPG','DPM','DPR','DQC','DRC','DRH','DRL','DSN','DTA','DTL','DTT','DVP','DXG','DXS','DXV','EIB','ELC','EMC','EVE','EVF','EVG','FCM','FCN','FDC','FIR','FIT','FMC','FPT','FRT','FTS','GAS','GDT','GEG','GEX','GIL','GMC','GMD','GMH','GSP','GTA','GVR','HAG','HAH','HAI','HAP','HAR','HAS','HAX','HBC','HCD','HCM','HDB','HDC','HDG','HHP','HHS','HHV','HID','HII','HMC','HNA','HNG','HPG','HPX','HQC','HRC','HSG','HSL','HT1','HTG','HTI','HTL','HTN','HTV','HU1','HU3','HUB','HVH','HVN','HVX','ICT','IDI','IJC','ILB','IMP','ITA','ITC','ITD','JVC','KBC','KDC','KDH','KHG','KHP','KMR','KOS','KPF','KSB','L10','LAF','LBM','LCG','LCM','LDG','LEC','LGC','LGL','LHG','LIX','LM8','LPB','LSS','MBB','MCM','MCP','MDG','MHC','MIG','MSB','MSH','MSN','MWG','NAF','NAV','NBB','NCT','NHA','NHH','NHT','NKG','NLG','NNC','NO1','NSC','NT2','NTL','NVL','NVT','OCB','OGC','OPC','ORS','PAC','PAN','PC1','PDN','PDR','PET','PGC','PGD','PGI','PGV','PHC','PHR','PIT','PJT','PLP','PLX','PMG','PNC','PNJ','POM','POW','PPC','PSH','PTB','PTC','PTL','PVD','PVP','PVT','QBS','QCG','RAL','RDP','REE','S4A','SAB','SAM','SAV','SBA','SBT','SBV','SC5','SCD','SCR','SCS','SFC','SFG','SFI','SGN','SGR','SGT','SHA','SHB','SHI','SHP','SIP','SJD','SJF','SJS','SKG','SMA','SMB','SMC','SPM','SRC','SRF','SSB','SSC','SSI','ST8','STB','STG','STK','SVC','SVD','SVI','SVT','SZC','SZL','TBC','TCB','TCD','TCH','TCI','TCL','TCM','TCO','TCR','TCT','TCX','TDC','TDG','TDH','TDM','TDP','TDW','TEG','THG','THI','TIP','TIX','TLD','TLG','TLH','TMP','TMS','TMT','TN1','TNA','TNC','TNH','TNI','TNT','TPB','TPC','TRA','TRC','TSC','TTA','TTB','TTE','TTF','TV2','TVB','TVS','TVT','TYA','UIC','VAF','VCA','VCB','VCF','VCG','VCI','VCK','VCP','VDS','VFG','VGC','VHC','VHM','VIB','VIC','VID','VIP','VIX','VJC','VMD','VND','VNE','VNG','VNL','VNM','VNS','VOS','VPB','VPD','VPG','VPH','VPI','VPL','VPS','VRC','VRE','VSC','VSH','VSI','VTB','VTO','VTP','YBM','YEG'}
HNX_MIGRATED_TO_HOSE = {'ADC','ALT','AMC','AME','AMV','API','APS','ARM','ATS','BAB','BAX','BBS','BCC','BCF','BED','BKC','BNA','BPC','BTS','BTW','BVS','BXH','C69','CAG','CAN','CAP','CAR','CCR','CDN','CEO','CET','CIA','CJC','CKV','CLH','CLM','CMC','CMS','CPC','CSC','CST','CTB','CTP','CTT','CX8','D11','DAD','DAE','DC2','DHP','DHT','DIH','DL1','DNC','DNP','DP3','DS3','DST','DTD','DTG','DTK','DVM','DXP','EBS','ECI','EID','EVS','FID','GDW','GIC','GKM','GLT','GMA','GMX','HAD','HAT','HBS','HCC','HCT','HDA','HEV','HGM','HHC','HJS','HKT','HLC','HLD','HMH','HMR','HOM','HTC','HUT','HVT','ICG','IDC','IDJ','IDV','INC','INN','IPA','ITQ','IVS','KDM','KHS','KKC','KMT','KSD','KSF','KST','KSV','KTS','L14','L18','L40','LAS','LBE','LCD','LDP','LHC','LIG','MAC','MAS','MBG','MBS','MCC','MCF','MCO','MDC','MED','MEL','MIC','MKV','MST','MVB','NAG','NAP','NBC','NBP','NBW','NDN','NDX','NET','NFC','NHC','NRC','NSH','NST','NTH','NTP','NVB','OCH','ONE','PBP','PCE','PCH','PCT','PDB','PEN','PGN','PGS','PGT','PHN','PIA','PIC','PJC','PLC','PMB','PMC','PMP','PMS','POT','PPE','PPP','PPS','PPT','PPY','PRC','PRE','PSC','PSD','PSE','PSI','PSW','PTD','PTI','PTS','PTX','PV2','PVB','PVC','PVG','PVI','PVS','QHD','QST','QTC','RCL','S55','S99','SAF','SCG','SCI','SD5','SD9','SDC','SDG','SDN','SDU','SEB','SED','SFN','SGC','SGD','SGH','SHE','SHN','SHS','SJ1','SJE','SLS','SMN','SMT','SPC','SRA','SSM','STC','STP','SVN','SZB','TA9','TD6','TDT','TET','TFC','THB','THD','THS','THT','TIG','TJC','TKU','TMB','TMC','TMX','TNG','TOT','TPP','TSB','TTC','TTH','TTL','TTT','TV3','TV4','TVC','TVD','TXM','UNI','V12','V21','VBC','VC1','VC2','VC3','VC6','VC7','VC9','VCC','VCM','VCS','VDL','VE1','VE3','VE4','VFS','VGP','VGS','VHE','VHL','VIF','VIG','VIT','VLA','VMC','VMS','VNC','VNF','VNR','VNT','VSA','VSM','VTC','VTH','VTJ','VTV','VTZ','WCS','WSS','X20'}
HNX_LEGACY_UNMAPPED = {'AAV','APP','ART','BDB','BLF','BSC','BST','CCM','CTC','CTM','DDG','DNM','DPC','DVG','DZM','KLF','KSQ','KTT','L43','L61','L62','MIM','PCG','PVL','PXK','SD6','SDA','SPI','TAR','TBX','TC6','TDN','TKC','TPH','VE8'}
HOSE_KNOWN = HOSE_KNOWN | HNX_MIGRATED_TO_HOSE
HNX_KNOWN = set()  # HNX-listed equities are no longer an active universe after 2026-12-28.
UPCOM_KNOWN = {'AAH','AAS','AAV','ABB','ABI','ACV','AGP','AGX','AMS','APF','AVC','BCR','BDG','BGE','BLI','BMJ','BOT','BSH','BSR','BVB','C4G','DDV','FOX','G36','GDA','HNG','KLB','LTG','MCH','MML','MSR','MVN','NAB','OIL','PGB','PHP','QNS','QTP','SGP','TVN','VAB','VEA','VGI','VGT','VOC','VTP'}
ETF_KNOWN = {'E1VFVN30','FUEVFVND','FUESSVFL','FUESSV30','FUESSV50','FUEMAV30','FUEMAVND','FUEKIV30','FUEKIVFS','FUEIP100','FUEFCV50','FUEBFVND'}
INDEX_KNOWN = {'VNINDEX','HNXINDEX','HNX','VN30','HNX30','HNXUPCOMINDEX'}
def classify_asset_type(symbol: str, api_type: str = "") -> str:
    sym = symbol.upper().strip()
    t_up = str(api_type or "").upper().strip()
    if sym in INDEX_KNOWN or t_up in ("INDEX", "IDX"):
        return "OTHER"
    if sym in ETF_KNOWN or sym.startswith("FUE") or sym.startswith("E1V") or t_up in ("ETF", "FUND"):
        return "ETF"
    if (len(sym) == 8 and sym.startswith("C")) or t_up in ("CW", "WARRANT", "COVERED_WARRANT"):
        return "CW"
    if len(sym) == 3 and sym.isalpha() and t_up in ("", "STOCK", "EQUITY", "CS", "IFC"):
        return "STOCK"
    return "OTHER"
def _parse_vndirect_security_record(it: dict, sym_override: str = "", source_tag: str = "VNDIRECT_API", updated_ts: str = "") -> dict:
    sym = (sym_override or str(it.get("code", ""))).upper().strip()
    fl = str(it.get("floor", "")).upper().strip()
    exchange = "HOSE" if sym in HNX_MIGRATED_TO_HOSE else (fl if fl in ("HOSE", "HNX", "UPCOM") else "UNKNOWN")
    api_t = str(it.get("type", "")).upper().strip()
    refined_type = classify_asset_type(sym, api_t)
    raw_st_val = it.get("status")
    raw_st = str(raw_st_val).upper().strip() if (raw_st_val is not None and pd.notna(raw_st_val)) else ""
    if not raw_st or raw_st in ("NAN", "NONE"):
        listing_status = "UNVERIFIED"
        trading_status = "DATA_GAP_UNVERIFIED"
    elif raw_st in ("LISTED", "ACTIVE", "NORMAL"):
        listing_status = "LISTED"
        if refined_type == "STOCK" and exchange in ACTIVE_EQUITY_EXCHANGES:
            trading_status = "ACTIVE_TRADABLE"
        else:
            trading_status = "DATA_GAP_UNVERIFIED"
    elif any(k in raw_st for k in ("DELIST", "CANCEL", "EXPIRE")):
        listing_status = raw_st
        trading_status = "HALTED_OR_DELISTED"
    elif any(k in raw_st for k in ("HALT", "SUSPEND", "RESTRICT", "STOP")):
        listing_status = raw_st
        trading_status = "OFFICIAL_HALTED"
    else:
        listing_status = raw_st
        trading_status = "HALTED_OR_DELISTED"
    is_tradable = (refined_type == "STOCK") and (exchange in ACTIVE_EQUITY_EXCHANGES) and (trading_status == "ACTIVE_TRADABLE")
    ts_now = updated_ts or (datetime.now(timezone.utc) + timedelta(hours=7)).strftime("%Y-%m-%d %H:%M:%S")
    return {
        "Symbol": sym,
        "Exchange": exchange,
        "Asset_Type": refined_type,
        "Listing_Status": listing_status,
        "Source": source_tag,
        "Last_Updated": ts_now,
        "Trading_Status": trading_status,
        "is_tradable": is_tradable
    }
SM_CACHE_GH_FILE = "security_master_cache.json"
SM_SCHEMA_VERSION = "SM_V10.0.8.2_R2"
EXPECTED_EXCHANGE_MIN = {"HOSE": 650, "HNX": 0, "UPCOM": 700}
ACTIVE_EQUITY_EXCHANGES = ("HOSE", "UPCOM")
HNX_EQUITY_MIGRATION_EFFECTIVE_DATE = "2026-12-28"
SSI_STATUS_ACTIVE_SET = {"N", "NORMAL", "LISTED", "ACTIVE", "A", "0"}
SSI_STATUS_HALTED_SET = {"H", "HALT", "HALTED", "SUSPEND", "SUSPENDED", "RESTRICT", "RESTRICTED", "STOP", "STOPPED", "T"}
SSI_STATUS_DELISTED_SET = {"DELIST", "DELISTED", "CANCEL", "CANCELLED", "EXPIRE", "EXPIRED"}
def _evaluate_sm_universe_quality(master_map: dict, source_name: str, generated_ts: str, epoch_val: float, err_type: str = "NONE", err_detail: str = "", has_explicit_status: bool = True) -> tuple:
    # Normalize the full 299-symbol migration set, including stale persistent-cache records.
    master_map = dict(master_map or {})
    for migrated_symbol in HNX_MIGRATED_TO_HOSE:
        cached_row = master_map.get(migrated_symbol)
        if isinstance(cached_row, dict):
            normalized_row = dict(cached_row)
            normalized_row["Exchange"] = "HOSE"
            if normalized_row.get("Asset_Type") == "STOCK" and normalized_row.get("Trading_Status") == "ACTIVE_TRADABLE":
                normalized_row["is_tradable"] = True
            master_map[migrated_symbol] = normalized_row
    ex_total_counts = {"HOSE": 0, "HNX": 0, "UPCOM": 0, "UNKNOWN": 0}
    ex_stock_counts = {"HOSE": 0, "HNX": 0, "UPCOM": 0}
    ex_tradable_counts = {"HOSE": 0, "HNX": 0, "UPCOM": 0}
    type_counts = {}
    verified_stocks = 0
    verified_listing_cnt = 0
    verified_cross_cnt = 0
    missing_status_cnt = 0
    for rec in master_map.values():
        ex_k = rec.get("Exchange", "UNKNOWN")
        tp_k = rec.get("Asset_Type", "OTHER")
        ex_total_counts[ex_k] = ex_total_counts.get(ex_k, 0) + 1
        type_counts[tp_k] = type_counts.get(tp_k, 0) + 1
        if tp_k == "STOCK" and ex_k in ex_stock_counts:
            ex_stock_counts[ex_k] += 1
        if rec.get("Listing_Status") == "LISTED":
            verified_listing_cnt += 1
        if bool(rec.get("in_vci", False)):
            verified_cross_cnt += 1
        if rec.get("Trading_Status") == "DATA_GAP_UNVERIFIED" or rec.get("Listing_Status") == "UNVERIFIED":
            missing_status_cnt += 1
        if rec.get("is_tradable"):
            verified_stocks += 1
            if ex_k in ex_tradable_counts:
                ex_tradable_counts[ex_k] += 1
    missing_floors = [fl for fl in ACTIVE_EQUITY_EXCHANGES if ex_stock_counts.get(fl, 0) < 100]
    has_active_equity_markets = (len(missing_floors) == 0)
    has_asset_types = (type_counts.get("STOCK", 0) >= 800) and ((type_counts.get("ETF", 0) + type_counts.get("CW", 0)) >= 1)
    has_status_field = has_explicit_status and (missing_status_cnt < max(len(master_map) * 0.25, 1))
    meets_5_criteria = (len(master_map) >= 1000) and has_active_equity_markets and has_asset_types and has_status_field
    if len(master_map) == 0:
        u_stat = "EMPTY"
    elif meets_5_criteria:
        u_stat = "COMPLETE_UNIVERSE"
    elif has_status_field and not has_active_equity_markets and verified_stocks > 0:
        u_stat = "PARTIAL_UNIVERSE"
    elif verified_cross_cnt >= 800 and has_active_equity_markets:
        u_stat = "DEGRADED_CROSS"
    else:
        u_stat = "PARTIAL_VERIFICATION"
    final_map = {}
    for sym_k, rec_v in master_map.items():
        r_c = dict(rec_v)
        row_cross = bool(r_c.get("in_vci", False))
        cross_tag = "YES (SSI+VIETCAP)" if row_cross else ("YES (CACHE)" if source_name == "GITHUB_CACHE" else "NO (SINGLE_SOURCE)")
        if u_stat in ("PARTIAL_VERIFICATION", "DEGRADED_CROSS"):
            r_c["Trading_Status"] = "DATA_GAP_UNVERIFIED"
            r_c["is_tradable"] = False
            if r_c.get("Listing_Status") == "LISTED" and row_cross and bool(r_c.get("has_recent_trade", False)):
                v_lvl = "VERIFIED_LISTING_CROSS"
                v_conf = "MEDIUM"
            elif r_c.get("Listing_Status") == "LISTED":
                v_lvl = "VERIFIED_LISTING"
                v_conf = "MEDIUM"
            else:
                v_lvl = "PARTIAL_VERIFICATION"
                v_conf = "LOW"
        else:
            if r_c.get("is_tradable"):
                v_lvl = "VERIFIED_TRADING"
                v_conf = "HIGH"
            elif r_c.get("Listing_Status") == "LISTED":
                v_lvl = "VERIFIED_LISTING"
                v_conf = "MEDIUM"
            else:
                v_lvl = "PARTIAL_VERIFICATION"
                v_conf = "LOW"
        r_c["Verification_Source"] = r_c.get("Source", source_name)
        r_c["Verification_Timestamp"] = generated_ts
        r_c["Verification_Level"] = v_lvl
        r_c["Verification_Evidence"] = f"Listing={r_c.get('Listing_Status')} | Trading={r_c.get('Trading_Status')} | CrossCheck={cross_tag}"
        r_c["Verification_Confidence"] = v_conf
        final_map[sym_k] = r_c
    if u_stat == "PARTIAL_VERIFICATION":
        verified_stocks = 0
        ex_tradable_counts = {"HOSE": 0, "HNX": 0, "UPCOM": 0}
    # DEGRADED_CROSS: allow only individual securities with dual-source confirmation,
    # explicit LISTED status and recent trade evidence; all others remain fail-closed.
    if u_stat == "DEGRADED_CROSS":
        verified_stocks = 0
        ex_tradable_counts = {"HOSE": 0, "HNX": 0, "UPCOM": 0}
        for sym_k, rec_k in final_map.items():
            eligible_cross = (
                rec_k.get("Asset_Type") == "STOCK"
                and rec_k.get("Exchange") in ("HOSE", "HNX", "UPCOM")
                and rec_k.get("Listing_Status") == "LISTED"
                and bool(rec_k.get("in_vci", False))
                and bool(rec_k.get("has_recent_trade", False))
                and rec_k.get("Trading_Status") not in ("OFFICIAL_HALTED", "HALTED_OR_DELISTED")
            )
            rec_k["is_tradable"] = bool(eligible_cross)
            rec_k["Trading_Status"] = "ACTIVE_TRADABLE" if eligible_cross else "DATA_GAP_UNVERIFIED"
            rec_k["Verification_Level"] = "VERIFIED_CROSS_TRADING" if eligible_cross else rec_k.get("Verification_Level", "PARTIAL_VERIFICATION")
            rec_k["Verification_Confidence"] = "MEDIUM" if eligible_cross else "LOW"
            if eligible_cross:
                verified_stocks += 1
                ex_tradable_counts[rec_k["Exchange"]] += 1
    allowed_scopes = []
    if u_stat in ("COMPLETE_UNIVERSE", "PARTIAL_UNIVERSE", "DEGRADED_CROSS"):
        for fl in ("HOSE", "UPCOM"):
            min_verified = 20 if u_stat == "DEGRADED_CROSS" else 100
            min_ratio = 0.25 if u_stat == "DEGRADED_CROSS" else 0.70
            if ex_tradable_counts.get(fl, 0) >= min_verified and (ex_tradable_counts.get(fl, 0) / max(ex_stock_counts.get(fl, 1), 1)) >= min_ratio:
                allowed_scopes.append(fl)
    scope_label = "ALL_ACTIVE_EQUITY_MARKETS" if len(allowed_scopes) == 2 else (" + ".join(allowed_scopes) if allowed_scopes else ("DEGRADED_CROSS (CONDITIONAL)" if u_stat == "DEGRADED_CROSS" else "NONE"))
    umc_by_ex = {}
    for fl in ("HOSE", "UPCOM"):
        exp_n = max(ex_stock_counts.get(fl, 0), EXPECTED_EXCHANGE_MIN[fl])
        ver_n = ex_tradable_counts.get(fl, 0)
        umc_by_ex[fl] = {"expected": exp_n, "listed": ex_stock_counts.get(fl, 0), "verified_tradable": ver_n, "umc_pct": round((ver_n / max(exp_n, 1)) * 100.0, 1)}
    tot_exp_all = sum(umc_by_ex[fl]["expected"] for fl in ("HOSE", "UPCOM"))
    umc_total_pct = round((verified_stocks / max(tot_exp_all, 1)) * 100.0, 1)
    meta = {
        "schema_version": SM_SCHEMA_VERSION,
        "source": source_name,
        "status": u_stat,
        "total": len(final_map),
        "verified_listing": verified_listing_cnt,
        "verified_cross": verified_cross_cnt,
        "verified_stocks": verified_stocks,
        "exchanges": ex_total_counts,
        "stock_by_exchange": ex_stock_counts,
        "tradable_by_exchange": ex_tradable_counts,
        "umc_by_exchange": umc_by_ex,
        "umc_total_pct": umc_total_pct,
        "allowed_scopes": allowed_scopes,
        "scope_label": scope_label,
        "types": type_counts,
        "missing_floors": missing_floors,
        "generated_at": generated_ts,
        "last_verified_at": generated_ts,
        "cache_loaded_at": None,
        "epoch": epoch_val,
        "error_type": err_type,
        "api_error": err_detail,
        "meets_5_criteria": meets_5_criteria
    }
    return final_map, meta
@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_tier1_vndirect_master() -> tuple:
    vnd_map = {}
    now_dt = datetime.now(timezone.utc) + timedelta(hours=7)
    now_ts = now_dt.strftime("%Y-%m-%d %H:%M:%S")
    page = 1
    page_size = 1000
    max_pages = 8
    try:
        while page <= max_pages:
            url_bulk = "https://finfo-api." + f"vndirect.com.vn/v4/stocks?q=floor:HOSE,UPCOM&size={page_size}&page={page}"
            r_vnd = http_request_with_retry("GET", url_bulk, max_retries=2, headers={'User-Agent': 'Mozilla/5.0', 'Accept': 'application/json'}, timeout=6)
            if r_vnd is None or r_vnd.status_code != 200:
                err_d = f"HTTP {r_vnd.status_code if r_vnd is not None else 'CONN_ERR'}"
                record_api_status("SecurityMaster_Tier1_VNDirect", False, f"QUERY_OR_HTTP_ERROR: {err_d}")
                return _evaluate_sm_universe_quality({}, "VNDIRECT_API", now_ts, now_dt.timestamp(), "QUERY_OR_HTTP_ERROR", err_d)
            res_vnd = r_vnd.json()
            items_vnd = res_vnd.get("data", [])
            if not isinstance(items_vnd, list) or len(items_vnd) == 0:
                if page == 1:
                    err_d = "API kết nối thành công nhưng trả về danh mục rỗng (data=[])"
                    record_api_status("SecurityMaster_Tier1_VNDirect", False, f"QUERY_OR_EMPTY_ERROR: {err_d}")
                    return _evaluate_sm_universe_quality({}, "VNDIRECT_API", now_ts, now_dt.timestamp(), "QUERY_OR_EMPTY_ERROR", err_d)
                break
            for it_vnd in items_vnd:
                rec_vnd = _parse_vndirect_security_record(it_vnd, source_tag="VNDIRECT_API", updated_ts=now_ts)
                if rec_vnd["Symbol"]:
                    rec_vnd["in_vci"] = False
                    rec_vnd["has_recent_trade"] = True
                    vnd_map[rec_vnd["Symbol"]] = rec_vnd
            tot_pages = int(res_vnd.get("totalPages") or 0)
            if (tot_pages > 0 and page >= tot_pages) or len(items_vnd) < page_size:
                break
            page += 1
    except requests.exceptions.RequestException as e:
        err_d = f"CONNECTION_ERROR: {str(e)[:75]}"
        record_api_status("SecurityMaster_Tier1_VNDirect", False, err_d)
        return _evaluate_sm_universe_quality({}, "VNDIRECT_API", now_ts, now_dt.timestamp(), "CONNECTION_ERROR", err_d)
    except Exception as e:
        err_d = f"PARSE_ERROR: {str(e)[:75]}"
        record_api_status("SecurityMaster_Tier1_VNDirect", False, err_d)
        return _evaluate_sm_universe_quality({}, "VNDIRECT_API", now_ts, now_dt.timestamp(), "PARSE_ERROR", err_d)
    f_map, meta = _evaluate_sm_universe_quality(vnd_map, "VNDIRECT_API", now_ts, now_dt.timestamp(), "NONE", "", has_explicit_status=True)
    record_api_status("SecurityMaster_Tier1_VNDirect", meta["status"] == "COMPLETE_UNIVERSE", "" if meta["status"] == "COMPLETE_UNIVERSE" else f"{meta['status']}: {meta['total']} mã | Sàn: {meta['exchanges']}")
    return f_map, meta
@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_tier2_cross_source_master() -> tuple:
    ssi_map = {}
    vci_listing_map = {}
    now_dt = datetime.now(timezone.utc) + timedelta(hours=7)
    now_ts = now_dt.strftime("%Y-%m-%d %H:%M:%S")
    headers_ssi = {'User-Agent': 'Mozilla/5.0', 'Accept': 'application/json', 'Origin': 'https://iboard.ssi.com.vn', 'Referer': 'https://iboard.ssi.com.vn/'}
    has_status_field = False
    errs = []
    try:
        url_vci_all = "https://trading." + "vietcap.com.vn/api/price/symbols/getAll"
        r_vci_all = http_request_with_retry("GET", url_vci_all, max_retries=2, headers={'User-Agent': 'Mozilla/5.0', 'Accept': 'application/json', 'Origin': 'vietcap.com.vn', 'Referer': 'vietcap.com.vn'}, timeout=6)
        if r_vci_all is not None and r_vci_all.status_code == 200:
            vci_items = r_vci_all.json()
            if isinstance(vci_items, list):
                for it_v in vci_items:
                    sym_v = str(it_v.get("symbol") or it_v.get("code") or "").upper().strip()
                    bd_v = str(it_v.get("board") or it_v.get("floor") or "").upper().strip()
                    tp_v = str(it_v.get("type") or "").upper().strip()
                    if sym_v in HNX_MIGRATED_TO_HOSE:
                        bd_v = "HOSE"
                    if sym_v and bd_v in ACTIVE_EQUITY_EXCHANGES:
                        vci_listing_map[sym_v] = {"exchange": bd_v, "type": classify_asset_type(sym_v, tp_v)}
            record_api_status("SecurityMaster_Tier2_Vietcap", len(vci_listing_map) > 0, "" if len(vci_listing_map) > 0 else "Vietcap trả về 0 mã")
        else:
            record_api_status("SecurityMaster_Tier2_Vietcap", False, f"HTTP {r_vci_all.status_code if r_vci_all is not None else 'CONN_ERR'}")
    except Exception as e:
        record_api_status("SecurityMaster_Tier2_Vietcap", False, str(e)[:70])
    for fl_ssi in ("hose", "upcom"):
        try:
            url_ssi = "https://iboard-query." + f"ssi.com.vn/stock/exchange/{fl_ssi}"
            r_s = http_request_with_retry("GET", url_ssi, max_retries=2, headers=headers_ssi, timeout=6)
            if r_s is None or r_s.status_code != 200:
                errs.append(f"{fl_ssi.upper()}:HTTP {r_s.status_code if r_s is not None else 'CONN_ERR'}")
                continue
            data_s = r_s.json().get("data", [])
            if not isinstance(data_s, list) or len(data_s) == 0:
                errs.append(f"{fl_ssi.upper()}:EMPTY")
                continue
            for it_s in data_s:
                sym_s = str(it_s.get("stockSymbol") or it_s.get("code") or "").upper().strip()
                if not sym_s:
                    continue
                st_type_raw = str(it_s.get("stockType") or it_s.get("type") or "").upper().strip()
                refined_type = classify_asset_type(sym_s, st_type_raw)
                in_vci = (sym_s in vci_listing_map) and (vci_listing_map[sym_s]["exchange"] == fl_ssi.upper())
                px_s = float(it_s.get("matchedPrice") or it_s.get("refPrice") or 0)
                vol_s = float(it_s.get("nmTotalTradedQty") or 0)
                has_recent_trade = (px_s > 0) and (vol_s > 0)
                raw_st_val = it_s.get("stockStatus") if it_s.get("stockStatus") is not None else it_s.get("tradingStatus")
                raw_st = str(raw_st_val).upper().strip() if (raw_st_val is not None and pd.notna(raw_st_val)) else ""
                if raw_st and raw_st not in ("NAN", "NONE"):
                    has_status_field = True
                    if raw_st in SSI_STATUS_ACTIVE_SET:
                        l_stat = "LISTED"
                        t_stat = "ACTIVE_TRADABLE" if refined_type == "STOCK" else "DATA_GAP_UNVERIFIED"
                    elif raw_st in SSI_STATUS_HALTED_SET:
                        l_stat = raw_st
                        t_stat = "OFFICIAL_HALTED"
                    elif raw_st in SSI_STATUS_DELISTED_SET:
                        l_stat = raw_st
                        t_stat = "HALTED_OR_DELISTED"
                    else:
                        l_stat = raw_st
                        t_stat = "UNKNOWN_STATUS"
                else:
                    l_stat = "LISTED" if (in_vci and has_recent_trade) else "UNVERIFIED"
                    t_stat = "DATA_GAP_UNVERIFIED"
                is_tr = (refined_type == "STOCK") and (t_stat == "ACTIVE_TRADABLE")
                src_lbl = "SSI+VIETCAP_CROSS_VERIFIED" if in_vci else "SSI_EXCHANGE_MASTER"
                ssi_map[sym_s] = {
                    "Symbol": sym_s,
                    "Exchange": fl_ssi.upper(),
                    "Asset_Type": refined_type,
                    "Listing_Status": l_stat,
                    "Source": src_lbl,
                    "Last_Updated": now_ts,
                    "Trading_Status": t_stat,
                    "in_vci": in_vci,
                    "has_recent_trade": has_recent_trade,
                    "is_tradable": is_tr
                }
        except Exception as e:
            errs.append(f"{fl_ssi.upper()}:{str(e)[:35]}")
    err_str = " | ".join(errs)
    src_summary = "SSI+VIETCAP_CROSS_SOURCE" if len(vci_listing_map) > 0 else "SSI_EXCHANGE_MASTER"
    f_map, meta = _evaluate_sm_universe_quality(ssi_map, src_summary, now_ts, now_dt.timestamp(), "PARTIAL_OR_CONN_ERR" if err_str else "NONE", err_str, has_explicit_status=has_status_field)
    record_api_status("SecurityMaster_Tier2_CrossSource", meta["status"] in ("COMPLETE_UNIVERSE", "PARTIAL_UNIVERSE"), "" if meta["status"] in ("COMPLETE_UNIVERSE", "PARTIAL_UNIVERSE") else f"{meta['status']}: {meta['total']} mã (Cross-Verified: {meta['verified_cross']}) | {err_str}")
    return f_map, meta
def save_sm_cache_to_github(master_map: dict, meta: dict) -> bool:
    if not master_map or len(master_map) < 500 or meta.get("status") not in ("COMPLETE_UNIVERSE", "PARTIAL_UNIVERSE"):
        return False
    try:
        token = st.secrets.get("GITHUB_TOKEN", "")
        if not token:
            return False
        api_url = "https://api." + "github.com" + f"/repos/{JOURNAL_GH_REPO}/contents/{SM_CACHE_GH_FILE}"
        headers = {"Authorization": f"token {token}", "Accept": "application/vnd.github.v3+json"}
        sha = None
        r_get = requests.get(api_url, headers=headers, timeout=6)
        if r_get.status_code == 200:
            sha = r_get.json().get("sha")
        import json
        cache_doc = {
            "schema_version": SM_SCHEMA_VERSION,
            "source": meta.get("source", "UNKNOWN"),
            "status": meta.get("status", "PARTIAL_UNIVERSE"),
            "generated_at": meta.get("generated_at", ""),
            "last_verified_at": meta.get("last_verified_at", ""),
            "epoch": meta.get("epoch", 0),
            "coverage_scope": meta.get("exchanges", {}),
            "stock_by_exchange": meta.get("stock_by_exchange", {}),
            "tradable_by_exchange": meta.get("tradable_by_exchange", {}),
            "allowed_scopes": meta.get("allowed_scopes", []),
            "verified_stocks": meta.get("verified_stocks", 0),
            "records": master_map
        }
        json_str = json.dumps(cache_doc, ensure_ascii=False)
        payload = {
            "message": f"Persist Security Master Cache ({meta.get('generated_at', '')})",
            "content": base64.b64encode(json_str.encode("utf-8")).decode("utf-8")
        }
        if sha:
            payload["sha"] = sha
        r_put = requests.put(api_url, json=payload, headers=headers, timeout=10)
        return r_put.status_code in (200, 201)
    except Exception:
        return False
@st.cache_data(ttl=1800, show_spinner=False)
def load_sm_cache_from_github() -> tuple:
    try:
        token = st.secrets.get("GITHUB_TOKEN", "")
        headers = {"Accept": "application/vnd.github.v3+json"}
        if token:
            headers["Authorization"] = f"token {token}"
        api_url = "https://api." + "github.com" + f"/repos/{JOURNAL_GH_REPO}/contents/{SM_CACHE_GH_FILE}"
        r = requests.get(api_url, headers=headers, timeout=6)
        if r.status_code != 200:
            return {}, None
        import json
        raw_json = base64.b64decode(r.json()["content"]).decode("utf-8")
        doc = json.loads(raw_json)
        if not isinstance(doc, dict) or doc.get("schema_version") != SM_SCHEMA_VERSION:
            return {}, None
        recs = doc.get("records", {})
        if not isinstance(recs, dict) or len(recs) < 500:
            return {}, None
        gen_at = doc.get("generated_at", "UNKNOWN")
        ver_at = doc.get("last_verified_at", gen_at)
        f_map, meta = _evaluate_sm_universe_quality(recs, doc.get("source", "GITHUB_CACHE"), gen_at, float(doc.get("epoch") or 0), "NONE", "", has_explicit_status=True)
        meta["last_verified_at"] = ver_at
        return f_map, meta
    except Exception:
        return {}, None
def get_bulk_security_master() -> tuple:
    CACHE_TTL_SEC = 24 * 3600
    now_dt = datetime.now(timezone.utc) + timedelta(hours=7)
    now_ts = now_dt.strftime("%Y-%m-%d %H:%M:%S")
    t1_map, t1_meta = _fetch_tier1_vndirect_master()
    if t1_map and t1_meta.get("status") in ("COMPLETE_UNIVERSE", "PARTIAL_UNIVERSE") and t1_meta.get("verified_stocks", 0) > 0:
        m_out = dict(t1_meta)
        m_out["operating_mode"] = "NORMAL"
        m_out["active_tier"] = "TIER_1_VNDIRECT"
        m_out["cache_status"] = f"FRESH_API (Xác minh lúc {now_ts})"
        m_out["cache_updated_at"] = now_ts
        if st.session_state.get("sm_persisted_epoch") != m_out["epoch"]:
            if save_sm_cache_to_github(t1_map, m_out):
                st.session_state["sm_persisted_epoch"] = m_out["epoch"]
        st.session_state["sm_last_good_map"] = t1_map
        st.session_state["sm_last_good_meta"] = m_out
        return t1_map, m_out
    t2_map, t2_meta = _fetch_tier2_cross_source_master()
    # Tier 2B: Private SSI snapshot is an observed-universe fallback only.
    # It has no authoritative exchange/listing-status fields, so it MUST NOT open trading gates.
    ssi_observed_map, ssi_observed_meta = ({}, {"ok": False, "err": "NOT_NEEDED", "freshness": "NOT_NEEDED"})
    if not (t2_map and t2_meta.get("status") in ("COMPLETE_UNIVERSE", "PARTIAL_UNIVERSE") and t2_meta.get("verified_stocks", 0) > 0):
        ssi_observed_map, ssi_observed_meta = _fetch_tier1_ssi_local_snapshot()
    t1_err_txt = f"VNDirect [{t1_meta.get('error_type', 'ERR')}]: {t1_meta.get('api_error', '')}"
    if t2_map and t2_meta.get("status") in ("COMPLETE_UNIVERSE", "PARTIAL_UNIVERSE") and t2_meta.get("verified_stocks", 0) > 0:
        m_out = dict(t2_meta)
        m_out["operating_mode"] = "NORMAL"
        m_out["active_tier"] = "TIER_2_CROSS_VERIFIED"
        m_out["api_error"] = f"{t1_err_txt} -> Chuyển Tầng 2 đạt chuẩn ({m_out['scope_label']})"
        m_out["cache_status"] = f"FRESH_TIER2 (Xác minh lúc {now_ts})"
        m_out["cache_updated_at"] = now_ts
        if st.session_state.get("sm_persisted_epoch") != m_out["epoch"]:
            if save_sm_cache_to_github(t2_map, m_out):
                st.session_state["sm_persisted_epoch"] = m_out["epoch"]
        st.session_state["sm_last_good_map"] = t2_map
        st.session_state["sm_last_good_meta"] = m_out
        return t2_map, m_out
    if isinstance(ssi_observed_map, dict) and len(ssi_observed_map) >= 20 and bool(ssi_observed_meta.get("is_fresh", False)):
        # Candidate-7: SSI exchange-board feed is treated as evidence of exchange presence
        # and recent market activity, NOT as proof of every legal/trading-status field.
        # This creates a DEGRADED analysis scope instead of globally locking all analysis.
        observed_master = dict(t2_map) if isinstance(t2_map, dict) else {}
        ex_counts = {"HOSE": 0, "HNX": 0, "UPCOM": 0}
        active_count = 0
        for observed_symbol, observed_row in ssi_observed_map.items():
            sym_o = str(observed_symbol).strip().upper()
            if not sym_o or sym_o in ("VNINDEX", "HNXINDEX", "HNXUPCOMINDEX") or classify_asset_type(sym_o) != "STOCK":
                continue
            ex_o = str(observed_row.get("exchange") or "UNKNOWN").upper()
            if ex_o not in ("HOSE", "UPCOM"):
                ex_o = "HOSE" if sym_o in HOSE_KNOWN else ("UPCOM" if sym_o in UPCOM_KNOWN else "UNKNOWN")
            if ex_o == "UNKNOWN":
                continue
            px_o = float(observed_row.get("close") or 0.0)
            vol_o = float(observed_row.get("volume") or 0.0)
            bid_o = float(observed_row.get("bid_volume") or 0.0)
            ask_o = float(observed_row.get("ask_volume") or 0.0)
            has_market_evidence = px_o > 0 and (vol_o > 0 or bid_o > 0 or ask_o > 0)
            if not has_market_evidence:
                continue
            ex_counts[ex_o] += 1
            active_count += 1
            prior = dict(observed_master.get(sym_o, {}))
            # Preserve stronger official/cross-source fields where present.
            prior.update({
                "Symbol": sym_o,
                "Exchange": "HOSE" if sym_o in HNX_MIGRATED_TO_HOSE else (prior.get("Exchange") if prior.get("Exchange") in ("HOSE", "HNX", "UPCOM") else ex_o),
                "Asset_Type": "STOCK",
                "Listing_Status": prior.get("Listing_Status") if prior.get("Listing_Status") not in (None, "", "UNVERIFIED") else "LISTED_OBSERVED_SSI_EXCHANGE_FEED",
                "Source": "SSI_EXCHANGE_FEED_OBSERVED",
                "Last_Updated": str(observed_row.get("last_updated") or ssi_observed_meta.get("last_updated") or "UNKNOWN"),
                "Trading_Status": "ACTIVE_MARKET_EVIDENCE_SSI",
                # This flag means eligible for quantitative analysis under DEGRADED mode;
                # it does not claim official exchange verification or guarantee execution.
                "is_tradable": True,
                "Verification_Level": "SSI_ACTIVE_FEED_EVIDENCE",
                "Verification_Confidence": "MEDIUM",
                "Verification_Evidence": f"SSI exchange endpoint observation; exchange={ex_o}; price={px_o}; volume={vol_o}; freshness={ssi_observed_meta.get('freshness_code', 'UNKNOWN')}",
                "Observed_Price": px_o,
                "Observed_Volume": vol_o,
                "Observed_Bid_Volume": bid_o,
                "Observed_Ask_Volume": ask_o,
                "SSI_Evidence_Timestamp": str(observed_row.get("last_updated") or ssi_observed_meta.get("last_updated") or "UNKNOWN")
            })
            observed_master[sym_o] = prior
        allowed_scopes = [ex for ex in ("HOSE", "UPCOM") if ex_counts[ex] >= 10]
        if active_count >= 20 and allowed_scopes:
            observed_meta = {
                "schema_version": SM_SCHEMA_VERSION,
                "status": "PARTIAL_UNIVERSE",
                "operating_mode": "DEGRADED",
                "active_tier": "TIER_2B_SSI_EXCHANGE_FEED_EVIDENCE",
                "source": "SSI_EXCHANGE_FEED_OBSERVED",
                "generated_at": ssi_observed_meta.get("generated_at", "UNKNOWN"),
                "last_verified_at": ssi_observed_meta.get("last_updated", "UNKNOWN"),
                "total": active_count,
                "verified_stocks": active_count,
                "verified_listing": active_count,
                "verified_cross": int(t2_meta.get("verified_cross", 0) or 0),
                "exchanges": ex_counts,
                "stock_by_exchange": ex_counts,
                "tradable_by_exchange": ex_counts,
                "allowed_scopes": allowed_scopes,
                "scope_label": " + ".join(allowed_scopes) + " (SSI active-feed evidence; DEGRADED)",
                "umc_by_exchange": {ex: {"expected": EXPECTED_EXCHANGE_MIN[ex], "listed": ex_counts[ex], "verified_tradable": ex_counts[ex], "umc_pct": round(ex_counts[ex] / max(EXPECTED_EXCHANGE_MIN[ex], 1) * 100, 1)} for ex in ("HOSE", "UPCOM")},
                "umc_total_pct": round(active_count / max(sum(EXPECTED_EXCHANGE_MIN.values()), 1) * 100, 1),
                "missing_floors": [ex for ex in ("HOSE", "UPCOM") if ex not in allowed_scopes],
                "cache_loaded_at": now_ts,
                "cache_updated_at": ssi_observed_meta.get("last_updated", "UNKNOWN"),
                "cache_status": f"SSI_FEED_EVIDENCE ({active_count} mã; không phải xác nhận pháp lý độc lập)",
                "api_error": f"{t1_err_txt} | {t2_meta.get('api_error', 'Tier2 unavailable')} | SSI freshness={ssi_observed_meta.get('freshness', 'UNKNOWN')}",
                "evidence_scope": "SSI exchange endpoint observation supports exchange presence and recent market activity only; official halt/restriction notices must override this evidence."
            }
            st.session_state["sm_last_observed_map"] = observed_master
            st.session_state["sm_last_observed_meta"] = observed_meta
            st.session_state["sm_last_good_map"] = observed_master
            st.session_state["sm_last_good_meta"] = observed_meta
            return observed_master, observed_meta
    cached_map = st.session_state.get("sm_last_good_map")
    cached_meta = st.session_state.get("sm_last_good_meta")
    if not cached_map or not cached_meta:
        gh_map, gh_meta = load_sm_cache_from_github()
        if gh_map and gh_meta:
            cached_map, cached_meta = gh_map, gh_meta
            st.session_state["sm_last_good_map"] = gh_map
            st.session_state["sm_last_good_meta"] = gh_meta
    t2_err_txt = f"Tier2 [{t2_meta.get('status', 'ERR')}]: {t2_meta.get('verified_cross', 0)} mã xác minh chéo SSI+VCI, thiếu trạng thái giao dịch"
    combined_api_err = f"{t1_err_txt} | {t2_err_txt}"
    if isinstance(cached_map, dict) and len(cached_map) > 0 and isinstance(cached_meta, dict):
        orig_epoch = float(cached_meta.get("epoch") or 0)
        orig_gen_at = cached_meta.get("generated_at", "UNKNOWN")
        orig_ver_at = cached_meta.get("last_verified_at", orig_gen_at)
        age_sec = max(now_dt.timestamp() - orig_epoch, 0.0) if orig_epoch > 0 else 999999.0
        if age_sec <= CACHE_TTL_SEC:
            deg_map = {}
            for sym_k, rec_v in cached_map.items():
                r_copy = dict(rec_v)
                r_copy["Source"] = f"PERSISTENT_CACHE ({cached_meta.get('source', 'CACHE')})"
                r_copy["Last_Updated"] = orig_gen_at
                deg_map[sym_k] = r_copy
            deg_meta = dict(cached_meta)
            deg_meta["operating_mode"] = "DEGRADED"
            deg_meta["active_tier"] = "TIER_3_PERSISTENT_CACHE"
            deg_meta["generated_at"] = orig_gen_at
            deg_meta["last_verified_at"] = orig_ver_at
            deg_meta["cache_loaded_at"] = now_ts
            deg_meta["cache_status"] = f"VALID_CACHE (Tạo: {orig_gen_at} | Xác minh: {orig_ver_at} | Đọc lại: {now_ts} | Tuổi: {age_sec/3600:.1f}h)"
            deg_meta["cache_updated_at"] = orig_gen_at
            deg_meta["api_error"] = combined_api_err
            return deg_map, deg_meta
        else:
            safe_meta = dict(t2_meta if t2_map else t1_meta)
            safe_meta["operating_mode"] = "SAFE_MODE"
            safe_meta["active_tier"] = "NONE_SAFE_MODE"
            safe_meta["cache_loaded_at"] = now_ts
            safe_meta["cache_status"] = f"EXPIRED_CACHE (Tạo: {orig_gen_at} | Quá hạn {age_sec/3600:.1f}h > 24h)"
            safe_meta["cache_updated_at"] = orig_gen_at
            safe_meta["api_error"] = combined_api_err
            return {}, safe_meta
    safe_base_map = t2_map if isinstance(t2_map, dict) else {}
    safe_meta = dict(t2_meta if t2_map else t1_meta)
    safe_meta["operating_mode"] = "SAFE_MODE"
    safe_meta["active_tier"] = "DEGRADED_CROSS_READONLY" if t2_meta.get("status") == "DEGRADED_CROSS" else ("TIER_2_LISTING_ONLY" if safe_base_map else "NONE_SAFE_MODE")
    safe_meta["cache_loaded_at"] = now_ts
    safe_meta["cache_status"] = "NO_CACHE (Chưa có bản lưu đệm VERIFIED_TRADING hợp lệ)"
    safe_meta["cache_updated_at"] = "N/A"
    safe_meta["api_error"] = combined_api_err
    return safe_base_map, safe_meta
@st.cache_data(ttl=3600, show_spinner=False)
def get_security_master(symbol: str) -> dict:
    # Security Master 6 truong chuan + 5 truong truy xuat xac minh (08.2.1)
    sym = symbol.upper().strip()
    bulk_map, bulk_meta = get_bulk_security_master()
    op_mode = bulk_meta.get("operating_mode", "SAFE_MODE") if isinstance(bulk_meta, dict) else "SAFE_MODE"
    u_stat = bulk_meta.get("status", "EMPTY") if isinstance(bulk_meta, dict) else "EMPTY"
    if sym in bulk_map:
        rec = dict(bulk_map[sym])
        if rec.get("is_tradable"):
            rec["Gap_Reason"] = "NONE"
        elif rec.get("Verification_Level") == "VERIFIED_LISTING":
            rec["Gap_Reason"] = "MISSING_TRADING_STATUS"
        else:
            rec["Gap_Reason"] = "SM_UNREACHABLE" if op_mode == "SAFE_MODE" else "MISSING_TRADING_STATUS"
        return rec
    now_ts = (datetime.now(timezone.utc) + timedelta(hours=7)).strftime("%Y-%m-%d %H:%M:%S")
    if op_mode == "NORMAL" and u_stat == "COMPLETE_UNIVERSE":
        gap_reason = "UNVERIFIED_LISTING"
    elif op_mode in ("NORMAL", "DEGRADED") and u_stat in ("PARTIAL_UNIVERSE", "PARTIAL_VERIFICATION"):
        gap_reason = "PARTIAL_UNIVERSE_OUT_OF_SCOPE"
    else:
        gap_reason = "SM_UNREACHABLE"
    asset_type = classify_asset_type(sym)
    known_ex = "HOSE" if sym in HOSE_KNOWN else ("UPCOM" if sym in UPCOM_KNOWN else "UNKNOWN")
    return {
        "Symbol": sym,
        "Exchange": known_ex,
        "Asset_Type": asset_type,
        "Listing_Status": "UNVERIFIED",
        "Source": "STATIC_PARTIAL_FALLBACK",
        "Last_Updated": now_ts,
        "Trading_Status": "DATA_GAP_UNVERIFIED",
        "Gap_Reason": gap_reason,
        "Verification_Source": "STATIC_PARTIAL_FALLBACK",
        "Verification_Timestamp": now_ts,
        "Verification_Level": "PARTIAL_VERIFICATION",
        "Verification_Evidence": "Not found in verified exchange master",
        "Verification_Confidence": "LOW",
        "is_tradable": False
    }
@st.cache_data(ttl=3600, show_spinner=False)
def get_fundamental_ratios(symbol: str) -> dict:
    sym = symbol.upper().strip()
    sm_info = get_security_master(sym)
    ex_safe = sm_info["Exchange"] if sm_info["Exchange"] in ("HOSE", "HNX", "UPCOM") else "HOSE"
    res = {
        "roe": None, "pe": None, "pb": None, "de": None, "cr": None,
        "exchange": ex_safe,
        "raw_exchange": sm_info["Exchange"],
        "asset_type": sm_info["Asset_Type"],
        "listing_status": sm_info["Listing_Status"],
        "trading_status": sm_info["Trading_Status"],
        "master_source": sm_info["Source"],
        "last_updated": sm_info["Last_Updated"],
        "is_tradable": sm_info["is_tradable"],
        "fund_status": "DATA_WARNING"
    }
    if sm_info["Asset_Type"] != "STOCK":
        return res
    try:
        url = "https://apipubaws." + f"tcbs.com.vn/tcanalysis/v1/finance/{sym}/financialratio?yearly=0&isAll=false"
        r_f = http_request_with_retry("GET", url, max_retries=1, headers={'User-Agent': 'Mozilla/5.0'}, timeout=5)
        data = r_f.json() if (r_f is not None and r_f.status_code == 200) else list()
        if isinstance(data, list) and len(data) > 0:
            latest = data[0]
            if latest.get("roe") is not None: res["roe"] = round(float(latest["roe"]) * 100, 1)
            if latest.get("priceToEarning") is not None: res["pe"] = round(float(latest["priceToEarning"]), 1)
            if latest.get("priceToBook") is not None: res["pb"] = round(float(latest["priceToBook"]), 2)
            if latest.get("debtOnEquity") is not None: res["de"] = round(float(latest["debtOnEquity"]), 2)
            if latest.get("currentPayment") is not None: res["cr"] = round(float(latest["currentPayment"]), 2)
            res["fund_status"] = "DATA_OK"
            record_api_status("Fundamental_TCBS", True)
        else:
            record_api_status("Fundamental_TCBS", False, f"{sym}: Danh sách chỉ số cơ bản trống")
    except Exception as e:
        record_api_status("Fundamental_TCBS", False, f"{sym}: {str(e)[:80]}")
    return res
@st.cache_data(ttl=600, show_spinner=False)
def get_foreign_flow_api(symbol: str) -> float:
    sym = symbol.upper().strip()
    try:
        url = "https://apipubaws." + f"tcbs.com.vn/stock-insight/v1/intraday/{sym}/investor/his/paging?page=0&size=5&headIndex=-1"
        r_ff = http_request_with_retry("GET", url, max_retries=1, headers={'User-Agent': 'Mozilla/5.0'}, timeout=4)
        res = r_ff.json() if (r_ff is not None and r_ff.status_code == 200) else {}
        items = res.get("data", list())
        if items and isinstance(items, list):
            buy_v = float(items[0].get("foreignBuyVolume") or 0)
            sell_v = float(items[0].get("foreignSellVolume") or 0)
            record_api_status("ForeignFlow_TCBS", True)
            return buy_v - sell_v
        record_api_status("ForeignFlow_TCBS", False, f"{sym}: Dữ liệu khối ngoại trống")
    except Exception as e:
        record_api_status("ForeignFlow_TCBS", False, f"{sym}: {str(e)[:80]}")
    return 0.0
@st.cache_data(ttl=3600, show_spinner=False)
def _cached_capm_by_symbol(sym_capm: str, last_date_capm: str, exchange: str = "HOSE") -> dict:
    try:
        df_stock = get_stock_data(sym_capm, days=400)
        if df_stock.empty or len(df_stock) < 60:
            return {"beta": 1.0, "rs_20d": 0.0, "idx_sym": "VNINDEX"}
        ex_up = exchange.upper()
        idx_sym = "HNXUPCOMINDEX" if ex_up == "UPCOM" else "VNINDEX"
        df_mkt = get_stock_data(idx_sym, days=400)
        if df_mkt.empty or len(df_mkt) < 60:
            df_mkt = get_stock_data("VNINDEX", days=400)
        if df_mkt.empty or len(df_mkt) < 60:
            return {"beta": 1.0, "rs_20d": 0.0, "idx_sym": idx_sym}
        merged = pd.merge(df_stock[['time', 'close']], df_mkt[['time', 'close']], on='time', suffixes=('_s', '_m'))
        if len(merged) < 60:
            return {"beta": 1.0, "rs_20d": 0.0, "idx_sym": idx_sym}
        ret_s = merged['close_s'].pct_change().dropna()
        ret_m = merged['close_m'].pct_change().dropna()
        cov = np.cov(ret_s, ret_m).item(1)
        var_m = np.var(ret_m)
        beta = round(float(cov / var_m), 2) if var_m > 0 else 1.0
        s_20 = (merged['close_s'].iloc[-1] / merged['close_s'].iloc[-21] - 1) * 100 if len(merged) >= 21 else 0.0
        m_20 = (merged['close_m'].iloc[-1] / merged['close_m'].iloc[-21] - 1) * 100 if len(merged) >= 21 else 0.0
        return {"beta": beta, "rs_20d": round(float(s_20 - m_20), 1), "idx_sym": idx_sym}
    except Exception:
        return {"beta": 1.0, "rs_20d": 0.0, "idx_sym": "VNINDEX"}
def calculate_capm_metrics(df_stock: pd.DataFrame, exchange: str = "HOSE", symbol: str = "") -> dict:
    lat_d = str(df_stock['time'].iloc[-1]) if not df_stock.empty else ""
    if symbol:
        return _cached_capm_by_symbol(symbol.upper().strip(), lat_d, exchange=exchange)
    try:
        ex_up = exchange.upper()
        idx_sym = "HNXUPCOMINDEX" if ex_up == "UPCOM" else "VNINDEX"
        df_mkt = get_stock_data(idx_sym, days=400)
        if df_mkt.empty or len(df_mkt) < 60:
            df_mkt = get_stock_data("VNINDEX", days=400)
        if df_mkt.empty or len(df_mkt) < 60:
            return {"beta": 1.0, "rs_20d": 0.0, "idx_sym": idx_sym}
        merged = pd.merge(df_stock[['time', 'close']], df_mkt[['time', 'close']], on='time', suffixes=('_s', '_m'))
        if len(merged) < 60:
            return {"beta": 1.0, "rs_20d": 0.0, "idx_sym": idx_sym}
        ret_s = merged['close_s'].pct_change().dropna()
        ret_m = merged['close_m'].pct_change().dropna()
        cov = np.cov(ret_s, ret_m).item(1)
        var_m = np.var(ret_m)
        beta = round(float(cov / var_m), 2) if var_m > 0 else 1.0
        s_20 = (merged['close_s'].iloc[-1] / merged['close_s'].iloc[-21] - 1) * 100 if len(merged) >= 21 else 0.0
        m_20 = (merged['close_m'].iloc[-1] / merged['close_m'].iloc[-21] - 1) * 100 if len(merged) >= 21 else 0.0
        return {"beta": beta, "rs_20d": round(float(s_20 - m_20), 1), "idx_sym": idx_sym}
    except Exception:
        return {"beta": 1.0, "rs_20d": 0.0, "idx_sym": "VNINDEX"}
@st.cache_data(ttl=900, show_spinner=False)
def get_global_macro_regime(nn_total_bil: float = 0.0, nn_source_cnt: int = 0) -> dict:
    macro = {
        "dxy": 0.0, "dxy_chg": 0.0,
        "us10y": 0.0, "us10y_chg": 0.0,
        "sp500_chg": 0.0,
        "nikkei_chg": 0.0, "hsi_chg": 0.0,
        "usdvnd": 0.0, "usdvnd_chg": 0.0,
        "oil": 0.0, "oil_chg": 0.0,
        "gold": 0.0, "gold_chg": 0.0,
        "nn_total_bil": round(float(nn_total_bil), 1),
        "nn_source_cnt": int(nn_source_cnt),
        "macro_risk_score": -100,
        "data_status": "DATA_UNAVAILABLE",
        "stale_sources": list(),
        "last_updated": "",
        "risk_level": "DATA_UNAVAILABLE",
        "geo_alerts": list(), "vn_alerts": list(),
        "summary": "Đang kiểm tra tính toàn vẹn dữ liệu vĩ mô..."
    }
    tickers = {
        "dxy": "DX-Y.NYB", "us10y": "^TNX",
        "sp500": "^GSPC",
        "nikkei": "^N225", "hsi": "^HSI",
        "usdvnd": "VND=X",
        "oil": "BZ=F", "gold": "GC=F"
    }
    now_utc = datetime.now(timezone.utc)
    macro["last_updated"] = (now_utc + timedelta(hours=7)).strftime("%Y-%m-%d %H:%M")
    fresh_map = {}
    for k, tk in tickers.items():
        try:
            df_m = yf.download(tk, period="7d", progress=False)
            if df_m is not None and len(df_m) >= 2:
                if isinstance(df_m.columns, pd.MultiIndex):
                    df_m.columns = df_m.columns.get_level_values(0)
                last_dt = pd.to_datetime(df_m.index[-1]).tz_localize(None)
                age_days = max((now_utc.replace(tzinfo=None).date() - last_dt.date()).days, 0)
                if age_days > 5:
                    macro["stale_sources"].append(f"{k.upper()} (trễ {age_days}N)")
                    fresh_map[k] = False
                    record_api_status(f"Macro_{k.upper()}", False, f"Dữ liệu quá hạn {age_days} ngày ({last_dt.strftime('%Y-%m-%d')})")
                    continue
                c_now = float(df_m["Close"].iloc[-1])
                c_prev = float(df_m["Close"].iloc[-2])
                if c_now <= 0 or c_prev <= 0:
                    fresh_map[k] = False
                    record_api_status(f"Macro_{k.upper()}", False, "Giá đóng cửa <= 0")
                    continue
                chg = ((c_now - c_prev) / c_prev) * 100.0
                if k in ("dxy", "us10y", "oil", "gold"):
                    macro[k] = round(c_now, 2)
                elif k == "usdvnd":
                    macro[k] = round(c_now, 0)
                macro[f"{k}_chg"] = round(chg, 2)
                fresh_map[k] = True
                record_api_status(f"Macro_{k.upper()}", True)
            else:
                fresh_map[k] = False
                record_api_status(f"Macro_{k.upper()}", False, "Thiếu nến lịch sử (< 2 phiên)")
        except Exception as e:
            fresh_map[k] = False
            record_api_status(f"Macro_{k.upper()}", False, str(e)[:80])
    geo_keywords_neg = ("chiến tranh", "xung đột", "tên lửa", "trừng phạt", "thuế quan", "suy thoái", "fed tăng lãi suất", "vỡ nợ", "khủng hoảng", "bán tháo", "thiên tai", "bão lớn")
    try:
        rss_world = base64.b64decode("aHR0cHM6Ly9uZXdzLmdvb2dsZS5jb20vcnNzL2hlYWRsaW5lcy9zZWN0aW9uL3RvcGljL1dPUkxEP2hsPXZpJmdsPVZOJmNlaWQ9Vk46dmk=").decode()
        res_w = requests.get(rss_world, headers={"User-Agent": "Mozilla/5.0"}, timeout=5)
        if res_w.status_code == 200:
            root_w = ET.fromstring(res_w.text)
            for item in root_w.findall(".//item")[:15]:
                title = (item.findtext("title") or "").strip()
                t_low = title.lower()
                if any(kw in t_low for kw in geo_keywords_neg):
                    clean_t = title.split(" - ")[0]
                    if clean_t not in macro["geo_alerts"]:
                        macro["geo_alerts"].append(clean_t)
                if len(macro["geo_alerts"]) >= 3:
                    break
            record_api_status("RSS_World_News", True)
        else:
            record_api_status("RSS_World_News", False, f"HTTP {res_w.status_code}")
    except Exception as e:
        record_api_status("RSS_World_News", False, str(e)[:80])
    vn_keywords_watch = ("ngân hàng nhà nước", "nhnn", "lãi suất", "tỷ giá", "tín phiếu", "omo", "tín dụng", "trái phiếu", "đầu tư công", "chứng khoán", "ủy ban chứng khoán", "nâng hạng", "bán ròng", "giải chấp")
    try:
        rss_vn = base64.b64decode("aHR0cHM6Ly9uZXdzLmdvb2dsZS5jb20vcnNzL2hlYWRsaW5lcy9zZWN0aW9uL3RvcGljL0JVU0lORVNTP2hsPXZpJmdsPVZOJmNlaWQ9Vk46dmk=").decode()
        res_v = requests.get(rss_vn, headers={"User-Agent": "Mozilla/5.0"}, timeout=5)
        if res_v.status_code == 200:
            root_v = ET.fromstring(res_v.text)
            for item in root_v.findall(".//item")[:18]:
                title = (item.findtext("title") or "").strip()
                t_low = title.lower()
                if any(kw in t_low for kw in vn_keywords_watch):
                    clean_t = title.split(" - ")[0]
                    if clean_t not in macro["vn_alerts"]:
                        macro["vn_alerts"].append(clean_t)
                if len(macro["vn_alerts"]) >= 3:
                    break
            record_api_status("RSS_VN_Business", True)
        else:
            record_api_status("RSS_VN_Business", False, f"HTTP {res_v.status_code}")
    except Exception as e:
        record_api_status("RSS_VN_Business", False, str(e)[:80])
    core_ok = fresh_map.get("usdvnd", False) and fresh_map.get("dxy", False)
    aux_cnt = sum(1 for k in ("us10y", "sp500", "nikkei", "hsi", "oil", "gold") if fresh_map.get(k, False))
    if not core_ok or aux_cnt < 3:
        macro["data_status"] = "DATA_UNAVAILABLE"
        macro["risk_level"] = "DATA_UNAVAILABLE"
        miss_note = f" | Nguồn trễ/lỗi: {', '.join(macro['stale_sources'])}" if macro["stale_sources"] else ""
        macro["summary"] = f"⛔ DATA_UNAVAILABLE (Vĩ mô): Thiếu nguồn thiết yếu USD/VND, DXY hoặc dữ liệu quốc tế ({aux_cnt}/6){miss_note} — Khóa giải ngân mới!"
        return macro
    macro["data_status"] = "DATA_WARNING" if (aux_cnt < 5 or len(macro["stale_sources"]) > 0 or nn_source_cnt < 10) else "DATA_OK"
    risk_pts = 0
    reasons = []
    if macro["dxy"] >= 106.0 or macro["dxy_chg"] >= 0.75:
        risk_pts += 2
        reasons.append(f"DXY tăng nóng ({macro['dxy']} | {macro['dxy_chg']:+.2f}%)")
    if macro["us10y"] >= 4.50 or macro["us10y_chg"] >= 2.5:
        risk_pts += 2
        reasons.append(f"Lợi suất US10Y căng ({macro['us10y']}% | {macro['us10y_chg']:+.2f}%)")
    if macro["usdvnd_chg"] >= 0.35:
        risk_pts += 2
        reasons.append(f"Tỷ giá USD/VND căng ({macro['usdvnd']:,.0f}đ | {macro['usdvnd_chg']:+.2f}%)")
    if macro["sp500_chg"] <= -1.8:
        risk_pts += 2
        reasons.append(f"S&P 500 lao dốc ({macro['sp500_chg']:+.2f}%)")
    if macro["nikkei_chg"] <= -2.0 or macro["hsi_chg"] <= -2.0:
        risk_pts += 2
        reasons.append(f"Châu Á giảm sâu (Nikkei {macro['nikkei_chg']:+.1f}% | HSI {macro['hsi_chg']:+.1f}%)")
    if abs(macro["oil_chg"]) >= 4.5:
        risk_pts += 1
        reasons.append(f"Dầu Brent biến động mạnh ({macro['oil_chg']:+.2f}%)")
    if nn_source_cnt >= 10 and macro["nn_total_bil"] <= -600.0:
        risk_pts += 2
        reasons.append(f"Khối ngoại bán ròng mạnh toàn sàn ({macro['nn_total_bil']:+,.0f} tỷ)")
    elif nn_source_cnt >= 10 and macro["nn_total_bil"] <= -250.0:
        risk_pts += 1
        reasons.append(f"Khối ngoại bán ròng ({macro['nn_total_bil']:+,.0f} tỷ)")
    # RSS keyword matches are unverified context, not a quantified geopolitical score.
    # Keep them out of Macro_Risk_Score until source verification and event-impact checks exist.
    macro["geopolitical_risk_score"] = None
    macro["geopolitical_risk_status"] = "UNVERIFIED_EVENTS" if macro.get("geo_alerts") else "NO_VERIFIED_EVENTS"
    # Quy doi Macro_Risk_Score ve thang chuan -100 (cuc ky rui ro) den +100 (thuan loi toi da)
    pos_bonus = 0
    if macro["dxy"] > 0 and macro["dxy"] < 103.5 and macro["dxy_chg"] <= 0:
        pos_bonus += 12
    if macro["us10y"] > 0 and macro["us10y"] < 4.10 and macro["us10y_chg"] <= 0:
        pos_bonus += 10
    if macro["usdvnd_chg"] <= 0:
        pos_bonus += 15
    if macro["sp500_chg"] >= 0.5:
        pos_bonus += 12
    if macro["nikkei_chg"] >= 0.3 and macro["hsi_chg"] >= 0.3:
        pos_bonus += 8
    if nn_source_cnt >= 10 and macro["nn_total_bil"] >= 200.0:
        pos_bonus += 12
    raw_macro_score = 35 + pos_bonus - (risk_pts * 20) - (12 if macro["data_status"] == "DATA_WARNING" else 0)
    macro["macro_risk_score"] = int(np.clip(raw_macro_score, -100, 100))
    warn_suffix = f" [⚠️ {macro['data_status']}]" if macro["data_status"] == "DATA_WARNING" else ""
    score_tag = f" [Macro Score: {macro['macro_risk_score']:+d}/100]"
    if risk_pts >= 3 or macro["macro_risk_score"] <= -40:
        macro["risk_level"] = "HIGH_RISK"
        macro["summary"] = "🚨 RỦI RO VĨ MÔ 3 TẦNG CAO: " + " | ".join(reasons) + score_tag + warn_suffix
    elif risk_pts >= 1 or macro["data_status"] == "DATA_WARNING" or macro["macro_risk_score"] < 0:
        macro["risk_level"] = "CAUTION"
        c_txt = " | ".join(reasons) if reasons else "Thiếu một phần dữ liệu phụ trợ quốc tế/khối ngoại"
        macro["summary"] = f"⚠️ VĨ MÔ THẬN TRỌNG: {c_txt}{score_tag}{warn_suffix}"
    else:
        macro["risk_level"] = "NORMAL"
        macro["summary"] = f"🟢 VĨ MÔ 3 TẦNG ({macro['data_status']}) ỔN ĐỊNH{score_tag}: Tỷ giá, DXY, US10Y & dòng vốn ngoại tích cực."
    return macro
@st.cache_data(ttl=1800, show_spinner=False)
def get_stock_news_sentiment(symbol: str) -> dict:
    sym = symbol.upper().strip()
    neg_kw = ("khởi tố", "bắt tạm giam", "đình chỉ", "hủy niêm yết", "cảnh báo", "kiểm soát", "lỗ ròng", "thua lỗ", "vi phạm", "phạt", "bán chui", "giải chấp", "call margin", "thanh tra", "vỡ nợ", "phá sản")
    pos_kw = ("lãi kỷ lục", "tăng trưởng mạnh", "chia cổ tức", "trúng thầu", "ký hợp đồng", "mua lại cổ phiếu", "nâng hạng", "vượt kế hoạch", "lợi nhuận tăng", "mua ròng")
    headlines = list()
    score = 0
    rss_ok = False
    checked_ts = (datetime.now(timezone.utc) + timedelta(hours=7)).strftime("%Y-%m-%d %H:%M")
    try:
        rss_base = base64.b64decode("aHR0cHM6Ly9uZXdzLmdvb2dsZS5jb20vcnNzL3NlYXJjaD9xPQ==").decode()
        rss_url = f"{rss_base}co+phieu+{sym}+when:5d&hl=vi&gl=VN&ceid=VN:vi"
        res = requests.get(rss_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=4)
        if res.status_code == 200:
            root = ET.fromstring(res.text)
            rss_ok = True
            for item in root.findall(".//item")[:8]:
                title = (item.findtext("title") or "").strip()
                if sym not in title.upper():
                    continue
                clean_t = title.split(" - ")[0]
                t_low = clean_t.lower()
                if any(k in t_low for k in neg_kw):
                    score -= 2
                    headlines.append(f"🔴 {clean_t}")
                elif any(k in t_low for k in pos_kw):
                    score += 1
                    headlines.append(f"🟢 {clean_t}")
                else:
                    headlines.append(f"⚪ {clean_t}")
                if len(headlines) >= 4:
                    break
            record_api_status("News_Stock_RSS", True)
        else:
            record_api_status("News_Stock_RSS", False, f"{sym}: HTTP {res.status_code}")
    except Exception as e:
        record_api_status("News_Stock_RSS", False, f"{sym}: {str(e)[:80]}")
    if not rss_ok:
        return {"status": "NEWS_UNAVAILABLE", "score": 0, "news_risk_score": None, "rss_ok": False, "checked_ts": checked_ts, "headlines": headlines}
    news_risk_score = int(np.clip(score * 35, -100, 100))
    if score <= -2 or news_risk_score <= -50:
        status = "NEWS_BAD"
    elif score >= 2 or news_risk_score >= 50:
        status = "NEWS_GOOD"
    else:
        status = "NEWS_CLEAR"
    return {"status": status, "score": score, "news_risk_score": news_risk_score, "rss_ok": True, "checked_ts": checked_ts, "headlines": headlines}
def get_vnindex_regime(exchange: str = "HOSE") -> dict:
    idx_sym = "HNXUPCOMINDEX" if exchange.upper() == "UPCOM" else "VNINDEX"
    idx_name = "UPCoM-Index" if idx_sym == "HNXUPCOMINDEX" else "VN-INDEX"
    try:
        chk = get_stock_data_checked(idx_sym, days=350, min_bars=55)
        df_vn = chk["df"]
        if chk["status"] == "DATA_UNAVAILABLE" or df_vn.empty:
            # Realtime-only fallback is display evidence, not a substitute for the
            # historical panel required to calculate MA20/ADX/ATR and certify regime.
            rt_map = get_auto_realtime_iboard() or {}
            rt_row = None
            for _k, _v in rt_map.items():
                if str(_k).strip().upper() == idx_sym and isinstance(_v, dict):
                    rt_row = _v
                    break
            if idx_sym == "HNXUPCOMINDEX" and rt_row:
                try:
                    rt_close = float(rt_row.get("close") or rt_row.get("Gia") or rt_row.get("price") or 0)
                    rt_chg = float(rt_row.get("change_pct") or rt_row.get("pct_change") or rt_row.get("changePercent") or 0)
                    rt_ts = str(rt_row.get("last_updated") or rt_row.get("timestamp") or "realtime SSI")
                except (TypeError, ValueError):
                    rt_close, rt_chg, rt_ts = 0.0, 0.0, "realtime SSI"
                if rt_close > 0:
                    record_api_status(f"Index_{idx_sym}", True, "REALTIME_ONLY_NO_HISTORICAL_PANEL")
                    return {
                        "status": "DATA_WARNING", "data_status": "REALTIME_ONLY",
                        "high_vol": False, "atr_pct": 0.0,
                        "label": f"🟠 {idx_name}: REALTIME ONLY ({rt_close:,.2f} điểm | {rt_chg:+.2f}%)",
                        "desc": f"Có snapshot SSI ({rt_ts}) nhưng thiếu lịch sử để xác nhận MA20/ADX/ATR. Fail-Closed: scale = 0% cho đến khi lịch sử được khôi phục.",
                        "scale": 0.0, "mkt_ret": 0.0, "day_chg_pct": rt_chg,
                        "last_time": rt_ts
                    }
            record_api_status(f"Index_{idx_sym}", False, chk["reason"])
            return {"status": "DATA_UNAVAILABLE", "data_status": "DATA_UNAVAILABLE", "high_vol": False, "atr_pct": 0.0, "label": f"⛔ {idx_name}: DATA_UNAVAILABLE", "desc": f"Fail-Closed (scale = 0%): Không xác minh được {idx_name} — {chk['reason']}", "scale": 0.0, "mkt_ret": 0.0, "day_chg_pct": None, "last_time": chk["last_time"]}
        df_vn, _ = merge_realtime_iboard(df_vn, idx_sym, get_auto_realtime_iboard())
        df_vn = add_technical_indicators(df_vn).dropna()
        if len(df_vn) < 25:
            record_api_status("Index_" + idx_sym, False, "Thiếu nến sau khi tính chỉ báo")
            return {"status": "DATA_UNAVAILABLE", "data_status": "DATA_UNAVAILABLE", "high_vol": False, "atr_pct": 0.0, "label": f"⛔ {idx_name}: LỖI CHỈ BÁO CHỈ SỐ", "desc": "Fail-Closed (scale = 0%): Thiếu dữ liệu chỉ báo thị trường.", "scale": 0.0, "mkt_ret": 0.0, "day_chg_pct": None, "last_time": chk["last_time"]}
        record_api_status("Index_" + idx_sym, True)
        last = df_vn.iloc[-1]
        vn_close = float(last['close'])
        vn_ma20 = float(last['MA20'])
        vn_st = int(last['ST_Dir'])
        vn_adx = float(last['ADX'])
        vn_atr_pct = round((float(last['ATR']) / max(vn_close, 1.0)) * 100.0, 2)
        intraday_rng_pct = ((float(last['high']) - float(last['low'])) / max(vn_close, 1.0)) * 100.0
        is_high_vol = (vn_atr_pct >= 1.65) or (intraday_rng_pct >= 2.20)
        vol_tag = f" [⚠️ HIGH_VOLATILITY: ATR {vn_atr_pct:.2f}%]" if is_high_vol else ""
        mkt_ret_150 = ((df_vn['close'].iloc[-1] / df_vn['close'].iloc[-min(150, len(df_vn))]) - 1) * 100
        vn_prev_close = float(df_vn['close'].iloc[-2])
        vn_chg_pct = ((vn_close - vn_prev_close) / vn_prev_close) * 100
        scale_cap = 0.5 if (chk["status"] == "DATA_WARNING" or is_high_vol) else 1.0
        if vn_chg_pct <= -1.5:
            return {"status": "CRASH", "data_status": chk["status"], "high_vol": True, "atr_pct": vn_atr_pct, "label": f"🚨 BÃO THỊ TRƯỜNG: {idx_name} GIẢM SÂU {vn_chg_pct:.2f}% ({vn_close:,.2f} điểm)", "desc": "Rủi ro hệ thống cực cao — Khóa toàn bộ điểm mua mới (scale = 0%), ưu tiên giữ tiền mặt!", "scale": 0.0, "mkt_ret": round(float(mkt_ret_150), 2), "day_chg_pct": round(float(vn_chg_pct), 4), "last_time": chk["last_time"]}
        if vn_st == 1 and vn_close > vn_ma20 and vn_adx >= 20:
            return {"status": "BULL", "data_status": chk["status"], "high_vol": is_high_vol, "atr_pct": vn_atr_pct, "label": f"🟢 LA BÀN {idx_name} [{chk['status']}]: UPTREND ({vn_close:,.2f} điểm){vol_tag}", "desc": "Thị trường chung ủng hộ xu hướng tăng — Ưu tiên cổ phiếu Momentum/Breakout.", "scale": min(1.0, scale_cap), "mkt_ret": round(float(mkt_ret_150), 2), "day_chg_pct": round(float(vn_chg_pct), 4), "last_time": chk["last_time"]}
        elif vn_st == -1 and vn_close < vn_ma20:
            if vn_chg_pct >= 0.5:
                return {"status": "REBOUND", "data_status": chk["status"], "high_vol": is_high_vol, "atr_pct": vn_atr_pct, "label": f"🟠 LA BÀN {idx_name} [{chk['status']}]: NHỊP HỒI KỸ THUẬT ({vn_close:,.2f} điểm | +{vn_chg_pct:.2f}%){vol_tag}", "desc": "Nhịp hồi trong xu hướng giảm — Chỉ thăm dò tối đa 25% vốn ở các mã RS > 0.", "scale": min(0.25, scale_cap), "mkt_ret": round(float(mkt_ret_150), 2), "day_chg_pct": round(float(vn_chg_pct), 4), "last_time": chk["last_time"]}
            return {"status": "BEAR", "data_status": chk["status"], "high_vol": is_high_vol, "atr_pct": vn_atr_pct, "label": f"🔴 LA BÀN {idx_name} [{chk['status']}]: RỦI RO CAO ({vn_close:,.2f} điểm | Thủng MA20){vol_tag}", "desc": "Thị trường điều chỉnh — Khóa mở mua mới thông thường (scale = 0%).", "scale": 0.0, "mkt_ret": round(float(mkt_ret_150), 2), "day_chg_pct": round(float(vn_chg_pct), 4), "last_time": chk["last_time"]}
        else:
            return {"status": "SIDEWAY", "data_status": chk["status"], "high_vol": is_high_vol, "atr_pct": vn_atr_pct, "label": f"🟡 LA BÀN {idx_name} [{chk['status']}]: ĐI NGANG / PHÂN HÓA ({vn_close:,.2f} điểm | ADX {vn_adx:.0f}){vol_tag}", "desc": "Dòng tiền phân hóa — Giảm 50% quy mô vốn, ưu tiên Pullback sát hỗ trợ.", "scale": min(0.5, scale_cap), "mkt_ret": round(float(mkt_ret_150), 2), "day_chg_pct": round(float(vn_chg_pct), 4), "last_time": chk["last_time"]}
    except Exception as e:
        record_api_status("Index_" + idx_sym, False, str(e)[:80])
        return {"status": "DATA_UNAVAILABLE", "data_status": "DATA_UNAVAILABLE", "high_vol": False, "atr_pct": 0.0, "label": f"⛔ {idx_name}: LỖI KẾT NỐI DỮ LIỆU", "desc": f"Fail-Closed (scale = 0%): Lỗi tải dữ liệu chỉ số — {e}", "scale": 0.0, "mkt_ret": 0.0, "day_chg_pct": None, "last_time": None}
@st.cache_data(ttl=600, show_spinner=False)
def get_market_context_series(exchange: str = "HOSE", days: int = 550) -> pd.DataFrame:
    # Lay chuoi boi canh chi so dung san (VNINDEX cho HOSE, HNXINDEX chỉ cho lịch sử HNX; HNXUPCOMINDEX cho UPCoM)
    ex_up = exchange.upper()
    df_vn = get_stock_data("VNINDEX", days=days)
    if ex_up == "HOSE" or df_vn.empty:
        df_idx = df_vn
    elif ex_up == "HNX":
        df_hnx = get_stock_data("HNXINDEX", days=days)
        df_idx = df_hnx if not df_hnx.empty else df_vn
    elif ex_up == "UPCOM":
        df_up = get_stock_data("HNXUPCOMINDEX", days=days)
        df_idx = df_up if not df_up.empty else df_vn
    else:
        # Historical HNX regime is retained only for pre-migration historical analysis.
        df_hnx = get_stock_data("HNXINDEX", days=days)
        df_idx = df_hnx if not df_hnx.empty else df_vn
    if df_idx.empty or len(df_idx) < 30:
        return pd.DataFrame(columns=['time', 'Mkt_Ret5', 'Mkt_Dist_MA20'])
    df_idx = df_idx.copy()
    df_idx['Mkt_MA20'] = df_idx['close'].rolling(20).mean()
    df_idx['Mkt_Ret5'] = df_idx['close'].pct_change(5).fillna(0.0) * 100
    df_idx['Mkt_Dist_MA20'] = ((df_idx['close'] - df_idx['Mkt_MA20']) / df_idx['Mkt_MA20'].replace(0, np.nan)).fillna(0.0) * 100
    return df_idx[['time', 'Mkt_Ret5', 'Mkt_Dist_MA20']]
BASE_AI_FEATURES = ['Ret_1D', 'Dist_MA20_Pct', 'Vol_Ratio', 'RSI', 'MFI', 'ADX', 'Z_Score', 'CMF_Safe', 'Close_Pos', 'Mkt_Ret5', 'Mkt_Dist_MA20', 'RS_5D']
ADAPTIVE_INTERACTION_FEATURES = ['Flow_RS_Synergy', 'Compression_Edge', 'Absorption_Power', 'Trend_Velocity', 'Regime_Alpha_Spread']
AI_FEATURES = BASE_AI_FEATURES + ADAPTIVE_INTERACTION_FEATURES
def extract_adaptive_pattern_features(df_m: pd.DataFrame) -> pd.DataFrame:
    # Stock Intelligence Engine (V10.0.3): Tao cac to hop dac trung tuong tac phi tuyen de AI tu kham pha quy luat an
    df_out = df_m.copy()
    atr_pct = ((df_out['ATR'] / df_out['close'].replace(0, np.nan)) * 100.0).fillna(2.0).clip(lower=0.5)
    range_20_safe = df_out['Range_20_Pct'].fillna(12.0).clip(lower=1.5)
    vol_norm = (df_out['Vol_Ratio'].fillna(100.0) / 100.0).clip(0.1, 5.0)
    # 1. Cong huong dong tien lon & suc manh tuong doi vuot thi truong
    df_out['Flow_RS_Synergy'] = (df_out['CMF_Safe'] * df_out['RS_5D']).clip(-25.0, 25.0)
    # 2. Do nen bien dong chat tren nen thanh khoan (phat hien VCP / Gom nen kin)
    df_out['Compression_Edge'] = ((15.0 / range_20_safe) * np.where(df_out['CMF_Safe'] > 0, 1.0 + df_out['CMF_Safe'], 0.5)).clip(0.0, 10.0)
    # 3. Luc hap thu cau chu dong: Vi tri dong cua cao kem dot bien khoi luong
    df_out['Absorption_Power'] = ((df_out['Close_Pos'].fillna(0.5) - 0.5) * 2.0 * vol_norm).clip(-5.0, 5.0)
    # 4. Van toc xu huong chuan hoa theo bien do bien dong ATR
    df_out['Trend_Velocity'] = ((df_out['Dist_MA20_Pct'].fillna(0.0) / atr_pct) * (df_out['ADX'].fillna(20.0) / 25.0)).clip(-8.0, 8.0)
    # 5. Do lech xung luc co phieu so voi do cang cua thi truong chung
    df_out['Regime_Alpha_Spread'] = (df_out['RS_5D'] - df_out['Mkt_Dist_MA20']).clip(-30.0, 30.0)
    return df_out
def _prepare_ai_feature_df(df_clean: pd.DataFrame, exchange: str = "HOSE") -> pd.DataFrame:
    df_ctx = get_market_context_series(exchange=exchange, days=max(len(df_clean) + 120, 450))
    df_m = pd.merge(df_clean, df_ctx, on='time', how='left')
    df_m['Mkt_Ret5'] = df_m['Mkt_Ret5'].fillna(0.0)
    df_m['Mkt_Dist_MA20'] = df_m['Mkt_Dist_MA20'].fillna(0.0)
    df_m['Stock_Ret5'] = df_m['close'].pct_change(5).fillna(0.0) * 100
    df_m['RS_5D'] = df_m['Stock_Ret5'] - df_m['Mkt_Ret5']
    df_m['CMF_Safe'] = df_m['CMF_20'].fillna(0.0)
    df_m = extract_adaptive_pattern_features(df_m)
    return df_m
@st.cache_resource(ttl=3600, show_spinner=False)
def train_global_cross_sectional_ai(model_version: str = MODEL_VERSION, latest_date: str = "", roundtrip_cost_pct: float = 0.60):
    # Validation Engine (V10.0.7): Dong bo chi phi khu hoi + Walk-Forward 3 cua so + Calibration 5 dai chi tiet
    cost_dec = float(roundtrip_cost_pct) / 100.0
    anchor_tickers = (
        'SSI','VCI','HCM','MBS','SHS','VIX','FTS','BSI','CTS','AGR','ORS','BVS',
        'MBB','TCB','ACB','CTG','BID','STB','VPB','HDB','SHB','VCB','MSB','TPB','OCB','EIB','LPB',
        'HPG','HSG','NKG','VCS','VGS','HT1',
        'VHM','KBC','DIG','PDR','DXG','NLG','VPI','IDC','SZC','KDH','CEO','HDC','HDG','NVL',
        'BSR','PVD','PVS','POW','GAS','PLX','PVT','GEX','PC1','NT2','REE','OIL',
        'FPT','CMG','CTR','VGI','ELC',
        'DGC','DCM','DPM','CSV','LAS','DRC',
        'MWG','MSN','PNJ','DGW','FRT','VNM','SAB','PAN','QNS',
        'GMD','HAH','VSC','HHV','VCG','CTD','DBC','BAF','VHC','ANV','TNG','PTB'
    )
    rows_2, rows_3, rows_10 = list(), list(), list()
    loaded_syms = list()
    def _collect_one(sym: str):
        try:
            df_s = get_stock_data(sym, days=650)
            if df_s.empty or len(df_s) < 160:
                return None
            ex = "UPCOM" if sym in UPCOM_KNOWN else "HOSE"
            sec_name = get_stock_sector(sym)
            df_s = add_technical_indicators(df_s).dropna().copy()
            if len(df_s) < 90:
                return None
            df_m = _prepare_ai_feature_df(df_s, exchange=ex)
            # 1. Nhan Phien Chieu T+2 Than trong (Execution-Aware): Lay gia thap hon giua Close T+2 va TB(Open+Close)/2 T+2, tru 0.60% phi/truot gia
            fut_close_t2 = df_m['close'].shift(-2)
            fut_mid_t2 = (df_m['open'].shift(-2) + df_m['close'].shift(-2)) * 0.5
            fut_exec_t2 = np.minimum(fut_close_t2, fut_mid_t2)
            fut_min_t2 = df_m['low'].rolling(2).min().shift(-2)
            ret2_net = ((fut_exec_t2 - df_m['close']) / df_m['close']) - cost_dec
            y2 = ((ret2_net >= 0.010) & ((fut_min_t2 - df_m['close']) / df_m['close'] > -0.045)).astype(int)
            # 2. Cua so chot loi ngan han T+2 den T+5
            fut_max_2_5 = df_m['high'].rolling(4).max().shift(-5)
            fut_min_1_5 = df_m['low'].rolling(5).min().shift(-5)
            ret3_net = ((fut_max_2_5 - df_m['close']) / df_m['close']) - cost_dec
            y3 = ((ret3_net >= 0.022) & ((fut_min_1_5 - df_m['close']) / df_m['close'] > -0.045)).astype(int)
            # 3. Cua so song trung han T+3 den T+10
            fut_max_3_10 = df_m['high'].rolling(8).max().shift(-10)
            fut_min10 = df_m['low'].rolling(10).min().shift(-10)
            ret10_net = ((fut_max_3_10 - df_m['close']) / df_m['close']) - cost_dec
            y10 = ((ret10_net >= 0.055) & ((fut_min10 - df_m['close']) / df_m['close'] > -0.06)).astype(int)
            active_setup = (df_m['Vol_Ratio'] >= 95.0) & ((df_m['Dist_MA20_Pct'] >= -3.5) | (df_m['Z_Score'] <= -1.2))
            m2 = df_m[AI_FEATURES].notna().all(axis=1) & fut_close_t2.notna() & active_setup
            m3 = df_m[AI_FEATURES].notna().all(axis=1) & fut_max_2_5.notna() & active_setup
            m10 = df_m[AI_FEATURES].notna().all(axis=1) & fut_max_3_10.notna() & active_setup
            def _build_sub(mask_s, y_s, ret_s):
                d_sub = df_m.loc[mask_s, ['time'] + AI_FEATURES].copy()
                d_sub['symbol'] = str(sym).strip().upper()
                d_sub['y'] = y_s.loc[mask_s].values
                d_sub['ret_net'] = ret_s.loc[mask_s].values * 100.0
                d_sub['sector'] = sec_name
                d_sub['regime'] = np.where(df_m.loc[mask_s, 'Mkt_Dist_MA20'] > 0.5, 'BULL', np.where(df_m.loc[mask_s, 'Mkt_Dist_MA20'] < -0.5, 'BEAR', 'SIDEWAY'))
                d_sub['base_trend'] = ((df_m.loc[mask_s, 'Dist_MA20_Pct'] > 0) & (df_m.loc[mask_s, 'RS_5D'] > 0)).astype(int)
                return d_sub
            return (sym, _build_sub(m2, y2, ret2_net), _build_sub(m3, y3, ret3_net), _build_sub(m10, y10, ret10_net))
        except Exception:
            return None
    with ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_collect_one, anchor_tickers):
            if res is not None:
                loaded_syms.append(res[0])
                rows_2.append(res[1])
                rows_3.append(res[2])
                rows_10.append(res[3])
    if not rows_2 or not rows_3 or not rows_10:
        return None
    df_all_2 = pd.concat(rows_2, ignore_index=True).sort_values('time').reset_index(drop=True)
    df_all_3 = pd.concat(rows_3, ignore_index=True).sort_values('time').reset_index(drop=True)
    df_all_10 = pd.concat(rows_10, ignore_index=True).sort_values('time').reset_index(drop=True)
    def _fit_walk_forward_horizon(df_h: pd.DataFrame, purge_days: int):
        uniq_dates = sorted(df_h['time'].unique())
        n_d = len(uniq_dates)
        if n_d < 90:
            return None
        windows = [(0.50, 0.66), (0.66, 0.82), (0.82, 1.00)]
        oos_records = list()
        wf_folds = list()
        fold_briers = list()
        fold_base_briers = list()
        last_sc, last_hgb, last_lr, last_cal = None, None, None, None
        last_sel_idx = list(range(len(AI_FEATURES)))
        last_top_patterns = list()
        for f_idx, (tr_end_r, te_end_r) in enumerate(windows, 1):
            tr_cut = int(n_d * tr_end_r)
            te_end = min(int(n_d * te_end_r), n_d - 1)
            tr_end_date = uniq_dates[max(tr_cut - purge_days, 15)]
            te_start_date = uniq_dates[min(tr_cut, n_d - 10)]
            te_end_date = uniq_dates[te_end]
            tr_df = df_h[df_h['time'] <= tr_end_date]
            te_df = df_h[(df_h['time'] >= te_start_date) & (df_h['time'] <= te_end_date)]
            if len(tr_df) < 300 or len(te_df) < 80 or tr_df['y'].nunique() < 2 or te_df['y'].nunique() < 2:
                continue
            X_tr_raw, y_tr = tr_df[AI_FEATURES].values, tr_df['y'].values
            X_te_raw, y_te = te_df[AI_FEATURES].values, te_df['y'].values
            mi_scores = mutual_info_classif(X_tr_raw, y_tr, random_state=42)
            top_k_idx = sorted(np.argsort(mi_scores)[::-1][:12].tolist())
            X_tr = X_tr_raw[:, top_k_idx]
            X_te = X_te_raw[:, top_k_idx]
            sc = StandardScaler().fit(X_tr)
            X_tr_s, X_te_s = sc.transform(X_tr), sc.transform(X_te)
            hgb = HistGradientBoostingClassifier(max_iter=120, max_depth=4, learning_rate=0.04, l2_regularization=2.5, random_state=42).fit(X_tr_s, y_tr)
            lr = LogisticRegression(C=0.4, max_iter=300, random_state=42).fit(X_tr_s, y_tr)
            lr_only_te = lr.predict_proba(X_te_s)[:, 1]
            raw_te = 0.7 * hgb.predict_proba(X_te_s)[:, 1] + 0.3 * lr_only_te
            # Chia Calibration vs Evaluation theo ngay giao dich (khong cat ngang cung 1 phien, khong fallback chia theo dong)
            te_dates = sorted(te_df['time'].unique())
            if len(te_dates) < 6:
                continue
            cal_dates_set = set(te_dates[:len(te_dates) // 2])
            cal_mask = te_df['time'].isin(cal_dates_set).values
            eval_mask = ~cal_mask
            y_cal = y_te[cal_mask]
            y_eval = y_te[eval_mask]
            if len(y_cal) < 25 or len(y_eval) < 25 or len(np.unique(y_cal)) < 2 or len(np.unique(y_eval)) < 2:
                continue
            cal_lr = LogisticRegression(C=1.0).fit(raw_te[cal_mask].reshape(-1, 1), y_cal)
            eval_df = te_df.loc[eval_mask].copy()
            oos_p = cal_lr.predict_proba(raw_te[eval_mask].reshape(-1, 1))[:, 1]
            eval_df['prob'] = oos_p
            eval_df['raw_te'] = raw_te[eval_mask]
            eval_df['prob_lr'] = lr_only_te[eval_mask]
            eval_df['Symbol'] = eval_df.get('symbol', eval_df.get('ticker', eval_df.index.astype(str)))
            top_fold = v108_deterministic_top_k(eval_df, score_col="prob", secondary_col="raw_te", symbol_col="Symbol", fraction=0.15, min_samples=1)
            eval_df['is_top15'] = eval_df.index.isin(top_fold.index).astype(int)
            # Top 15% doc lap tung Fold x Regime; nho hon 10 mau khong xep hang.
            top15_reg_flags = np.zeros(len(eval_df), dtype=int)
            for reg_k in eval_df['regime'].unique():
                reg_mask = (eval_df['regime'].values == reg_k)
                if int(reg_mask.sum()) >= 10:
                    reg_part = eval_df.loc[reg_mask]
                    top_reg = v108_deterministic_top_k(reg_part, score_col="prob", secondary_col="raw_te", symbol_col="Symbol", fraction=0.15, min_samples=10)
                    top15_reg_flags[np.isin(eval_df.index, top_reg.index)] = 1
            eval_df['is_top15_reg'] = top15_reg_flags
            oos_records.append(eval_df[['Symbol', 'prob', 'prob_lr', 'is_top15', 'is_top15_reg', 'base_trend', 'y', 'ret_net', 'regime', 'sector']])
            b_fold = float(brier_score_loss(eval_df['y'].values, oos_p))
            fold_base_rate = float(eval_df['y'].mean())
            fold_base_prob = np.full(len(eval_df), fold_base_rate)
            brier_base_fold = float(brier_score_loss(eval_df['y'].values, fold_base_prob))
            fold_briers.append(b_fold)
            fold_base_briers.append(brier_base_fold)
            wf_folds.append({"Cửa sổ WF": f"Fold {f_idx} ({te_start_date} -> {te_end_date})", "Số mẫu OOS": len(eval_df), "Brier Score": round(b_fold, 4), "Brier Baseline Fold": round(brier_base_fold, 4), "Beats Baseline": bool(b_fold <= brier_base_fold), "Tỷ lệ thắng thực": f"{eval_df['y'].mean()*100:.1f}%"})
            last_sc, last_hgb, last_lr, last_cal = sc, hgb, lr, cal_lr
            last_sel_idx = top_k_idx
            ranked_mi = sorted([(AI_FEATURES[i], round(float(mi_scores[i]), 4)) for i in top_k_idx], key=lambda x: x[1], reverse=True)
            last_top_patterns = [f"{fn} (MI={sc_v})" for fn, sc_v in ranked_mi[:5]]
        if not oos_records or last_sc is None:
            return None
        df_oos = pd.concat(oos_records, ignore_index=True)
        brier = float(brier_score_loss(df_oos['y'].values, df_oos['prob'].values))
        brier_lr = float(brier_score_loss(df_oos['y'].values, df_oos['prob_lr'].values))
        base_rate_all = float(df_oos['y'].mean())
        base_prob_const = np.full(len(df_oos), base_rate_all)
        brier_base = float(brier_score_loss(df_oos['y'].values, base_prob_const))
        preds_hi = (df_oos['prob'].values >= 0.50).astype(int)
        prec = float(precision_score(df_oos['y'].values, preds_hi, zero_division=0)) if preds_hi.sum() > 0 else base_rate_all
        oos_ret_hi = round(float(df_oos.loc[df_oos['prob'] >= 0.50, 'ret_net'].mean()), 2) if (df_oos['prob'] >= 0.50).sum() > 0 else round(float(df_oos['ret_net'].mean()), 2)
        # Benchmark Challenger Table (So sanh HGB+LR Ensemble vs Top 15% WF vs Logistic Regression vs Baseline)
        sub_ens = df_oos[df_oos['prob'] >= 0.50]
        sub_top15 = df_oos[df_oos['is_top15'] == 1]
        sub_lr = df_oos[df_oos['prob_lr'] >= 0.50]
        sub_tr = df_oos[df_oos['base_trend'] == 1]
        wr_top15 = float(sub_top15['y'].mean()) if len(sub_top15) > 0 else 0.0
        lift_top15 = round(wr_top15 / max(base_rate_all, 1e-6), 2) if len(sub_top15) > 0 else 0.0
        benchmark_rows = [
            {"Mô hình Đối Chứng": "1. HGB + LR Ensemble (>= 50%)", "Brier Score (Thấp=Tốt)": round(brier, 4), "Số kèo chọn": len(sub_ens), "Tỷ lệ thắng OOS": f"{sub_ens['y'].mean()*100:.1f}%" if len(sub_ens) > 0 else "N/A", "Lift vs Base": f"{(sub_ens['y'].mean()/max(base_rate_all,1e-6)):.2f}x" if len(sub_ens) > 0 else "N/A", "Lãi/Lỗ TB sau phí": f"{sub_ens['ret_net'].mean():+.2f}%" if len(sub_ens) > 0 else "N/A"},
            {"Mô hình Đối Chứng": f"2. HGB + LR Top 15% WF (Base {base_rate_all*100:.1f}%)", "Brier Score (Thấp=Tốt)": round(brier, 4), "Số kèo chọn": len(sub_top15), "Tỷ lệ thắng OOS": f"{wr_top15*100:.1f}%" if len(sub_top15) > 0 else "N/A", "Lift vs Base": f"{lift_top15:.2f}x" if len(sub_top15) > 0 else "N/A", "Lãi/Lỗ TB sau phí": f"{sub_top15['ret_net'].mean():+.2f}%" if len(sub_top15) > 0 else "N/A"},
            {"Mô hình Đối Chứng": "3. Logistic Regression Thuần (>= 50%)", "Brier Score (Thấp=Tốt)": round(brier_lr, 4), "Số kèo chọn": len(sub_lr), "Tỷ lệ thắng OOS": f"{sub_lr['y'].mean()*100:.1f}%" if len(sub_lr) > 0 else "N/A", "Lift vs Base": f"{(sub_lr['y'].mean()/max(base_rate_all,1e-6)):.2f}x" if len(sub_lr) > 0 else "N/A", "Lãi/Lỗ TB sau phí": f"{sub_lr['ret_net'].mean():+.2f}%" if len(sub_lr) > 0 else "N/A"},
            {"Mô hình Đối Chứng": "4. Baseline Theo Xu Hướng", "Brier Score (Thấp=Tốt)": round(brier_base, 4), "Số kèo chọn": len(sub_tr), "Tỷ lệ thắng OOS": f"{sub_tr['y'].mean()*100:.1f}%" if len(sub_tr) > 0 else "N/A", "Lift vs Base": f"{(sub_tr['y'].mean()/max(base_rate_all,1e-6)):.2f}x" if len(sub_tr) > 0 else "N/A", "Lãi/Lỗ TB sau phí": f"{sub_tr['ret_net'].mean():+.2f}%" if len(sub_tr) > 0 else "N/A"}
        ]
        # Dong bo 5 dai chia giua ECE va bang Calibration (0-50%, 50-60%, 60-70%, 70-80%, >=80%)
        ece_val = 0.0
        n_tot = len(df_oos)
        cal_bins = [
            ("1. Dưới 50% (< 50%)", 0.0, 0.50),
            ("2. Vùng 50% – 60%", 0.50, 0.60),
            ("3. Vùng 60% – 70%", 0.60, 0.70),
            ("4. Vùng 70% – 80%", 0.70, 0.80),
            ("5. Từ 80% trở lên (>= 80%)", 0.80, 1.01)
        ]
        bucket_rows = list()
        for b_lbl, b_low, b_high in cal_bins:
            sub_b = df_oos[(df_oos['prob'] >= b_low) & (df_oos['prob'] < b_high)]
            n_sb = len(sub_b)
            if n_sb > 0:
                ece_val += (n_sb / n_tot) * abs(float(sub_b['prob'].mean()) - float(sub_b['y'].mean()))
            sample_note = f"{n_sb} (⚠️ Ít mẫu <20)" if (0 < n_sb < 20) else str(n_sb)
            bucket_rows.append({
                "Dải Xác Suất AI": b_lbl,
                "Số mẫu OOS": sample_note,
                "Xác suất AI TB": f"{sub_b['prob'].mean()*100:.1f}%" if n_sb > 0 else "N/A",
                "Tỷ lệ thắng thực tế": f"{sub_b['y'].mean()*100:.1f}%" if n_sb > 0 else "N/A",
                "Lãi/Lỗ TB sau phí": f"{sub_b['ret_net'].mean():+.2f}%" if n_sb > 0 else "N/A"
            })
        ece_pct = round(ece_val * 100.0, 2)
        # Giam sat suy giam mo hinh theo thoi gian (Drift Monitoring: so sanh Brier Fold cuoi voi TB cac Fold truoc)
        drift_alert = False
        drift_msg = "Ổn định qua các cửa sổ Walk-Forward"
        if len(fold_briers) >= 2:
            prev_b = float(np.mean(fold_briers[:-1]))
            last_b = float(fold_briers[-1])
            if last_b > prev_b + 0.045:
                drift_alert = True
                drift_msg = f"Cảnh báo suy giảm độ chính xác gần đây (Brier Fold cuối {last_b:.4f} tăng mạnh so với {prev_b:.4f})"
        regime_rows = list()
        for reg_name in ["BULL", "SIDEWAY", "BEAR"]:
            sub_reg_all = df_oos[df_oos['regime'] == reg_name]
            n_reg_tot = len(sub_reg_all)
            base_r = float(sub_reg_all['y'].mean()) if n_reg_tot > 0 else 0.0
            b_reg = round(float(brier_score_loss(sub_reg_all['y'].values, sub_reg_all['prob'].values)), 4) if n_reg_tot >= 10 else "Ít mẫu"
            sub_r_top15 = sub_reg_all[sub_reg_all['is_top15_reg'] == 1]
            n_r15 = len(sub_r_top15)
            if n_r15 < 5:
                top15_cnt_lbl = f"{n_r15} (INSUFFICIENT_SAMPLE)"
                wr_r15_lbl = "N/A"
                lift_r15_lbl = "N/A"
                ret_r15_lbl = "N/A"
            else:
                wr_r15 = float(sub_r_top15['y'].mean())
                lift_r15 = round(wr_r15 / max(base_r, 1e-6), 2)
                top15_cnt_lbl = f"{n_r15} (⚠️ <20 mẫu)" if n_r15 < 20 else str(n_r15)
                wr_r15_lbl = f"{wr_r15*100:.1f}%"
                lift_r15_lbl = f"{lift_r15:.2f}x"
                ret_r15_lbl = f"{sub_r_top15['ret_net'].mean():+.2f}%"
            regime_rows.append({
                "Trạng thái Thị trường": reg_name,
                "Tổng mẫu Regime": n_reg_tot,
                "Brier (OOS)": b_reg,
                "Base Rate": f"{base_r*100:.1f}%" if n_reg_tot > 0 else "N/A",
                "Mẫu Top 15% (Fold×Regime)": top15_cnt_lbl,
                "Thắng Top 15%": wr_r15_lbl,
                "Lift": lift_r15_lbl,
                "Lãi TB Top 15%": ret_r15_lbl
            })
        sector_rows = list()
        for sec_n, grp_s in df_oos.groupby('sector'):
            if len(grp_s) < 20:
                continue
            b_sec = float(brier_score_loss(grp_s['y'].values, grp_s['prob'].values))
            sector_rows.append({
                "Nhóm Ngành": sec_n,
                "Mẫu OOS": len(grp_s),
                "Brier Ngành": round(b_sec, 4),
                "Tỷ lệ thắng thực": f"{grp_s['y'].mean()*100:.1f}%",
                "Lãi/Lỗ TB sau phí": f"{grp_s['ret_net'].mean():+.2f}%"
            })
        sector_rows = sorted(sector_rows, key=lambda x: x["Brier Ngành"])
        # Require the model to beat the constant-rate baseline independently in each WF fold.
        beats_base = bool(fold_briers) and all(float(m) <= float(b) for m, b in zip(fold_briers, fold_base_briers))
        if brier <= 0.245 and prec >= 0.45 and beats_base and not drift_alert:
            status = "ACTIVE"
        elif brier <= 0.27:
            status = "WARNING"
        else:
            status = "DISABLED"
        return {"sc": last_sc, "hgb": last_hgb, "lr": last_lr, "cal": last_cal, "sel_idx": last_sel_idx, "top_patterns": last_top_patterns, "brier": round(brier, 4), "ece": ece_pct, "drift_alert": drift_alert, "drift_msg": drift_msg, "prec": round(prec * 100, 1), "oos_mean_ret": oos_ret_hi, "status": status, "n_oos": len(df_oos), "wf_folds": wf_folds, "benchmark_report": benchmark_rows, "bucket_report": bucket_rows, "regime_report": regime_rows, "sector_report": sector_rows}
    m2_bundle = _fit_walk_forward_horizon(df_all_2, purge_days=3)
    m3_bundle = _fit_walk_forward_horizon(df_all_3, purge_days=6)
    m10_bundle = _fit_walk_forward_horizon(df_all_10, purge_days=11)
    if m2_bundle is None or m3_bundle is None or m10_bundle is None:
        return None
    return {"m2": m2_bundle, "m3": m3_bundle, "m10": m10_bundle, "n_samples": len(df_all_3), "n_tickers": len(loaded_syms), "total_universe": len(anchor_tickers), "model_version": model_version, "latest_date": latest_date}
def predict_global_ai_probs(df_clean: pd.DataFrame, exchange: str = "HOSE", roundtrip_cost_pct: float = 0.60) -> dict:
    lat_d = str(df_clean['time'].iloc[-1]) if not df_clean.empty else ""
    bundle = train_global_cross_sectional_ai(model_version=MODEL_VERSION, latest_date=lat_d, roundtrip_cost_pct=roundtrip_cost_pct)
    if bundle is None:
        record_api_status("Global_AI_Model", False, "Không đủ mẫu huấn luyện Global AI")
        return {"p2": None, "p3": None, "p10": None, "ok2": False, "ok3": False, "ok10": False, "status2": "DISABLED", "status3": "DISABLED", "status10": "DISABLED", "brier2": None, "brier3": None, "prec3": None, "oos_ret2": 0.0, "oos_ret3": 0.0, "lbl2": "⛔ AI T+2 DISABLED", "lbl3": "⛔ AI DISABLED", "lbl10": "⛔ AI DISABLED", "model_version": MODEL_VERSION}
    try:
        df_m = _prepare_ai_feature_df(df_clean, exchange=exchange)
        X_lat_full = df_m[AI_FEATURES].iloc[[-1]].values
        if np.isnan(X_lat_full).any():
            return {"p2": None, "p3": None, "p10": None, "ok2": False, "ok3": False, "ok10": False, "status2": "ERROR", "status3": "ERROR", "status10": "ERROR", "brier2": None, "brier3": None, "prec3": None, "oos_ret2": 0.0, "oos_ret3": 0.0, "lbl2": "⚠️ AI FEATURE_NAN", "lbl3": "⚠️ AI FEATURE_NAN", "lbl10": "⚠️ AI FEATURE_NAN", "model_version": MODEL_VERSION}
        def _infer_one_horizon(m_b: dict, tag_h: str):
            if m_b["status"] == "DISABLED":
                return None, False, f"⛔ AI {tag_h} DISABLED"
            X_sub = X_lat_full[:, m_b.get("sel_idx", list(range(len(AI_FEATURES))))]
            X_s = m_b["sc"].transform(X_sub)
            p_ens = 0.7 * float(m_b["hgb"].predict_proba(X_s).ravel()[-1]) + 0.3 * float(m_b["lr"].predict_proba(X_s).ravel()[-1])
            p_cal = float(m_b["cal"].predict_proba(np.array([[p_ens]])).ravel()[-1])
            p_val = round(float(np.clip(p_cal * 100.0, 8.0, 92.0)), 1)
            ok_v = (m_b["status"] == "ACTIVE")
            st_tag = "" if m_b["status"] == "ACTIVE" else f" [{m_b['status']}]"
            lbl_v = (f"🔥 {p_val:.0f}% {tag_h}" if p_val >= 65.0 else (f"🟢 {p_val:.0f}% {tag_h}" if p_val >= 55.0 else f"⚪ {p_val:.0f}% {tag_h}")) + st_tag
            return p_val, ok_v, lbl_v
        m2, m3, m10 = bundle["m2"], bundle["m3"], bundle["m10"]
        p2, ok2, lbl2 = _infer_one_horizon(m2, "T+2")
        p3, ok3, lbl3 = _infer_one_horizon(m3, "T+3")
        p10, ok10, lbl10 = _infer_one_horizon(m10, "T+10")
        record_api_status("Global_AI_Model", True)
        return {"p2": p2, "p3": p3, "p10": p10, "ok2": ok2, "ok3": ok3, "ok10": ok10, "status2": m2["status"], "status3": m3["status"], "status10": m10["status"], "brier2": m2["brier"], "brier3": m3["brier"], "prec3": m3["prec"], "oos_ret2": m2.get("oos_mean_ret", 0.0), "oos_ret3": m3.get("oos_mean_ret", 0.0), "lbl2": lbl2, "lbl3": lbl3, "lbl10": lbl10, "model_version": MODEL_VERSION}
    except Exception as e:
        record_api_status("Global_AI_Model", False, str(e))
        return {"p2": None, "p3": None, "p10": None, "ok2": False, "ok3": False, "ok10": False, "status2": "ERROR", "status3": "ERROR", "status10": "ERROR", "brier2": None, "brier3": None, "prec3": None, "oos_ret2": 0.0, "oos_ret3": 0.0, "lbl2": "⚠️ AI ERROR", "lbl3": "⚠️ AI ERROR", "lbl10": "⚠️ AI ERROR", "model_version": MODEL_VERSION}
def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['MA20'] = df['close'].rolling(window=20).mean()
    df['MA50'] = df['close'].rolling(window=50).mean()
    df['MA150'] = df['close'].rolling(window=150, min_periods=100).mean()
    df['MA200'] = df['close'].rolling(window=200, min_periods=120).mean()
    df['STD20'] = df['close'].rolling(window=20).std()
    df['BB_Upper'] = df['MA20'] + (2 * df['STD20'])
    df['BB_Lower'] = df['MA20'] - (2 * df['STD20'])
    df['Z_Score'] = (df['close'] - df['MA20']) / df['STD20'].replace(0, np.nan)
    df['Vol_MA20'] = df['volume'].rolling(window=20).mean()
    df['Vol_Ratio'] = (df['volume'] / df['Vol_MA20'].replace(0, np.nan)) * 100
    # Phóng đại khối lượng phiên hiện tại (Intraday Projected Volume) nếu đang trong giờ giao dịch
    today_str = (datetime.utcnow() + timedelta(hours=7)).strftime('%Y-%m-%d')
    if not df.empty and str(df['time'].iloc[-1]) == today_str:
        vol_mult = get_intraday_vol_multiplier()
        if vol_mult > 1.0:
            df.loc[df.index[-1], 'Vol_Ratio'] = float(df['Vol_Ratio'].iloc[-1]) * vol_mult
    df['Val_Bil'] = (df['close'] * df['volume']) / 1e9
    df['Avg_Val_20_Bil'] = df['Val_Bil'].rolling(window=20).mean()
    df['Ret_1D'] = df['close'].pct_change().fillna(0.0) * 100
    df['Dist_MA20_Pct'] = ((df['close'] - df['MA20']) / df['MA20'].replace(0, np.nan)) * 100
    hl_diff = (df['high'] - df['low']).replace(0, np.nan)
    mf_mult = (((df['close'] - df['low']) - (df['high'] - df['close'])) / hl_diff).fillna(0.0)
    mf_vol = mf_mult * df['volume']
    df['CMF_20'] = mf_vol.rolling(window=20).sum() / df['volume'].rolling(window=20).sum().replace(0, np.nan)
    df['AD_Line'] = mf_vol.cumsum()
    df['AD_MA20'] = df['AD_Line'].rolling(window=20).mean()
    rng_20 = (df['high'].rolling(20).max() - df['low'].rolling(20).min()) / df['low'].rolling(20).min().replace(0, np.nan)
    rng_10 = (df['high'].rolling(10).max() - df['low'].rolling(10).min()) / df['low'].rolling(10).min().replace(0, np.nan)
    rng_5 = (df['high'].rolling(5).max() - df['low'].rolling(5).min()) / df['low'].rolling(5).min().replace(0, np.nan)
    vol_5_avg = df['volume'].rolling(5).mean()
    high_250_tmp = df['high'].rolling(window=250, min_periods=60).max()
    is_vcp_uptrend = (df['close'] > df['MA50']) & (df['MA50'] > df['MA150']) & (df['close'] >= high_250_tmp * 0.75)
    df['VCP_Tight'] = is_vcp_uptrend & (rng_5 < rng_10 * 0.75) & (rng_10 < rng_20 * 0.85) & (rng_5 < 0.08) & (vol_5_avg < df['Vol_MA20'] * 0.9)
    df['Bottom_Base'] = (df['close'] < df['MA150']) & (rng_20 <= 0.10) & (df['CMF_20'] >= 0.05) & (df['AD_Line'] > df['AD_MA20'])
    df['Spread'] = df['high'] - df['low']
    df['Spread_MA20'] = df['Spread'].rolling(window=20).mean()
    df['Close_Pos'] = ((df['close'] - df['low']) / hl_diff).fillna(0.5)
    tr1 = df['high'] - df['low']
    tr2 = (df['high'] - df['close'].shift(1)).abs()
    tr3 = (df['low'] - df['close'].shift(1)).abs()
    df['TR'] = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df['ATR'] = df['TR'].ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    up_move = df['high'] - df['high'].shift(1)
    down_move = df['low'].shift(1) - df['low']
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr_14 = df['ATR'].replace(0, np.nan)
    df['Plus_DI'] = 100 * (pd.Series(plus_dm, index=df.index).ewm(alpha=1/14, min_periods=14, adjust=False).mean() / atr_14)
    df['Minus_DI'] = 100 * (pd.Series(minus_dm, index=df.index).ewm(alpha=1/14, min_periods=14, adjust=False).mean() / atr_14)
    di_sum = (df['Plus_DI'] + df['Minus_DI']).replace(0, np.nan)
    dx = 100 * ((df['Plus_DI'] - df['Minus_DI']).abs() / di_sum)
    df['ADX'] = dx.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    st_atr = df['TR'].ewm(alpha=1/10, min_periods=1, adjust=False).mean()
    hl2 = (df['high'] + df['low']) / 2
    basic_ub = (hl2 + 3.0 * st_atr).fillna(df['close']).values
    basic_lb = (hl2 - 3.0 * st_atr).fillna(df['close']).values
    close_vals = df['close'].values
    n = len(df)
    final_ub = np.zeros(n)
    final_lb = np.zeros(n)
    supertrend = np.zeros(n)
    st_dir = np.ones(n, dtype=int)
    for i in range(n):
        if i == 0:
            final_ub[i] = basic_ub[i]
            final_lb[i] = basic_lb[i]
            supertrend[i] = basic_lb[i]
            continue
        final_ub[i] = basic_ub[i] if (basic_ub[i] < final_ub[i-1] or close_vals[i-1] > final_ub[i-1]) else final_ub[i-1]
        final_lb[i] = basic_lb[i] if (basic_lb[i] > final_lb[i-1] or close_vals[i-1] < final_lb[i-1]) else final_lb[i-1]
        if st_dir[i-1] == 1:
            if close_vals[i] < final_lb[i]:
                st_dir[i] = -1
                supertrend[i] = final_ub[i]
            else:
                st_dir[i] = 1
                supertrend[i] = final_lb[i]
        else:
            if close_vals[i] > final_ub[i]:
                st_dir[i] = 1
                supertrend[i] = final_lb[i]
            else:
                st_dir[i] = -1
                supertrend[i] = final_ub[i]
    df['SuperTrend'] = supertrend
    df['ST_Dir'] = st_dir
    low_14 = df['low'].rolling(window=14).min()
    high_14 = df['high'].rolling(window=14).max()
    denom_stoch = (high_14 - low_14).replace(0, np.nan)
    fast_k = (100 * ((df['close'] - low_14) / denom_stoch)).fillna(50.0)
    df['Stoch_K'] = fast_k.rolling(window=3, min_periods=1).mean()
    df['Stoch_D'] = df['Stoch_K'].rolling(window=3, min_periods=1).mean()
    df['Tenkan'] = (df['high'].rolling(9).max() + df['low'].rolling(9).min()) / 2
    df['Kijun'] = (df['high'].rolling(26).max() + df['low'].rolling(26).min()) / 2
    df['Span_A_Raw'] = (df['Tenkan'] + df['Kijun']) / 2
    df['Span_B_Raw'] = (df['high'].rolling(52).max() + df['low'].rolling(52).min()) / 2
    df['Senkou_A'] = df['Span_A_Raw'].shift(26)
    df['Senkou_B'] = df['Span_B_Raw'].shift(26)
    df['High_20'] = df['high'].rolling(window=20).max()
    df['Low_20'] = df['low'].rolling(window=20).min()
    df['High_60'] = df['high'].rolling(window=60, min_periods=30).max()
    df['High_250'] = df['high'].rolling(window=250, min_periods=60).max()
    df['Low_250'] = df['low'].rolling(window=250, min_periods=60).min()
    df['Range_20_Pct'] = ((df['High_20'] - df['Low_20']) / df['Low_20'].replace(0, np.nan)) * 100
    delta = df['close'].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    rsi_vals = np.where((avg_gain == 0) & (avg_loss == 0), 50.0, np.where(avg_loss == 0, 100.0, 100.0 - (100.0 / (1.0 + (avg_gain / avg_loss.replace(0, np.nan))))))
    df['RSI'] = pd.Series(rsi_vals, index=df.index)
    tp = (df['high'] + df['low'] + df['close']) / 3
    raw_mf = tp * df['volume']
    pos_mf = pd.Series(np.where(tp > tp.shift(1), raw_mf, 0.0), index=df.index)
    neg_mf = pd.Series(np.where(tp < tp.shift(1), raw_mf, 0.0), index=df.index)
    pos_sum = pos_mf.rolling(window=14).sum()
    neg_sum = neg_mf.rolling(window=14).sum()
    mfi_vals = np.where((pos_sum == 0) & (neg_sum == 0), 50.0, np.where(neg_sum == 0, 100.0, np.where(pos_sum == 0, 0.0, 100.0 - (100.0 / (1.0 + (pos_sum / neg_sum.replace(0, np.nan)))))))
    df['MFI'] = pd.Series(mfi_vals, index=df.index)
    exp1 = df['close'].ewm(span=12, adjust=False).mean()
    exp2 = df['close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp1 - exp2
    df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
    return df
def detect_rsi_divergence(df_clean: pd.DataFrame, lookback: int = 30):
    if len(df_clean) < lookback + 5:
        return False, False
    sub = df_clean.tail(lookback)
    half = lookback // 2
    first_half = sub.iloc[:half]
    second_half = sub.iloc[half:]
    p1_high, rsi1_high = float(first_half['high'].max()), float(first_half['RSI'].max())
    p2_high, rsi2_high = float(second_half['high'].max()), float(second_half['RSI'].max())
    curr_p, curr_rsi = float(sub['close'].iloc[-1]), float(sub['RSI'].iloc[-1])
    p1_low, rsi1_low = float(first_half['low'].min()), float(first_half['RSI'].min())
    p2_low, rsi2_low = float(second_half['low'].min()), float(second_half['RSI'].min())
    bearish_div = (p2_high > p1_high * 1.01) and (curr_p >= p2_high * 0.985) and (rsi2_high < rsi1_high - 5.0) and (rsi1_high > 62.0)
    bullish_div = (p2_low < p1_low * 0.99) and (curr_p <= p2_low * 1.015) and (rsi2_low > rsi1_low + 5.0) and (rsi1_low < 38.0)
    return bearish_div, bullish_div
def detect_smart_money_footprint(df_clean: pd.DataFrame, rt_info: dict = None) -> tuple:
    # Nhan dien 4 giai doan hanh dong cua dong tien lon: Gom hang kin -> Ru bo Spring -> Day gia -> Xa hang
    if len(df_clean) < 25:
        return "➖ Chưa rõ", 0.0
    last = df_clean.iloc[-1]
    prev = df_clean.iloc[-2]
    sub20 = df_clean.iloc[-20:-1]
    curr_p = float(last['close'])
    low_p = float(last['low'])
    high_p = float(last['high'])
    open_p = float(last['open'])
    vol_r = float(last['Vol_Ratio'])
    cmf = float(last['CMF_20']) if pd.notna(last['CMF_20']) else 0.0
    close_pos = float(last['Close_Pos']) if pd.notna(last['Close_Pos']) else 0.5
    range_20 = float(last['Range_20_Pct']) if pd.notna(last['Range_20_Pct']) else 15.0
    ad_now = float(last['AD_Line'])
    ad_max_prev = float(sub20['AD_Line'].max())
    low_20_prev = float(sub20['Low_20'].min())
    high_20_prev = float(sub20['High_20'].max())
    # Tinh ty le trung binh Vol phien xanh vs Vol phien do trong 15 phien gan nhat
    sub15 = df_clean.tail(15)
    green_days = sub15[sub15['close'] >= sub15['open']]
    red_days = sub15[sub15['close'] < sub15['open']]
    avg_vol_g = float(green_days['volume'].mean()) if not green_days.empty else 1.0
    avg_vol_r = float(red_days['volume'].mean()) if not red_days.empty else 1.0
    vol_skew = avg_vol_g / max(avg_vol_r, 1.0)
    bid_ask = float(rt_info.get("bid_ask_ratio", 1.0)) if rt_info else 1.0
    # 1. Canh bao Xa hang / Phan phoi kin (Gia keo xanh hoac di ngang nhung CMF am sau, Vol do ap dao)
    if (cmf <= -0.08 and vol_skew < 0.75) or (vol_r >= 165.0 and close_pos < 0.35 and curr_p < open_p):
        return "⚠️ XẢ HÀNG / PHÂN PHỐI", -15.0
    # 2. Giai doan 3: Day gia (SOS Breakout) - Bung Vol >= 145%, vuot dinh 20P, dong cua sat cao nhat phien
    if (curr_p >= high_20_prev * 0.995) and (vol_r >= 145.0) and (close_pos >= 0.70) and (cmf > 0.03):
        return "🚀 ĐẨY GIÁ (SOS BREAKOUT)", 14.0
    # 3. Giai doan 2: Cu ru bo cuoi cung (Wyckoff Spring) - Dap thung day 20P trong phien roi keo rut chan dong cua cao
    if (low_p < low_20_prev) and (curr_p >= low_20_prev) and (close_pos >= 0.65) and (vol_r >= 95.0):
        return "🪝 RŨ BỎ SPRING (CHUẨN BỊ ĐÁNH)", 12.0
    # 4. Giai doan 1: Gom hang kin (Stealth Accumulation) - Gia di ngang bien hep < 9.5% nhung AD_Line vuot dinh & Vol xanh > Vol do
    is_ad_breakout = (ad_now >= ad_max_prev * 0.998)
    if (range_20 <= 9.5) and (cmf >= 0.07) and is_ad_breakout and (vol_skew >= 1.25):
        extra_rt = " + Kê mua đỡ" if bid_ask >= 1.3 else ""
        return f"🕵️ GOM HÀNG KÍN (Wyckoff{extra_rt})", 10.0
    # 5. Dang thu gom nhe / Can cung cho danh len
    if (cmf >= 0.05) and (vol_skew >= 1.15) and (curr_p >= float(last['MA20'])):
        return "🔵 THU GOM TÍCH CỰC", 5.0
    return "➖ Trung tính", 0.0
def detect_vsa_and_candles(df_clean: pd.DataFrame) -> str:
    last = df_clean.iloc[-1]
    prev = df_clean.iloc[-2]
    o, h, l, c = float(last['open']), float(last['high']), float(last['low']), float(last['close'])
    po, pc = float(prev['open']), float(prev['close'])
    vol_r = float(last['Vol_Ratio'])
    spread = float(last['Spread'])
    spread_ma = float(last['Spread_MA20'])
    close_pos = float(last['Close_Pos'])
    body = abs(c - o)
    lower_wick = min(o, c) - l
    upper_wick = h - max(o, c)
    if (c >= pc) and (vol_r < 70.0) and (spread < spread_ma * 0.75) and (close_pos >= 0.5):
        return "VSA No Supply (Cạn cung)"
    if (c > o) and (vol_r >= 145.0) and (spread > spread_ma * 1.15) and (close_pos >= 0.70):
        return "VSA SOS (Dấu hiệu sức mạnh)"
    if (vol_r >= 170.0) and (upper_wick > body * 1.8) and (close_pos < 0.35):
        return "⚠️ VSA Upthrust / Nến Sao Băng"
    if (lower_wick > body * 2.0) and (upper_wick < body * 0.5) and (close_pos >= 0.65):
        return "🕯️ Nến Búa (Hammer rút chân)"
    if (c > o) and (pc < po) and (c >= po) and (o <= pc) and (vol_r >= 100.0):
        return "🕯️ Nhấn chìm Tăng (Bullish Engulfing)"
    if (c < o) and (pc > po) and (c <= po) and (o >= pc) and (vol_r >= 110.0):
        return "⚠️ Nhấn chìm Giảm (Bearish Engulfing)"
    return "Trung tính"
SECTOR_MAP = {
    "Chứng khoán": ('MBS','SHS','SSI','VND','VCI','HCM','FTS','BSI','CTS','AGR','VIX','ORS','BVS'),
    "Ngân hàng": ('ACB','BID','CTG','EIB','HDB','LPB','MBB','MSB','NAB','OCB','SHB','SSB','STB','TCB','TPB','VCB','VIB','VPB'),
    "BĐS & KCN": ('CEO','DIG','DXG','HDC','HDG','HUT','IDC','KBC','KDH','NLG','NVL','PDR','SZC','TCH','VHM','VIC','VPI','VRE','PHR','GVR'),
    "Thép & Vật liệu": ('HPG','HSG','NKG','VGS','KSB','HT1','VCS'),
    "Dầu khí & Năng lượng": ('BSR','GAS','OIL','PLX','POW','PVD','PVS','PVC','PVT','GEG','NT2','PC1','REE','GEX'),
    "Công nghệ & Viễn thông": ('FPT','CMG','ELC','CTR','VGI'),
    "Hóa chất & Phân bón": ('DGC','DCM','DPM','CSV','LAS','DRC'),
    "Bán lẻ & Tiêu dùng": ('MWG','MSN','PNJ','DGW','FRT','VNM','SAB','KDC','MCH','PAN'),
    "Nông nghiệp & Thủy sản": ('DBC','BAF','HAG','ANV','VHC'),
    "Cảng biển & Vận tải": ('GMD','HAH','VSC','VOS','VJC','HVN'),
    "Xây dựng & Đầu tư công": ('CTD','VCG','HHV','LCG','FCN','CII'),
    "Dệt may & Gỗ": ('TNG','VGT','MSH','PTB')
}
def get_stock_sector(symbol: str) -> str:
    sym = symbol.upper().strip()
    for sec, tickers in SECTOR_MAP.items():
        if sym in tickers:
            return sec
    return "Khác"
@st.cache_data(ttl=900, show_spinner=False)
def get_dynamic_top_tickers(fallback_tuple: tuple, iboard_data: dict = None, max_tickers: int = 150) -> tuple:
    # Pheu tang 1 (V10.0.8.1-R3): Tach bach Quyen lay du lieu vs Quyen xac minh Top Picks
    hose_pool, upcom_pool = {}, {}
    bulk_sm, bulk_meta = get_bulk_security_master()
    op_mode = bulk_meta.get("operating_mode", "SAFE_MODE") if isinstance(bulk_meta, dict) else "SAFE_MODE"
    def _route_candidate(sym: str, score_v: float):
        s_up = sym.upper().strip()
        if classify_asset_type(s_up) != "STOCK":
            return
        if op_mode in ("NORMAL", "DEGRADED") and bulk_sm:
            rec = bulk_sm.get(s_up)
            if not rec or not rec.get("is_tradable", False):
                return
            ex_std = rec.get("Exchange", "UNKNOWN")
        else:
            if s_up in HOSE_KNOWN: ex_std = "HOSE"
            elif s_up in UPCOM_KNOWN: ex_std = "UPCOM"
            else: return
        if ex_std == "HOSE":
            hose_pool[s_up] = max(hose_pool.get(s_up, 0.0), score_v)
        elif ex_std == "UPCOM":
            upcom_pool[s_up] = max(upcom_pool.get(s_up, 0.0), score_v)
    if iboard_data:
        for sym, d in iboard_data.items():
            if classify_asset_type(sym) == "STOCK":
                val = float(d.get("volume", 0)) * float(d.get("close", 0))
                nn_abs = abs(float(d.get("nn_net", 0))) * float(d.get("close", 0)) * 0.5
                min_v = 0.8e9 if sym in UPCOM_KNOWN else 2.0e9
                if val >= min_v:
                     _route_candidate(sym, val + nn_abs)
    if (len(hose_pool) + len(upcom_pool)) < 60:
        try:
            url = "https://apipubaws." + "tcbs.com.vn/stock-insight/v1/stock/second-tc-price"
            r_dyn = http_request_with_retry("GET", url, max_retries=1, headers={'User-Agent': 'Mozilla/5.0'}, timeout=6)
            res = r_dyn.json() if (r_dyn is not None and r_dyn.status_code == 200) else {}
            for it in res.get("data", []):
                t = str(it.get("ticker", "")).strip().upper()
                if classify_asset_type(t) != "STOCK":
                    continue
                cp = float(it.get("cp") or 0)
                val = float(it.get("tv") or 0) * cp
                min_v = 0.8e9 if t in UPCOM_KNOWN else 2.0e9
                if val >= min_v:
                     _route_candidate(t, val)
        except Exception:
            pass
    if op_mode in ("NORMAL", "DEGRADED") and bulk_sm:
        for sym_m, rec_m in bulk_sm.items():
            if rec_m.get("is_tradable", False):
                ex_m = rec_m.get("Exchange")
                if ex_m == "UPCOM": upcom_pool.setdefault(sym_m, 1.0)
                elif ex_m == "HOSE": hose_pool.setdefault(sym_m, 1.0)
    else:
        for u_sym in ('AAS','ABB','ACV','AGP','BCR','BSR','C4G','DDV','FOX','G36','MCH','MSR','OIL','QNS','QTP','SGP','VAB','VEA','VGI','VGT','VOC','VTP'):
            if u_sym in UPCOM_KNOWN: upcom_pool.setdefault(u_sym, 1.0)
    top_hose = [x[0] for x in sorted(hose_pool.items(), key=lambda x: x[1], reverse=True)[:110]]
    top_upcom = [x[0] for x in sorted(upcom_pool.items(), key=lambda x: x[1], reverse=True)[:40]]
    combined = top_hose + [m for m in top_upcom if m not in top_hose]
    if len(combined) >= 40:
        return combined[:max_tickers], bulk_meta
    fb_stocks = [m for m in fallback_tuple if classify_asset_type(m) == "STOCK"]
    return fb_stocks, bulk_meta
def evaluate_stock_signals(df_clean: pd.DataFrame, ai_pct_change: float = 0.0, ai_is_reliable: bool = False, fund_info: dict = None, min_liq_bil: float = 0.0, rt_info: dict = None, beta_val: float = 1.0, market_regime: str = "BULL", ai_prob_t3: float = 50.0, rs_20d: float = 0.0, ai_prob_t10: float = 50.0):
    if fund_info is None:
        fund_info = {"roe": None, "pe": None, "pb": None, "de": None, "cr": None, "exchange": "HOSE"}
    exchange = fund_info.get("exchange", "HOSE")
    last = df_clean.iloc[-1]
    prev = df_clean.iloc[-2]
    curr_p = float(last['close'])
    prev_p = float(prev['close'])
    vol_ratio = float(last['Vol_Ratio'])
    vol_ma20 = max(float(last['Vol_MA20']), 1.0)
    avg_val_20_bil = float(last['Avg_Val_20_Bil'])
    atr_val = float(last['ATR'])
    rsi_val = float(last['RSI'])
    mfi_val = float(last['MFI'])
    cmf_val = float(last['CMF_20']) if pd.notna(last['CMF_20']) else 0.0
    close_pos = float(last['Close_Pos']) if pd.notna(last['Close_Pos']) else 0.5
    is_vcp = bool(last['VCP_Tight']) or bool(prev['VCP_Tight'])
    is_bottom_base = bool(last['Bottom_Base']) or bool(prev['Bottom_Base'])
    ma20_val = float(last['MA20'])
    ma50_val = float(last['MA50'])
    ma150_val = float(last['MA150'])
    ma200_val = float(last['MA200'])
    ma200_20d_ago = float(df_clean['MA200'].iloc[-min(20, len(df_clean))])
    low_250 = float(last['Low_250'])
    high_250 = float(last['High_250'])
    high_60 = float(last['High_60'])
    z_score = float(last['Z_Score']) if pd.notna(last['Z_Score']) else 0.0
    kijun_val = float(last['Kijun'])
    bb_upper = float(last['BB_Upper'])
    high_20 = float(last['High_20'])
    low_20 = float(last['Low_20'])
    cloud_top = max(float(last['Senkou_A']), float(last['Senkou_B']))
    cloud_bot = min(float(last['Senkou_A']), float(last['Senkou_B']))
    range_20 = float(last['Range_20_Pct'])
    adx_val = float(last['ADX'])
    plus_di = float(last['Plus_DI'])
    minus_di = float(last['Minus_DI'])
    st_val = float(last['SuperTrend'])
    st_dir = int(last['ST_Dir'])
    ad_bull = float(last['AD_Line']) > float(last['AD_MA20'])
    money_flow_confirmed = (cmf_val > 0.05) and ad_bull
    bearish_div, bullish_div = detect_rsi_divergence(df_clean, lookback=30)
    vsa_pattern = detect_vsa_and_candles(df_clean)
    radar_label, radar_bonus = detect_smart_money_footprint(df_clean, rt_info=rt_info)
    is_sepa_stage2 = (curr_p > ma150_val) and (curr_p > ma200_val) and (ma50_val > ma150_val) and (ma150_val > ma200_val) and (ma200_val >= ma200_20d_ago * 0.995) and (curr_p >= low_250 * 1.20) and (curr_p >= high_250 * 0.75)
    dist_ma20_pct = ((curr_p - ma20_val) / ma20_val) * 100
    is_good_entry = (-1.5 <= dist_ma20_pct <= 5.5) and (z_score <= 2.2)
    is_short_entry = (-1.0 <= dist_ma20_pct <= 3.5) and (z_score <= 2.0)
    is_pullback_entry = (-1.5 <= dist_ma20_pct <= 2.5) and (42.0 <= rsi_val <= 58.0)
    is_overextended = (dist_ma20_pct > 6.5) or (z_score > 2.4)
    # Liquidity is informational/risk context, not a hard prediction gate.
    is_liquid = bool(np.isfinite(avg_val_20_bil) and avg_val_20_bil > 0)
    if not np.isfinite(avg_val_20_bil) or avg_val_20_bil <= 0:
        liquidity_quality = "LIQUIDITY_DATA_UNAVAILABLE"
        execution_risk = "UNVERIFIED"
    elif avg_val_20_bil < 1.0:
        liquidity_quality = "VERY_LOW"
        execution_risk = "VERY_HIGH"
    elif avg_val_20_bil < 3.0:
        liquidity_quality = "LOW"
        execution_risk = "HIGH"
    elif avg_val_20_bil < 10.0:
        liquidity_quality = "MODERATE"
        execution_risk = "MODERATE"
    else:
        liquidity_quality = "HIGH"
        execution_risk = "LOW"
    limit_pct = 0.07 if exchange == "HOSE" else (0.10 if exchange == "HNX" else 0.15)
    ceil_price = round_vn_tick(prev_p * (1 + limit_pct), exchange)
    dist_to_ceil_pct = ((ceil_price - curr_p) / prev_p) * 100
    is_near_ceiling = (dist_to_ceil_pct <= 1.2)
    near_res_60 = (curr_p < high_60 * 0.998) and (((high_60 - curr_p) / curr_p) * 100 < 2.5)
    under_falling_ma200 = (curr_p < ma200_val) and (((ma200_val - curr_p) / curr_p) * 100 < 3.0) and (ma200_val < ma200_20d_ago)
    has_overhead_res = near_res_60 or under_falling_ma200
    supports = [ma20_val, kijun_val]
    if st_dir == 1:
        supports.append(st_val)
    valid_supports = [s for s in supports if s < curr_p]
    support_level = max(valid_supports) if valid_supports else (curr_p - 1.5 * atr_val)
    raw_sl = max(support_level - 0.5 * atr_val, curr_p - 2.5 * atr_val)
    if raw_sl >= curr_p * 0.985:
        raw_sl = curr_p - 1.5 * atr_val
    # Mo rong du dia chot loi khi co phieu chuan bi vuot dinh High_20 hoac dat SEPA Stage 2
    is_breakout_zone = (curr_p >= high_20 * 0.985) or is_sepa_stage2
    raw_tp = max(high_60, curr_p + 3.5 * atr_val) if is_breakout_zone else max(bb_upper, high_20, curr_p + 3.0 * atr_val)
    raw_tp_swing = max(high_60 * 1.05, curr_p + 5.0 * atr_val)
    raw_sl_swing = min(raw_sl, ma50_val * 0.985) if ma50_val < curr_p else (curr_p - 3.0 * atr_val)
    stop_loss = round_vn_tick(raw_sl, exchange)
    take_profit = round_vn_tick(raw_tp, exchange)
    max_sl_swing_pct = 0.09 if exchange == "HOSE" else (0.12 if exchange == "HNX" else 0.16)
    sl_swing = round_vn_tick(max(raw_sl_swing, curr_p * (1.0 - max_sl_swing_pct)), exchange)
    tp_swing = round_vn_tick(raw_tp_swing, exchange)
    risk_per_share = max(curr_p - stop_loss, 10.0)
    reward_per_share = max(take_profit - curr_p, 0.0)
    rr_ratio = round(reward_per_share / risk_per_share, 2)
    is_st_green = (st_dir == 1)
    is_adx_strong = (adx_val >= 22.0) and (plus_di > minus_di)
    is_vsa_bearish = ("Upthrust" in vsa_pattern) or ("Nhấn chìm Giảm" in vsa_pattern)
    mandatory_buy_gate = is_st_green and is_adx_strong and (not bearish_div) and (not is_vsa_bearish) and (not is_near_ceiling)
    is_uptrend = (curr_p > ma20_val) and (curr_p > cloud_top) and is_st_green and (ma20_val >= ma50_val * 0.98)
    is_sideway = ((range_20 < 9.5) and (abs(dist_ma20_pct) < 2.5)) or (adx_val < 18.0 and abs(dist_ma20_pct) < 3.0)
    is_bull_trap = ((curr_p > prev_p * 1.02) and (vol_ratio < 75.0) and (rsi_val > 65)) or is_vsa_bearish
    is_vol_breakout = (curr_p > prev_p * 1.015) and (vol_ratio >= 150.0) and is_uptrend and mandatory_buy_gate and (not is_bull_trap)
    nn_net = float(rt_info["nn_net"]) if rt_info else 0.0
    nn_pct_vol = (nn_net / vol_ma20) * 100.0
    bid_ask = float(rt_info["bid_ask_ratio"]) if rt_info else 1.0
    has_rt = (rt_info is not None) and (rt_info.get("volume", 0) > 0 or abs(nn_net) > 0)
    nn_note = f" + NN mua {nn_net/1000:,.0f}k ({nn_pct_vol:+.1f}% Vol)" if nn_pct_vol >= 3.0 else (f" | ⚠️ NN bán {nn_net/1000:,.0f}k ({nn_pct_vol:+.1f}% Vol)" if nn_pct_vol <= -5.0 else "")
    buy_score = (1 if (is_uptrend and last['MACD'] > last['Signal_Line']) else 0) + (1 if mandatory_buy_gate else 0) + (1 if (vol_ratio >= 105.0 and curr_p >= prev_p and mfi_val >= 45 and money_flow_confirmed) else 0) + (1 if is_good_entry else 0) + (1 if rr_ratio >= 1.5 else 0) + (1 if is_sepa_stage2 else 0)
    sell_score = (1 if last['MACD'] < last['Signal_Line'] else 0) + (1 if curr_p < ma20_val else 0) + (1 if (curr_p < cloud_bot or st_dir == -1) else 0) + (1 if (bearish_div or is_vsa_bearish) else 0) + (2 if (z_score > 2.5 or (rsi_val > 76 and mfi_val > 80 and not is_uptrend)) else (1 if (rsi_val > 80 or mfi_val > 85) else 0))
    # 0. BO LOC BAT DAY HOI KY THUAT T+3 (MEAN REVERSION KHI THI TRUONG XAU)
    has_reversal_candle = any(k in vsa_pattern for k in ["Nhấn chìm Tăng", "Nến Búa", "VSA SOS"]) or ("RŨ BỎ SPRING" in radar_label)
    is_oversold = (z_score <= -1.10) or (rsi_val <= 38.0) or (ai_is_reliable and ai_prob_t3 >= 68.0 and curr_p < ma20_val)
    is_heavy_nn_sell = (nn_pct_vol <= -15.0) or (nn_net <= -500000.0)
    is_t3_rebound = (
        is_oversold and
        has_reversal_candle and
        (vol_ratio >= 115.0) and
        (nn_pct_vol >= 2.5 or (ai_is_reliable and ai_prob_t3 >= 60.0)) and
        is_liquid and
        (not is_vsa_bearish) and
        (not is_heavy_nn_sell)
    )
    if is_t3_rebound:
        reb_tp = round_vn_tick(min(ma20_val * 0.995, curr_p * 1.075), exchange)
        reb_sl = round_vn_tick(float(last['low']) * 0.99, exchange)
        if reb_sl >= curr_p * 0.985:
            reb_sl = round_vn_tick(curr_p * 0.96, exchange)
        reb_risk = max(curr_p - reb_sl, 10.0)
        reb_reward = max(reb_tp - curr_p, 0.0)
        reb_rr = round(reb_reward / reb_risk, 2)
        if reb_rr >= 1.3:
            stop_loss, take_profit, rr_ratio = reb_sl, reb_tp, reb_rr
    # 1. CHAM DIEM CHUYEN BIET SONG NGAN T+3 - T+5 (Score_Short)
    s_short = 0.0
    if is_t3_rebound and rr_ratio >= 1.3:
        s_short += 48.0
        if has_reversal_candle: s_short += 12.0
        if nn_pct_vol >= 3.0: s_short += 12.0
        if ai_is_reliable and ai_prob_t3 >= 60.0: s_short += 16.0
        if rr_ratio >= 1.8: s_short += 8.0
    else:
        if is_st_green: s_short += 14.0
        if is_adx_strong: s_short += 10.0
        if vol_ratio >= 150.0 and curr_p > prev_p: s_short += 18.0
        elif vol_ratio >= 120.0 and curr_p >= prev_p: s_short += 10.0
        if close_pos >= 0.75: s_short += 10.0
        if cmf_val >= 0.08: s_short += 12.0
        elif cmf_val > 0.03: s_short += 6.0
        if is_short_entry: s_short += 12.0
        if rr_ratio >= 1.5: s_short += 8.0
        if ai_is_reliable and ai_prob_t3 >= 65.0: s_short += 16.0
        elif ai_is_reliable and ai_prob_t3 >= 56.0: s_short += 8.0
        if nn_pct_vol >= 5.0: s_short += 8.0
        elif nn_pct_vol <= -6.0: s_short -= 12.0
        if (not is_short_entry) or has_overhead_res or bearish_div or is_bull_trap or is_near_ceiling or (not mandatory_buy_gate):
            s_short -= 35.0
        s_short += radar_bonus
    score_short = int(np.clip(round(s_short), 0, 100))
    # 2. CHAM DIEM CHUYEN BIET TRUNG HAN 3 TUAN - VAI THANG (Score_Swing)
    s_swing = 0.0
    if is_sepa_stage2: s_swing += 26.0
    if is_vcp: s_swing += 14.0
    if is_bottom_base: s_swing += 10.0
    if is_st_green and (curr_p > ma50_val): s_swing += 14.0
    if is_adx_strong: s_swing += 10.0
    if money_flow_confirmed: s_swing += 10.0
    if rs_20d >= 3.0: s_swing += 10.0
    elif rs_20d > 0: s_swing += 5.0
    if "No Supply" in vsa_pattern or "Hammer" in vsa_pattern or is_pullback_entry: s_swing += 8.0
    if ai_prob_t10 >= 65.0: s_swing += 14.0
    elif ai_prob_t10 >= 56.0: s_swing += 7.0
    if fund_info.get("roe") is not None and fund_info["roe"] >= 12.0: s_swing += 8.0
    if fund_info.get("roe") is not None and fund_info["roe"] < 5.0: s_swing -= 20.0
    if fund_info.get("de") is not None and fund_info["de"] > 2.2: s_swing -= 12.0
    if bearish_div or is_bull_trap or is_overextended:
        s_swing -= 35.0
    s_swing += radar_bonus
    score_swing = int(np.clip(round(s_swing), 0, 100))
    # 3. ALPHA SCORE TONG HOP
    raw_alpha = max(float(score_short) * 0.85, 0.55 * score_short + 0.45 * score_swing) if is_t3_rebound else (0.55 * score_short + 0.45 * score_swing)
    fa_warn = ""
    if fund_info.get("roe") is not None and fund_info["roe"] < 0:
        fa_warn += f" | ⚠️ Lỗ (ROE {fund_info['roe']}%)"
    if fund_info.get("de") is not None and fund_info["de"] > 2.5:
        fa_warn += f" | ⚠️ Nợ cao (D/E {fund_info['de']})"
    if beta_val > 1.8:
        fa_warn += f" | ⚠️ Biến động gắt (Beta {beta_val})"
    if has_overhead_res and not is_t3_rebound:
        fa_warn += " | ⚠️ Sát kháng cự cứng"
    alpha_score = int(np.clip(round(raw_alpha), 0, 100))
    ai_note = f" | AI T+3: {ai_prob_t3:.0f}%" if ai_is_reliable else ""
    vcp_note = " + Nén VCP" if is_vcp else (" + Tạo nền đáy" if is_bottom_base else "")
    if is_bull_trap:
        trang_thai = "🚨 CẢNH BÁO BẪY GIÁ / UPTHRUST"
        ly_do = f"Tín hiệu phân phối/bẫy giá ({vsa_pattern}, Vol {vol_ratio:.0f}%, RSI {rsi_val:.0f}){nn_note}{fa_warn}"
    elif is_t3_rebound and rr_ratio >= 1.3 and score_short >= 68:
        trang_thai = "⚡ SĂN NHỊP HỒI T+3 (BẮT ĐÁY)"
        sig_txt = vsa_pattern if vsa_pattern != "Trung tính" else radar_label
        ly_do = f"Quá bán (Z={z_score:+.1f}, RSI {rsi_val:.0f}) + {sig_txt}, Vol {vol_ratio:.0f}%, Mục tiêu hồi MA20 (R:R {rr_ratio}:1){nn_note}{ai_note}{fa_warn}"
    elif is_vol_breakout and is_good_entry and rr_ratio >= 1.5 and sell_score <= 1:
        trang_thai = "🔥 BÙNG NỔ VOL + ĐIỂM MUA CHUẨN"
        ly_do = f"ST Xanh + ADX {adx_val:.0f}{vcp_note}, Vol {vol_ratio:.0f}% ({avg_val_20_bil:.1f} tỷ/P), R:R {rr_ratio}:1{nn_note}{ai_note}{fa_warn}"
    elif bearish_div and is_uptrend:
        trang_thai = "⚠️ PHÂN KỲ ÂM (CHẶN MUA MỚI)"
        ly_do = f"Giá tạo đỉnh mới nhưng RSI suy yếu -> Rủi ro đảo chiều{nn_note}{fa_warn}"
    elif is_near_ceiling and is_uptrend:
        trang_thai = "⏳ SÁT GIÁ TRẦN (CHẶN ĐU ĐỈNH)"
        ly_do = f"Giá sát trần ({curr_p:,.0f}đ / Trần {ceil_price:,.0f}đ) -> Không đua lệnh giá trần{fa_warn}"
    elif is_overextended and is_uptrend:
        trang_thai = "⏳ QUA ĐIỂM MUA (CHỜ CHỈNH)"
        ly_do = f"Uptrend khỏe nhưng giá kéo căng xa MA20 (+{dist_ma20_pct:.1f}%, Z={z_score:+.1f}) -> Chờ kéo ngược{nn_note}{fa_warn}"
    elif is_sideway:
        trang_thai = "⏸️ SIDEWAY (ĐI NGANG)"
        ly_do = f"Xu hướng yếu (ADX {adx_val:.0f}), biên độ 20P {range_20:.1f}% ({low_20:,.0f}–{high_20:,.0f}đ){nn_note}{fa_warn}"
    elif sell_score >= 3:
        trang_thai = "🔴 CẢNH BÁO BÁN / CHỐT LỜI"
        ly_do = f"Gãy hỗ trợ MA20/ST Đỏ hoặc quá căng (Z={z_score:+.1f}, RSI {rsi_val:.0f}){nn_note}{ai_note}{fa_warn}"
    elif mandatory_buy_gate and buy_score >= 4 and rr_ratio >= 1.5 and sell_score <= 1 and ("XẢ HÀNG" not in radar_label):
        trang_thai = "🟢 TÍN HIỆU MUA ĐẸP (R:R TỐT)"
        ly_do = f"ST Xanh + ADX {adx_val:.0f}{vcp_note}, CMF {cmf_val:+.2f}, R:R {rr_ratio}:1{nn_note}{ai_note}{fa_warn}"
    elif buy_score >= 3 and sell_score <= 2:
        trang_thai = "🟡 NẮM GIỮ / THEO DÕI"
        ly_do = f"Giữ xu hướng{vcp_note}, ADX {adx_val:.0f}, R:R {rr_ratio}:1{nn_note}{ai_note}{fa_warn}"
    else:
        trang_thai = "⚪ ĐỨNG NGOÀI QUAN SÁT"
        if "THU GOM" in radar_label and not is_st_green:
            ly_do = f"Có dấu hiệu thu gom nhẹ nhưng ST vẫn Đỏ (ADX {adx_val:.0f}) -> Chờ xác nhận, chưa mua{nn_note}{fa_warn}"
        else:
            ly_do = f"Chưa đạt chuẩn xu hướng (ST {'Xanh' if is_st_green else 'Đỏ'}, ADX {adx_val:.0f}){nn_note}{fa_warn}"
    return {"trang_thai": trang_thai, "ly_do": ly_do, "buy_score": buy_score, "sell_score": sell_score, "alpha_score": alpha_score, "score_short": score_short, "score_swing": score_swing, "cat_lo": stop_loss, "chot_loi": take_profit, "sl_swing": sl_swing, "tp_swing": tp_swing, "rr_ratio": rr_ratio, "dist_ma20_pct": dist_ma20_pct, "ma20": round_vn_tick(ma20_val, exchange), "z_score": round(z_score, 2), "is_sepa_stage2": is_sepa_stage2, "is_vcp": is_vcp, "is_bottom_base": is_bottom_base, "vsa_pattern": vsa_pattern, "radar_label": radar_label, "avg_val_20_bil": round(avg_val_20_bil, 1), "is_liquid": is_liquid, "liquidity_quality": liquidity_quality, "execution_risk": execution_risk, "adx": adx_val, "plus_di": plus_di, "minus_di": minus_di, "st_val": st_val, "st_dir": st_dir, "exchange": exchange, "is_t3_rebound": is_t3_rebound}
def run_strategy_backtest(df_clean: pd.DataFrame, mkt_ret_150: float = 0.0, beta_val: float = 1.0, exchange: str = "HOSE", lookback_bars: int = 500, roundtrip_cost_pct: float = 0.60, symbol: str = ""):
    # Backtest Engine Bao Thu (V10.0.6): 500 phien, uu tien kiem tra Stop Loss truoc Take Profit, chan mua tran & mo phong khoa san
    df_bt = df_clean.tail(lookback_bars).copy().reset_index(drop=True)
    n_bars = len(df_bt)
    ex_up = exchange.upper()
    # Legacy default is retained only when a row has no usable session date; such rows are audited.
    default_limit_pct = 0.07 if ex_up == "HOSE" else (0.10 if ex_up == "HNX" else 0.15)
    symbol = str(symbol or df_clean.attrs.get("symbol", df_clean.attrs.get("ticker", ""))).upper().strip()
    migrated_symbols = set(HNX_MIGRATED_TO_HOSE)
    in_pos = False
    trade_mode = "TREND"
    entry_p, sl_p, tp_p, atr_entry, days_held = 0.0, 0.0, 0.0, 0.0, 0
    trades, hold_days_list, equity_curve, daily_strat_rets = list(), list(), [1.0], list()
    blocked_ceil_cnt, locked_floor_cnt = 0, 0
    SIDE_COST = max(0.0, float(roundtrip_cost_pct)) / 200.0  # Half of roundtrip cost on each side
    for i in range(1, n_bars):
        row = df_bt.iloc[i]
        prev = df_bt.iloc[i-1]
        curr_eq = equity_curve[-1]
        o_p, h_p, l_p, c_p = float(row['open']), float(row['high']), float(row['low']), float(row['close'])
        prev_c = float(prev['close'])
        session_date = row.get('time', row.get('date', row.get('datetime', None)))
        band_info = v10_historical_price_band(symbol, session_date, security_master_exchange=exchange, migrated_symbols=migrated_symbols) if session_date is not None and symbol else {"price_band_pct": default_limit_pct * 100.0, "status": "LEGACY_DEFAULT_NO_SYMBOL_OR_DATE"}
        limit_pct = (float(band_info["price_band_pct"]) / 100.0) if band_info.get("price_band_pct") is not None else default_limit_pct
        ceil_p = prev_c * (1.0 + limit_pct - 0.002)
        floor_p = prev_c * (1.0 - limit_pct + 0.002)
        is_locked_floor = (o_p <= floor_p) and (h_p <= floor_p) and (c_p <= floor_p)
        if not in_pos:
            dist_ma20 = ((prev_c - float(prev['MA20'])) / max(float(prev['MA20']), 1.0)) * 100
            cloud_top_prev = max(float(prev['Senkou_A']), float(prev['Senkou_B']))
            cmf_ok = float(prev['CMF_20']) > 0.05 if pd.notna(prev['CMF_20']) else True
            ad_ok = float(prev['AD_Line']) > float(prev['AD_MA20'])
            cond_trend = (prev['MACD'] > prev['Signal_Line']) and (prev['ST_Dir'] == 1) and (prev['ADX'] >= 22.0) and (prev['Plus_DI'] > prev['Minus_DI']) and (prev_c > float(prev['MA50'])) and (prev_c > cloud_top_prev)
            prev_z = float(prev['Z_Score']) if pd.notna(prev['Z_Score']) else 0.0
            prev_rsi = float(prev['RSI']) if pd.notna(prev['RSI']) else 50.0
            prev_cpos = float(prev['Close_Pos']) if pd.notna(prev['Close_Pos']) else 0.5
            cond_rebound = ((prev_z <= -1.3) or (prev_rsi <= 35.0)) and (prev['Vol_Ratio'] >= 115.0) and (prev_cpos >= 0.65) and (prev_c >= float(prev['open']))
            entered = False
            want_buy = (cond_trend and cmf_ok and ad_ok and (-1.5 <= dist_ma20 <= 5.0) and (prev['Vol_Ratio'] >= 110)) or cond_rebound
            if want_buy and (o_p >= ceil_p or is_locked_floor):
                blocked_ceil_cnt += 1
            elif cond_trend and cmf_ok and ad_ok and (-1.5 <= dist_ma20 <= 5.0) and (prev['Vol_Ratio'] >= 110):
                in_pos, trade_mode, days_held, entered = True, "TREND", 0, True
                entry_p = o_p * (1.0 + SIDE_COST)
                atr_entry = float(prev['ATR'])
                sl_p = o_p - 2.0 * atr_entry
                tp_p = o_p + 3.5 * atr_entry
            elif cond_rebound:
                in_pos, trade_mode, days_held, entered = True, "REBOUND", 0, True
                entry_p = o_p * (1.0 + SIDE_COST)
                atr_entry = float(prev['ATR'])
                sl_p = min(float(prev['low']) * 0.99, o_p * 0.955)
                tp_p = min(float(prev['MA20']) * 0.995, o_p * 1.07)
            if entered and entry_p > 0:
                day_ret = (c_p - entry_p) / entry_p
                equity_curve.append(curr_eq * (1.0 + day_ret))
                daily_strat_rets.append(day_ret)
            else:
                equity_curve.append(curr_eq)
                daily_strat_rets.append(0.0)
        else:
            days_held += 1
            exited = False
            exit_raw_p = c_p
            # Quy tac bao thu V10.0.6: Chi ban duoc tu T+2, kiem tra Stop Loss TRUOC Take Profit, khoa ban neu trang ben mua (san cung)
            if days_held >= 2:
                if is_locked_floor:
                    locked_floor_cnt += 1
                else:
                    if o_p <= sl_p:
                        exit_raw_p = o_p
                        exited = True
                    elif l_p <= sl_p:
                        exit_raw_p = max(sl_p, floor_p)
                        exited = True
                    elif o_p >= tp_p:
                        exit_raw_p = o_p
                        exited = True
                    elif h_p >= tp_p:
                        exit_raw_p = tp_p
                        exited = True
                    elif trade_mode == "REBOUND" and days_held >= 5:
                        exit_raw_p = c_p
                        exited = True
                    elif trade_mode == "TREND" and ((row['ST_Dir'] == -1) or ((row['MACD'] < row['Signal_Line']) and (c_p < float(row['MA20'])))):
                        exit_raw_p = c_p
                        exited = True
            # Cap nhat Trailing Stop cuoi phien neu chua thoat lenh
            if not exited and trade_mode == "TREND":
                if h_p >= entry_p + 2.2 * atr_entry:
                    sl_p = max(sl_p, h_p - 1.5 * atr_entry)
                elif h_p >= entry_p + 1.5 * atr_entry:
                    sl_p = max(sl_p, entry_p * 1.005)
            if exited:
                net_exit_p = exit_raw_p * (1.0 - SIDE_COST)
                day_ret = (net_exit_p - prev_c) / max(prev_c, 1.0)
                equity_curve.append(curr_eq * (1.0 + day_ret))
                daily_strat_rets.append(day_ret)
                trades.append((net_exit_p - entry_p) / entry_p)
                hold_days_list.append(days_held)
                in_pos = False
            else:
                day_ret = (c_p - prev_c) / max(prev_c, 1.0)
                equity_curve.append(curr_eq * (1.0 + day_ret))
                daily_strat_rets.append(day_ret)
    if in_pos and n_bars > 0:
        last_c = float(df_bt.iloc[-1]['close'])
        mtm_exit_p = last_c * (1.0 - SIDE_COST)
        trades.append((mtm_exit_p - entry_p) / entry_p)
        hold_days_list.append(max(days_held, 1))
        equity_curve[-1] = equity_curve[-1] * (1.0 - SIDE_COST)
    eq_series = pd.Series(equity_curve)
    max_dd = float(((eq_series - eq_series.cummax()) / eq_series.cummax()).min()) * 100
    net_profit = (equity_curve[-1] - 1.0) * 100
    rets_arr = np.array(daily_strat_rets)
    excess_rets = rets_arr - (0.05 / 252.0)
    std_all = float(np.std(excess_rets))
    downside_rets = excess_rets[excess_rets < 0]
    std_down = float(np.std(downside_rets)) if len(downside_rets) > 0 else 0.0
    sharpe_ratio = round((float(np.mean(excess_rets)) / std_all) * np.sqrt(252), 2) if std_all > 1e-6 else 0.0
    sortino_ratio = round((float(np.mean(excess_rets)) / std_down) * np.sqrt(252), 2) if std_down > 1e-6 else 0.0
    recovery_factor = round(net_profit / abs(max_dd), 2) if abs(max_dd) > 0.1 else 0.0
    rf_period = 5.0 * (float(max(n_bars, 1)) / 252.0)
    mkt_scaled = mkt_ret_150 * (float(max(n_bars, 1)) / 150.0)
    jensen_alpha = round(net_profit - (rf_period + beta_val * (mkt_scaled - rf_period)), 2)
    if trades:
        wins = [t for t in trades if t > 0]
        losses = [abs(t) for t in trades if t <= 0]
        win_rate = (len(wins) / len(trades)) * 100
        profit_factor = (sum(wins) / sum(losses)) if sum(losses) > 0 else (9.99 if sum(wins) > 0 else 0.0)
        avg_hold_days = round(float(np.mean(hold_days_list)), 1)
    else:
        win_rate, profit_factor, avg_hold_days = 0.0, 0.0, 0.0
    return {"total_trades": len(trades), "win_rate": win_rate, "net_profit": net_profit, "profit_factor": profit_factor, "max_dd": max_dd, "avg_hold_days": avg_hold_days, "sharpe": sharpe_ratio, "sortino": sortino_ratio, "recovery": recovery_factor, "alpha": jensen_alpha, "bars_used": n_bars, "blocked_ceil": blocked_ceil_cnt, "locked_floor": locked_floor_cnt}
def simulate_future_scenarios(curr_p: float, atr_val: float, sl_p: float, tp_p: float, p3: float = None, p10: float = None, p2: float = None, horizon: str = "T3", roundtrip_cost_pct: float = 0.60, n_paths: int = 1000, horizon_days: int = 10) -> dict:
    # Mo phong 1.000 kich ban duong gia tuong lai (Khoa doc lap 3 chan troi + Chi phi dong bo + Tach bach AI vs MC)
    if curr_p <= 0:
        return {"paths_p10": [], "paths_p50": [], "paths_p75": [], "paths_p90": [], "tp_first_prob": 0.0, "sl_first_prob": 0.0, "expected_ret_10d": 0.0, "mc_prob_up_t2": 0.0, "mc_prob_loss_t2": 0.0, "expected_ret_t2": 0.0, "risk_range_t2": "0% -> 0%", "scen_probs": {"BULLISH": 0.0, "NEUTRAL": 100.0, "BEARISH": 0.0}, "uncertainty": "HIGH"}
    daily_vol = max(atr_val / curr_p, 0.012)
    ai_edge = 0.0
    h_up = str(horizon).upper()
    if h_up == "T2" and p2 is not None:
        ai_edge = ((p2 - 50.0) / 100.0) * 0.007
    elif h_up == "T3" and p3 is not None:
        ai_edge = ((p3 - 50.0) / 100.0) * 0.006
    elif h_up == "T10" and p10 is not None:
        ai_edge = ((p10 - 50.0) / 100.0) * 0.008
    rng = np.random.default_rng(int(curr_p) % 10000 + 42)
    shocks = rng.normal(loc=ai_edge - 0.5 * (daily_vol ** 2), scale=daily_vol, size=(n_paths, horizon_days))
    cum_rets = np.exp(np.cumsum(shocks, axis=1))
    price_paths = curr_p * cum_rets
    paths_p10 = np.percentile(price_paths, 10, axis=0).round(0).tolist()
    paths_p50 = np.percentile(price_paths, 50, axis=0).round(0).tolist()
    paths_p75 = np.percentile(price_paths, 75, axis=0).round(0).tolist()
    paths_p90 = np.percentile(price_paths, 90, axis=0).round(0).tolist()
    # Chi tinh va cong bo chi so T+2 khi horizon == "T2" (tranh dung nham cho T+3/T+10)
    if h_up == "T2":
        t2_prices = price_paths[:, 1] if horizon_days >= 2 else price_paths[:, -1]
        t2_net_rets = ((t2_prices - curr_p) / curr_p) * 100.0 - float(roundtrip_cost_pct)
        mc_prob_up_t2 = round(float((t2_net_rets > 0.0).mean() * 100.0), 1)
        mc_prob_loss_t2 = round(float((t2_net_rets <= 0.0).mean() * 100.0), 1)
        expected_ret_t2 = round(float(np.median(t2_net_rets)), 2)
        t2_p10_ret = round(float(np.percentile(t2_net_rets, 10)), 1)
        t2_p90_ret = round(float(np.percentile(t2_net_rets, 90)), 1)
        risk_range_t2 = f"{t2_p10_ret:+.1f}% đến {t2_p90_ret:+.1f}%"
    else:
        mc_prob_up_t2, mc_prob_loss_t2, expected_ret_t2, risk_range_t2 = None, None, None, None
    end_rets = ((price_paths[:, -1] - curr_p) / curr_p) * 100.0
    p_bull = round(float((end_rets >= 3.0).mean() * 100.0), 1)
    p_bear = round(float((end_rets <= -3.0).mean() * 100.0), 1)
    p_neut = round(max(0.0, 100.0 - p_bull - p_bear), 1)
    tp_first, sl_first = 0, 0
    for path in price_paths:
        hit_tp = np.where(path >= tp_p)[0]
        hit_sl = np.where(path <= sl_p)[0]
        t_tp = int(hit_tp[0]) if len(hit_tp) > 0 else 999
        t_sl = int(hit_sl[0]) if len(hit_sl) > 0 else 999
        if t_sl <= t_tp and t_sl < 999:
            sl_first += 1
        elif t_tp < t_sl and t_tp < 999:
            tp_first += 1
    spread_pct = ((paths_p90[-1] - paths_p10[-1]) / curr_p) * 100.0
    unc_lvl = "LOW" if spread_pct < 16.0 else ("MEDIUM" if spread_pct < 28.0 else "HIGH")
    exp_ret = round(((paths_p50[-1] - curr_p) / curr_p) * 100.0, 2)
    return {
        "paths_p10": paths_p10, "paths_p50": paths_p50, "paths_p75": paths_p75, "paths_p90": paths_p90,
        "tp_first_prob": round((tp_first / n_paths) * 100.0, 1),
        "sl_first_prob": round((sl_first / n_paths) * 100.0, 1),
        "expected_ret_10d": exp_ret,
        "mc_prob_up_t2": mc_prob_up_t2,
        "mc_prob_loss_t2": mc_prob_loss_t2,
        "expected_ret_t2": expected_ret_t2,
        "risk_range_t2": risk_range_t2,
        "scen_probs": {"BULLISH": p_bull, "NEUTRAL": p_neut, "BEARISH": p_bear},
        "uncertainty": unc_lvl
    }
def evaluate_portfolio_risk(symbol: str, nav_total: float) -> dict:
    sym = symbol.upper().strip()
    sec_target = get_stock_sector(sym)
    records = st.session_state.get("nhat_ky_lenh", list())
    nav_safe = max(float(nav_total), 1000000.0)
    open_risk_vnd = 0.0
    sector_val_vnd = 0.0
    open_syms = list()
    for r in records:
        mc = str(r.get("Mã CP", "")).upper().strip()
        gv = float(r.get("Giá vào (đ)", 0) or 0)
        sh = int(r.get("Khối lượng", 0) or 0)
        gdt = float(r.get("Giá đóng tay (đ)", 0) or 0)
        if not mc or gv <= 0 or sh <= 0 or gdt > 0 or str(r.get("Vòng đời", "OPEN")) == "CLOSED":
            continue
        sl = float(r.get("Cắt lỗ (đ)", gv * 0.93) or (gv * 0.93))
        pos_val = gv * sh
        pos_risk = max(gv - sl, 0.0) * sh
        open_risk_vnd += pos_risk
        open_syms.append(mc)
        if get_stock_sector(mc) == sec_target:
            sector_val_vnd += pos_val
    open_risk_pct = round((open_risk_vnd / nav_safe) * 100.0, 2)
    sector_pct = round((sector_val_vnd / nav_safe) * 100.0, 1)
    already_held = (sym in open_syms)
    flags = list()
    scale_cap = 1.0
    if open_risk_pct >= 6.0:
        flags.append(f"Tổng rủi ro danh mục đang mở cao ({open_risk_pct:.1f}% >= 6.0% NAV) — Hạ quy mô giải ngân mới")
        scale_cap = min(scale_cap, 0.5)
    if sec_target != "Khác" and sector_pct >= 35.0:
        flags.append(f"Tỷ trọng ngành {sec_target} trong danh mục đã đạt {sector_pct:.0f}% NAV — Tránh tập trung quá mức")
        scale_cap = min(scale_cap, 0.5)
    if already_held:
        flags.append(f"Mã {sym} đã có vị thế đang mở trong Sổ cái Tab 3 — Chỉ gia tăng khi có lãi đệm")
    return {"open_risk_pct": open_risk_pct, "sector_pct": sector_pct, "already_held": already_held, "scale_cap": scale_cap, "flags": flags, "open_count": len(open_syms)}

def run_master_simulation(simulation_input: dict) -> dict:
    """Production entry point: all decisions pass through the Core Unified Gate."""
    payload = dict(simulation_input or {})
    if payload.get("prediction_timestamp"):
        ts_check = v10_validate_prediction_timestamps(payload.get("data_timestamp"), payload.get("prediction_timestamp"))
        if not ts_check.get("valid"):
            return {"symbol": payload.get("symbol", ""), "status": "DATA_UNAVAILABLE", "scale": 0.0,
                    "scenario": "NEUTRAL", "horizon": payload.get("horizon", "UNKNOWN"),
                    "probabilities": {}, "risk_flags": [], "rejection_reasons": [ts_check.get("reason", "INVALID_TIMESTAMP")],
                    "decision_reason": "DATA_UNAVAILABLE: timestamp không hợp lệ", "gate_version": V10_BUILD}
    return v10_core.unified_decision_engine(payload, simulation_fn=simulate_future_scenarios, model_version=MODEL_VERSION, default_roundtrip_cost_pct=ROUNDTRIP_COST_PCT)


def find_historical_analogs(df_clean: pd.DataFrame, exchange: str = "HOSE", top_k: int = 8, roundtrip_cost_pct: float = 0.60) -> dict:
    # Tim cac phien trong qua khu (2 nam) tren chinh ma nay co trang thai ky thuat tuong tu phien hien tai
    if len(df_clean) < 60:
        return {"rows": [], "win_3d": 0.0, "avg_3d": 0.0, "win_10d": 0.0, "avg_10d": 0.0, "count": 0}
    df_m = _prepare_ai_feature_df(df_clean, exchange=exchange).copy()
    df_m['Ret_3D_Net'] = ((df_m['close'].shift(-3) - df_m['close']) / df_m['close']) * 100.0 - float(roundtrip_cost_pct)
    df_m['Ret_10D_Net'] = ((df_m['close'].shift(-10) - df_m['close']) / df_m['close']) * 100.0 - float(roundtrip_cost_pct)
    hist = df_m.iloc[:-11].dropna(subset=['Dist_MA20_Pct', 'RSI', 'Vol_Ratio', 'ST_Dir', 'Ret_3D_Net', 'Ret_10D_Net']).copy()
    if hist.empty:
        return {"rows": [], "win_3d": 0.0, "avg_3d": 0.0, "win_10d": 0.0, "avg_10d": 0.0, "count": 0}
    cur = df_m.iloc[-1]
    c_st = int(cur['ST_Dir'])
    c_dist = float(cur['Dist_MA20_Pct'])
    c_rsi = float(cur['RSI'])
    c_vol = float(cur['Vol_Ratio'])
    # Tinh khoang cach chuan hoa giua phien hien tai va tung phien qua khu cung xu huong SuperTrend
    same_trend = hist[hist['ST_Dir'] == c_st].copy()
    if len(same_trend) < 5:
        same_trend = hist.copy()
    same_trend['sim_dist'] = (
        ((same_trend['Dist_MA20_Pct'] - c_dist).abs() / 3.0) +
        ((same_trend['RSI'] - c_rsi).abs() / 12.0) +
        ((same_trend['Vol_Ratio'] - c_vol).abs() / 50.0)
    )
    analogs = same_trend.sort_values('sim_dist').head(top_k).sort_values('time', ascending=False)
    rows = []
    for _, r in analogs.iterrows():
        r3 = float(r['Ret_3D_Net'])
        r10 = float(r['Ret_10D_Net'])
        rows.append({
            "Ngày xuất hiện": str(r['time']),
            "Giá lúc đó": f"{float(r['close']):,.0f} đ",
            "Cách MA20": f"{float(r['Dist_MA20_Pct']):+.1f}%",
            "RSI / Vol": f"RSI {float(r['RSI']):.0f} | Vol {float(r['Vol_Ratio']):.0f}%",
            "Sau 3 phiên (T+3)": f"{r3:+.2f}%",
            "Sau 10 phiên (T+10)": f"{r10:+.2f}%",
            "Diễn biến thực tế": "🟢 Tăng tốt" if (r3 >= 2.0 or r10 >= 5.0) else ("🔴 Giảm thêm" if (r3 <= -2.0 and r10 <= -3.0) else "🟡 Đi ngang / Phân hóa")
        })
    w3 = round(float((analogs['Ret_3D_Net'] > 0).mean() * 100.0), 1)
    a3 = round(float(analogs['Ret_3D_Net'].mean()), 2)
    w10 = round(float((analogs['Ret_10D_Net'] > 0).mean() * 100.0), 1)
    a10 = round(float(analogs['Ret_10D_Net'].mean()), 2)
    return {"rows": rows, "win_3d": w3, "avg_3d": a3, "win_10d": w10, "avg_10d": a10, "count": len(analogs)}
def analyze_one_stock(symbol: str, days_history: int, nav_von: float, risk_pct: float, iboard_data: dict = None, macro_info: dict = None):
    if macro_info is None:
        macro_info = get_global_macro_regime()
    sm_chk = get_security_master(symbol)
    if sm_chk["Asset_Type"] != "STOCK" or sm_chk["Exchange"] == "UNKNOWN" or sm_chk["Trading_Status"] in ("OFFICIAL_HALTED", "HALTED_OR_DELISTED"):
        st.error(f"⛔ Từ chối phân tích {symbol}: Loại `{sm_chk['Asset_Type']}` | Sàn `{sm_chk['Exchange']}` | Niêm yết `{sm_chk['Listing_Status']}` | Giao dịch `{sm_chk['Trading_Status']}` (Nguồn: `{sm_chk['Source']}` | Cập nhật: `{sm_chk['Last_Updated']}`).")
        return
    chk_data = get_stock_data_checked(symbol, days=days_history, min_bars=120)
    if not chk_data["df"].empty and int((chk_data["df"]['volume'].tail(5) <= 0).sum()) >= 3:
        sm_chk["Trading_Status"] = "ILLIQUID_ZERO_VOL"
        sm_chk["is_tradable"] = False
    if not sm_chk["is_tradable"]:
        st.warning(f"⚠️ **Chế độ Tham Khảo Fail-Closed (`{sm_chk['Trading_Status']}` | Nguồn: `{sm_chk['Source']}` | Cập nhật: `{sm_chk['Last_Updated']}`):** Mã **{symbol}** chưa đủ điều kiện xác minh giao dịch bình thường (`Listing_Status: {sm_chk['Listing_Status']}`). Hiển thị dữ liệu tham khảo nhưng **khóa giải ngân mới (0 CP)**.")
    df = chk_data["df"]
    if chk_data["status"] in ["DATA_UNAVAILABLE", "UNTRUSTED"] or df.empty:
        st.error(f"⛔ Từ chối phân tích {symbol}: {chk_data['reason']}")
        return
    df, rt_info = merge_realtime_iboard(df, symbol, iboard_data)
    integrity_check = v108_signal_integrity(df, str(df["time"].iloc[-1]), (datetime.now(timezone.utc) + timedelta(hours=7)).isoformat(timespec="seconds"), bar_close_lock=v108_session_bar_close_state(data_timestamp=str(df["time"].iloc[-1])).get("bar_close_lock", False))
    df = add_technical_indicators(df)
    df_clean = df.dropna().copy()
    if len(df_clean) < 45:
        st.error(f"Dữ liệu sau khi tính chỉ báo quá ít cho mã {symbol}.")
        return
    fund_info = get_fundamental_ratios(symbol)
    exchange = fund_info["exchange"]
    capm = calculate_capm_metrics(df_clean, exchange=exchange)
    beta_val = capm["beta"]
    vn_regime = get_vnindex_regime(exchange)
    current_price = float(df_clean['close'].iloc[-1])
    price_structure = v108_price_structure(df_clean)
    integrity_check = v108_signal_integrity(df_clean, str(df_clean["time"].iloc[-1]), (datetime.now(timezone.utc) + timedelta(hours=7)).isoformat(timespec="seconds"), bar_close_lock=v108_session_bar_close_state(data_timestamp=str(df_clean["time"].iloc[-1])).get("bar_close_lock", False))
    ai_res = predict_global_ai_probs(df_clean, exchange=exchange, roundtrip_cost_pct=ROUNDTRIP_COST_PCT)
    ai_prob_t3 = ai_res["p3"] if ai_res["p3"] is not None else 0.0
    ai_prob_t10 = ai_res["p10"] if ai_res["p10"] is not None else 0.0
    ai_is_reliable, ai_lbl = ai_res["ok3"], f"{ai_res['lbl3']} | {ai_res['lbl10']}"
    ai_pseudo_pct = 1.5 if (ai_is_reliable and ai_prob_t3 >= 65.0) else (0.6 if (ai_is_reliable and ai_prob_t3 >= 55.0) else 0.0)
    sig = evaluate_stock_signals(df_clean, ai_pct_change=ai_pseudo_pct, ai_is_reliable=ai_is_reliable, fund_info=fund_info, rt_info=rt_info, beta_val=beta_val, market_regime=vn_regime["status"], ai_prob_t3=ai_prob_t3, rs_20d=capm["rs_20d"], ai_prob_t10=ai_prob_t10)
    bt = run_strategy_backtest(df_clean, mkt_ret_150=vn_regime["mkt_ret"], beta_val=beta_val, exchange=exchange, lookback_bars=500, roundtrip_cost_pct=ROUNDTRIP_COST_PCT, symbol=symbol)
    news_info = get_stock_news_sentiment(symbol)
    gia_cat_lo, gia_chot_loi = sig["cat_lo"], sig["chot_loi"]
    is_buy_sig = any(k in sig["trang_thai"] for k in ["BÙNG NỔ", "MUA ĐẸP", "SĂN NHỊP HỒI"])
    sim_res = run_master_simulation({
        "symbol": symbol,
        "sm_tradable": sm_chk["is_tradable"],
        "sm_trading_status": sm_chk["Trading_Status"],
        "sm_gap_reason": sm_chk.get("Gap_Reason", "NONE"),
        "data_status": chk_data["status"] if integrity_check.get("status") == "PASS" else "UNTRUSTED",
        "data_timestamp": str(df_clean['time'].iloc[-1]),
        "market_status": vn_regime["status"],
        "market_scale": vn_regime["scale"],
        "market_high_vol": vn_regime.get("high_vol", False),
        "macro_status": macro_info["risk_level"],
        "macro_risk_score": macro_info.get("macro_risk_score", 0),
        "geopolitical_risk_score": macro_info.get("geopolitical_risk_score"),
        "geopolitical_risk_status": macro_info.get("geopolitical_risk_status", "UNVERIFIED_EVENTS"),
        "news_status": news_info["status"],
        "news_risk_score": news_info.get("news_risk_score", 0),
        "ai_status_t3": ai_res.get("status3", "DISABLED"),
        "ai_status_t10": ai_res.get("status10", "DISABLED"),
        "prediction": {"p3": ai_res["p3"], "p10": ai_res["p10"]},
        "risk_metrics": {"curr_p": current_price, "atr_val": float(df_clean['ATR'].iloc[-1]), "sl_p": gia_cat_lo, "tp_p": gia_chot_loi, "rr_ratio": sig["rr_ratio"]},
        "horizon": "T3",
        "is_t3_rebound": sig.get("is_t3_rebound", False),
        "portfolio_risk": evaluate_portfolio_risk(symbol, nav_von),
        "model_version": MODEL_VERSION
    })
    effective_nav = nav_von * (sim_res["scale"] if (is_buy_sig and sm_chk["is_tradable"]) else 0.0)
    recommended_shares = min((int((effective_nav * (risk_pct / 100.0)) / max(current_price - gia_cat_lo, 10.0)) // 100) * 100, (int(effective_nav / current_price) // 100) * 100) if effective_nav > 0 else 0
    st.divider()
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric(f"Giá hiện tại ({exchange})", f"{current_price:,.0f} đ", f"Vol: {float(df_clean['Vol_Ratio'].iloc[-1]):.0f}% | TB: {sig['avg_val_20_bil']} tỷ")
    sepa_lbl = ("✅ SEPA S2" + (" + VCP" if sig["is_vcp"] else "")) if sig["is_sepa_stage2"] else ("🎯 VCP" if sig["is_vcp"] else ("⚓ TẠO NỀN ĐÁY" if sig.get("is_bottom_base") else "⚠️ Chưa đạt SEPA"))
    m2.metric("Alpha Score & SEPA/VCP", f"{sig['alpha_score']} / 100 đ", sepa_lbl, delta_color="off")
    m3.metric(f"ST ({'🟢 XANH' if sig['st_dir']==1 else '🔴 ĐỎ'}) & ADX", f"ADX: {sig['adx']:.1f}", f"+DI: {sig['plus_di']:.1f} | -DI: {sig['minus_di']:.1f}", delta_color="off")
    nn_src_lbl = f"NN ({rt_info.get('source','RT')}): {rt_info['nn_net']/1000:+,.0f}k" if rt_info else "Chưa có DL RT"
    m4.metric("Tỷ lệ R:R & Khối ngoại", f"{sig['rr_ratio']} : 1", nn_src_lbl, delta_color="off")
    m5.metric(f"Cơ bản & Beta ({capm.get('idx_sym','VNINDEX')})", f"ROE: {fund_info['roe']}% | P/E: {fund_info['pe']}", f"Beta: {beta_val} | RS20: {capm['rs_20d']:+.1f}%", delta_color="off")
    ai_val_disp = f"{ai_res['p3']:.1f}%" if ai_res["p3"] is not None else ai_res.get("status3", "DISABLED")
    brier_disp = ai_res.get("brier3") if ai_res.get("brier3") is not None else "N/A"
    prec_disp = f"{ai_res.get('prec3')}%" if ai_res.get("prec3") is not None else "N/A"
    m6.metric(f"AI ({ai_res.get('status3','DISABLED')} | Brier {brier_disp})", f"Ước lượng: {ai_val_disp}", f"{ai_lbl} | Prec: {prec_disp}", delta_color="off")
    if is_buy_sig and sim_res["status"] in ["REJECTED", "DATA_UNAVAILABLE"]:
        final_headline = f"⛔ {sim_res['status']} (KHÓA MUA) — Mẫu hình gốc: {sig['trang_thai']}"
    elif is_buy_sig and sim_res["status"] == "WARNING":
        final_headline = f"⚠️ WARNING (GIẢM VỐN {int(sim_res['scale']*100)}%) — {sig['trang_thai']}"
    else:
        final_headline = sig['trang_thai']
    st.subheader(f"🤖 Kết Luận Đồng Nhất: {final_headline}")
    st.caption(f"Chi tiết phân tích: {sig['ly_do']}")
    st.caption(f"Price Structure: {price_structure.get('structure')} | Swing: {price_structure.get('swing_low')}–{price_structure.get('swing_high')} | Fib 0.618: {price_structure.get('fib', {}).get('fib_0.618', 'N/A')}")
    mc_p = sim_res["mc_paths"]
    with st.expander(f"🔮 MÔ PHỎNG 1.000 KỊCH BẢN GIÁ TƯƠNG LAI (10 PHIÊN) — Kịch bản: {sim_res['scenario']} | Kỳ vọng: {sim_res['expected_return']:+.2f}% | Bất định: {sim_res['uncertainty']}", expanded=True):
        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric("Xác suất Chạm Chốt Lời trước", f"{mc_p['tp_first_prob']}%", f"Mục tiêu: {gia_chot_loi:,.0f} đ", delta_color="off")
        sc2.metric("Xác suất Chạm Cắt Lỗ trước", f"{mc_p['sl_first_prob']}%", f"Cắt lỗ: {gia_cat_lo:,.0f} đ", delta_color="off")
        sc3.metric("Kịch bản Trung vị (T+10)", f"{mc_p['paths_p50'][-1]:,.0f} đ", f"Lạc quan (P90): {mc_p['paths_p90'][-1]:,.0f} đ", delta_color="off")
        sc4.metric("Kịch bản Rủi ro (P10)", f"{mc_p['paths_p10'][-1]:,.0f} đ", f"Phiên DL: {sim_res['data_timestamp']} | {sim_res['model_version']}", delta_color="off")
        if mc_p["paths_p50"]:
            x_days = [f"T+{i}" for i in range(0, len(mc_p["paths_p50"]) + 1)]
            y_p90 = [current_price] + mc_p["paths_p90"]
            y_p50 = [current_price] + mc_p["paths_p50"]
            y_p10 = [current_price] + mc_p["paths_p10"]
            fig_mc = go.Figure()
            fig_mc.add_trace(go.Scatter(x=x_days, y=y_p90, line=dict(color='rgba(0, 160, 80, 0.7)', width=1.5, dash='dot'), name='Vùng Lạc quan (P90)'))
            fig_mc.add_trace(go.Scatter(x=x_days, y=y_p10, line=dict(color='rgba(220, 50, 50, 0.7)', width=1.5, dash='dot'), fill='tonexty', fillcolor='rgba(100, 180, 255, 0.14)', name='Vùng Rủi ro (10%)'))
            fig_mc.add_trace(go.Scatter(x=x_days, y=y_p50, line=dict(color='#1f77b4', width=2.5), name='Kịch bản Trung vị (50%)'))
            fig_mc.add_hline(y=gia_chot_loi, line_dash="dash", line_color="green", annotation_text=f"Chốt lời {gia_chot_loi:,.0f}đ")
            fig_mc.add_hline(y=gia_cat_lo, line_dash="dash", line_color="red", annotation_text=f"Cắt lỗ {gia_cat_lo:,.0f}đ")
            fig_mc.update_layout(height=260, margin=dict(l=10, r=10, t=25, b=10), hovermode='x unified', title=f"Biểu đồ quạt dự báo 10 phiên tới ({symbol}) — Macro Score: {macro_info.get('macro_risk_score', 0):+d}/100 | News Score: {news_info.get('news_risk_score', 0):+d}/100")
            st.plotly_chart(fig_mc, use_container_width=True)
        if sim_res["rejection_reasons"]:
            st.warning("🚫 **Lý do Master Simulation Engine từ chối mở lệnh:** " + " • ".join(sim_res["rejection_reasons"]))
        if sim_res["risk_flags"]:
            st.info("⚠️ **Lưu ý quản trị rủi ro (Risk Flags):** " + " • ".join(sim_res["risk_flags"]))
    analog_res = find_historical_analogs(df_clean, exchange=exchange, top_k=8, roundtrip_cost_pct=ROUNDTRIP_COST_PCT)
    if analog_res["count"] > 0:
        with st.expander(f"🕰️ LỊCH SỬ {analog_res['count']} LẦN XUẤT HIỆN TÍN HIỆU TƯƠNG TỰ TRÊN MÃ {symbol} — T+3 Thắng: {analog_res['win_3d']}% (TB {analog_res['avg_3d']:+.2f}%) | T+10 Thắng: {analog_res['win_10d']}% (TB {analog_res['avg_10d']:+.2f}%)", expanded=True):
            st.dataframe(pd.DataFrame(analog_res["rows"]), use_container_width=True, hide_index=True)
    if news_info["status"] == "NEWS_BAD":
        st.error(f"🚨 CẢNH BÁO TIN XẤU DOANH NGHIỆP ({symbol}): Phát hiện tin tức bất lợi trong 5 ngày qua — Tự động khóa điểm mua mới!")
    if news_info["headlines"]:
        with st.expander(f"📰 Tin tức mới nhất liên quan đến {symbol} ({len(news_info['headlines'])} tin)", expanded=(news_info["status"] == "NEWS_BAD")):
            for hl in news_info["headlines"]:
                st.write(hl)
    st.markdown("#### 🎯 Kế hoạch giao dịch, Bước giá chuẩn KRX & Phân bổ vốn (Position Sizing):")
    p1, p2, p3, p4 = st.columns(4)
    p1.info(f"Vùng mua hợp lý:\n\n**{sig['ma20']:,.0f} đ – {round_vn_tick(sig['ma20']*1.035, exchange):,.0f} đ**")
    p2.success(f"Mục tiêu Chốt lời:\n\n**{gia_chot_loi:,.0f} đ ({((gia_chot_loi-current_price)/current_price)*100:+.1f}%)**")
    p3.error(f"Mốc Cắt lỗ chuẩn:\n\n**Thủng {gia_cat_lo:,.0f} đ ({((gia_cat_lo-current_price)/current_price)*100:+.1f}%)**")
    p4.warning(f"Khối lượng đi vốn ({risk_pct}% rủi ro):\n\n{recommended_shares:,} CP (~{(recommended_shares*current_price)/1e6:,.1f} triệu đ)")
    if effective_nav == 0:
        block_why = " • ".join(sim_res["rejection_reasons"]) if sim_res["rejection_reasons"] else f"Chưa kích hoạt tín hiệu mua mới ({sig['trang_thai']})"
        st.error(f"🚨 MASTER GATE (0 CP): Không giải ngân mới — {block_why}")
    st.markdown(f"#### 📊 AI Kiểm Chứng & Backtest Bảo Thủ {bt.get('bars_used', 500)} Phiên (Ưu tiên SL trước TP • Phí/Thuế 0.60% • Chặn mua trần {bt.get('blocked_ceil', 0)} lần • Trễ thoát sàn {bt.get('locked_floor', 0)} phiên):")
    b1, b2, b3, b4, b5, b6 = st.columns(6)
    b1.metric("Số lệnh / Win Rate", f"{bt['total_trades']} lệnh", f"Thắng: {bt['win_rate']:.1f}% | Giữ TB {bt['avg_hold_days']}P", delta_color="off")
    b2.metric(f"Lợi nhuận ròng {bt.get('bars_used', 500)}P", f"{bt['net_profit']:+.2f}%", f"Alpha: {bt['alpha']:+.2f}%")
    b3.metric("Sharpe / Sortino", f"{bt['sharpe']} / {bt['sortino']}", delta_color="off")
    b4.metric("Profit Factor", f"{bt['profit_factor']:.2f}", delta_color="off")
    b5.metric("Recovery Factor", f"{bt['recovery']:.2f}", delta_color="off")
    b6.metric("Max Drawdown", f"{bt['max_dd']:.2f}%", delta_color="inverse")
    ngay_moi_nhat = str(df_clean['time'].iloc[-1])
    today_vn_chart = (datetime.now(timezone.utc) + timedelta(hours=7)).strftime("%Y-%m-%d")
    has_today_overlay = bool(rt_info and rt_info.get("overlay_date") == today_vn_chart)
    st.subheader(f"📈 Biểu đồ kỹ thuật 3 tầng {symbol} — Giá, Khối lượng & RSI + MACD (Dữ liệu đến: {ngay_moi_nhat})")
    if has_today_overlay:
        st.caption(
            f"🟢 Đã ghép quan sát realtime {symbol} ngày {today_vn_chart} vào biểu đồ. "
            "Nến ngày hiện tại là nến đang hình thành, chưa phải giá đóng cửa cuối ngày."
        )
    elif ngay_moi_nhat < today_vn_chart:
        st.warning(
            f"⚠️ Biểu đồ hiện chỉ có OHLC đến {ngay_moi_nhat}; chưa ghép được snapshot realtime "
            f"ngày {today_vn_chart} cho {symbol}. Không coi biểu đồ này là dữ liệu hiện tại. "
            "Kiểm tra mã trong snapshot SSI, timestamp và trạng thái nguồn realtime."
        )
    else:
        st.caption("Dữ liệu biểu đồ đã bao gồm phiên hiện tại hoặc phiên mới nhất được nguồn OHLC xác nhận.")
    df_plot = df_clean.tail(100).copy().reset_index(drop=True)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.5, 0.2, 0.3], specs=[[{"secondary_y": False}], [{"secondary_y": False}], [{"secondary_y": True}]], subplot_titles=("Giá nến, MA20, MA200 & SuperTrend", "Khối lượng giao dịch (Volume)", "Động lượng RSI (14) & MACD"))
    fig.add_trace(go.Candlestick(x=df_plot['time'], open=df_plot['open'], high=df_plot['high'], low=df_plot['low'], close=df_plot['close'], name='Giá'), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['MA20'], line=dict(color='orange', width=1.5), name='MA20'), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['MA200'], line=dict(color='purple', width=1.5), name='MA200'), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_plot['time'], y=np.where(df_plot['ST_Dir']==1, df_plot['SuperTrend'], np.nan), line=dict(color='green', width=2), name='ST Tăng'), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_plot['time'], y=np.where(df_plot['ST_Dir']==-1, df_plot['SuperTrend'], np.nan), line=dict(color='red', width=2), name='ST Giảm'), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['Senkou_A'], line=dict(color='rgba(0, 180, 0, 0.35)', width=1), name='Mây Senkou A'), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['Senkou_B'], line=dict(color='rgba(220, 0, 0, 0.35)', width=1), fill='tonexty', fillcolor='rgba(150, 200, 150, 0.18)', name='Mây Ichimoku'), row=1, col=1)
    fig.add_trace(go.Bar(x=df_plot['time'], y=df_plot['volume'], name='Volume'), row=2, col=1)
    fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['MACD'], line=dict(color='blue'), name='MACD'), row=3, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['Signal_Line'], line=dict(color='orange'), name='Signal'), row=3, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['RSI'], line=dict(color='purple'), name='RSI'), row=3, col=1, secondary_y=True)
    fig.update_xaxes(type='category', tickangle=-45, nticks=30)
    fig.update_layout(xaxis_rangeslider_visible=False, height=600, hovermode='x unified')
    st.plotly_chart(fig, use_container_width=True)
def quick_ai_next_session(df_clean: pd.DataFrame, exchange: str = "HOSE", roundtrip_cost_pct: float = 0.60) -> dict:
    return predict_global_ai_probs(df_clean, exchange=exchange, roundtrip_cost_pct=roundtrip_cost_pct)
def scan_single_stock(ma: str, min_liq_bil: float = 0.0, iboard_data: dict = None, market_regime: str = "BULL", roundtrip_cost_pct: float = 0.60):
    ohlcv_ready = False
    try:
        sm_m = get_security_master(ma)
        if sm_m.get("Asset_Type") != "STOCK" or sm_m.get("Trading_Status") in ("OFFICIAL_HALTED", "HALTED_OR_DELISTED"):
            return {"__sec_bucket__": "Excluded_Non_Tradable", "__sym__": ma, "__reason__": f"{sm_m.get('Asset_Type')}/{sm_m.get('Trading_Status')}"}
        chk_m = get_stock_data_checked(ma, days=400, min_bars=60)
        df_ma = chk_m["df"]
        if df_ma.empty:
            return {"__sec_bucket__": "API_Error", "__sym__": ma, "__reason__": chk_m.get("reason", "EMPTY_DATA")}
        if chk_m["status"] in ["DATA_UNAVAILABLE", "UNTRUSTED"] or len(df_ma) < 60:
            return {"__sec_bucket__": "Insufficient_Bars", "__sym__": ma, "__reason__": chk_m.get("reason", f"bars={len(df_ma)}<60")}
        if int((df_ma['volume'].tail(5) <= 0).sum()) >= 3:
            sm_m["Trading_Status"] = "ILLIQUID_ZERO_VOL"
            sm_m["is_tradable"] = False
        df_ma, rt_info = merge_realtime_iboard(df_ma, ma, iboard_data)
        integrity_check = v108_signal_integrity(df_ma, str(df_ma["time"].iloc[-1]), (datetime.now(timezone.utc) + timedelta(hours=7)).isoformat(timespec="seconds"), bar_close_lock=v108_session_bar_close_state(data_timestamp=str(df_ma["time"].iloc[-1])).get("bar_close_lock", False))
        df_ma = add_technical_indicators(df_ma).dropna()
        if len(df_ma) < 45:
            return {"__sec_bucket__": "Insufficient_Bars", "__sym__": ma, "__reason__": f"valid_indicator_bars={len(df_ma)}<45"}
        ohlcv_ready = True
        fund_info = get_fundamental_ratios(ma)
        exchange = fund_info["exchange"]
        capm = calculate_capm_metrics(df_ma, exchange=exchange, symbol=ma)
        last, prev = df_ma.iloc[-1], df_ma.iloc[-2]
        curr_p, prev_p = float(last['close']), float(prev['close'])
        bt = run_strategy_backtest(df_ma, beta_val=capm["beta"], exchange=exchange, lookback_bars=500, roundtrip_cost_pct=ROUNDTRIP_COST_PCT, symbol=ma)
        ai_res = quick_ai_next_session(df_ma, exchange=exchange, roundtrip_cost_pct=roundtrip_cost_pct)
        ai_prob_t2 = ai_res["p2"] if ai_res["p2"] is not None else 0.0
        ai_prob_t3 = ai_res["p3"] if ai_res["p3"] is not None else 0.0
        ai_prob_t10 = ai_res["p10"] if ai_res["p10"] is not None else 0.0
        ai_ok, ai_lbl = ai_res["ok3"], f"{ai_res['lbl3']} | {ai_res['lbl10']}"
        ai_pseudo_pct = 1.5 if (ai_ok and ai_prob_t3 >= 65.0) else (0.6 if (ai_ok and ai_prob_t3 >= 55.0) else 0.0)
        is_bt_good = (bt['net_profit'] >= -2.0) and (bt['win_rate'] >= 33.0 and bt['total_trades'] > 0)
        nn_net_val = float(rt_info["nn_net"]) if rt_info else get_foreign_flow_api(ma)
        nn_k = nn_net_val / 1000.0
        src_tag = rt_info.get("source", "RT") if rt_info else "API"
        nn_txt = f"🟢 +{nn_k:,.0f}k ({src_tag})" if nn_k >= 30 else (f"🔴 {nn_k:,.0f}k ({src_tag})" if nn_k <= -30 else f"⚪ {nn_k:+.0f}k ({src_tag})")
        rt_merged = rt_info if rt_info else {"nn_net": nn_net_val, "bid_ask_ratio": 1.0, "volume": 0.0}
        sig = evaluate_stock_signals(df_ma, ai_pct_change=ai_pseudo_pct, ai_is_reliable=ai_ok, fund_info=fund_info, min_liq_bil=min_liq_bil, rt_info=rt_merged, beta_val=capm["beta"], market_regime=market_regime, ai_prob_t3=ai_prob_t3, rs_20d=capm["rs_20d"], ai_prob_t10=ai_prob_t10)
        # Tinh chuoi phien tang gia lien tiep (Win_Streak) tinh den phien moi nhat
        win_streak = 0
        for k_i in range(len(df_ma) - 1, 0, -1):
            if float(df_ma['close'].iloc[k_i]) > float(df_ma['close'].iloc[k_i - 1]):
                win_streak += 1
            else:
                break
        if win_streak >= 1:
            start_idx_st = max(len(df_ma) - win_streak, 1)
            base_p_st = float(df_ma['close'].iloc[start_idx_st - 1])
            streak_gain = round(((curr_p - base_p_st) / max(base_p_st, 1.0)) * 100.0, 2)
            d_start_st = "/".join(str(df_ma['time'].iloc[start_idx_st]).split("-")[1:][::-1])
            d_end_st = "/".join(str(df_ma['time'].iloc[-1]).split("-")[1:][::-1])
            streak_range = f"{d_start_st} → {d_end_st}"
            streak_lbl = f"🔥 {win_streak}P ({streak_range} | {streak_gain:+.1f}%)" if win_streak >= 3 else f"{win_streak}P ({streak_gain:+.1f}%)"
        else:
            streak_gain = 0.0
            streak_range = "-"
            streak_lbl = "0P"
        p_2d_ago = float(df_ma['close'].iloc[-3]) if len(df_ma) >= 3 else prev_p
        ret_2d = round(((curr_p - p_2d_ago) / max(p_2d_ago, 1.0)) * 100.0, 2)
        # Tinh Mom_Quality (0-100d chuan hoa tung bien, kep bien 0-100, gan co MISSING_MOM_INPUT neu thieu)
        cpos_raw = last.get('Close_Pos')
        cmf_raw = last.get('CMF_20')
        volr_raw = last.get('Vol_Ratio')
        rs5_raw = ((curr_p / max(float(df_ma['close'].iloc[-6]), 1.0) - 1.0) * 100.0) if len(df_ma) >= 6 else None
        lim_p = 0.07 if exchange == "HOSE" else (0.10 if exchange == "HNX" else 0.15)
        ceil_p_m = round_vn_tick(prev_p * (1.0 + lim_p), exchange)
        ceil_buf_pct = ((ceil_p_m - curr_p) / max(prev_p, 1.0)) * 100.0 if prev_p > 0 else None
        mom_missing = any(v is None or pd.isna(v) for v in (cpos_raw, cmf_raw, volr_raw, rs5_raw, ceil_buf_pct))
        if mom_missing:
            mom_quality = 0.0
            mom_flag = "MISSING_MOM_INPUT"
        else:
            s_cpos = float(np.clip(float(cpos_raw) * 100.0, 0.0, 100.0))
            s_cmf = float(np.clip(((float(cmf_raw) + 0.25) / 0.50) * 100.0, 0.0, 100.0))
            s_rs5 = float(np.clip(((float(rs5_raw) + 5.0) / 13.0) * 100.0, 0.0, 100.0))
            s_vol = float(np.clip(((float(volr_raw) - 60.0) / 140.0) * 100.0, 0.0, 100.0))
            s_ceil = float(np.clip(30.0 + (float(ceil_buf_pct) / 5.0) * 70.0, 30.0, 100.0))
            mom_quality = round(0.25 * s_cpos + 0.25 * s_cmf + 0.25 * s_rs5 + 0.15 * s_vol + 0.10 * s_ceil, 1)
            mom_flag = "OK"
        price_structure = v108_price_structure(df_ma)
        fib_levels = price_structure.get("fib", {})
        structure_signal = price_structure.get("structure", "INSUFFICIENT_DATA")
        sepa_vcp_lbl = ("✅ SEPA" + ("+VCP" if sig["is_vcp"] else "")) if sig["is_sepa_stage2"] else ("🎯 VCP" if sig["is_vcp"] else ("⚓ TẠO NỀN ĐÁY" if sig.get("is_bottom_base") else "➖ Chưa"))
        return {
            "__sec_bucket__": "Valid_OHLCV_Symbols",
            "Mã CP": ma, "Ngành": get_stock_sector(ma), "Sàn": exchange,
            "Ret_2D": ret_2d, "Biến động 2P": f"{ret_2d:+.2f}%",
            "Mom_Quality": mom_quality, "Mom_Flag": mom_flag,
            "Integrity_Status": integrity_check.get("integrity_audit", "INTEGRITY_REJECTED"),
            "Integrity_Reasons": " | ".join(integrity_check.get("reasons", [])),
            "Fibonacci_0.382": fib_levels.get("fib_0.382"),
            "Fibonacci_0.500": fib_levels.get("fib_0.500"),
            "Fibonacci_0.618": fib_levels.get("fib_0.618"),
            "Price_Structure": structure_signal,
            "Above_MA20": bool(last["close"] > last["MA20"]) if pd.notna(last.get("MA20")) else None,
            "Above_MA50": bool(last["close"] > last["MA50"]) if pd.notna(last.get("MA50")) else None,
            "Advance": bool(curr_p > prev_p),
            "Decline": bool(curr_p < prev_p),
            "Win_Streak": win_streak, "Streak_Gain": streak_gain, "Streak_Range": streak_range, "Chuỗi tăng": streak_lbl,
            "SM_Tradable": bool(sm_m.get("is_tradable", False)), "SM_Trading_Status": sm_m.get("Trading_Status", "DATA_GAP_UNVERIFIED"), "SM_Gap_Reason": sm_m.get("Gap_Reason", "NONE"), "SM_Source": sm_m.get("Source", "STATIC_PARTIAL_FALLBACK"), "SM_Verification_Level": sm_m.get("Verification_Level", "PARTIAL_VERIFICATION"),
            "Xác minh SM": f"✅ {sm_m.get('Verification_Level', 'VERIFIED_TRADING')}" if sm_m.get("is_tradable", False) else f"⚠️ {sm_m.get('Verification_Level', 'PARTIAL_VERIFICATION')} ({sm_m.get('Gap_Reason', 'UNVERIFIED')})",
            "Data_Status": chk_m["status"] if integrity_check.get("status") == "PASS" else "UNTRUSTED", "Data_Score": chk_m.get("data_score", 0), "Data_Timestamp": str(df_ma['time'].iloc[-1]),
            "AI_Status_T2": ai_res.get("status2", "DISABLED"), "AI_Status_T3": ai_res.get("status3", "DISABLED"), "AI_Status_T10": ai_res.get("status10", "DISABLED"),
            "Alpha (100đ)": sig["alpha_score"], "Score_Short": sig["score_short"], "Score_Swing": sig["score_swing"],
            "AI_Prob_T2": ai_prob_t2, "AI_Prob_T3": ai_prob_t3, "AI_Prob_T10": ai_prob_t10, "AI_OK": ai_ok, "ROE": fund_info.get("roe"),
            "Giá hiện tại (đ)": round(curr_p, 0), "Day_Chg": ((curr_p - prev_p)/prev_p)*100,
            "Vùng mua (đ)": f"{sig['ma20']:,.0f}–{round_vn_tick(sig['ma20']*1.035, exchange):,.0f}",
            "Max_Buy_Short": round_vn_tick(sig['ma20']*1.035, exchange),
            "Cắt lỗ (đ)": round(sig["cat_lo"], 0), "Chốt lời (đ)": round(sig["chot_loi"], 0),
            "SL_Swing": round(sig["sl_swing"], 0), "TP_Swing": round(sig["tp_swing"], 0),
            "Tỷ lệ R:R": f"{sig['rr_ratio']} : 1", "Khối ngoại (NN)": nn_txt, "NN_Net_K": nn_k,
            "SEPA / VCP": sepa_vcp_lbl, "Is_SEPA": sig["is_sepa_stage2"],
            "SuperTrend": "🟢 Xanh" if sig["st_dir"] == 1 else "🔴 Đỏ",
            "ADX (+DI/-DI)": f"{sig['adx']:.0f} ({sig['plus_di']:.0f}/{sig['minus_di']:.0f})",
            "Z-Score": sig["z_score"], "VSA / Nến": sig["vsa_pattern"], "Radar Đội Lái": sig["radar_label"], "RS (20P)": f"{capm['rs_20d']:+.1f}%",
            "AI Xác suất T+3": ai_lbl, "Is_BT_Good": is_bt_good, "Is_Liquid": sig["is_liquid"], "Liquidity_Quality": sig.get("liquidity_quality", "UNKNOWN"), "Execution_Risk": sig.get("execution_risk", "UNVERIFIED"),
            "GTGD TB20 (Tỷ)": sig["avg_val_20_bil"], "Liquidity Quality": sig.get("liquidity_quality", "UNKNOWN"), "Execution Risk": sig.get("execution_risk", "UNVERIFIED"), "Vol (%)": f"{float(last['Vol_Ratio']):.0f}%", "Vol_Num": float(last['volume']),
            "Avg_Hold": bt["avg_hold_days"], "ATR_Val": round(float(last['ATR']), 0),
            "Điểm Số": int(sig['buy_score']), "Khuyến nghị": sig["trang_thai"], "Phân tích & Lý do chi tiết": sig["ly_do"]
        }
    except Exception as e:
        bucket_err = "Analysis_Pipeline_Error" if ohlcv_ready else "API_Error"
        return {"__sec_bucket__": bucket_err, "__sym__": ma, "__err__": f"{ma}: {type(e).__name__} - {str(e)}"}
@st.cache_data(ttl=120, show_spinner=False)
def check_journal_trade_history(ma_cp: str, ngay_vao: str, gia_vao: float, cat_lo: float, chot_loi: float, rt_close: float = 0.0, rt_high: float = 0.0, rt_low: float = 0.0, exit_cost_pct: float = 0.30):
    df_hist = get_stock_data(ma_cp, days=90)
    if df_hist.empty: return (rt_close if rt_close > 0 else gia_vao), "⏳ ĐANG NẮM GIỮ", "-"
    today_str = (datetime.utcnow() + timedelta(hours=7)).strftime('%Y-%m-%d')
    if rt_close > 0 and str(df_hist['time'].iloc[-1]) == today_str:
        df_hist.loc[df_hist.index[-1], 'close'] = rt_close
        df_hist.loc[df_hist.index[-1], 'high'] = max(float(df_hist['high'].iloc[-1]), rt_high)
        if rt_low > 0:
            df_hist.loc[df_hist.index[-1], 'low'] = min(float(df_hist['low'].iloc[-1]), rt_low)
    df_sub = df_hist[df_hist['time'] >= ngay_vao].reset_index(drop=True)
    if df_sub.empty: return gia_vao, "⏳ ĐANG NẮM GIỮ", "-"
    for idx, r in df_sub.iterrows():
        t_str = str(r['time'])
        is_closed_day = (t_str < today_str)
        # 1. Bo qua T+0 va T+1 vi co phieu chua ve tai khoan (Luat T+2.5 Viet Nam)
        if idx < 2:
            continue
        # 2. Tu phien T+2 (idx >= 2) tro di: Quy tac bao thu uu tien kiem tra Cat lo TRUOC Chot loi
        if float(r['open']) <= cat_lo:
            return float(r['open']), "🛑 MỞ CỬA THỦNG CẮT LỖ", t_str
        if float(r['low']) <= cat_lo * 0.985:
            return round(cat_lo * 0.985, 0), "🛑 THỦNG SÂU CẮT LỖ", t_str
        if is_closed_day and float(r['close']) <= cat_lo:
            return float(r['close']), "🛑 ĐÓNG CỬA THỦNG CẮT LỖ", t_str
        if float(r['high']) >= chot_loi:
            return chot_loi, "🎉 ĐẠT CHỐT LỜI", t_str
    curr_c = float(df_sub['close'].iloc[-1])
    max_since_entry = float(df_sub['high'].max())
    days_held = len(df_sub) - 1
    pnl_pct = ((curr_c - gia_vao) / gia_vao) * 100 - float(exit_cost_pct)
    max_pnl_pct = ((max_since_entry - gia_vao) / gia_vao) * 100
    if days_held < 2:
        status_lbl = f"🔒 CHỜ HÀNG VỀ (T+{days_held} — CHƯA BÁN ĐƯỢC)"
    elif curr_c <= cat_lo * 1.015:
        status_lbl = f"🚨 CHUẨN BỊ BÁN CẮT LỖ (Sát đáy {cat_lo:,.0f}đ)"
    elif max_pnl_pct >= 6.0 and curr_c < max_since_entry * 0.965:
        status_lbl = f"🔔 BÁN CHỐT CHẶN LÃI (Tụt từ đỉnh +{max_pnl_pct:.1f}%)"
    elif pnl_pct >= 4.0:
        status_lbl = f"💰 BÁN CHỐT LỜI ĐẠT MỤC TIÊU (+{pnl_pct:.1f}% | Hoặc giữ nếu đặt lệnh bán hòa vốn {gia_vao:,.0f}đ)"
    elif days_held >= 3 and pnl_pct >= 2.5:
        status_lbl = f"💰 BÁN CHỐT LỜI T+{days_held} (Đã có lãi +{pnl_pct:.1f}%)"
    else:
        status_lbl = f"⏳ TIẾP TỤC GIỮ (T+{days_held} | Chưa chạm điểm bán)"
    return curr_c, status_lbl, "-"
DEFAULT_TOP_125 = ('MBS','SHS','SSI','VND','VCI','HCM','FTS','BSI','CTS','AGR','VIX','ORS','BVS','ACB','BID','CTG','EIB','HDB','LPB','MBB','MSB','NAB','OCB','SHB','SSB','STB','TCB','TPB','VCB','VIB','VPB','CEO','DIG','DXG','HDC','HDG','HUT','IDC','KBC','KDH','NLG','NVL','PDR','SZC','TCH','VHM','VIC','VPI','VRE','HPG','HSG','NKG','VGS','BSR','GAS','OIL','PLX','POW','PVD','PVS','PVC','PVT','GEG','NT2','PC1','REE','GEX','FPT','CMG','ELC','CTR','VGI','DGC','DCM','DPM','CSV','LAS','GVR','PHR','DRC','MWG','MSN','PNJ','DGW','FRT','VNM','SAB','KDC','MCH','PAN','DBC','BAF','HAG','ANV','VHC','GMD','HAH','VSC','VOS','VJC','HVN','CTD','VCG','HHV','LCG','FCN','CII','KSB','HT1','TNG','VGT','MSH','VCS','PTB')
DANH_MUC_NHOM = {
    "🌐 Toàn Thị Trường (HOSE + UPCoM)": "DYNAMIC",
    "🏛️ Nhóm cổ phiếu HNX lịch sử (trước 28/12/2026)": ('BVS','CEO','DTD','DXP','HUT','IDC','IDJ','L14','L18','LAS','LHC','MBS','NBC','NDN','NTP','NVB','PLC','PVC','PVI','PVS','SHS','SLS','TAR','TNG','VC3','VCS','VGS','VIG','VNR'),
    "🚀 Nhóm Sàn UPCOM (Thanh khoản cao)": ('AAS','ABB','ACV','AGP','BCR','BSR','C4G','DDV','FOX','G36','MCH','MSR','OIL','QNS','QTP','SGP','VAB','VEA','VGI','VGT','VOC','VTP'),
    "📈 Nhóm Chứng khoán": ('MBS','SHS','SSI','VND','VCI','HCM','FTS','BSI','CTS','AGR','VIX','ORS','BVS'),
    "🏦 Nhóm Ngân hàng": ('ACB','BID','CTG','EIB','HDB','LPB','MBB','MSB','NAB','OCB','SHB','SSB','STB','TCB','TPB','VCB','VIB','VPB'),
    "🏗️ Nhóm BĐS & KCN": ('CEO','DIG','DXG','HDC','HDG','HUT','IDC','KBC','KDH','NLG','NVL','PDR','SZC','TCH','VHM','VIC','VPI','VRE','PHR','GVR'),
    "⚙️ Nhóm Thép - Dầu khí - Hóa chất - Công nghệ": ('HPG','HSG','NKG','BSR','GAS','OIL','PLX','POW','PVD','PVS','PVC','PVT','FPT','CMG','CTR','VGI','DGC','DCM','DPM','CSV','GMD','HAH','MWG','FRT','DGW','PNJ','VHC','ANV','DBC','HAG')
}
# Kien truc Primary Realtime Data & Automatic Failover (V10.0.8.2 — Khong tron lan snapshot giua cac nguon)
iboard_dict = get_auto_realtime_iboard()
auto_cnt = len(iboard_dict)
ssi_meta_top = st.session_state.get("ssi_meta", {})
with st.expander(f"📡 PRIMARY REALTIME & FAILOVER ENGINE [{ssi_meta_top.get('tier', 'INIT')}] — {auto_cnt} mã ({ssi_meta_top.get('freshness_code', 'N/A')})", expanded=False):
    st.caption(f"🛡️ **Snapshot Integrity:** `{ssi_meta_top.get('snapshot_integrity', 'N/A')}` | **Seq ID:** `{ssi_meta_top.get('sequence_id', 0)}` | **Row Last Updated:** `{ssi_meta_top.get('last_updated', 'N/A')}` | **File Generated At:** `{ssi_meta_top.get('generated_at', 'N/A')}` | **GitHub Commit Time:** `{ssi_meta_top.get('commit_time', 'N/A')}`")
    cov_status = ssi_meta_top.get("coverage_status", "NOT_CHECKED")
    ex_counts = ssi_meta_top.get("exchange_counts", {})
    st.caption(f"🧭 **SSI Snapshot Validation:** `{ssi_meta_top.get('snapshot_validation_status', 'NOT_CHECKED')}` | **Coverage:** `{cov_status}` | **HOSE/UPCOM (HNX lịch sử):** `{ex_counts.get('HOSE', 'N/A')}/{ex_counts.get('HNX', 'N/A')}/{ex_counts.get('UPCOM', 'N/A')}` | **Duplicate symbols:** `{ssi_meta_top.get('duplicate_symbols', 'N/A')}`")
    if ssi_meta_top.get("provider_attempts"):
        st.caption("🔁 **Multi-Source Failover:** " + " → ".join(
            f"{x.get('provider')}:{x.get('status')}" for x in ssi_meta_top.get("provider_attempts", [])
        ))
    if ssi_meta_top.get("source_access_mode"):
        st.caption(f"🔐 **Source Access:** `{ssi_meta_top.get('source_access_mode')}` | **Latency:** `{ssi_meta_top.get('source_latency_ms', 'N/A')} ms`")
    if ssi_meta_top.get("provider_attempts"):
        with st.expander("Chi tiết kiểm tra từng nguồn dự phòng", expanded=False):
            st.dataframe(pd.DataFrame(ssi_meta_top.get("provider_attempts", [])), use_container_width=True, hide_index=True)
    tcbs_circuit = st.session_state.get("v1010_provider_circuit", {}).get("TCBS_PUBLIC_LEGACY", {})
    if tcbs_circuit:
        st.warning(
            f"TCBS public legacy đang tạm nghỉ sau lỗi truy cập. "
            f"Lý do: {tcbs_circuit.get('reason', 'HTTP 403')}. "
            f"Thử lại sau: {tcbs_circuit.get('cooldown_until', 'N/A')}."
        )
    if str(cov_status).startswith("PARTIAL_UNIVERSE") or cov_status == "EXCHANGE_FIELD_MISSING":
        st.warning("SSI snapshot chưa chứng minh đủ độ phủ hai thị trường cổ phiếu hiện tại (HOSE + UPCoM). Dữ liệu có thể dùng cho phân tích mã đã xác minh, nhưng không được coi là toàn thị trường đầy đủ.")
    uploaded_ssi = st.file_uploader("Tải lên file CSV xuất từ ssi.com.vn (Thay thế toàn bộ snapshot hiện tại, không trộn chéo):", type=["csv"], accept_multiple_files=True)
    csv_dict = parse_ssi_iboard_csv(uploaded_ssi)
    if csv_dict:
        iboard_dict = csv_dict
        now_csv_ts = (datetime.now(timezone.utc) + timedelta(hours=7)).strftime("%Y-%m-%d %H:%M:%S")
        st.session_state["ssi_meta"] = {"ok": True, "tier": "MANUAL_CSV_OVERRIDE", "source": "MANUAL_SSI_CSV", "generated_at": now_csv_ts, "last_updated": now_csv_ts, "session_date": now_csv_ts[:10], "sequence_id": 0, "freshness_code": "REALTIME", "freshness": f"REALTIME (CSV Thủ công lúc {now_csv_ts})", "is_fresh": True, "count": len(csv_dict), "snapshot_integrity": "SINGLE_SOURCE_PURE (MANUAL_CSV)"}
    if iboard_dict:
        nn_buy = sorted([(k, v["nn_net"]/1000.0) for k, v in iboard_dict.items() if v["nn_net"] > 0], key=lambda x: x[1], reverse=True)[:5]
        nn_sell = sorted([(k, v["nn_net"]/1000.0) for k, v in iboard_dict.items() if v["nn_net"] < 0], key=lambda x: x[1])[:5]
        st.success(f"✅ Dữ liệu Realtime sẵn sàng cho {len(iboard_dict)} mã! | Top NN Mua: {', '.join([f'{m} (+{v:,.0f}k)' for m, v in nn_buy])} | Top NN Bán: {', '.join([f'{m} ({v:,.0f}k)' for m, v in nn_sell])}")
# ================= V10.0.10-A..F ROADMAP INTEGRATION =================
# This layer connects observable inputs and durable research records while preserving
# the invariant: research modules have NO authority over Unified Decision Engine/Master Gate.
V1010_EVENT_FEEDS = [
    ("VnExpress Kinh doanh", "https://vnexpress.net/rss/kinh-doanh.rss"),
    ("VietnamNet Kinh doanh", "https://vietnamnet.vn/rss/kinh-doanh.rss"),
]
V1010_GOVERNANCE_FILE = "v1010_model_governance_registry.json"
V1010_RESEARCH_FILE = "v1010_research_competition.csv"


def v1010_fetch_public_events(max_per_feed=15, timeout=8):
    """Fetch public RSS headlines. Metadata presence is not factual verification."""
    events, attempts = [], []
    headers = {"User-Agent": "Mozilla/5.0 (compatible; V1010Research/1.0)", "Accept": "application/rss+xml, application/xml, text/xml"}
    for source_name, url in V1010_EVENT_FEEDS:
        try:
            response = requests.get(url, headers=headers, timeout=timeout)
            response.raise_for_status()
            root = ET.fromstring(response.content)
            items = root.findall(".//item")
            if not items:
                items = root.findall(".//{*}entry")
            count = 0
            for item in items[:max_per_feed]:
                def _child_text(names):
                    for name in names:
                        found = item.find(name)
                        if found is None:
                            found = item.find("{*}" + name)
                        if found is not None and (found.text or "").strip():
                            return found.text.strip()
                    return ""
                title = _child_text(["title"])
                link = _child_text(["link"])
                if not link:
                    link_node = item.find("link")
                    if link_node is not None:
                        link = str(link_node.attrib.get("href", ""))
                published = _child_text(["pubDate", "published", "updated"])
                summary = _child_text(["description", "summary", "content"])
                if not title:
                    continue
                events.append({"title": title[:500], "summary": summary[:1200], "source": source_name,
                               "url": link[:1000], "published_at": published[:100],
                               "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
                count += 1
            attempts.append({"provider": source_name, "status": "OK" if count else "EMPTY", "count": count})
        except Exception as exc:
            attempts.append({"provider": source_name, "status": "ERROR", "count": 0, "reason": str(exc)[:180]})
    # Deduplicate by normalized title, preserving first source occurrence.
    unique, seen = [], set()
    for event in events:
        key = " ".join(str(event.get("title", "")).lower().split())
        if key and key not in seen:
            seen.add(key); unique.append(event)
    return unique, attempts


def v1010_event_intelligence_enriched(events, snapshot=None):
    result = v1010_event_intelligence(events)
    snap = snapshot if isinstance(snapshot, dict) else {}
    # Do not claim causality from a single contemporaneous snapshot.
    for row in result.get("events", []):
        row["url"] = next((str(e.get("url", ""))[:1000] for e in (events or [])
                           if isinstance(e, dict) and str(e.get("title", "")) == row.get("title")), "")
        row["market_reaction_status"] = "AWAITING_POST_EVENT_WINDOW"
        row["market_reaction_evidence"] = "Cần chuỗi giá trước/sau thời điểm công bố và đối chứng thị trường; không suy luận nhân quả từ snapshot đơn lẻ."
    result["reaction_panel_connected"] = False
    result["gate_effect"] = "NONE"
    return result


def v1010_agent_critique(agent_result, diagnosis_result):
    """Evidence-based cross-check among local specialist agents; not external LLM debate."""
    agents = (agent_result or {}).get("agents", [])
    issues = (diagnosis_result or {}).get("issues", [])
    votes = [a.get("vote") for a in agents if a.get("vote") in {"POSITIVE", "NEGATIVE"}]
    contradictions = []
    if "POSITIVE" in votes and "NEGATIVE" in votes:
        contradictions.append("Agent đưa ra tín hiệu trái chiều; giữ kết luận MIXED, không bỏ phiếu thiểu số.")
    if any(str(x.get("severity", "")).upper() in {"CRITICAL", "HIGH"} for x in issues):
        contradictions.append("Chất lượng dữ liệu có cảnh báo nghiêm trọng; hạ mức tin cậy của toàn bộ nhận định.")
    if (agent_result or {}).get("agent_type") != "DETERMINISTIC_SPECIALIST_RULES":
        contradictions.append("Không xác định được loại Agent; không công nhận kết quả.")
    return {"status": "RESEARCH_ONLY", "critique": contradictions or ["Không thấy mâu thuẫn logic trực tiếp trong bằng chứng hiện có."],
            "evidence_count": len(agents), "data_issue_count": len(issues), "gate_effect": "NONE"}


def v1010_research_competition(candidate_metrics, min_samples=100):
    """Compare only supplied OOS candidates; winner is review-only, never promoted."""
    rows = []
    for item in (candidate_metrics or []):
        if not isinstance(item, dict):
            continue
        n = int(item.get("sample_size", 0) or 0)
        brier = v1010_safe_float(item.get("brier"))
        rows.append({"candidate": str(item.get("candidate", "UNKNOWN")), "sample_size": n,
                     "brier": brier, "oos_verified": bool(item.get("oos_verified", False)),
                     "eligible_for_review": bool(n >= min_samples and np.isfinite(brier) and item.get("oos_verified", False))})
    eligible = [r for r in rows if r["eligible_for_review"]]
    winner = min(eligible, key=lambda r: r["brier"]) if eligible else None
    return {"status": "REVIEW_CANDIDATE_FOUND" if winner else "INSUFFICIENT_VALIDATED_CANDIDATES",
            "candidates": rows, "winner_for_review": winner, "automatic_promotion": False, "gate_effect": "NONE"}




# ---------------- V10.0.11-R10: durable OOS baseline registry ----------------
V1010_BASELINE_REGISTRY_FILE = "v1010_baseline_registry.json"

def v1010_baseline_registry_load():
    """Load the immutable OOS baseline registry from GitHub; fail closed on invalid data."""
    try:
        token = st.secrets.get("GITHUB_TOKEN", "")
        if not token:
            return None, "MISSING_GITHUB_TOKEN"
        url = f"https://api.github.com/repos/{JOURNAL_GH_REPO}/contents/{V1010_BASELINE_REGISTRY_FILE}"
        headers = {"Authorization": f"token {token}", "Accept": "application/vnd.github+json"}
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code == 404:
            return None, "NOT_CREATED"
        response.raise_for_status()
        body = response.json()
        raw = base64.b64decode(body.get("content", "")).decode("utf-8")
        record = json.loads(raw)
        validation = v10_core.baseline_registry_validate(record)
        if validation.get("status") != "PASS":
            return None, "INVALID_HASH_OR_SCHEMA"
        return record, "SYNCED"
    except Exception as exc:
        return None, "SYNC_ERROR:" + str(exc)[:140]

def v1010_baseline_registry_save_atomic(record):
    """Create-only immutable registry. Never overwrite an existing frozen baseline."""
    validation = v10_core.baseline_registry_validate(record)
    if validation.get("status") != "PASS":
        return False, "INVALID_BASELINE_REGISTRY"
    token = st.secrets.get("GITHUB_TOKEN", "")
    if not token:
        return False, "MISSING_GITHUB_TOKEN"
    url = f"https://api.github.com/repos/{JOURNAL_GH_REPO}/contents/{V1010_BASELINE_REGISTRY_FILE}"
    headers = {"Authorization": f"token {token}", "Accept": "application/vnd.github+json"}
    content = json.dumps(record, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
    payload = {"message": "V10.0.11-R10 freeze OOS baseline registry",
               "content": base64.b64encode(content).decode("ascii")}
    try:
        # Create-only semantics: a pre-existing file is never overwritten.
        current = requests.get(url, headers=headers, timeout=10)
        if current.status_code == 200:
            return False, "IMMUTABLE_REGISTRY_ALREADY_EXISTS"
        if current.status_code != 404:
            return False, f"GET_HTTP_{current.status_code}"
        put = requests.put(url, headers=headers, json=payload, timeout=15)
        if put.status_code not in (200, 201):
            return False, f"PUT_HTTP_{put.status_code}"
        # Read-after-write verification.
        saved, status = v1010_baseline_registry_load()
        if status != "SYNCED" or saved.get("registry_id") != record.get("registry_id"):
            return False, "READ_AFTER_WRITE_VERIFY_FAILED"
        return True, "CREATED_AND_VERIFIED"
    except Exception as exc:
        return False, "SYNC_ERROR:" + str(exc)[:140]

def v1010_governance_registry_load():
    """Load durable governance metadata from GitHub when configured; otherwise session-only."""
    try:
        token = st.secrets.get("GITHUB_TOKEN", "")
        if not token:
            return {"status": "SESSION_ONLY", "champion": None, "challengers": [], "history": []}
        url = f"https://api.github.com/repos/{JOURNAL_GH_REPO}/contents/{V1010_GOVERNANCE_FILE}"
        response = requests.get(url, headers={"Authorization": f"token {token}", "Accept": "application/vnd.github+json"}, timeout=8)
        if response.status_code == 404:
            return {"status": "READY_NEW", "champion": None, "challengers": [], "history": []}
        response.raise_for_status()
        raw = base64.b64decode(response.json().get("content", "")).decode("utf-8")
        data = json.loads(raw) if raw.strip() else {}
        if not isinstance(data, dict):
            raise ValueError("Registry JSON root is not an object")
        data.setdefault("champion", None); data.setdefault("challengers", []); data.setdefault("history", [])
        data["status"] = "SYNCED"
        return data
    except Exception as exc:
        return {"status": "SYNC_ERROR", "error": str(exc)[:180], "champion": None, "challengers": [], "history": []}


def v1010_governance_registry_save(registry):
    """Atomic GitHub update of registry metadata; never changes production model weights."""
    token = st.secrets.get("GITHUB_TOKEN", "")
    if not token:
        return False, "MISSING_GITHUB_TOKEN"
    url = f"https://api.github.com/repos/{JOURNAL_GH_REPO}/contents/{V1010_GOVERNANCE_FILE}"
    headers = {"Authorization": f"token {token}", "Accept": "application/vnd.github+json"}
    try:
        get_r = requests.get(url, headers=headers, timeout=8)
        sha = get_r.json().get("sha") if get_r.status_code == 200 else None
        if get_r.status_code not in (200, 404):
            return False, f"HTTP_{get_r.status_code}"
        clean = {k: v for k, v in dict(registry or {}).items() if k != "status"}
        content = json.dumps(clean, ensure_ascii=False, indent=2).encode("utf-8")
        payload = {"message": "V10.0.10 governance registry update", "content": base64.b64encode(content).decode("ascii")}
        if sha: payload["sha"] = sha
        put_r = requests.put(url, headers=headers, json=payload, timeout=10)
        return put_r.status_code in (200, 201), f"HTTP_{put_r.status_code}"
    except Exception as exc:
        return False, str(exc)[:180]


def v1010_data_acceptance(snapshot, meta):
    """Strict three-exchange acceptance; partial feeds remain usable only for verified symbols."""
    coverage = _snapshot_exchange_coverage(snapshot if isinstance(snapshot, dict) else {})
    freshness = str((meta or {}).get("freshness_code", "UNKNOWN")).upper()
    source = str((meta or {}).get("source", (meta or {}).get("tier", "UNKNOWN")))
    accepted = bool(snapshot) and freshness in {"REALTIME", "SESSION_PAUSED", "LAST_SESSION_DATA"} and coverage.get("coverage_complete")
    return {"accepted_for_market_wide_research": accepted,
            "accepted_for_verified_symbol_research": bool(snapshot) and freshness not in {"STALE_DATA", "DATA_UNAVAILABLE", "INVALID_TIMESTAMP"},
            "coverage": coverage, "freshness": freshness, "source": source,
            "reason": "FULL_FRESH_ACTIVE_EQUITY_MARKETS" if accepted else "PARTIAL_OR_STALE_DATA; ACTIVE_MARKET_WIDE_CLAIMS_BLOCKED",
            "gate_effect": "NONE"}

# ================= END V10.0.10-A..F ROADMAP INTEGRATION =================

# V10.0.10 — Behavioral & Market Dynamics (descriptive research only)
v1010_behavior = v1010_behavioral_market_dynamics(iboard_dict)
with st.expander("🧠 V10.0.10 — BEHAVIORAL & MARKET DYNAMICS (RESEARCH ONLY)", expanded=False):
    st.caption("Chỉ mô tả hành vi giá, breadth, phân tán lợi suất và tập trung thanh khoản quan sát được. Không phải chỉ báo tâm lý trực tiếp và không tác động Master Gate.")
    if v1010_behavior.get("status") != "RESEARCH_ONLY":
        st.warning("Chưa đủ dữ liệu hợp lệ để tính các chỉ số hành vi thị trường.")
    else:
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Mẫu mã hợp lệ", f"{v1010_behavior['sample_size']:,}")
        b2.metric("Tăng / Giảm", f"{v1010_behavior['advances']} / {v1010_behavior['declines']}")
        b3.metric("Breadth Balance", f"{v1010_behavior['breadth_balance_pct']:+.2f}%")
        b4.metric("Độ phân tán lợi suất", f"{v1010_behavior['return_dispersion_pct']:.3f}%")
        b5, b6, b7 = st.columns(3)
        conc = v1010_behavior.get("top10_volume_concentration_pct")
        b5.metric("Tập trung KL Top 10", f"{conc:.2f}%" if pd.notna(conc) else "N/A")
        b6.metric("Mã NN mua ròng", f"{v1010_behavior['foreign_buying_symbols']:,}")
        b7.metric("Mã NN bán ròng", f"{v1010_behavior['foreign_selling_symbols']:,}")
        st.caption(f"Tổng NN mua/bán ròng (đơn vị dữ liệu nguồn): {v1010_behavior['foreign_net_total']:,.2f} | Gate effect: NONE")
        ex_df = pd.DataFrame([
            {"Sàn": ex, "Mẫu": vals["sample"], "Tăng": vals["advances"],
             "Giảm": vals["declines"], "Đứng giá": vals["unchanged"]}
            for ex, vals in v1010_behavior.get("exchange_breakdown", {}).items()
        ])
        if not ex_df.empty:
            st.dataframe(ex_df, use_container_width=True, hide_index=True)


# V10.0.10 full roadmap control room. Research outputs are strictly isolated from Master Gate.
v1010_attempts_ui = ssi_meta_top.get("provider_attempts", []) if isinstance(ssi_meta_top, dict) else []
v1010_diagnosis = v1010_error_diagnosis(
    snapshot_meta=ssi_meta_top if isinstance(ssi_meta_top, dict) else {},
    provider_attempts=v1010_attempts_ui,
    snapshot=iboard_dict
)
v1010_agents = v1010_multi_agent_consensus(iboard_dict)
v1010_research = v1010_autonomous_research(iboard_dict)
v1010_interaction = v1010_market_interaction(iboard_dict)
v1010_acceptance = v1010_data_acceptance(iboard_dict, ssi_meta_top if isinstance(ssi_meta_top, dict) else {})
v1010_critique = v1010_agent_critique(v1010_agents, v1010_diagnosis)

with st.expander("🧩 V10.0.10 — MULTI-AGENT INTELLIGENCE (RESEARCH ONLY)", expanded=False):
    st.caption("Các Agent hiện là specialist rule-based chạy cục bộ, minh bạch bằng chứng; chưa gọi ChatGPT/Grok/Gemini API. Không có quyền thay đổi Master Gate.")
    if v1010_agents["status"] != "RESEARCH_ONLY":
        st.warning("Chưa đủ dữ liệu để tạo nhận định đa tác tử.")
    else:
        a1, a2, a3 = st.columns(3)
        a1.metric("Đồng thuận", v1010_agents["consensus"])
        a2.metric("Phiếu tích cực", v1010_agents["positive_votes"])
        a3.metric("Phiếu tiêu cực", v1010_agents["negative_votes"])
        if v1010_agents["disagreement"]:
            st.warning("Các Agent đang bất đồng. Không tổng hợp thành khuyến nghị giao dịch.")
        st.dataframe(pd.DataFrame(v1010_agents["agents"]), use_container_width=True, hide_index=True)
        st.caption("Agent type: DETERMINISTIC_SPECIALIST_RULES | External LLM calls: False | Gate effect: NONE")
    st.markdown("**Phản biện chéo bằng chứng**")
    for critique_item in v1010_critique["critique"]:
        st.write("• " + critique_item)
    st.caption("Cross-critique là kiểm tra logic cục bộ, không phải hội đồng LLM độc lập.")

with st.expander("📰 V10.0.10 — EVENT & CAUSAL INTELLIGENCE", expanded=False):
    st.caption("Pipeline phân loại sự kiện và kiểm tra metadata. Chưa coi severity từ khóa là xác minh sự kiện hoặc quan hệ nhân quả.")
    v1010_event_rows, v1010_event_attempts = v1010_fetch_public_events()
    v1010_events = v1010_event_intelligence_enriched(v1010_event_rows, iboard_dict)
    if v1010_events.get("events"):
        st.dataframe(pd.DataFrame(v1010_events["events"])[[c for c in ["title", "source", "published_at", "severity", "verification", "causal_status", "market_reaction_status", "url"] if c in pd.DataFrame(v1010_events["events"]).columns]], use_container_width=True, hide_index=True)
    else:
        st.warning("Không nhận được headline hợp lệ từ các RSS feed trong lần tải này; không đồng nghĩa không có sự kiện.")
    st.dataframe(pd.DataFrame(v1010_event_attempts), use_container_width=True, hide_index=True)
    st.caption(v1010_events["warning"] + " | Market reaction: chưa kết luận nhân quả; Gate effect: NONE")

with st.expander("🔬 V10.0.10 — AUTONOMOUS RESEARCH LAB", expanded=False):
    st.caption("Tạo giả thuyết nghiên cứu từ snapshot. Chưa được xem là backtest, OOS validation hay alpha đã xác nhận.")
    st.dataframe(pd.DataFrame(v1010_research["hypotheses"]), use_container_width=True, hide_index=True)
    st.warning("Trạng thái kiểm định: " + v1010_research["validation_status"])
    v1010_competition = v1010_research_competition([])
    st.write("Adaptive Research Competition:", v1010_competition["status"])
    st.caption("Chưa có candidate OOS đã xác minh được truyền vào; không tạo người thắng giả. Production eligible: False | Gate effect: NONE")

with st.expander("🛠️ V10.0.10 — ERROR DIAGNOSIS & DATA QUALITY", expanded=False):
    st.metric("Chẩn đoán", v1010_diagnosis["status"])
    if v1010_diagnosis["issues"]:
        st.dataframe(pd.DataFrame(v1010_diagnosis["issues"]), use_container_width=True, hide_index=True)
    else:
        st.success("Không phát hiện lỗi trong phạm vi telemetry hiện có.")
    cov = v1010_diagnosis["coverage"]
    st.dataframe(pd.DataFrame([
        {"Sàn": "HOSE", "Số mã": cov.get("exchange_counts", {}).get("HOSE", 0)},
        {"Sàn": "HNX (historical/reference)", "Số mã": cov.get("exchange_counts", {}).get("HNX", 0)},
        {"Sàn": "UPCoM", "Số mã": cov.get("exchange_counts", {}).get("UPCOM", 0)},
        {"Sàn": "Không xác định", "Số mã": cov.get("unknown_exchange_count", 0)},
    ]), use_container_width=True, hide_index=True)
    st.caption(f"Trạng thái Coverage: {cov.get('coverage_status', 'UNKNOWN')}")
    st.dataframe(pd.DataFrame([{
        "Nghiên cứu toàn thị trường": "Được phép" if v1010_acceptance["accepted_for_market_wide_research"] else "Chưa đủ điều kiện",
        "Nghiên cứu mã đã xác minh": "Được phép" if v1010_acceptance["accepted_for_verified_symbol_research"] else "Chưa đủ điều kiện",
        "Lý do": v1010_acceptance["reason"]
    }]), use_container_width=True, hide_index=True)
    st.caption("Chẩn đoán dựa trên telemetry quan sát được; không tự sửa dữ liệu và không tác động Gate.")

with st.expander("📉 V10.0.10 — DRIFT MONITORING", expanded=False):
    st.caption("Số mẫu được đếm từ Outcome Ledger: chỉ WIN/LOSS đã chấm xong; T+2/T+3/T+10 độc lập.")
    _oos_counts = v1010_oos_sample_counts(st.session_state.get("event_ledger", []), model_version=MODEL_VERSION)
    _drift_rows = []
    for _h in ("T+2", "T+3", "T+10"):
        _n = int(_oos_counts[_h])
        _drift_rows.append({"Khung": _h, "Mẫu OOS thực tế": _n, "Ngưỡng Drift": 30,
                            "Còn thiếu": max(0, 30 - _n),
                            "Trạng thái": "ĐỦ MẪU — CHỜ Brier baseline/current" if _n >= 30 else "INSUFFICIENT_DATA"})
    st.dataframe(pd.DataFrame(_drift_rows), use_container_width=True, hide_index=True)
    _brier_current = v10_brier_by_horizon(
        st.session_state.get("event_ledger", []), model_version=MODEL_VERSION
    )
    _drift_input = {}
    for _h, _metric in _brier_current.items():
        _drift_input[_h] = {
            "current_brier": _metric["brier"],
            "baseline_brier": None,
            "sample_size": _metric["sample_size"]
        }
    # R9: derive drift baseline only from a frozen, hash-validated OOS registry.
    if "v1010_baseline_registry" not in st.session_state:
        _loaded_baseline, _baseline_load_status = v1010_baseline_registry_load()
        st.session_state["v1010_baseline_registry"] = _loaded_baseline
        st.session_state["v1010_baseline_registry_status"] = _baseline_load_status
    _baseline_registry = st.session_state.get("v1010_baseline_registry")
    _baseline_validation = v10_core.baseline_registry_validate(_baseline_registry) if isinstance(_baseline_registry, dict) else {"status": "MISSING"}
    if _baseline_validation.get("status") == "PASS":
        _drift_input = dict(_drift_input) if isinstance(_drift_input, dict) else {}
        for _h, _b in _baseline_registry.get("horizons", {}).items():
            _drift_input.setdefault(_h, {})["baseline_brier"] = _b.get("baseline_brier")
    if _baseline_validation.get("status") != "PASS":
        st.caption("Baseline Registry GitHub: " + str(st.session_state.get("v1010_baseline_registry_status", "MISSING")))
        if st.button("🔒 Đóng băng Baseline từ OOS Ledger và tạo GitHub Registry", key="r10_freeze_baseline"):
            _candidate_registry = v10_core.baseline_registry_freeze(
                st.session_state.get("event_ledger", []), MODEL_VERSION, minimum_samples=100
            )
            _save_ok, _save_msg = v1010_baseline_registry_save_atomic(_candidate_registry)
            if _save_ok:
                st.session_state["v1010_baseline_registry"] = _candidate_registry
                st.session_state["v1010_baseline_registry_status"] = "SYNCED"
                st.success("Baseline Registry đã tạo và xác minh trên GitHub.")
            else:
                st.error("Không thể đóng băng Baseline: " + _save_msg)
    v1010_drift = v1010_drift_monitor(_drift_input)
    v1010_drift["baseline_registry_status"] = _baseline_validation.get("status", "MISSING")
    st.dataframe(pd.DataFrame(v1010_drift["horizons"]), use_container_width=True, hide_index=True)
    st.caption("Current Brier được tính từ Outcome Ledger nếu từng bản ghi có AI_Probability/AI_Prob/Probability. Baseline phải lấy từ registry OOS độc lập; không tự tạo baseline.")
    if v1010_drift["status"] == "INSUFFICIENT_DATA":
        st.warning("Chưa có baseline độc lập hợp lệ hoặc chưa đủ dữ liệu Brier; Drift classification vẫn INSUFFICIENT_DATA.")

with st.expander("🛡️ V10.0.10 — MODEL GOVERNANCE & ROLLBACK", expanded=False):
    # No Champion/Challenger OOS registry rows are currently available to this UI path.
    # Keep HOLD rather than fabricating metrics from the active model's own predictions.
    v1010_governance = v1010_model_governance(None, None)
    if "v1010_governance_registry" not in st.session_state:
        st.session_state["v1010_governance_registry"] = v1010_governance_registry_load()
    v1010_registry = st.session_state["v1010_governance_registry"]
    st.write("Decision:", v1010_governance["decision"])
    _gov_rows = []
    for _h in ("T+2", "T+3", "T+10"):
        _n = int(_oos_counts[_h])
        _gov_rows.append({"Khung": _h, "Mẫu OOS thực tế": _n, "Ngưỡng Governance": 100,
                          "Còn thiếu": max(0, 100 - _n),
                          "Trạng thái": "ĐỦ MẪU OOS — CHƯA ĐỦ CHAMPION/CHALLENGER" if _n >= 100 else "HOLD_INSUFFICIENT_EVIDENCE"})
    st.dataframe(pd.DataFrame(_gov_rows), use_container_width=True, hide_index=True)
    st.write("Registry status:", v1010_registry.get("status", "UNKNOWN"))
    if v1010_registry.get("error"):
        st.warning(v1010_registry["error"])
    st.caption("Registry lưu metadata Champion/Challenger; không tự động promote/rollback và không thay đổi production weights. Cần OOS evidence + phê duyệt độc lập.")

with st.expander("🔗 V10.0.10 — MARKET INTERACTION & EMERGENCE", expanded=False):
    st.caption("Hiện có phân tích cross-section theo ngành. Cross-stock influence và liquidity migration cần chuỗi lịch sử đồng bộ, không suy ra từ snapshot đơn lẻ.")
    if v1010_interaction["status"] == "RESEARCH_ONLY" and not v1010_interaction["sector_summary"].empty:
        st.dataframe(v1010_interaction["sector_summary"], use_container_width=True, hide_index=True)
    else:
        st.warning("Chưa đủ dữ liệu để phân tích tương tác thị trường.")
    st.write("Historical correlation panel:", "AVAILABLE" if v1010_interaction["correlation_available"] else "NOT_CONNECTED")
    st.caption(v1010_interaction["limitations"] + " | Gate effect: NONE")



with st.expander("🧾 V10.0.10 — FULL ROADMAP ACCEPTANCE MATRIX", expanded=False):
    acceptance_rows = [
        {"Workstream": "A — Data Integrity & Coverage", "status": "PASS" if v1010_acceptance["accepted_for_market_wide_research"] else "BLOCKED_PARTIAL_OR_STALE", "evidence": v1010_acceptance["coverage"].get("coverage_status", "UNKNOWN")},
        {"Workstream": "B — Event Intelligence", "status": "CONNECTED" if v1010_events.get("count", 0) else "NO_VALID_EVENTS", "evidence": f"{v1010_events.get('count', 0)} headlines"},
        {"Workstream": "C — Behavioral & Market Interaction", "status": v1010_behavior.get("status", "UNKNOWN"), "evidence": f"sample={v1010_behavior.get('sample_size', 0)}"},
        {"Workstream": "D — Multi-Agent Research", "status": v1010_agents.get("status", "UNKNOWN"), "evidence": v1010_agents.get("agent_type", "N/A")},
        {"Workstream": "E — Autonomous Research & Governance", "status": v1010_research.get("validation_status", "UNKNOWN"), "evidence": v1010_governance.get("decision", "N/A")},
        {"Workstream": "F — Full System Acceptance", "status": "NOT_CERTIFIED", "evidence": "Cần kiểm thử runtime, OOS, paper trading và coverage HOSE + UPCoM."},
    ]
    st.dataframe(pd.DataFrame(acceptance_rows), use_container_width=True, hide_index=True)
    st.caption("Ma trận tự báo cáo theo bằng chứng đầu vào; không phải chứng nhận production. Research modules không tác động Master Gate.")

vn_compass = get_vnindex_regime("HOSE")
upcom_compass = get_vnindex_regime("UPCOM")
col_cp1, col_cp2 = st.columns(2)
with col_cp1:
    if vn_compass["status"] == "BULL": st.success(f"{vn_compass['label']} — {vn_compass['desc']}")
    elif vn_compass["status"] in ["BEAR", "CRASH"]: st.error(f"{vn_compass['label']} — {vn_compass['desc']}")
    else: st.warning(f"{vn_compass['label']} — {vn_compass['desc']}")
with col_cp2:
    if upcom_compass["status"] == "BULL": st.success(f"{upcom_compass['label']} — {upcom_compass['desc']}")
    elif upcom_compass["status"] in ["BEAR", "CRASH"]: st.error(f"{upcom_compass['label']} — {upcom_compass['desc']}")
    else: st.warning(f"{upcom_compass['label']} — {upcom_compass['desc']}")
tot_nn_vnd = 0.0
nn_valid_cnt = 0
if iboard_dict:
    for _sym_k, _v_d in iboard_dict.items():
        if len(_sym_k) == 3 and _sym_k not in ("VNINDEX", "HNXINDEX", "HNXUPCOMINDEX"):
            p_ref = float(_v_d.get("close") or 0)
            if p_ref > 0 and p_ref < 1000.0:
                p_ref *= 1000.0
            nn_net_sh = float(_v_d.get("nn_net") or 0)
            if p_ref > 0 and (float(_v_d.get("nn_mua") or 0) > 0 or float(_v_d.get("nn_ban") or 0) > 0):
                tot_nn_vnd += nn_net_sh * p_ref
                nn_valid_cnt += 1
tot_nn_bil_now = round(tot_nn_vnd / 1e9, 1)
macro_info = get_global_macro_regime(nn_total_bil=tot_nn_bil_now, nn_source_cnt=nn_valid_cnt)
with st.expander(f"🌍 RADAR VĨ MÔ 3 TẦNG (MỸ – CHÂU Á – VIỆT NAM) — {macro_info['summary']}", expanded=(macro_info["risk_level"] in ["HIGH_RISK", "DATA_UNAVAILABLE"])):
    mc1, mc2, mc3, mc4, mc5, mc6, mc7 = st.columns(7)
    mc1.metric("USD Index (DXY)", f"{macro_info['dxy']}", f"{macro_info['dxy_chg']:+.2f}%", delta_color="inverse")
    mc2.metric("Trái phiếu US10Y", f"{macro_info['us10y']}%", f"{macro_info['us10y_chg']:+.2f}%", delta_color="inverse")
    mc3.metric("Tỷ giá USD/VND", f"{macro_info['usdvnd']:,.0f} đ", f"{macro_info['usdvnd_chg']:+.2f}%", delta_color="inverse")
    mc4.metric("Khối ngoại Toàn sàn", f"{macro_info['nn_total_bil']:+,.1f} tỷ", f"Từ {macro_info['nn_source_cnt']} mã RT", delta_color="normal")
    mc5.metric("Mỹ & Châu Á", f"S&P {macro_info['sp500_chg']:+.2f}%", f"NK {macro_info['nikkei_chg']:+.1f}% | HSI {macro_info['hsi_chg']:+.1f}%", delta_color="off")
    mc6.metric("Dầu Brent (USD)", f"{macro_info['oil']}", f"{macro_info['oil_chg']:+.2f}%", delta_color="off")
    mc7.metric("Vàng TG (USD/oz)", f"{macro_info['gold']:,.1f}", f"{macro_info['gold_chg']:+.2f}%", delta_color="off")
    st.caption(f"🕒 **Cập nhật vĩ mô:** {macro_info.get('last_updated', 'N/A')} | **Trạng thái nguồn:** `{macro_info.get('data_status', 'UNKNOWN')}`")
    if macro_info["geo_alerts"]:
        st.error("🌐 **Tin nóng Thế giới & Địa chính trị:** " + " • ".join(macro_info["geo_alerts"]))
    if macro_info["vn_alerts"]:
        st.info("🇻🇳 **Tin Tài chính & Chính sách Việt Nam:** " + " • ".join(macro_info["vn_alerts"]))
if st.session_state.get("api_health"):
    with st.expander(f"🩺 GIÁM SÁT SỨC KHỎE DỮ LIỆU & API ({len(st.session_state.api_health)} nguồn | {len(st.session_state.sys_warnings)} cảnh báo)", expanded=(len(st.session_state.sys_warnings) > 0)):
        ah_rows = [{"Nguồn API": k, "Thành công": v["ok"], "Lỗi": v["fail"], "Trạng thái cuối": v["last_status"], "Cập nhật": v["last_time"], "Chi tiết lỗi": v["last_err"]} for k, v in st.session_state.api_health.items()]
        st.dataframe(pd.DataFrame(ah_rows), use_container_width=True, hide_index=True)
ai_val_bundle = train_global_cross_sectional_ai(model_version=MODEL_VERSION, latest_date=str(vn_compass.get("last_time", "")), roundtrip_cost_pct=ROUNDTRIP_COST_PCT)
if ai_val_bundle:
    m2_v, m3_v, m10_v = ai_val_bundle["m2"], ai_val_bundle["m3"], ai_val_bundle["m10"]
    n_tk_ok = ai_val_bundle.get("n_tickers", 0)
    n_tk_tot = ai_val_bundle.get("total_universe", 65)
    with st.expander(f"🧪 VALIDATION ENGINE (WALK-FORWARD 3 CỬA SỔ) — AI T+2 Chiều: {m2_v['status']} (Brier {m2_v['brier']}) | AI T+3: {m3_v['status']} (Brier {m3_v['brier']}) | AI T+10: {m10_v['status']} (Brier {m10_v['brier']})", expanded=False):
        st.caption(f"📊 **Tập dữ liệu huấn luyện đa ngành:** Nạp thành công **{n_tk_ok}/{n_tk_tot}** cổ phiếu trụ ({ai_val_bundle.get('n_samples', 0):,} mẫu Setup kích hoạt) — Giám sát suy giảm T+2: **{m2_v.get('drift_msg', 'OK')}**.")
        if m2_v.get("drift_alert") or m3_v.get("drift_alert"):
            st.warning(f"⚠️ **Cảnh báo suy giảm mô hình (Model Drift):** T+2: {m2_v['drift_msg']} | T+3: {m3_v['drift_msg']}")
        if m2_v.get("benchmark_report"):
            st.markdown(f"**0. Model Benchmark Challenger — So sánh Ngoài Mẫu (OOS) Phiên Chiều T+2 (Chi phí giả định {ROUNDTRIP_COST_PCT:.2f}% | Execution Proxy mô phỏng, không phải giá khớp thực tế):**")
            st.dataframe(pd.DataFrame(m2_v["benchmark_report"]), use_container_width=True, hide_index=True)
        vc1, vc2 = st.columns(2)
        with vc1:
            st.markdown("**1. Kết quả Walk-Forward 3 Cửa Sổ (Phiên chiều T+2):**")
            st.dataframe(pd.DataFrame(m2_v["wf_folds"]), use_container_width=True, hide_index=True)
            st.markdown("**2. Độ tin cậy Hiệu chuẩn & Lợi thế sau phí T+2 Chiều:**")
            st.dataframe(pd.DataFrame(m2_v["bucket_report"]), use_container_width=True, hide_index=True)
        with vc2:
            st.markdown("**3. Hiệu suất AI T+2 (>= 50%) theo Trạng Thái Thị Trường:**")
            st.dataframe(pd.DataFrame(m2_v["regime_report"]), use_container_width=True, hide_index=True)
            st.markdown("**4. Độ tin cậy Hiệu chuẩn & Lợi thế sau phí T+3:**")
            st.dataframe(pd.DataFrame(m3_v["bucket_report"]), use_container_width=True, hide_index=True)
        if m3_v.get("sector_report"):
            st.markdown("**5. Phân rã Kiểm định Ngoài Mẫu (OOS) theo Từng Nhóm Ngành (Xếp từ độ chính xác cao nhất):**")
            st.dataframe(pd.DataFrame(m3_v["sector_report"]), use_container_width=True, hide_index=True)
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Phân Tích Định Lượng & SEPA (Tab 1)", "🏆 Chốt Kèo Top Picks & Quét Thị Trường (Tab 2)", "📝 Nhật Ký Thực Chiến (Tab 3)", "🌐 Digital Market Twin & Replay (Tab 4)", "🧠 Multi-Agent & Governance Lab (Tab 5)"])
with tab1:
    c1, c2, c3, c4, c5 = st.columns((1.3, 1.2, 1.4, 1.1, 1.3))
    symbol = c1.text_input("Mã CP:", value="MBS").upper().strip()
    days_history = c2.selectbox("Dữ liệu lịch sử (ngày):", (350, 550, 730, 1000), index=2)
    nav_von = c3.number_input("Tổng vốn NAV (VNĐ):", min_value=1000000, value=10000000, step=1000000, format="%d")
    risk_pct = c4.number_input("Rủi ro/lệnh (%):", min_value=0.5, max_value=10.0, value=2.0, step=0.5)
    c5.write(""); c5.write("")
    if c5.button("🚀 Chạy Phân Tích", use_container_width=True, type="primary") and symbol:
        with st.spinner(f"Đang phân tích chuyên sâu mã {symbol}..."):
            analyze_one_stock(symbol, days_history, nav_von, risk_pct, iboard_data=iboard_dict, macro_info=macro_info)
with tab2:
    st.subheader("Chấm Điểm Alpha Score Động (100đ) & Đề Xuất Top 5 Cổ Phiếu Đáng Đầu Tư Nhất Hôm Nay")
    sm_preview_map, sm_preview_meta = get_bulk_security_master() 
    op_mode_now = sm_preview_meta.get("operating_mode", "SAFE_MODE") if isinstance(sm_preview_meta, dict) else "SAFE_MODE" 
    active_tier_now = sm_preview_meta.get("active_tier", "NONE_SAFE_MODE") if isinstance(sm_preview_meta, dict) else "NONE_SAFE_MODE" 
    allowed_scopes_now = sm_preview_meta.get("allowed_scopes", []) if isinstance(sm_preview_meta, dict) else [] 
    scope_lbl_now = sm_preview_meta.get("scope_label", "NONE") if isinstance(sm_preview_meta, dict) else "NONE" 
    umc_ex_now = sm_preview_meta.get("umc_by_exchange", {}) if isinstance(sm_preview_meta, dict) else {} 
    umc_tot_now = float(sm_preview_meta.get("umc_total_pct", 0.0)) if isinstance(sm_preview_meta, dict) else 0.0 
    ssi_m = st.session_state.get("ssi_meta", {"source": "NONE", "last_updated": "N/A", "freshness_code": "DATA_UNAVAILABLE", "freshness": "DATA_UNAVAILABLE", "is_fresh": False}) 
    scan_meta_prev = st.session_state.get("scan_meta") 
    scan_df_prev = pd.DataFrame(st.session_state["scan_kq"]) if st.session_state.get("scan_kq") else pd.DataFrame() 
    sec_cov_disp = f"{scan_meta_prev['cov_pct']}% ({scan_meta_prev['ok']}/{scan_meta_prev.get('elig_total', scan_meta_prev['total'])} mã hợp lệ | Loại NT: {scan_meta_prev.get('excluded_nt', 0)} | Thiếu nến: {scan_meta_prev.get('insuff_bars', 0)} | API Err: {scan_meta_prev.get('api_err', 0)} | Pipe Err: {scan_meta_prev.get('pipe_err', 0)})" if isinstance(scan_meta_prev, dict) else "Chưa chạy quét" 
    unverified_cnt_disp = f"{int((~scan_df_prev['SM_Tradable']).sum())} mã trong lần quét cuối" if (not scan_df_prev.empty and "SM_Tradable" in scan_df_prev.columns) else (f"Cross-Verified SSI+VCI: {sm_preview_meta.get('verified_cross', 0)} mã | Thiếu trạng thái giao dịch" if sm_preview_meta.get("verified_cross", 0) > 0 else "Toàn bộ (SM_UNREACHABLE)") 
    verified_cnt_disp = f"{sm_preview_meta.get('verified_stocks', 0):,} CP VERIFIED_TRADING ({sm_preview_meta.get('status', 'EMPTY')} | UMC: {umc_tot_now:.1f}%)" 
    sm_api_disp = f"🟢 Hoạt động ({active_tier_now})" if op_mode_now == "NORMAL" else f"🔴 Chưa đạt chuẩn giao dịch ({sm_preview_meta.get('api_error', 'SM_UNREACHABLE')})" 
    status_board_rows = [ 
        {"Chỉ tiêu Giám sát": "1. Chế độ Vận hành & Phạm vi Cấp phép", "Trạng thái & Giá trị Thực tế": f"{'🟢 NORMAL' if op_mode_now == 'NORMAL' else (f'🟡 DEGRADED ({active_tier_now})' if op_mode_now == 'DEGRADED' else '🟠 SAFE MODE')} | Phạm vi Top Picks: {scope_lbl_now}"}, 
        {"Chỉ tiêu Giám sát": "2. Primary Realtime & Failover Tier", "Trạng thái & Giá trị Thực tế": f"{'🟢' if ssi_m.get('is_fresh') else '🟠'} {ssi_m.get('tier', 'SAFE_DATA_MODE')} ({len(iboard_dict)} mã | Seq #{ssi_m.get('sequence_id', 0)} | {ssi_m.get('snapshot_integrity', 'N/A')})"}, 
        {"Chỉ tiêu Giám sát": "3. 3 Mốc Thời Gian SSI & Trading Calendar", "Trạng thái & Giá trị Thực tế": f"Row: {ssi_m.get('last_updated', 'N/A')} | Gen: {ssi_m.get('generated_at', 'N/A')} | Commit: {ssi_m.get('commit_time', 'N/A')} | {ssi_m.get('freshness', 'DATA_UNAVAILABLE')}"}, 
        {"Chỉ tiêu Giám sát": "4. Multi-Tier Security Master (Tầng 1 & 2)", "Trạng thái & Giá trị Thực tế": sm_api_disp}, 
        {"Chỉ tiêu Giám sát": "5. Cache Timestamps (Gốc / Xác minh / Nạp)", "Trạng thái & Giá trị Thực tế": f"Tạo: {sm_preview_meta.get('generated_at', 'N/A')} | Xác minh: {sm_preview_meta.get('last_verified_at', 'N/A')} | Nạp: {sm_preview_meta.get('cache_loaded_at') or 'LIVE'}"}, 
        {"Chỉ tiêu Giám sát": "6. Universe Master Coverage (UMC)", "Trạng thái & Giá trị Thực tế": verified_cnt_disp}, 
        {"Chỉ tiêu Giám sát": "7. Scan Execution Coverage (SEC 5 Nhóm)", "Trạng thái & Giá trị Thực tế": sec_cov_disp}, 
        {"Chỉ tiêu Giám sát": "8. Mã Chưa Xác Minh / Thiếu Trạng Thái", "Trạng thái & Giá trị Thực tế": unverified_cnt_disp}, 
        {"Chỉ tiêu Giám sát": "9. Quyền Phân tích & Quyền Top Picks", "Trạng thái & Giá trị Thực tế": f"Phân tích tham khảo: ✅ CHO PHÉP | Top Picks: {'✅ MỞ (' + scope_lbl_now + ')' if allowed_scopes_now else '⛔ KHÓA TOÀN BỘ'}"} 
    ] 
    with st.expander(f"📊 MARKET COVERAGE & DATA INTEGRITY MONITOR: [{op_mode_now}] | UMC: {umc_tot_now:.1f}% | SEC: {scan_meta_prev['cov_pct'] if isinstance(scan_meta_prev, dict) else 'N/A'}% | Scope: {scope_lbl_now}", expanded=True): 
        mc_col1, mc_col2, mc_col3, mc_col4 = st.columns(4) 
        mc_col1.metric("Universe Master Coverage", f"{umc_tot_now:.1f}%", f"{sm_preview_meta.get('status', 'EMPTY')} ({sm_preview_meta.get('verified_stocks', 0):,} CP)", delta_color="off") 
        mc_col2.metric("Scan Execution Coverage", f"{scan_meta_prev['cov_pct']}%" if isinstance(scan_meta_prev, dict) else "N/A", f"Valid: {scan_meta_prev['ok']}/{scan_meta_prev.get('elig_total', scan_meta_prev['total'])} | NT: {scan_meta_prev.get('excluded_nt', 0)} | Thiếu: {scan_meta_prev.get('insuff_bars', 0)} | Lỗi: {scan_meta_prev.get('api_err', 0) + scan_meta_prev.get('pipe_err', 0)}" if isinstance(scan_meta_prev, dict) else "Chưa quét", delta_color="off") 
        mc_col3.metric("Data Freshness (SSI 15:00)", ssi_m.get("freshness_code", "DATA_UNAVAILABLE"), f"Row: {ssi_m.get('last_updated', 'N/A')}", delta_color="off") 
        mc_col4.metric("Top Picks Scope Permission", scope_lbl_now, f"Chế độ: {op_mode_now}", delta_color="off") 
        if umc_ex_now: 
            ex_cov_rows = list() 
            for fl_k in ("HOSE", "UPCOM"): 
                d_fl = umc_ex_now.get(fl_k, {"expected": 0, "listed": 0, "verified_tradable": 0, "umc_pct": 0.0}) 
                sc_ok_fl = int((scan_df_prev["Sàn"] == fl_k).sum()) if (not scan_df_prev.empty and "Sàn" in scan_df_prev.columns) else 0 
                ex_cov_rows.append({ 
                    "Sàn": fl_k, 
                    "Expected Symbols": d_fl["expected"], 
                    "Verified Listing": d_fl["listed"], 
                    "Verified Tradable": d_fl["verified_tradable"], 
                    "Universe Master Coverage (UMC)": f"{d_fl['umc_pct']:.1f}%", 
                    "Scanned Valid OHLCV": sc_ok_fl, 
                    "Quyền Top Picks Sàn": "✅ MỞ" if fl_k in allowed_scopes_now else "⛔ KHÓA" 
                }) 
            st.dataframe(pd.DataFrame(ex_cov_rows), use_container_width=True, hide_index=True) 
        integrity_alerts = list() 
        if not allowed_scopes_now: 
            integrity_alerts.append("🔴 **HIGH:** Không có sàn nào đạt chuẩn `VERIFIED_TRADING` — Khóa toàn bộ Top Picks (SAFE MODE).") 
        elif len(allowed_scopes_now) < 2: 
            integrity_alerts.append(f"🟠 **MEDIUM:** Phạm vi xác minh mới đạt `{scope_lbl_now}` — Chỉ mở Top Picks trong phạm vi này, khóa các sàn còn lại.") 
        if isinstance(scan_meta_prev, dict) and scan_meta_prev.get("cov_pct", 100.0) < 85.0: 
            integrity_alerts.append(f"🟡 **MEDIUM:** LOW_COVERAGE_WARNING — SEC đạt {scan_meta_prev['cov_pct']}% (Thiếu nến: {scan_meta_prev.get('insuff_bars', 0)}, API Error: {scan_meta_prev.get('api_err', 0)}, Pipeline Error: {scan_meta_prev.get('pipe_err', 0)}).") 
        if ssi_m.get("freshness_code") not in ("REALTIME", "LAST_SESSION_DATA"): 
            integrity_alerts.append(f"🟡 **MEDIUM:** Độ mới dữ liệu bảng điện ở trạng thái `{ssi_m.get('freshness_code', 'DATA_UNAVAILABLE')}`.") 
        for al_txt in integrity_alerts: 
            st.markdown(al_txt) 
        st.dataframe(pd.DataFrame(status_board_rows), use_container_width=True, hide_index=True)
    cf1, cf2, cf3 = st.columns((2, 1.5, 1.5))
    nhom_chon = cf1.selectbox("Chọn nhóm cổ phiếu:", list(DANH_MUC_NHOM.keys()))
    ma_rieng = cf2.text_input("Thêm mã riêng (cách dấu phẩy):", placeholder="VD: BSR, KBC, TCB").upper().strip()
    che_do_loc = cf3.multiselect(
        "Bộ lọc trạng thái (Tích chọn nhiều điều kiện):",
        [
            "🔥 Tăng 3+ phiên liên tiếp",
            "🟢 MUA ĐẸP & Bùng nổ Vol",
            "⚡ SĂN NHỊP HỒI T+3 (Bắt đáy)",
            "⚓ TẠO NỀN ĐÁY (Mua gom giá rẻ)",
            "🕵️ ĐỘI LÁI GOM HÀNG / RŨ BỎ SPRING",
            "🌍 KHỐI NGOẠI MUA RÒNG",
            "⭐ Đạt chuẩn SEPA / VCP",
            "🔴 Cảnh báo BÁN / Bẫy giá"
        ],
        default=list(),
        placeholder="Mặc định: Hiện TẤT CẢ (Bấm để tích chọn...)"
    )
    cs1, cs2, cs3 = st.columns((1.4, 1.2, 1.4))
    min_liq_bil = 0.0  # V10.0.8-C6: không dùng ngưỡng thanh khoản cố định để loại mã
    cs1.caption("💧 Thanh khoản được chấm chất lượng và rủi ro thực thi; không còn ngưỡng loại cứng.")
    nav_tab2 = cs2.number_input("💼 Vốn NAV đi lệnh (VNĐ):", min_value=1000000, value=10000000, step=1000000, format="%d")
    only_good_bt = cs3.checkbox("🛡️ Chỉ giữ mã có Lịch sử Sóng tốt", value=False)
    if st.button("⚡ Bắt Đầu Quét & Chốt Top Cổ Phiếu Đầu Tư Ngay", type="primary"):
        nhom_val = DANH_MUC_NHOM[nhom_chon]
        if nhom_val == "DYNAMIC":
            ds_quet, bulk_meta_run = get_dynamic_top_tickers(DEFAULT_TOP_125, iboard_data=iboard_dict, max_tickers=150)
            op_mode_run = bulk_meta_run.get("operating_mode", "SAFE_MODE") if isinstance(bulk_meta_run, dict) else "SAFE_MODE"
            if op_mode_run == "SAFE_MODE":
                st.warning("🟠 **Chế độ SAFE MODE:** Không có Security Master hợp lệ — Hệ thống tiếp tục quét phân tích định lượng tham khảo từ SSI/TCBS nhưng **khóa 100% Top Picks**.")
            elif op_mode_run == "DEGRADED":
                st.warning(f"🟡 **Chế độ DEGRADED:** Security Master chính/dự phòng chưa đầy đủ; đang dùng bằng chứng mã và hoạt động thị trường từ SSI ({bulk_meta_run.get('verified_stocks', 0)} mã; phạm vi {bulk_meta_run.get('scope_label', 'N/A')}). Đây là quyền phân tích định lượng có điều kiện, không phải xác nhận pháp lý độc lập hay bảo đảm khớp lệnh.")
            elif bulk_meta_run.get("status") == "PARTIAL_UNIVERSE":
                st.warning(f"⚠️ **Cảnh báo `PARTIAL_UNIVERSE`:** Security Master chỉ nạp được một phần thị trường (Thiếu sàn: {', '.join(bulk_meta_run.get('missing_floors', list()))}). Các mã ngoài danh mục xác minh đều bị khóa Fail-Closed.")
        else:
            ds_quet = [m for m in nhom_val if classify_asset_type(m) == "STOCK"]
        if ma_rieng:
            for m in ma_rieng.split(','):
                if m.strip() and m.strip() not in ds_quet: ds_quet.insert(0, m.strip())
        t0_scan = time.time()
        pbar, stxt, kq, tong, xong = st.progress(0), st.empty(), list(), len(ds_quet), 0
        sec_counts = {"Valid_OHLCV_Symbols": 0, "Excluded_Non_Tradable": 0, "Insufficient_Bars": 0, "API_Error": 0, "Analysis_Pipeline_Error": 0}
        scan_errs = list()
        with ThreadPoolExecutor(max_workers=3) as ex:
            futs = {ex.submit(scan_single_stock, ma, min_liq_bil, iboard_dict, (upcom_compass["status"] if ma in UPCOM_KNOWN else vn_compass["status"]), ROUNDTRIP_COST_PCT): ma for ma in ds_quet}
            for f in as_completed(futs):
                xong += 1; pbar.progress(xong/tong); stxt.text(f"⚡ Phễu Tầng 2 — Đang phân tích sâu: {xong}/{tong} mã...")
                r = f.result()
                if isinstance(r, dict):
                    b_k = r.get("__sec_bucket__", "API_Error")
                    if b_k in sec_counts:
                        sec_counts[b_k] += 1
                    if b_k == "Valid_OHLCV_Symbols":
                        r.pop("__sec_bucket__", None)
                        kq.append(r)
                    elif "__err__" in r:
                        scan_errs.append(r["__err__"])
        elapsed_scan = round(time.time() - t0_scan, 1)
        kq = sorted(kq, key=lambda x: str(x.get("Mã CP", "")))
        elig_total = max(tong - sec_counts["Excluded_Non_Tradable"], 1)
        cov_pct = round((sec_counts["Valid_OHLCV_Symbols"] / elig_total) * 100.0, 1)
        stxt.text(f"✅ Hoàn tất trong {elapsed_scan}s | SEC: {sec_counts['Valid_OHLCV_Symbols']}/{elig_total} mã ({cov_pct}%) | Loại NT: {sec_counts['Excluded_Non_Tradable']} | Thiếu nến: {sec_counts['Insufficient_Bars']} | API Err: {sec_counts['API_Error']} | Pipeline Err: {sec_counts['Analysis_Pipeline_Error']}")
        now_scan_ts = (datetime.now(timezone.utc) + timedelta(hours=7)).strftime('%Y-%m-%d %H:%M:%S')
        st.session_state.scan_kq = kq
        st.session_state.scan_id = f"SCAN_{now_scan_ts.replace('-', '').replace(' ', '_').replace(':', '')}"
        st.session_state.scan_scope_name = nhom_chon
        st.session_state.scan_meta = {
            "total": tong,
            "elig_total": elig_total,
            "ok": sec_counts["Valid_OHLCV_Symbols"],
            "cov_pct": cov_pct,
            "excluded_nt": sec_counts["Excluded_Non_Tradable"],
            "insuff_bars": sec_counts["Insufficient_Bars"],
            "api_err": sec_counts["API_Error"],
            "pipe_err": sec_counts["Analysis_Pipeline_Error"],
            "skip": sec_counts["Insufficient_Bars"],
            "err": sec_counts["API_Error"] + sec_counts["Analysis_Pipeline_Error"],
            "sec": elapsed_scan,
            "cost_pct": ROUNDTRIP_COST_PCT,
            "scanned_at": now_scan_ts
        }
        if not kq:
            sample_err = scan_errs[0] if scan_errs else "Tất cả mã đều không đạt điều kiện OHLCV tối thiểu"
            st.error(f"⚠️ Chi tiết quét ({len(scan_errs)}/{tong} mã vấp lỗi): {sample_err}")
    sm = st.session_state.get("scan_meta")
    cost_mismatch = isinstance(sm, dict) and (abs(float(sm.get("cost_pct", ROUNDTRIP_COST_PCT)) - float(ROUNDTRIP_COST_PCT)) > 1e-6)
    if st.session_state.get("scan_kq") and cost_mismatch:
        st.warning(f"⚠️ Cấu hình chi phí đã thay đổi (Kết quả cũ quét lúc {sm.get('scanned_at')} dùng phí {sm.get('cost_pct'):.2f}%, hiện tại đang chọn {ROUNDTRIP_COST_PCT:.2f}%). Kết quả cũ đã được vô hiệu hóa — Hãy bấm ⚡ Bắt Đầu Quét & Chốt Top Cổ Phiếu Đầu Tư Ngay để tính toán lại theo chi phí mới!")
    elif st.session_state.get("scan_kq"):
        if isinstance(sm, dict):
            st.caption(f"📡 Báo cáo Độ bao phủ Quét SEC ({st.session_state.get('scan_id', 'N/A')}): Valid OHLCV {sm['ok']}/{sm.get('elig_total', sm['total'])} mã ({sm['cov_pct']}%) trong {sm['sec']}s • Loại Non-Tradable: {sm.get('excluded_nt', 0)} • Thiếu nến: {sm.get('insuff_bars', 0)} • API Error: {sm.get('api_err', 0)} • Pipeline Error: {sm.get('pipe_err', 0)} • Chi phí khóa: {sm.get('cost_pct', ROUNDTRIP_COST_PCT):.2f}%")
        df_raw = pd.DataFrame(st.session_state.scan_kq)
        df_sec_valid = df_raw[df_raw["Ngành"] != "Khác"].copy()
        leading_sectors = list()
        if not df_sec_valid.empty:
            sec_rows = list()
            for sec_name, grp in df_sec_valid.groupby("Ngành"):
                if len(grp) < 2: continue
                avg_chg = round(float(grp["Day_Chg"].mean()), 2)
                avg_alpha = round(float(grp["Alpha (100đ)"].mean()), 1)
                pct_green = round((len(grp[grp["Day_Chg"] > 0.1]) / len(grp)) * 100, 0)
                nn_sum_k = round(float(grp["NN_Net_K"].sum()), 0)
                top_leader = grp.sort_values(by=["Alpha (100đ)", "Day_Chg"], ascending=False).iloc[0]["Mã CP"]
                sec_score = round(avg_alpha * 0.5 + pct_green * 0.3 + avg_chg * 4.0 + (5.0 if nn_sum_k > 100 else 0.0), 1)
                sec_rows.append({"Nhóm Ngành": sec_name, "Điểm Sóng": sec_score, "TB Phiên (%)": f"{avg_chg:+.2f}%", "Tỷ lệ Xanh": f"{pct_green:.0f}% ({len(grp[grp['Day_Chg']>0.1])}/{len(grp)})", "Alpha TB": avg_alpha, "NN Ròng (k)": f"{nn_sum_k:+,.0f}k", "Mã Dẫn Dắt": top_leader})
            if sec_rows:
                df_sec_rank = pd.DataFrame(sec_rows).sort_values(by="Điểm Sóng", ascending=False).reset_index(drop=True)
                leading_sectors = df_sec_rank.head(3)["Nhóm Ngành"].tolist()
                df_raw["Alpha (100đ)"] = df_raw.apply(lambda r: min(100, int(r["Alpha (100đ)"]) + 5) if r["Ngành"] in leading_sectors else r["Alpha (100đ)"], axis=1)
                df_raw["Score_Short"] = df_raw.apply(lambda r: min(100, int(r["Score_Short"]) + 4) if r["Ngành"] in leading_sectors else r["Score_Short"], axis=1)
                df_raw["Score_Swing"] = df_raw.apply(lambda r: min(100, int(r["Score_Swing"]) + 4) if r["Ngành"] in leading_sectors else r["Score_Swing"], axis=1)
        df_breadth_valid = df_raw[df_raw["Day_Chg"].notna() & (df_raw["Vol_Num"] > 0)].copy()
        adv, dec = df_breadth_valid[df_breadth_valid["Day_Chg"] > 0.1], df_breadth_valid[df_breadth_valid["Day_Chg"] < -0.1]
        n_adv, n_dec = len(adv), len(dec)
        n_unchg = max(len(df_breadth_valid) - n_adv - n_dec, 0)
        n_selected_tot = int(sm.get("elig_total", sm["total"])) if isinstance(sm, dict) else len(df_raw)
        full_mkt_expected = sum(EXPECTED_EXCHANGE_MIN.values())
        sm_stock_tot = sum(sm_preview_meta.get("stock_by_exchange", {}).values()) if isinstance(sm_preview_meta, dict) else 0
        n_full_market_denom = max(sm_stock_tot, full_mkt_expected)
        breadth_cov_selected_pct = round((len(df_breadth_valid) / max(n_selected_tot, 1)) * 100.0, 1)
        breadth_cov_full_pct = round((len(df_breadth_valid) / max(n_full_market_denom, 1)) * 100.0, 1)
        scope_disp_short = st.session_state.get("scan_scope_name", "Rổ quét đã chọn")
        trin = round((n_adv/max(n_dec,1))/(max(float(adv["Vol_Num"].sum()),1.0)/max(float(dec["Vol_Num"].sum()),1.0)), 2) if n_dec > 0 else 1.0
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Độ rộng Tăng / Giảm", f"{n_adv} Tăng / {n_dec} Giảm / {n_unchg} Đứng", f"Selected: {len(df_breadth_valid)}/{n_selected_tot} ({breadth_cov_selected_pct}%) | Full Mkt: {len(df_breadth_valid)}/{n_full_market_denom} ({breadth_cov_full_pct}%)", delta_color="off")
        b2.metric("Chỉ số TRIN (Arms)", f"{trin}", f"Phạm vi: {scope_disp_short[:28]}",
delta_color="off")
        b3.metric("Ngành Dẫn Dắt Hôm Nay", leading_sectors[0] if leading_sectors else "Phân hóa", f"Top 2: {leading_sectors[1]}" if len(leading_sectors) > 1 else "", delta_color="off")
        raw_t3_cnt = int(len(df_raw[df_raw['Khuyến nghị'].str.contains('BÙNG NỔ|MUA ĐẸP|SĂN NHỊP HỒI')]))
        b4.metric("Tín hiệu KT Tham khảo T+3", f"{raw_t3_cnt} mã (Chưa qua SM/Gate)", "Đã duyệt Gate: 0 mã [Khóa SAFE MODE]" if op_mode_now == "SAFE_MODE" else "Chờ lọc qua Master Gate", delta_color="off")
        if leading_sectors:
            with st.expander(f"🌊 BẢNG XẾP HẠNG SỨC MẠNH SÓNG NGÀNH (SECTOR ROTATION) — Dẫn dắt: {', '.join(leading_sectors)}", expanded=True):
                st.dataframe(df_sec_rank, use_container_width=True, hide_index=True)
        is_macro_danger = (macro_info["risk_level"] in ["HIGH_RISK", "DATA_UNAVAILABLE"])
        both_bear = (vn_compass["status"] in ["CRASH", "BEAR"]) and (upcom_compass["status"] in ["CRASH", "BEAR"])
        hose_only_bear = (vn_compass["status"] in ["CRASH", "BEAR"]) and (upcom_compass["status"] not in ["CRASH", "BEAR"])
        if is_macro_danger or both_bear or (n_dec >= max(n_adv, 1) * 2.0 and n_dec >= 30):
            storm_reason = macro_info["summary"] if is_macro_danger else ("Bên bán áp đảo trong phiên" if n_dec >= max(n_adv, 1) * 2.0 else "VN-Index và UPCoM Index đều dưới MA20")
            st.error(f"🚨 MASTER GATE KÍCH HOẠT ({n_adv} Tăng / {n_dec} Giảm — {storm_reason}): Khóa mua mới thông thường, chỉ mở tối đa 25% NAV nếu có kèo bắt đáy hồi kỹ thuật T+3 chuẩn!")
        elif hose_only_bear:
            st.warning(f"🟠 PHÂN HÓA GIỮA HOSE VÀ UPCoM ({n_adv} Tăng / {n_dec} Giảm): Sàn HOSE đang điều chỉnh (khóa mua mới mã HOSE), trong khi UPCoM Index đang {upcom_compass['status']} — đánh giá riêng nhóm UPCoM.")
        elif vn_compass["status"] == "REBOUND" or macro_info["risk_level"] == "CAUTION":
            st.warning(f"🟠 THẬN TRỌNG ({n_adv} Tăng / {n_dec} Giảm): Hạ quy mô đi vốn tối đa 25%–50% NAV để phòng thủ trước biến động thị trường/vĩ mô.")
        if "rejected_signals" not in st.session_state:
            st.session_state.rejected_signals = list()
        now_log_ts = (datetime.now(timezone.utc) + timedelta(hours=7)).strftime('%Y-%m-%d %H:%M:%S')
        # CONG KIEM SOAT TRUNG TAM DUY NHAT (V10.0.7): Khoa doc lap T2/T3/T10 + RSS 4 trang thai + T2 Composite Score + Event Ledger
        sim_map_t2, sim_map_t3, sim_map_t10 = {}, {}, {}
        m_stat_t2_list, m_stat_t3_list, m_stat_t10_list, trace_t2_list, trace_t3_list, t2_comp_list = list(), list(), list(), list(), list(), list()
        scan_id_now = st.session_state.get("scan_id", f"SCAN_{now_log_ts.replace(' ', '_').replace(':', '')}")
        for _, r in df_raw.iterrows():
            sym_c = str(r.get("Mã CP", ""))
            cp_ex = upcom_compass if r["Sàn"] == "UPCOM" else vn_compass
            is_reb_c = "SĂN NHỊP HỒI" in str(r["Khuyến nghị"])
            is_buy_cand = any(k in str(r["Khuyến nghị"]) for k in ["BÙNG NỔ", "MUA ĐẸP", "SĂN NHỊP HỒI"]) or (float(r["Score_Swing"]) >= 65) or (int(r.get("Win_Streak", 0)) >= 3) or (float(r.get("Ret_2D", 0.0)) > 0.0)
            n_chk = get_stock_news_sentiment(sym_c) if is_buy_cand else {"status": "NEWS_CLEAR", "news_risk_score": 0}
            pc_c = float(r["Giá hiện tại (đ)"])
            sl_3, tp_3 = float(r["Cắt lỗ (đ)"]), float(r["Chốt lời (đ)"])
            rr_3 = round(max(tp_3 - pc_c, 0.0) / max(pc_c - sl_3, 10.0), 2)
            sm_ok_c = bool(r.get("SM_Tradable", False))
            sm_st_c = str(r.get("SM_Trading_Status", "DATA_GAP_UNVERIFIED"))
            sm_gap_c = str(r.get("SM_Gap_Reason", "NONE"))
            sm_scope_ok_c = (str(r.get("Sàn", "")) in allowed_scopes_now)
            sim_3 = run_master_simulation({
                "symbol": sym_c,
                "sm_tradable": sm_ok_c,
                "sm_trading_status": sm_st_c,
                "sm_gap_reason": sm_gap_c,
                "sm_scope_allowed": sm_scope_ok_c,
                "data_status": r.get("Data_Status", "DATA_OK"),
                "data_timestamp": r.get("Data_Timestamp", now_log_ts[:10]),
                "market_status": cp_ex["status"],
                "market_scale": cp_ex["scale"],
                "market_high_vol": cp_ex.get("high_vol", False),
                "macro_status": macro_info["risk_level"],
                "macro_risk_score": macro_info.get("macro_risk_score", 0),
        "geopolitical_risk_score": macro_info.get("geopolitical_risk_score"),
        "geopolitical_risk_status": macro_info.get("geopolitical_risk_status", "UNVERIFIED_EVENTS"),
                "news_status": n_chk["status"],
                "news_risk_score": n_chk.get("news_risk_score"),
                "ai_status_t3": r.get("AI_Status_T3", "DISABLED"),
                "prediction": {"p3": r["AI_Prob_T3"] if r.get("AI_Status_T3") != "DISABLED" else None},
                "risk_metrics": {"curr_p": pc_c, "atr_val": float(r["ATR_Val"]), "sl_p": sl_3, "tp_p": tp_3, "rr_ratio": rr_3},
                "horizon": "T3",
                "is_t3_rebound": is_reb_c,
                "portfolio_risk": evaluate_portfolio_risk(sym_c, nav_tab2),
                "roundtrip_cost_pct": ROUNDTRIP_COST_PCT,
                "model_version": MODEL_VERSION
            })
            sl_10, tp_10 = float(r["SL_Swing"]), float(r["TP_Swing"])
            rr_10 = round(max(tp_10 - pc_c, 0.0) / max(pc_c - sl_10, 10.0), 2)
            sim_10 = run_master_simulation({
                "symbol": sym_c,
                "sm_tradable": sm_ok_c,
                "sm_trading_status": sm_st_c,
                "sm_gap_reason": sm_gap_c,
                "sm_scope_allowed": sm_scope_ok_c,
                "data_status": r.get("Data_Status", "DATA_OK"),
                "data_timestamp": r.get("Data_Timestamp", now_log_ts[:10]),
                "market_status": cp_ex["status"],
                "market_scale": cp_ex["scale"],
                "market_high_vol": cp_ex.get("high_vol", False),
                "macro_status": macro_info["risk_level"],
                "macro_risk_score": macro_info.get("macro_risk_score", 0),
        "geopolitical_risk_score": macro_info.get("geopolitical_risk_score"),
        "geopolitical_risk_status": macro_info.get("geopolitical_risk_status", "UNVERIFIED_EVENTS"),
                "news_status": n_chk["status"],
                "news_risk_score": n_chk.get("news_risk_score"),
                "ai_status_t10": r.get("AI_Status_T10", "DISABLED"),
                "prediction": {"p10": r["AI_Prob_T10"] if r.get("AI_Status_T10") != "DISABLED" else None},
                "risk_metrics": {"curr_p": pc_c, "atr_val": float(r["ATR_Val"]), "sl_p": sl_10, "tp_p": tp_10, "rr_ratio": rr_10},
                "horizon": "T10",
                "is_t3_rebound": False,
                "portfolio_risk": evaluate_portfolio_risk(sym_c, nav_tab2),
                "roundtrip_cost_pct": ROUNDTRIP_COST_PCT,
                "model_version": MODEL_VERSION
            })
            sim_2 = run_master_simulation({
                "symbol": sym_c,
                "sm_tradable": sm_ok_c,
                "sm_trading_status": sm_st_c,
                "sm_gap_reason": sm_gap_c,
                "sm_scope_allowed": sm_scope_ok_c,
                "data_status": r.get("Data_Status", "DATA_OK"),
                "data_timestamp": r.get("Data_Timestamp", now_log_ts[:10]),
                "market_status": cp_ex["status"],
                "market_scale": cp_ex["scale"],
                "market_high_vol": cp_ex.get("high_vol", False),
                "macro_status": macro_info["risk_level"],
                "macro_risk_score": macro_info.get("macro_risk_score", 0),
        "geopolitical_risk_score": macro_info.get("geopolitical_risk_score"),
        "geopolitical_risk_status": macro_info.get("geopolitical_risk_status", "UNVERIFIED_EVENTS"),
                "news_status": n_chk["status"],
                "news_risk_score": n_chk.get("news_risk_score"),
                "ai_status_t2": r.get("AI_Status_T2", "DISABLED"),
                "prediction": {"p2": r["AI_Prob_T2"] if r.get("AI_Status_T2") != "DISABLED" else None},
                "risk_metrics": {"curr_p": pc_c, "atr_val": float(r["ATR_Val"]), "sl_p": sl_3, "tp_p": tp_3, "rr_ratio": rr_3},
                "horizon": "T2",
                "is_t3_rebound": False,
                "portfolio_risk": evaluate_portfolio_risk(sym_c, nav_tab2),
                "roundtrip_cost_pct": ROUNDTRIP_COST_PCT,
                "model_version": MODEL_VERSION
            })
            sim_map_t2[sym_c] = sim_2
            sim_map_t3[sym_c] = sim_3
            sim_map_t10[sym_c] = sim_10
            m_stat_t2_list.append(sim_2["status"])
            m_stat_t3_list.append(sim_3["status"])
            m_stat_t10_list.append(sim_10["status"])
            trace_t2_list.append(sim_2["decision_reason"])
            trace_t3_list.append(sim_3["decision_reason"])
            exp_r2 = float(sim_2.get("expected_ret_t2", 0.0))
            ret_score_2 = float(np.clip(((exp_r2 + 2.0) / 8.0) * 100.0, 0.0, 100.0))
            safety_score_2 = float(np.clip(100.0 - float(sim_2["probabilities"].get("mc_prob_loss_t2", 50.0)), 0.0, 100.0))
            mom_q_val = float(r.get("Mom_Quality", 0.0))
            t2_comp_score = round(0.35 * float(r.get("AI_Prob_T2", 0.0)) + 0.25 * ret_score_2 + 0.25 * mom_q_val + 0.15 * safety_score_2, 1)
            t2_comp_list.append(t2_comp_score)
            # V10.0.9.1: Record every verified model prediction for each independent horizon.
            # Do not condition ledger inclusion on realized/forward return or Gate approval.
            integrity_event = str(r.get("Integrity_Status", "UNKNOWN"))
            if integrity_event == "INTEGRITY_VERIFIED":
                horizon_specs = (
                    ("T2", r.get("AI_Prob_T2"), r.get("AI_Status_T2", "DISABLED"), sim_2),
                    ("T3", r.get("AI_Prob_T3"), r.get("AI_Status_T3", "DISABLED"), sim_3),
                    ("T10", r.get("AI_Prob_T10"), r.get("AI_Status_T10", "DISABLED"), sim_10),
                )
                for h_code, h_prob, h_ai_status, h_sim in horizon_specs:
                    h_prob_num = v109_num(h_prob)
                    if not np.isfinite(h_prob_num) or str(h_ai_status).upper() in ("DISABLED", "ERROR"):
                        continue
                    h_dedupe = v108_dedupe_key(
                        r.get("Data_Timestamp"), sym_c, h_code,
                        float(ROUNDTRIP_COST_PCT), MODEL_VERSION
                    )
                    if any(str(x.get("Dedupe_Key", "")) == h_dedupe for x in st.session_state.rejected_signals):
                        continue
                    h_pid = v108_create_prediction_id()
                    h_detail = (
                        f"AI_Prob_{h_code}: {h_prob_num:.1f}% | AI_Status: {h_ai_status} | "
                        f"Gate: {h_sim.get('status', 'UNKNOWN')} | "
                        f"Opportunity_Score: {v109_num(r.get('Opportunity_Score'), np.nan)} | "
                        f"Integrity: {integrity_event}"
                    )
                    st.session_state.rejected_signals.append({
                        **v108_prepare_ledger_record({
                            "key": h_pid, "Prediction_ID": h_pid, "Scan_ID": scan_id_now,
                            "Data_Timestamp": r.get("Data_Timestamp", ""),
                            "Mã CP": sym_c, "Khung": h_code,
                            "roundtrip_cost_pct": float(ROUNDTRIP_COST_PCT),
                            "Model_Version": MODEL_VERSION
                        }),
                        "Prediction_Timestamp": now_log_ts,
                        "Thời gian": now_log_ts,
                        "Data_Timestamp": r.get("Data_Timestamp", ""),
                        "Model_Version": MODEL_VERSION,
                        "AI_Probability": round(float(h_prob_num), 2),
                        "roundtrip_cost_pct": float(ROUNDTRIP_COST_PCT),
                        "Mã CP": sym_c,
                        "Khung": h_code,
                        "Trạng thái": h_sim.get("status", "UNKNOWN"),
                        "Giá lúc phát tín hiệu": float(pc_c),
                        "Mẫu hình gốc": h_detail,
                        "Lý do Master Engine từ chối": h_sim.get("decision_reason", ""),
                        "Evaluation_Date": f"PENDING_{h_code}",
                        "Realized_Return": "PENDING",
                        "Outcome": "PENDING"
                    })
        scan_id_v108 = f"SCAN_{(datetime.now(timezone.utc) + timedelta(hours=7)).strftime('%Y%m%d_%H%M%S')}"
        scan_ts_v108 = (datetime.now(timezone.utc) + timedelta(hours=7)).strftime("%Y-%m-%d %H:%M:%S")
        df_raw["Scan_ID"] = scan_id_v108
        df_raw["Scan_Timestamp"] = scan_ts_v108
        df_raw["Master Gate (T+2)"] = m_stat_t2_list
        df_raw["Master Gate (T+3)"] = m_stat_t3_list
        df_raw["Master Gate (T+10)"] = m_stat_t10_list
        df_raw["Decision Trace (T+3)"] = trace_t3_list
        df_raw["T2_Composite"] = t2_comp_list
        df_raw["Điểm DL"] = df_raw["Data_Score"].apply(lambda s: f"{int(s)}/100")
        # Breadth is explicitly scoped to the successfully scanned subset, never represented as full-market breadth.
        internal_strength = v108_market_internal_strength(df_raw)
        scan_scope_audit = {
            "Scan_ID": str(df_raw["Scan_ID"].iloc[0]) if len(df_raw) else "NO_SCAN_ID",
            "Scan_Timestamp": str(df_raw["Scan_Timestamp"].iloc[0]) if len(df_raw) else "N/A",
            "Selected_Universe": int(len(df_raw)),
            "Valid_OHLCV": int(len(df_raw)),
            "Integrity_Verified": int((df_raw.get("Integrity_Status", pd.Series(index=df_raw.index, dtype=str)) == "INTEGRITY_VERIFIED").sum()),
            "Top_Picks_Eligible_T2": int((df_raw.get("Master Gate (T+2)", pd.Series(index=df_raw.index, dtype=str)) == "APPROVED").sum())
        }
        st.caption(
            f"Scan audit: {scan_scope_audit['Scan_ID']} | "
            f"{scan_scope_audit['Scan_Timestamp']} | "
            f"Selected={scan_scope_audit['Selected_Universe']} | "
            f"Valid OHLCV={scan_scope_audit['Valid_OHLCV']} | "
            f"Integrity Verified={scan_scope_audit['Integrity_Verified']} | "
            f"T+2 Approved={scan_scope_audit['Top_Picks_Eligible_T2']}"
        )
        index_return_pct = pd.to_numeric(vn_compass.get("day_chg_pct"), errors="coerce")
        breadth_ma20 = internal_strength.get("pct_above_ma20")
        if breadth_ma20 is None or pd.isna(index_return_pct):
            index_breadth_divergence = "INSUFFICIENT_BREADTH_DATA"
        elif index_return_pct > 0 and breadth_ma20 < 50:
            index_breadth_divergence = "INDEX_UP_BREADTH_WEAK"
        elif index_return_pct < 0 and breadth_ma20 >= 50:
            index_breadth_divergence = "INDEX_DOWN_BREADTH_RESILIENT"
        else:
            index_breadth_divergence = "NO_CLEAR_DIVERGENCE"
        data_alerts = []
        if len(df_raw) and float(df_raw.get("Data_Score", pd.Series([100])).mean()) < 70:
            data_alerts.append("LOW_DATA_QUALITY_IN_SCANNED_UNIVERSE")
        if len(df_raw) and (df_raw.get("Integrity_Status", pd.Series(index=df_raw.index, dtype=str)) != "INTEGRITY_VERIFIED").any():
            data_alerts.append("SIGNAL_INTEGRITY_REJECTIONS_PRESENT")
        market_alerts = []
        if internal_strength.get("pct_above_ma20") is not None and internal_strength["pct_above_ma20"] < 30:
            market_alerts.append("WEAK_BREADTH_ABOVE_MA20")
        if internal_strength.get("advance_decline_ratio") is not None and internal_strength["advance_decline_ratio"] < 0.7:
            market_alerts.append("NEGATIVE_ADVANCE_DECLINE")
        if index_breadth_divergence in ("INDEX_UP_BREADTH_WEAK", "INDEX_DOWN_BREADTH_RESILIENT"):
            market_alerts.append(index_breadth_divergence)
        model_alerts = []
        if any(str(x).upper() in ("DRIFT", "DEGRADED", "DISABLED", "ERROR") for x in m_stat_t3_list):
            model_alerts.append("MASTER_OR_MODEL_DEGRADED_STATUS")
        alert_groups = v108_anomaly_alerts(data_alerts, market_alerts, model_alerts)
        st.markdown("### V10.0.8 — Market Internal Strength & Early Warning")
        st.caption(f"Độ rộng trên tập mã quét thành công ({internal_strength.get('valid_symbols', 0)} mã); không đại diện toàn sàn.")
        b1, b2, b3 = st.columns(3)
        b1.metric("% mã trên MA20", f"{internal_strength['pct_above_ma20']:.1f}%" if internal_strength.get("pct_above_ma20") is not None else "N/A")
        b2.metric("% mã trên MA50", f"{internal_strength['pct_above_ma50']:.1f}%" if internal_strength.get("pct_above_ma50") is not None else "N/A")
        b3.metric("Advance/Decline", f"{internal_strength['advance_decline_ratio']:.2f}" if internal_strength.get("advance_decline_ratio") is not None else "N/A")
        st.caption(f"VN-Index return: {index_return_pct:+.2f}% | Index/Breadth divergence: {index_breadth_divergence}")
        alert_descriptions = {
            "LOW_DATA_QUALITY_IN_SCANNED_UNIVERSE": ("Chất lượng dữ liệu thấp", "Điểm chất lượng dữ liệu trung bình của tập mã quét dưới 70/100."),
            "SIGNAL_INTEGRITY_REJECTIONS_PRESENT": ("Có tín hiệu bị loại do kiểm tra toàn vẹn", "Một hoặc nhiều mã không vượt qua kiểm tra timestamp / dữ liệu / nguy cơ look-ahead."),
            "WEAK_BREADTH_ABOVE_MA20": ("Độ rộng thị trường yếu", "Tỷ lệ mã trong tập quét nằm trên MA20 dưới 30%."),
            "NEGATIVE_ADVANCE_DECLINE": ("Số mã giảm áp đảo", "Tỷ lệ số mã tăng / giảm dưới 0,70."),
            "INDEX_UP_BREADTH_WEAK": ("VN-Index tăng nhưng độ rộng yếu", "Chỉ số tăng trong khi tỷ lệ mã trên MA20 dưới 50%."),
            "INDEX_DOWN_BREADTH_RESILIENT": ("VN-Index giảm nhưng độ rộng còn chống chịu", "Chỉ số giảm trong khi tỷ lệ mã trên MA20 vẫn từ 50% trở lên."),
            "MASTER_OR_MODEL_DEGRADED_STATUS": ("Master Gate hoặc mô hình suy giảm", "Có trạng thái DRIFT / DEGRADED / DISABLED / ERROR trong kết quả kiểm soát.")
        }
        with st.expander("Cảnh báo độc lập DATA / MARKET / MODEL", expanded=bool(data_alerts or market_alerts or model_alerts)):
            for group_name, group_label in (("DATA_ALERT", "DỮ LIỆU"), ("MARKET_ALERT", "THỊ TRƯỜNG"), ("MODEL_ALERT", "MÔ HÌNH")):
                codes = alert_groups[group_name]
                st.markdown(f"**{group_label}**")
                if not codes:
                    st.caption("Không có cảnh báo.")
                else:
                    for code in codes:
                        title, detail = alert_descriptions.get(code, (code.replace("_", " ").title(), "Chưa có mô tả chi tiết cho mã cảnh báo này."))
                        st.warning(f"**{title}** — {detail}")
                        st.caption(f"Mã kiểm toán: `{code}`")
        # V10.0.9: opportunity discovery is deliberately independent from Master Gate eligibility.
        st.markdown(f"## 🧭 {MODEL_VERSION} – Governed Reliability & OOS Integrity")
        opp_df_v109 = v109_opportunity_frame(df_raw)
        if not opp_df_v109.empty:
            st.markdown("### Độ phủ quét và quyết định")
            total_candidates = int(len(opp_df_v109))
            data_verified_n = int((opp_df_v109["Opportunity_Data_Status"] == "DATA_VERIFIED").sum())
            gate_eval_n = int(sum(opp_df_v109.get(f"Master Gate ({h})", pd.Series(index=opp_df_v109.index, dtype=object)).astype(str).ne("UNKNOWN").sum() for h in ("T+2", "T+3", "T+10")))
            rejected_n = int(sum(opp_df_v109.get(f"Master Gate ({h})", pd.Series(index=opp_df_v109.index, dtype=object)).astype(str).eq("REJECTED").sum() for h in ("T+2", "T+3", "T+10")))
            st.dataframe(pd.DataFrame([
                {"Tầng": "Danh sách mã đã đưa vào scan", "Số lượng": total_candidates},
                {"Tầng": "Có dữ liệu được xác minh", "Số lượng": data_verified_n},
                {"Tầng": "Đã có kết quả Gate theo horizon (tổng lượt)", "Số lượng": gate_eval_n},
                {"Tầng": "Bị Gate từ chối (tổng lượt) — xem theo từng horizon", "Số lượng": rejected_n},
            ]), use_container_width=True, hide_index=True)
            k1,k2,k3,k4 = st.columns(4)
            k1.metric("Cơ hội được phát hiện", int(len(opp_df_v109)))
            k2.metric("Dữ liệu đã xác minh", int((opp_df_v109["Opportunity_Data_Status"]=="DATA_VERIFIED").sum()))
            k3.metric("Bị Master Gate từ chối T+2", int((opp_df_v109["Opportunity_State_T+2"]=="GATE_REJECTED").sum()))
            k4.metric("Đủ điều kiện mô phỏng T+2", int((opp_df_v109["Opportunity_State_T+2"]=="ELIGIBLE_FOR_SIMULATION").sum()))
            st.caption("Opportunity Engine phát hiện độc lập với Master Gate. Mã bị từ chối vẫn được hiển thị để phân tích; mã chưa xác minh không được xếp hạng như cơ hội hợp lệ.")
            opp_show=opp_df_v109.copy()
            # Recommendation label sits immediately after ticker, as requested. It is a model classification, not a trade instruction.
            opp_show.insert(1,"Khuyến nghị mô phỏng",opp_show["Opportunity_Recommendation"])
            display_cols=[c for c in ["Mã CP","Khuyến nghị mô phỏng","Sàn","Ngành","Opportunity_Score","Opportunity_Prob","Opportunity_Data_Status","Opportunity_Lifecycle","Opportunity_State_T+2","Opportunity_State_T+3","Opportunity_State_T+10"] if c in opp_show.columns]
            st.dataframe(opp_show[display_cols].rename(columns={"Opportunity_Score":"Điểm cơ hội","Opportunity_Prob":"Xác suất AI tổng hợp (%)","Opportunity_Data_Status":"Trạng thái dữ liệu","Opportunity_Lifecycle":"Vòng đời","Opportunity_State_T+2":"T+2","Opportunity_State_T+3":"T+3","Opportunity_State_T+10":"T+10"}),use_container_width=True,hide_index=True)
            with st.expander("🔬 Mô phỏng V10.0.9 cho mã có dữ liệu đầu vào"):
                # Search and select from the full opportunity universe, not the first 30 rows.
                symbols_all = sorted(opp_df_v109["Mã CP"].astype(str).str.upper().dropna().unique().tolist())
                symbol_query = st.text_input("Tìm mã cổ phiếu HOSE/UPCoM", key="v109_symbol_search", placeholder="Nhập mã, ví dụ POW hoặc HAG")
                symbols_filtered = [x for x in symbols_all if symbol_query.strip().upper() in x] if symbol_query.strip() else symbols_all
                if not symbols_filtered:
                    st.warning("Không tìm thấy mã trong tập mã đã quét. Không tự thay bằng mã khác.")
                    symbols_filtered = ["__NO_MATCH__"]
                current_choice = st.session_state.get("v109_symbol")
                default_index = symbols_filtered.index(current_choice) if current_choice in symbols_filtered else 0
                selected = st.selectbox("Chọn mã để xem mô phỏng (toàn bộ mã đã quét)", symbols_filtered, index=default_index, key="v109_symbol")
                rr_match = opp_df_v109[opp_df_v109["Mã CP"].astype(str).str.upper() == str(selected).upper()]
                if rr_match.empty:
                    st.warning("Mã đã chọn không có trong snapshot scan hiện tại; vui lòng chạy scan lại. Không tự thay bằng mã khác.")
                    rr = pd.Series(dtype=object)
                else:
                    rr = rr_match.iloc[0]
                    if str(rr.get("Opportunity_Data_Status", "DATA_UNVERIFIED")) != "DATA_VERIFIED":
                        st.warning("Mã này chưa có dữ liệu đủ tin cậy để mô phỏng. Không tự chọn mã thay thế.")
                price=v109_num(rr.get("Giá hiện tại (đ)")); atr_abs=v109_num(rr.get("ATR_Val"))
                atr=(atr_abs/price*100.0) if np.isfinite(price) and price>0 and np.isfinite(atr_abs) else np.nan
                mc_rows=[]
                # Fetch stock news once per selected ticker, not once per horizon.
                selected_macro_risk = macro_info.get("macro_risk_score")
                selected_news_info = get_stock_news_sentiment(selected)
                selected_news_risk = selected_news_info.get("news_risk_score")
                for horizon,(prob_col,days) in V109_HORIZONS.items():
                    seed_hex=hashlib.sha256(f"{selected}|{horizon}|{rr.get('Data_Timestamp','')}".encode("utf-8")).hexdigest()[:8]
                    mc=v109_monte_carlo(price,atr,rr.get(prob_col),days,seed=int(seed_hex,16),paths=1000)
                    # Use canonical macro/news engines; these scores are not columns in df_raw.
                    tree=v109_scenario_tree(rr.get(prob_col), selected_macro_risk, selected_news_risk)
                    mc_rows.append({"Khung":horizon,"MC status":mc["status"],"P10 (%)":mc["p10"],"P50 (%)":mc["p50"],"P75 (%)":mc["p75"],"P90 (%)":mc["p90"],"Xác suất mô phỏng tăng (%)":mc["prob_up"],"Kịch bản BULL (%)":tree["bull"],"SIDEWAY (%)":tree["neutral"],"BEAR (%)":tree["bear"],"Macro_Risk_Score":selected_macro_risk,"News_Risk_Score":selected_news_risk,"News_Status":selected_news_info.get("status","NEWS_UNAVAILABLE")})
                st.dataframe(pd.DataFrame(mc_rows),use_container_width=True,hide_index=True)
                stress=v109_stress_test(price,atr)
                if stress.get("status")=="INSUFFICIENT_INPUT": st.info("Chưa đủ giá/ATR hợp lệ để chạy stress test.")
                else: st.caption(f"Stress test cơ học (không phải xác suất): -2%: {stress['shock_2pct']:,.0f}đ | -4%: {stress['shock_4pct']:,.0f}đ | -6%: {stress['shock_6pct']:,.0f}đ | ATR: {stress['atr_pct']:.2f}%")
                st.caption("Digital Market Twin bản đầu: ảnh chụp trạng thái của tập mã đã quét ở Scan_ID hiện tại; Cross-Market Simulation và bất định nguồn dữ liệu chỉ được kết luận khi có dữ liệu macro/liên thị trường có timestamp và provenance. Không có dữ liệu thì hiển thị thiếu, không tự tạo giá trị.")
        else:
            st.info("Chưa có dữ liệu quét để xây dựng Opportunity Intelligence.")

        def _pick_validated_top(df_cand: pd.DataFrame, sort_cols: list, sim_dict: dict, max_per_sector: int = 2, top_n: int = 5) -> list:
            df_cand = df_cand.copy()
            if "Integrity_Status" in df_cand.columns:
                df_cand = df_cand[df_cand["Integrity_Status"] == "INTEGRITY_VERIFIED"]
            # Strict Top 15% of the integrity-approved candidate universe.
            # N < 10 is intentionally empty; sector caps and simulator checks happen after ranking.
            if len(df_cand) < 10 or not sort_cols or "Mã CP" not in df_cand.columns:
                return []
            rank_frame = pd.DataFrame({
                "Score": pd.to_numeric(df_cand[sort_cols[0]], errors="coerce").fillna(-np.inf),
                "Mom_Quality": pd.to_numeric(df_cand.get("Mom_Quality", pd.Series(-np.inf, index=df_cand.index)), errors="coerce").fillna(-np.inf),
                "GTGD TB20 (Tỷ)": pd.to_numeric(df_cand.get("GTGD TB20 (Tỷ)", pd.Series(-np.inf, index=df_cand.index)), errors="coerce").fillna(-np.inf),
                "Symbol": df_cand["Mã CP"].astype(str).str.strip().str.upper()
            }, index=df_cand.index)
            ranked_top15 = v108_deterministic_top_k(
                rank_frame, score_col="Score", secondary_col="Mom_Quality",
                liquidity_col="GTGD TB20 (Tỷ)", symbol_col="Symbol",
                fraction=0.15, min_samples=10
            )
            if ranked_top15.empty:
                return []
            df_cand = df_cand.loc[ranked_top15.index]
            # Apply the same deterministic tie-break order used by the Top-15% selector.
            if "Mom_Quality" not in df_cand.columns:
                df_cand["Mom_Quality"] = -np.inf
            if "GTGD TB20 (Tỷ)" not in df_cand.columns:
                df_cand["GTGD TB20 (Tỷ)"] = -np.inf
            df_cand["_rank_symbol"] = df_cand["Mã CP"].astype(str).str.strip().str.upper()
            df_s = df_cand.sort_values(
                by=[sort_cols[0], "Mom_Quality", "GTGD TB20 (Tỷ)", "_rank_symbol"],
                ascending=[False, False, False, True], kind="mergesort"
            )
            picked, sec_cnt = list(), {}
            for _, r in df_s.iterrows():
                sec = str(r.get("Ngành", "Khác"))
                if sec != "Khác" and sec_cnt.get(sec, 0) >= max_per_sector:
                    continue
                sym_c = str(r.get("Mã CP", ""))
                sim_c = sim_dict.get(sym_c)
                if not sim_c or sim_c["status"] not in ["APPROVED", "WARNING"]:
                    continue
                picked.append((r, sim_c))
                sec_cnt[sec] = sec_cnt.get(sec, 0) + 1
                if len(picked) >= top_n:
                    break
            return picked
        cur_sm_map, cur_sm_meta = get_bulk_security_master()
        active_op_mode = cur_sm_meta.get("operating_mode", "SAFE_MODE") if isinstance(cur_sm_meta, dict) else "SAFE_MODE"
        allowed_scopes_top = cur_sm_meta.get("allowed_scopes", []) if isinstance(cur_sm_meta, dict) else []
        allow_top_picks = (active_op_mode in ("NORMAL", "DEGRADED")) and (len(allowed_scopes_top) > 0)
        # HANG 1: TOP 5 LUOT SONG NGAN HAN (CHI LAY MA DA QUA CONG APPROVED / WARNING VA XAC MINH SM)
        st.markdown("### ⚡ HÀNG 1: TOP CỔ PHIẾU LƯỚT SÓNG NGẮN HẠN (T+3 ĐẾN T+5 — Đã qua Master Simulation Engine)")
        cond_short = (
            (allow_top_picks) &
            (df_raw["SM_Tradable"] == True) &
            (df_raw.get("Integrity_Status", pd.Series("INTEGRITY_REJECTED", index=df_raw.index)) == "INTEGRITY_VERIFIED") &
            (df_raw["Sàn"].isin(allowed_scopes_top)) &
            (df_raw["Master Gate (T+3)"].isin(["APPROVED", "WARNING"])) &
            (df_raw["Is_Liquid"] == True) &
            (df_raw["Score_Short"] >= 68) &
            (
                (df_raw["Khuyến nghị"].str.contains("BÙNG NỔ|MUA ĐẸP") & (df_raw["Giá hiện tại (đ)"] <= df_raw["Max_Buy_Short"])) |
                (df_raw["Khuyến nghị"].str.contains("SĂN NHỊP HỒI"))
            )
        )
        picks_short_list = _pick_validated_top(df_raw[cond_short], ["Score_Short", "AI_Prob_T3", "NN_Net_K"], sim_map_t3, max_per_sector=2, top_n=5)
        if picks_short_list:
            scols = st.columns(len(picks_short_list))
            for idx, (pr, sim_s) in enumerate(picks_short_list):
                pc, psl, ptp = float(pr["Giá hiện tại (đ)"]), float(pr["Cắt lỗ (đ)"]), float(pr["Chốt lời (đ)"])
                eff_v = nav_tab2 * sim_s["scale"]
                sh = min((int((eff_v * 0.02)/max(pc - psl, 10.0)) // 100) * 100, (int(eff_v/pc) // 100) * 100) if eff_v > 0 else 0
                with scols[idx]:
                    tp_pct = ((ptp - pc) / pc) * 100
                    sl_pct = ((psl - pc) / pc) * 100
                    atr_v = max(float(pr["ATR_Val"]), 10.0)
                    trail_be = round_vn_tick(pc + 1.5 * atr_v, pr["Sàn"])
                    st.success(f"#{idx+1}. {pr['Mã CP']} ({pr['Sàn']}) | {pr['Ngành']} [{sim_s['status']}]\n\nĐiểm T+3: {pr['Score_Short']}/100đ ({pr['AI Xác suất T+3']})")
                    st.write(f"• Giá TT: {pc:,.0f}đ | Vol: {pr['Vol (%)']} | {pr['Khối ngoại (NN)']}")
                    st.write(f"• 🔮 Mô phỏng T+10: Kỳ vọng {sim_s['expected_return']:+.1f}% | Chạm TP trước: {sim_s['probabilities']['tp_first']}%")
                    max_b_disp = round_vn_tick(pc * 1.02, pr["Sàn"]) if "SĂN NHỊP HỒI" in str(pr["Khuyến nghị"]) else pr["Max_Buy_Short"]
                    st.write(f"• Giá mua tối đa: <= {max_b_disp:,.0f}đ | Cắt lỗ: <{psl:,.0f}đ ({sl_pct:.1f}%)")
                    st.write(f"• 🎯 Chốt lời: {ptp:,.0f}đ ({tp_pct:+.1f}%) | Hòa vốn: {trail_be:,.0f}đ")
                    st.write(f"• 💼 Đi vốn gợi ý: {sh:,} CP (~{(sh * pc)/1e6:,.1f}tr)" if sh > 0 else "• 💼 Đi vốn: 0 CP (Vượt 2% rủi ro)")
        else:
            st.info("Hiện chưa có mã nào vượt qua đầy đủ 9 bước kiểm soát của Master Simulation Engine để lướt sóng T+3 an toàn.")
        # HANG 2: TOP 5 SONG TRUNG HAN (CHI LAY MA DA QUA CONG APPROVED / WARNING VA XAC MINH SM)
        st.markdown("### 🏛️ HÀNG 2: TOP CỔ PHIẾU SÓNG TRUNG HẠN (3 Tuần – Vài Tháng | Đã qua Master Simulation Engine)")
        cond_swing = (
            (allow_top_picks) &
            (df_raw["SM_Tradable"] == True) &
            (df_raw.get("Integrity_Status", pd.Series("INTEGRITY_REJECTED", index=df_raw.index)) == "INTEGRITY_VERIFIED") &
            (df_raw["Sàn"].isin(allowed_scopes_top)) &
            (df_raw["Master Gate (T+10)"].isin(["APPROVED", "WARNING"])) &
            (df_raw["Is_Liquid"] == True) &
            (df_raw["Score_Swing"] >= 65) &
            (~df_raw["Khuyến nghị"].str.contains("BẪY GIÁ|CẢNH BÁO BÁN|PHÂN KỲ ÂM|QUA ĐIỂM MUA|ĐỨNG NGOÀI"))
        )
        picks_swing_list = _pick_validated_top(df_raw[cond_swing], ["Score_Swing", "AI_Prob_T10", "NN_Net_K"], sim_map_t10, max_per_sector=2, top_n=5)
        if picks_swing_list:
            wcols = st.columns(len(picks_swing_list))
            for idx, (pr, sim_w) in enumerate(picks_swing_list):
                pc, psl_w, ptp_w = float(pr["Giá hiện tại (đ)"]), float(pr["SL_Swing"]), float(pr["TP_Swing"])
                eff_v = nav_tab2 * sim_w["scale"]
                sh_w = min((int((eff_v * 0.02)/max(pc - psl_w, 10.0)) // 100) * 100, (int(eff_v/pc) // 100) * 100) if eff_v > 0 else 0
                roe_txt = f"ROE {pr['ROE']}%" if pd.notna(pr['ROE']) else "Cơ bản ổn"
                with wcols[idx]:
                    tp_pct_w = ((ptp_w - pc) / pc) * 100
                    sl_pct_w = ((psl_w - pc) / pc) * 100
                    st.info(f"#{idx+1}. {pr['Mã CP']} ({pr['Sàn']}) | {pr['Ngành']} [{sim_w['status']}]\n\nĐiểm Trung hạn: {pr['Score_Swing']}/100đ ({pr['SEPA / VCP']})")
                    st.write(f"• Giá TT: {pc:,.0f}đ | {roe_txt} | RS20: {pr['RS (20P)']}")
                    st.write(f"• 🔮 Mô phỏng T+10: Kỳ vọng {sim_w['expected_return']:+.1f}% | Chạm TP trước: {sim_w['probabilities']['tp_first']}%")
                    st.write(f"• Vùng gom nền: {pr['Vùng mua (đ)']}đ | Cắt lỗ ĐC: <{psl_w:,.0f}đ ({sl_pct_w:.1f}%)")
                    st.write(f"• 🎯 Mục tiêu sóng lớn: {ptp_w:,.0f}đ ({tp_pct_w:+.1f}%)")
                    st.write(f"• 💼 Đi vốn gợi ý: {sh_w:,} CP (~{(sh_w * pc)/1e6:,.1f}tr)" if sh_w > 0 else "• 💼 Đi vốn: 0 CP (Vượt 2% rủi ro)")
        else:
            st.info("Chưa có cổ phiếu nào vượt qua đầy đủ 9 bước kiểm soát của Master Simulation Engine để nắm giữ trung hạn.")
        # HANG 3: AI DU BAO CO PHIEU TANG TIEP TAI PHIEN CHIEU T+2 (XEP HANG THEO T2_COMPOSITE SAU KHI QUA MASTER GATE)
        st.markdown(f"### 🔥 HÀNG 3: AI DỰ BÁO CỔ PHIẾU TĂNG TIẾP (Phiên chiều T+2 | Chi phí {ROUNDTRIP_COST_PCT:.2f}% — Đã qua Master Gate)")
        missing_mom_df = df_raw[(df_raw["Is_Liquid"] == True) & (df_raw["Ret_2D"] > 0.0) & (df_raw["Mom_Flag"] != "OK")]
        cond_t2_cont = (
            (allow_top_picks) &
            (df_raw["SM_Tradable"] == True) &
            (df_raw.get("Integrity_Status", pd.Series("INTEGRITY_REJECTED", index=df_raw.index)) == "INTEGRITY_VERIFIED") &
            (df_raw["Sàn"].isin(allowed_scopes_top)) &
            (df_raw["Master Gate (T+2)"].isin(["APPROVED", "WARNING"])) &
            (df_raw["Is_Liquid"] == True) &
            (df_raw["Ret_2D"] > 0.0) &
            (df_raw["Mom_Flag"] == "OK") &
            (df_raw["AI_Prob_T2"] >= 50.0)
        )
        picks_t2_list = _pick_validated_top(df_raw[cond_t2_cont], ["T2_Composite", "AI_Prob_T2", "Ret_2D"], sim_map_t2, max_per_sector=2, top_n=5)
        # Independent audit of actual displayed pick membership against each horizon's Master Gate.
        _picked_symbols = {
            "T2": {str(item[0].get("Mã CP", "")).upper() for item in picks_t2_list},
            "T3": {str(item[0].get("Mã CP", "")).upper() for item in picks_short_list},
            "T10": {str(item[0].get("Mã CP", "")).upper() for item in picks_swing_list},
        }
        _audit_frame = df_raw.copy()
        for _h in ("T2", "T3", "T10"):
            _audit_frame[f"In_Picks_{_h}"] = _audit_frame["Mã CP"].astype(str).str.upper().isin(_picked_symbols[_h])
        _audit_rows = []
        for _, _audit_row in _audit_frame.iterrows():
            _audit_rows.append({
                "Master Gate (T+2)": _audit_row.get("Master Gate (T+2)"),
                "Master Gate (T+3)": _audit_row.get("Master Gate (T+3)"),
                "Master Gate (T+10)": _audit_row.get("Master Gate (T+10)"),
                "AI_Prob_T2": _audit_row.get("AI_Prob_T2"),
                "AI_Prob_T3": _audit_row.get("AI_Prob_T3"),
                "AI_Prob_T10": _audit_row.get("AI_Prob_T10"),
                "In_Picks_T2": _audit_row.get("In_Picks_T2", False),
                "In_Picks_T3": _audit_row.get("In_Picks_T3", False),
                "In_Picks_T10": _audit_row.get("In_Picks_T10", False),
            })
        _decision_audit_result = v10_decision_audit(_audit_rows)
        if _decision_audit_result["status"] == "FAIL":
            st.error(f"🚨 Decision Audit phát hiện GATE_LEAK: {_decision_audit_result['findings']}")
        else:
            st.caption(f"Decision Audit: {_decision_audit_result['status']} | rows={_decision_audit_result['rows_audited']} | picks T+2/T+3/T+10={len(_picked_symbols['T2'])}/{len(_picked_symbols['T3'])}/{len(_picked_symbols['T10'])}")
        blocked_t2_df = df_raw[(df_raw["Is_Liquid"] == True) & (df_raw["Ret_2D"] > 0.0) & (~df_raw["Master Gate (T+2)"].isin(["APPROVED", "WARNING"]))]
        if len(missing_mom_df) > 0:
            st.caption(f"⚠️ **Kiểm soát dữ liệu động lượng:** Đã loại **{len(missing_mom_df)} mã** tăng 2 phiên khỏi xếp hạng Hàng 3 do thiếu đầu vào động lượng (`MISSING_MOM_INPUT`): {', '.join(missing_mom_df['Mã CP'].tolist())}")
        if picks_t2_list:
            stcols = st.columns(len(picks_t2_list))
            for idx, (sr, sim_s2) in enumerate(picks_t2_list):
                sym_s2 = str(sr["Mã CP"])
                pc_s2, psl_s2, ptp_s2 = float(sr["Giá hiện tại (đ)"]), float(sr["Cắt lỗ (đ)"]), float(sr["Chốt lời (đ)"])
                gate_st2 = sim_s2["status"]
                eff_v2 = nav_tab2 * sim_s2["scale"]
                sh_s2 = min((int((eff_v2 * 0.02)/max(pc_s2 - psl_s2, 10.0)) // 100) * 100, (int(eff_v2/pc_s2) // 100) * 100) if eff_v2 > 0 else 0
                with stcols[idx]:
                    st.success(f"#{idx+1}. {sym_s2} ({sr['Sàn']}) | Gate: [{gate_st2}] | Comp: {sr['T2_Composite']}/100\n\nGiá TT: {pc_s2:,.0f}đ | Biến động 2P: {sr['Biến động 2P']} | MomQ: {sr['Mom_Quality']}/100")
                    st.write(f"• 🤖 AI Prob T+2: {sr['AI_Prob_T2']:.1f}% | MC Up/Loss: {sim_s2['probabilities']['mc_prob_up_t2']:.1f}% / {sim_s2['probabilities']['mc_prob_loss_t2']:.1f}%")
                    st.write(f"• 💰 Expected Return T+2: {sim_s2['expected_ret_t2']:+.2f}% | Risk Range: {sim_s2['risk_range_t2']}")
                    st.write(f"• 🛡️ Data Score: {sr['Điểm DL']} | Cắt lỗ: <{psl_s2:,.0f}đ | Chốt lời: {ptp_s2:,.0f}đ")
                    st.caption(f"📋 Decision Reason: {sim_s2['decision_reason']}")
                    if sh_s2 > 0:
                        st.write(f"• ✅ Đi vốn T+2: MUA {sh_s2:,} CP (~{(sh_s2 * pc_s2)/1e6:,.1f}tr)")
                    else:
                        st.write("• 💼 Đi vốn: 0 CP (Vượt 2% rủi ro)")
        else:
            st.info("Hiện chưa có cổ phiếu tăng 2 phiên nào vượt qua được bộ lọc rủi ro T+2 của Master Simulation Gate.")
        if not blocked_t2_df.empty:
            blk_syms = [f"{r['Mã CP']} (2P: {r['Biến động 2P']} | AI T+2: {r['AI_Prob_T2']:.0f}% | MomQ: {r['Mom_Quality']:.0f})" for _, r in blocked_t2_df.sort_values(by=["T2_Composite", "AI_Prob_T2"], ascending=False).head(8).iterrows()]
            st.caption(f"🚫 Danh sách theo dõi ứng viên tăng 2 phiên (Không thuộc Top Picks — Đã bị Master Gate T+2 chặn): {', '.join(blk_syms)}")
        st.markdown("### 📋 Bảng Tra Cứu Toàn Thị Trường (Bao gồm cả mã APPROVED, WARNING & REJECTED)")
        df_res = df_raw.sort_values(by=["Alpha (100đ)", "Điểm Số", "GTGD TB20 (Tỷ)"], ascending=[False, False, False])
        # Attach V10.0.9 opportunity classification by ticker before display/CSV projection.
        if not opp_df_v109.empty and "Mã CP" in df_res.columns:
            _opp_rec_map = (
                opp_df_v109.drop_duplicates(subset=["Mã CP"], keep="first")
                .set_index("Mã CP")["Opportunity_Recommendation"]
            )
            df_res["Opportunity_Recommendation"] = df_res["Mã CP"].map(_opp_rec_map)
        # Liquidity is not a hard universe filter in Candidate-6.
        if only_good_bt: df_res = df_res[df_res["Is_BT_Good"] == True]
        if che_do_loc:
            for dk in che_do_loc:
                if "Tăng 3+" in dk: df_res = df_res[df_res["Win_Streak"] >= 3]
                elif "MUA ĐẸP" in dk: df_res = df_res[df_res["Khuyến nghị"].str.contains("BÙNG NỔ|MUA ĐẸP")]
                elif "SĂN NHỊP HỒI" in dk: df_res = df_res[df_res["Khuyến nghị"].str.contains("SĂN NHỊP HỒI")]
                elif "TẠO NỀN ĐÁY" in dk: df_res = df_res[df_res["SEPA / VCP"].str.contains("TẠO NỀN ĐÁY")]
                elif "ĐỘI LÁI" in dk: df_res = df_res[df_res["Radar Đội Lái"].str.contains("GOM HÀNG|SPRING|ĐẨY GIÁ|THU GOM")]
                elif "KHỐI NGOẠI" in dk: df_res = df_res[df_res["NN_Net_K"] > 0]
                elif "SEPA" in dk: df_res = df_res[df_res["SEPA / VCP"].str.contains("SEPA|VCP")]
                elif "BÁN" in dk: df_res = df_res[df_res["Khuyến nghị"].str.contains("CẢNH BÁO BÁN|BẪY GIÁ|PHÂN KỲ ÂM")]
        df_res = df_res.drop(columns=["Điểm Số", "Is_BT_Good", "Is_Liquid", "Day_Chg", "Vol_Num", "NN_Net_K", "Avg_Hold", "ATR_Val", "Score_Short", "Score_Swing", "AI_Prob_T2", "AI_Prob_T3", "AI_Prob_T10", "AI_OK", "ROE", "Max_Buy_Short", "SL_Swing", "TP_Swing", "Is_SEPA", "Data_Status", "Data_Score", "Data_Timestamp", "AI_Status_T2", "AI_Status_T3", "AI_Status_T10", "Win_Streak", "Streak_Gain", "Streak_Range", "Ret_2D", "Biến động 2P", "Master Gate (T+2)", "Mom_Quality", "Mom_Flag", "T2_Composite", "SM_Tradable", "SM_Trading_Status", "SM_Gap_Reason", "SM_Source", "SM_Verification_Level"], errors="ignore")
        df_res["Scan_ID"] = scan_id_now
        df_res = df_res.rename(columns={"Khuyến nghị": "Mẫu hình Kỹ thuật (Chưa qua Gate)"})
        if "Opportunity_Recommendation" in df_res.columns and "Mã CP" in df_res.columns:
            df_res.insert(1, "Khuyến nghị (Mô phỏng V10.0.9)", df_res["Opportunity_Recommendation"])
        st.dataframe(df_res, use_container_width=True, hide_index=True)
        csv_scan = df_res.to_csv(index=False).encode('utf-8-sig')
        st.download_button("📥 Tải Bảng Xếp Hạng Cổ Phiếu về máy (CSV)", data=csv_scan, file_name=f"top_co_phieu_alpha_{scan_id_now}.csv", mime="text/csv")
with tab3:
    st.subheader("📝 Paper Trading & Event Ledger (R5: Legacy OPEN/CLOSED + State-Machine Audit)")
    st.info("R5 giữ nguyên các bản ghi OPEN/CLOSED cũ để bảo toàn sổ lệnh. State machine CREATED/PENDING/PARTIAL_FILL/FILLED/CLOSED/CANCELLED được kiểm thử ở Core; chuyển đổi UI/Journal cần migration có kiểm soát trước khi bật ghi trạng thái mới.")
    j_stat_now = st.session_state.get("journal_status", "OK")
    j_msg_now = st.session_state.get("journal_msg", "")
    l_stat_now = st.session_state.get("ledger_status", "SYNCED")
    l_msg_now = st.session_state.get("ledger_msg", "")
    if j_stat_now == "ERROR":
        st.error(f"🚨 {j_msg_now}")
    elif j_stat_now in ["EMPTY", "MISSING_TOKEN"] and j_msg_now:
        st.info(f"ℹ️ {j_msg_now}")
    st.caption(f"🔗 **Trạng thái đồng bộ Event Ledger GitHub:** `{l_stat_now}` — {l_msg_now}")
    nav_c1, nav_c2 = st.columns(2)
    nav_paper_init = nav_c1.number_input("💼 Vốn gốc ban đầu (VNĐ):", min_value=1000000, value=100000000, step=1000000, format="%d", key="nav_paper_init")
    cash_adj_vnd = nav_c2.number_input("💵 Điều chỉnh Tiền mặt / Nạp-Rút / Cổ tức (VNĐ):", value=0, step=500000, format="%d", key="cash_adj_vnd", help="Nhập số dương (+) nếu nạp thêm vốn hoặc nhận cổ tức tiền mặt; nhập số âm (-) nếu rút tiền hoặc trừ phí ngoài.")
    # Tinh truoc Tien mat kha dung (Cash Available) de kiem soat suc mua khi khop lenh moi
    pre_cash_used, pre_realized = 0.0, 0.0
    for it_pre in st.session_state.nhat_ky_lenh:
        mc_p = str(it_pre.get("Mã CP", "")).upper().strip()
        gv_p = float(it_pre.get("Giá vào (đ)", 0) or 0)
        sh_p = int(it_pre.get("Khối lượng", 1000) or 1000)
        if not mc_p or gv_p <= 0:
            continue
        frozen_cost = it_pre.get("roundtrip_cost_pct")
        if frozen_cost in (None, "") or pd.isna(frozen_cost):
            # Legacy rows lack immutable cost provenance; do not silently rewrite them using today's setting.
            st.session_state.setdefault("paper_legacy_cost_warning", True)
            continue
        try:
            frozen_cost = float(str(frozen_cost).replace("%", ""))
        except (TypeError, ValueError):
            st.session_state.setdefault("paper_legacy_cost_warning", True)
            continue
        if not (0.0 <= frozen_cost <= 5.0):
            st.session_state.setdefault("paper_legacy_cost_warning", True)
            continue
        entry_rate = float(it_pre.get("Entry_Cost_Pct", frozen_cost / 2.0) or 0.0) / 100.0
        exit_rate = float(it_pre.get("Exit_Cost_Pct", frozen_cost / 2.0) or 0.0) / 100.0
        b_cost_p = gv_p * sh_p  # Entry price already includes the entry-side execution proxy.
        gdt_p = float(it_pre.get("Giá đóng tay (đ)", 0) or 0)
        if gdt_p > 0:
            pre_realized += (gdt_p * sh_p * (1.0 - exit_rate)) - b_cost_p
        elif str(it_pre.get("Vòng đời", "OPEN")) == "CLOSED":
            pre_realized += (gv_p * sh_p * (1.0 - exit_rate)) - b_cost_p
        else:
            pre_cash_used += b_cost_p
    curr_cash_avail = max(float(nav_paper_init) + float(cash_adj_vnd) + pre_realized - pre_cash_used, 0.0)
    if st.session_state.get("paper_legacy_cost_warning"):
        st.warning("Một số lệnh Paper Trading cũ thiếu roundtrip_cost_pct bất biến hoặc dữ liệu phí không hợp lệ; các dòng này chưa được cộng vào phép tính tiền để tránh tự áp phí hiện tại ngược về lịch sử. Hãy rà soát/chuẩn hóa ledger trước khi dùng số dư làm căn cứ.")
    with st.form("form_them_ma"):
        fc1, fc2, fc3, fc4, fc5, fc6 = st.columns((1.1, 1.1, 1.2, 1.2, 1.2, 1.8))
        ma_luu = fc1.text_input("Mã CP:", placeholder="VD: POW, HAG").upper().strip()
        kl_mua = fc2.number_input("Số lượng (lô 100):", min_value=100, value=1000, step=100)
        g_vao_t = fc3.number_input("Giá vào (0=Tự lấy):", min_value=0, value=0, step=50)
        c_lo_t = fc4.number_input("Cắt lỗ (0=Tự tính):", min_value=0, value=0, step=50)
        c_loi_t = fc5.number_input("Chốt lời (0=Tự tính):", min_value=0, value=0, step=50)
        ghi_chu = fc6.text_input("Ghi chú:", value="Điểm mua chuẩn R:R >= 1.5")
        sub_luu = fc6.form_submit_button("➕ Khớp lệnh Paper Trade", type="primary")
    if sub_luu and ma_luu: 
        raw_info_ma = scan_single_stock(ma_luu, min_liq_bil=0.0, iboard_data=iboard_dict, market_regime=vn_compass["status"]) 
        info_ma = raw_info_ma if (isinstance(raw_info_ma, dict) and raw_info_ma.get("__sec_bucket__") == "Valid_OHLCV_Symbols") else None 
        now_str = (datetime.now(timezone.utc) + timedelta(hours=7)).strftime('%Y-%m-%d')
        now_ts_ev = (datetime.now(timezone.utc) + timedelta(hours=7)).strftime('%Y-%m-%d %H:%M')
        if info_ma or g_vao_t > 0:
            ex_ma = info_ma["Sàn"] if info_ma else "HOSE"
            raw_gv = float(g_vao_t) if g_vao_t > 0 else float(info_ma["Giá hiện tại (đ)"])
            # Freeze the selected roundtrip cost into the paper-trade execution proxy.
            # Half is charged on entry and half on exit; no separate hidden 0.15% surcharge.
            side_cost_rate = max(0.0, float(ROUNDTRIP_COST_PCT)) / 200.0
            gv = round_vn_tick(raw_gv * (1.0 + side_cost_rate), ex_ma)
            max_liq_shares = int(((float(info_ma["GTGD TB20 (Tỷ)"]) * 1e9 * 0.05) / max(gv, 1.0)) // 100) * 100 if info_ma else kl_mua
            max_cash_shares = int((curr_cash_avail / max(gv, 1.0)) // 100) * 100
            if max_cash_shares < 100:
                st.error(f"⛔ TỪ CHỐI KHỚP LỆNH (REJECTED): Tiền mặt khả dụng ({curr_cash_avail:,.0f} đ) không đủ mua tối thiểu 100 CP {ma_luu} giá {gv:,.0f} đ!")
            else:
                final_shares = max(100, min(int(kl_mua // 100) * 100, max(max_liq_shares, 100), max_cash_shares))
                cl = float(c_lo_t) if c_lo_t > 0 else (float(info_ma["Cắt lỗ (đ)"]) if info_ma else round_vn_tick(gv * 0.93, ex_ma))
                cloi = float(c_loi_t) if c_loi_t > 0 else (float(info_ma["Chốt lời (đ)"]) if info_ma else round_vn_tick(gv * 1.10, ex_ma))
                st.session_state.nhat_ky_lenh.append({
                    "Ngày vào": now_str, "Mã CP": ma_luu, "Vòng đời": "OPEN", "State": "FILLED", "Filled_Quantity": final_shares, "Open_Quantity": final_shares, "Transition_History": [{"from": "CREATED", "to": "PENDING", "action": "SUBMIT", "at": now_ts_ev}, {"from": "PENDING", "to": "FILLED", "action": "FILL", "at": now_ts_ev, "quantity": final_shares, "price": round(gv, 0)}],
                    "Khối lượng": final_shares, "Giá vào (đ)": round(gv, 0),
                    "Cắt lỗ (đ)": round(cl, 0), "Chốt lời (đ)": round(cloi, 0),
                    "Giá đóng tay (đ)": 0.0, "Ngày đóng": "", "Ghi chú": ghi_chu,
                    "roundtrip_cost_pct": float(ROUNDTRIP_COST_PCT),
                    "Entry_Cost_Pct": float(ROUNDTRIP_COST_PCT) / 2.0,
                    "Exit_Cost_Pct": float(ROUNDTRIP_COST_PCT) / 2.0
                })
                save_journal_to_github(st.session_state.nhat_ky_lenh)
                st.session_state.event_ledger.append({"key": f"FILL_{now_ts_ev}_{ma_luu}", "Thời gian": now_ts_ev, "Loại sự kiện": "ORDER_FILLED", "Mã CP": ma_luu, "Khung": "T3", "Giá": round(gv, 0), "Chi tiết": f"Khớp {final_shares:,} CP | SL {cl:,.0f} | TP {cloi:,.0f} | {ghi_chu}"})
                save_event_ledger_to_github(st.session_state.event_ledger)
                st.success(f"✅ FILLED -> OPEN: Đã khớp {final_shares:,} CP {ma_luu} giá {gv:,.0f}đ (chi phí vào lệnh theo cấu hình {ROUNDTRIP_COST_PCT:.2f}%, sức mua còn {curr_cash_avail - final_shares*gv:,.0f} đ)!")
                st.rerun()
    if st.session_state.nhat_ky_lenh:
        # R9: normalize every journal row into the six-state paper lifecycle; preserve legacy provenance.
        _normalized_orders = []
        for _raw_order in st.session_state.nhat_ky_lenh:
            _normalized_orders.append(v10_normalize_paper_order(_raw_order))
        st.session_state.nhat_ky_lenh = _normalized_orders

        # R10: explicit six-state lifecycle controls, with append-only transition history.
        st.markdown("#### 🔁 Điều khiển State Machine Paper Trading")
        _orders_now = st.session_state.nhat_ky_lenh
        _order_labels = [f"{i+1}. {o.get('Mã CP', '?')} — {o.get('State', 'LEGACY')} — {o.get('Trade_ID', o.get('TradeID', i))}" for i, o in enumerate(_orders_now)]
        _sel_col, _act_col, _qty_col, _px_col, _go_col = st.columns([2.4, 1.2, 1.0, 1.2, 1.0])
        _selected_label = _sel_col.selectbox("Lệnh", _order_labels, key="r10_paper_order_select")
        _selected_idx = _order_labels.index(_selected_label)
        _selected_order = _orders_now[_selected_idx]
        _state_now = str(_selected_order.get("State", "CREATED")).upper()
        _actions_by_state = {
            "CREATED": ["SUBMIT", "CANCEL"],
            "PENDING": ["PARTIAL_FILL", "FILL", "CANCEL"],
            "PARTIAL_FILL": ["PARTIAL_FILL", "FILL", "CANCEL"],
            "FILLED": ["CLOSE"],
            "CLOSED": [], "CANCELLED": []
        }
        _allowed_actions = _actions_by_state.get(_state_now, [])
        _paper_action = _act_col.selectbox("Thao tác", _allowed_actions or ["KHÔNG CÓ THAO TÁC"], key="r10_paper_action")
        _paper_qty = _qty_col.number_input("SL khớp/đóng", min_value=0, value=0, step=100, key="r10_paper_qty")
        _paper_price = _px_col.number_input("Giá thực hiện", min_value=0.0, value=0.0, step=50.0, key="r10_paper_price")
        if _go_col.button("Cập nhật", key="r10_paper_transition", disabled=not _allowed_actions):
            try:
                _transitioned = v10_paper_order_transition(
                    _selected_order, _paper_action,
                    quantity=(_paper_qty if _paper_action in {"PARTIAL_FILL", "FILL"} and _paper_qty > 0 else None),
                    price=(_paper_price if _paper_price > 0 else None)
                )
                _orders_now[_selected_idx] = _transitioned
                # Preserve the legacy OPEN/CLOSED field for old readers.
                _transitioned["Vòng đời"] = "CLOSED" if _transitioned.get("State") in {"CLOSED", "CANCELLED"} else "OPEN"
                _transitioned["Giá đóng tay (đ)"] = _paper_price if _paper_action == "CLOSE" and _paper_price > 0 else _transitioned.get("Giá đóng tay (đ)", 0)
                if _paper_action == "CLOSE":
                    _transitioned["Ngày đóng"] = datetime.now().strftime("%Y-%m-%d")
                st.session_state.nhat_ky_lenh = _orders_now
                _event = {"key": f"STATE_{_transitioned.get('Trade_ID', _selected_idx)}_{datetime.now().isoformat()}",
                          "Thời gian": datetime.now().isoformat(), "Loại sự kiện": "ORDER_STATE_TRANSITION",
                          "Mã CP": _transitioned.get("Mã CP", ""), "State": _transitioned.get("State"),
                          "Action": _paper_action, "Chi tiết": json.dumps(_transitioned.get("Transition_History", [])[-1], ensure_ascii=False)}
                st.session_state.event_ledger.append(_event)
                if save_journal_to_github(st.session_state.nhat_ky_lenh):
                    save_event_ledger_to_github(st.session_state.event_ledger)
                    st.success(f"Đã chuyển lệnh sang {_transitioned.get('State')}.")
                else:
                    st.error("Không lưu được Journal lên GitHub; dữ liệu phiên được giữ lại.")
                st.rerun()
            except Exception as _paper_exc:
                st.error(f"Không thể chuyển trạng thái: {_paper_exc}")

        # NAV audit uses explicit current marks; missing marks remain INCOMPLETE.
        _price_map = {}
        for _o in _orders_now:
            _sym = str(_o.get("Mã CP", "")).upper().strip()
            _mark = _o.get("Giá đóng tay (đ)") or _o.get("Giá vào (đ)")
            try:
                if _sym and float(_mark or 0) > 0:
                    _price_map[_sym] = float(_mark)
            except Exception:
                pass
        _cash_for_audit = float(curr_cash_avail)
        _nav_audit_r10 = v10_paper_nav_audit(_cash_for_audit, _orders_now, _price_map, initial_cash=nav_paper_init)
        if _nav_audit_r10.get("status") == "PASS":
            st.success(f"NAV Audit: PASS — NAV đánh dấu theo giá có sẵn: {_nav_audit_r10.get('nav', 0):,.0f} VNĐ")
        else:
            st.warning(f"NAV Audit: INCOMPLETE — thiếu giá: {_nav_audit_r10.get('missing_prices', [])}")

        df_edit = pd.DataFrame(st.session_state.nhat_ky_lenh)
        if "Khối lượng" not in df_edit.columns:
            df_edit["Khối lượng"] = 100
        df_edit["Khối lượng"] = pd.to_numeric(df_edit["Khối lượng"], errors="coerce").fillna(100).astype(int)
        if "roundtrip_cost_pct" not in df_edit.columns:
            df_edit["roundtrip_cost_pct"] = np.nan
        st.caption("Lệnh Legacy thiếu phí không được tự gán phí hiện tại. Chỉ nhập phí khi có căn cứ hoặc xác nhận giả định; mọi thay đổi được ghi vào Event Ledger.")
        legacy_cost_reason = st.text_input("Lý do/căn cứ chuẩn hóa phí Legacy (nếu có chỉnh sửa)", key="legacy_cost_reason", placeholder="Ví dụ: đối chiếu biểu phí môi giới tại ngày giao dịch")
        pref_cols = [c for c in ["Ngày vào", "Mã CP", "Khối lượng", "Giá vào (đ)", "Cắt lỗ (đ)", "Chốt lời (đ)", "Giá đóng tay (đ)", "Ngày đóng", "Vòng đời", "State", "Filled_Quantity", "Open_Quantity", "roundtrip_cost_pct", "Ghi chú"] if c in df_edit.columns]
        other_cols = [c for c in df_edit.columns if c not in pref_cols]
        df_edit = df_edit[pref_cols + other_cols]
        edited_df = st.data_editor(
            df_edit,
            num_rows="dynamic",
            use_container_width=True,
            column_config={
                "Khối lượng": st.column_config.NumberColumn("Khối lượng (CP)", min_value=100, step=100, format="%d"),
                "Giá vào (đ)": st.column_config.NumberColumn("Giá vào (đ)", min_value=0, step=50, format="%d"),
                "Cắt lỗ (đ)": st.column_config.NumberColumn("Cắt lỗ (đ)", min_value=0, step=50, format="%d"),
                "Chốt lời (đ)": st.column_config.NumberColumn("Chốt lời (đ)", min_value=0, step=50, format="%d"),
                "Giá đóng tay (đ)": st.column_config.NumberColumn("Giá đóng tay (đ)", min_value=0, step=50, format="%d"),
                "roundtrip_cost_pct": st.column_config.NumberColumn("Phí khứ hồi (%) — cần xác minh với lệnh Legacy", min_value=0.0, max_value=5.0, step=0.05, format="%.2f")
            },
            key="editor_nk"
        )
        btn_c1, btn_c2, btn_c3 = st.columns((1.5, 2.2, 1.3))
        if btn_c1.button("💾 Lưu & Cập nhật Sổ cái", use_container_width=True):
            new_records = edited_df.to_dict('records')
            old_records = st.session_state.nhat_ky_lenh
            for idx, new_row in enumerate(new_records):
                old_row = old_records[idx] if idx < len(old_records) else {}
                old_cost, new_cost = old_row.get("roundtrip_cost_pct"), new_row.get("roundtrip_cost_pct")
                old_missing = old_cost in (None, "") or pd.isna(old_cost)
                new_missing = new_cost in (None, "") or pd.isna(new_cost)
                if old_missing != new_missing or (not old_missing and not new_missing and str(old_cost) != str(new_cost)):
                    st.session_state.event_ledger.append({
                        "key": f"COST_AUDIT_{uuid.uuid4()}", "Thời gian": (datetime.now(timezone.utc) + timedelta(hours=7)).isoformat(timespec="seconds"),
                        "Loại sự kiện": "PAPER_COST_LEGACY_NORMALIZED", "Mã CP": new_row.get("Mã CP", ""),
                        "roundtrip_cost_pct_old": "MISSING" if old_missing else old_cost,
                        "roundtrip_cost_pct_new": "MISSING" if new_missing else new_cost,
                        "Chi tiết": f"Người dùng chỉnh sửa phí trong Paper Trading editor. Lý do/căn cứ: {legacy_cost_reason.strip() or 'CHƯA CUNG CẤP — cần xác minh trước khi coi NAV là đầy đủ'}."
                    })
            st.session_state.nhat_ky_lenh = new_records
            if save_journal_to_github(new_records):
                if st.session_state.event_ledger:
                    save_event_ledger_to_github(st.session_state.event_ledger)
                st.toast("✅ Đã lưu vĩnh viễn Sổ cái Paper Trading lên GitHub!")
            st.rerun()
        del_options = [f"Dòng {i+1}: {r.get('Mã CP','')} ({int(r.get('Khối lượng',1000)):,} CP | Giá {float(r.get('Giá vào (đ)',0)):,.0f}đ)" for i, r in enumerate(st.session_state.nhat_ky_lenh)]
        sel_del = btn_c2.selectbox("Chọn dòng cần xóa:", del_options, label_visibility="collapsed")
        if btn_c3.button("🗑️ Xóa dòng đã chọn", use_container_width=True):
            del_idx = del_options.index(sel_del)
            st.session_state.nhat_ky_lenh.pop(del_idx)
            if save_journal_to_github(st.session_state.nhat_ky_lenh):
                st.toast("🗑️ Đã xóa dòng và cập nhật GitHub!")
            st.rerun()
        bang_cd = []
        cash_used_open = 0.0
        market_val_open = 0.0
        realized_pnl_vnd = 0.0
        closed_wins, closed_total = 0, 0
        for it in edited_df.to_dict('records'):
            mc = str(it.get("Mã CP", "")).upper().strip()
            gv = float(it.get("Giá vào (đ)", 0) or 0)
            sh_it = int(it.get("Khối lượng", 1000) or 1000)
            if not mc or gv <= 0: continue
            gdt = float(it.get("Giá đóng tay (đ)", 0) or 0)
            # Never invent a historical fee for Legacy rows. Keep them visible but exclude from confirmed NAV.
            raw_cost = it.get("roundtrip_cost_pct")
            try:
                if raw_cost in (None, "") or pd.isna(raw_cost):
                    raise ValueError("MISSING_HISTORICAL_COST")
                roundtrip_cost = float(str(raw_cost).replace("%", ""))
                if not 0.0 <= roundtrip_cost <= 5.0:
                    raise ValueError("INVALID_HISTORICAL_COST")
            except (TypeError, ValueError):
                bang_cd.append({"Ngày vào": it.get("Ngày vào", ""), "Mã CP": mc, "KL (CP)": f"{sh_it:,}",
                    "Giá vào": round(gv, 0), "Giá TT/Khớp": "N/A", "Ngày đóng": it.get("Ngày đóng", ""),
                    "Lãi/Lỗ ròng (đ)": "CHƯA XÁC NHẬN", "Lãi/Lỗ (%)": "N/A",
                    "Trạng thái": "LEGACY_INCOMPLETE — thiếu phí lịch sử", "Ghi chú": it.get("Ghi chú", "")})
                continue
            entry_cost_pct = float(it.get("Entry_Cost_Pct", roundtrip_cost / 2.0) or 0.0)
            exit_cost_pct = float(it.get("Exit_Cost_Pct", roundtrip_cost / 2.0) or 0.0)
            if entry_cost_pct < 0 or exit_cost_pct < 0 or entry_cost_pct + exit_cost_pct > 5.0:
                bang_cd.append({"Ngày vào": it.get("Ngày vào", ""), "Mã CP": mc, "KL (CP)": f"{sh_it:,}",
                    "Giá vào": round(gv, 0), "Giá TT/Khớp": "N/A", "Ngày đóng": it.get("Ngày đóng", ""),
                    "Lãi/Lỗ ròng (đ)": "CHƯA XÁC NHẬN", "Lãi/Lỗ (%)": "N/A",
                    "Trạng thái": "INVALID_COST_DATA", "Ghi chú": it.get("Ghi chú", "")})
                continue
            buy_cost_vnd = gv * sh_it
            if gdt > 0:
                gk, kq_nk, nd = gdt, ("✅ ĐÃ CHỐT LÃI" if ((gdt-gv)/gv*100-exit_cost_pct)>0 else "🔻 ĐÃ CẮT LỖ"), str(it.get("Ngày đóng", ""))
                sell_net_vnd = gk * sh_it * (1.0 - max(0.0, exit_cost_pct) / 100.0)
                pnl_vnd = sell_net_vnd - buy_cost_vnd
                realized_pnl_vnd += pnl_vnd
                closed_total += 1
                if pnl_vnd > 0: closed_wins += 1
            else:
                rt_item = iboard_dict.get(mc, {}) if iboard_dict else {}
                gk, kq_nk, nd = check_journal_trade_history(mc, str(it.get("Ngày vào", "")), gv, float(it.get("Cắt lỗ (đ)", 0) or 0), float(it.get("Chốt lời (đ)", 0) or 0), float(rt_item.get("close", 0) or 0), float(rt_item.get("high", 0) or 0), float(rt_item.get("low", 0) or 0), exit_cost_pct=exit_cost_pct)
                sell_est_vnd = gk * sh_it * (1.0 - max(0.0, exit_cost_pct) / 100.0)
                pnl_vnd = sell_est_vnd - buy_cost_vnd
                if "🎉 ĐẠT CHỐT LỜI" in kq_nk or "🛑" in kq_nk:
                    realized_pnl_vnd += pnl_vnd
                    closed_total += 1
                    if pnl_vnd > 0: closed_wins += 1
                else:
                    cash_used_open += buy_cost_vnd
                    market_val_open += sell_est_vnd
            pnl_net_pct = (pnl_vnd / max(buy_cost_vnd, 1.0)) * 100.0
            bang_cd.append({"Ngày vào": it.get("Ngày vào", ""), "Mã CP": mc, "KL (CP)": f"{sh_it:,}", "Giá vào": round(gv, 0), "Giá TT/Khớp": round(gk, 0), "Ngày đóng": nd, "Lãi/Lỗ ròng (đ)": f"{pnl_vnd:+,.0f} đ", "Lãi/Lỗ (%)": f"{pnl_net_pct:+.2f}%", "Trạng thái": kq_nk, "Ghi chú": it.get("Ghi chú", "")})
        effective_base_nav = float(nav_paper_init) + float(cash_adj_vnd)
        total_nav_now = effective_base_nav + realized_pnl_vnd + (market_val_open - cash_used_open)
        cash_avail = effective_base_nav + realized_pnl_vnd - cash_used_open
        nav_chg_pct = ((total_nav_now - effective_base_nav) / max(effective_base_nav, 1.0)) * 100.0
        wr_paper = (closed_wins / closed_total * 100.0) if closed_total > 0 else 0.0
        pm1, pm2, pm3, pm4 = st.columns(4)
        pm1.metric("Tổng Tài Sản Ròng (NAV)", f"{total_nav_now:,.0f} đ", f"{nav_chg_pct:+.2f}% so với vốn gốc")
        pm2.metric("Tiền Mặt Khả Dụng", f"{cash_avail:,.0f} đ", f"Đang giải ngân: {(cash_used_open/max(total_nav_now,1))*100:.1f}%", delta_color="off")
        pm3.metric("Lãi/Lỗ Đã Chốt (Realized)", f"{realized_pnl_vnd:+,.0f} đ", f"Win Rate: {wr_paper:.1f}% ({closed_wins}/{closed_total} lệnh)", delta_color="off")
        pm4.metric("Lãi/Lỗ Tạm Tính (Open)", f"{(market_val_open - cash_used_open):+,.0f} đ", f"Giá trị CP: {market_val_open:,.0f} đ", delta_color="off")
        if bang_cd:
            st.dataframe(pd.DataFrame(bang_cd), use_container_width=True, hide_index=True)
    else:
        st.info("Sổ cái Paper Trading hiện đang trống (hoặc chưa kết nối được GitHub). Hãy nhập lệnh ở form trên để bắt đầu theo dõi mô phỏng thực chiến.")
    # Gop nhat ky tin hieu trong phien vao Event Ledger & tu dong cham diem ket qua thuc te (Outcome Evaluator V10.0.9.1)
    ledger_dirty = False
    if st.session_state.get("rejected_signals"):
        existing_dedupe_keys = {
            str(x.get("Dedupe_Key", "")).strip()
            for x in st.session_state.event_ledger if str(x.get("Dedupe_Key", "")).strip()
        }
        existing_prediction_ids = {
            str(x.get("Prediction_ID", x.get("key", ""))).strip()
            for x in st.session_state.event_ledger if str(x.get("Prediction_ID", x.get("key", ""))).strip()
        }
        for rj in st.session_state.rejected_signals:
            rk = str(rj.get("key", rj.get("Prediction_ID", ""))).strip()
            dedupe_key = str(rj.get("Dedupe_Key", "")).strip()
            if not dedupe_key:
                try:
                    cost_for_dedupe = float(str(rj.get("roundtrip_cost_pct", "")).replace("%", "").strip())
                    dedupe_key = v108_dedupe_key(
                        rj.get("Data_Timestamp"), rj.get("Mã CP", rj.get("Symbol")),
                        rj.get("Khung", "T3"), cost_for_dedupe,
                        rj.get("Model_Version", MODEL_VERSION)
                    )
                except Exception:
                    dedupe_key = ""
            if rk and rk not in existing_prediction_ids and (not dedupe_key or dedupe_key not in existing_dedupe_keys):
                raw_c_rj = rj.get("roundtrip_cost_pct")
                try:
                    valid_c_rj = float(raw_c_rj) if (raw_c_rj is not None and pd.notna(raw_c_rj) and str(raw_c_rj).strip() != "") else None
                    if valid_c_rj is not None and not (0.0 < valid_c_rj <= 5.0):
                        valid_c_rj = None
                except Exception:
                    valid_c_rj = None
                init_outcome = rj.get("Outcome", "PENDING") if valid_c_rj is not None else "LEGACY_INCOMPLETE"
                st.session_state.event_ledger.append({
                    "key": rk,
                    "Prediction_ID": rj.get("Prediction_ID", rk),
                    "Scan_ID": rj.get("Scan_ID", ""),
                    "Prediction_Timestamp": rj.get("Prediction_Timestamp", rj.get("Thời gian", "")),
                    "Data_Timestamp": rj.get("Data_Timestamp", ""),
                    "Model_Version": rj.get("Model_Version", MODEL_VERSION),
                    "AI_Probability": rj.get("AI_Probability", rj.get("AI_Prob", rj.get("Probability"))),
                    "roundtrip_cost_pct": valid_c_rj,
                    "Dedupe_Key": dedupe_key or rj.get("Dedupe_Key", ""),
                    "Cost_Bucket": rj.get("Cost_Bucket", v108_cost_bucket(valid_c_rj) if valid_c_rj is not None else ""),
                    "Retry_Count": int(rj.get("Retry_Count") or 0),
                    "Last_Retry_Timestamp": rj.get("Last_Retry_Timestamp", ""),
                    "Loại sự kiện": f"SIGNAL_{rj.get('Trạng thái', 'REJECTED')}",
                    "Mã CP": rj.get("Mã CP", ""),
                    "Khung": rj.get("Khung", "T3"),
                    "Giá": rj.get("Giá lúc phát tín hiệu", 0),
                    "Evaluation_Date": rj.get("Evaluation_Date", ""),
                    "Realized_Return": rj.get("Realized_Return", "PENDING") if valid_c_rj is not None else "N/A",
                    "Outcome": init_outcome,
                    "Chi tiết": f"[{rj.get('Mẫu hình gốc', '')}] {rj.get('Lý do Master Engine từ chối', '')}"
                })
                if dedupe_key:
                    existing_dedupe_keys.add(dedupe_key)
                existing_prediction_ids.add(rk)
                ledger_dirty = True
    if st.session_state.get("event_ledger"):
        st.session_state.event_ledger, eval_cnt = evaluate_pending_ledger_outcomes(st.session_state.event_ledger)
        if eval_cnt > 0:
            ledger_dirty = True
        if ledger_dirty:
            save_event_ledger_to_github(st.session_state.event_ledger)
        with st.expander(f"📒 EVENT LEDGER & OUTCOME EVALUATOR ({len(st.session_state.event_ledger)} sự kiện — Trạng thái: {st.session_state.get('ledger_status', 'SYNCED')})", expanded=False):
            ev_c1, ev_c2 = st.columns(2)
            if ev_c1.button("🧪 Đối chiếu & Chấm điểm Kết quả Thực tế (T+2/T+3/T+10)", key="btn_eval_ledger", use_container_width=True):
                before_rows = list(st.session_state.event_ledger)
                total_before = len(before_rows)
                legacy_before = sum(str(x.get("Outcome", "")).upper() == "LEGACY_INCOMPLETE" for x in before_rows)
                eligible_before = sum(str(x.get("Outcome", "PENDING")).upper() not in {"WIN", "LOSS", "NO_VALID_PRICE", "SUSPENDED", "LEGACY_INCOMPLETE", "INVALID_COST_DATA", "EXPIRED_NO_DATA", "CLOSED_CORPORATE_ACTION", "INVALID_DATE"} and str(x.get("Loại sự kiện", "")).startswith("SIGNAL_") for x in before_rows)
                st.session_state.event_ledger, n_up = evaluate_pending_ledger_outcomes(before_rows)
                sync_ok = save_event_ledger_to_github(st.session_state.event_ledger)
                st.session_state["last_outcome_audit_report"] = {
                    "Thời điểm": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "Tổng bản ghi": total_before,
                    "Đủ điều kiện đối chiếu trước chạy": eligible_before, "Bản ghi cập nhật": int(n_up),
                    "Legacy bỏ qua": legacy_before, "GitHub Sync": "SUCCESS" if sync_ok else "FAILED",
                    "Kết luận": "PASS" if sync_ok and (eligible_before == 0 or n_up > 0) else "WARNING"
                }
                st.rerun()
            if ev_c2.button("🔄 Đồng bộ Event Ledger lên GitHub ngay", key="btn_sync_ledger", use_container_width=True):
                sync_ok = save_event_ledger_to_github(st.session_state.event_ledger)
                st.session_state["last_event_sync_report"] = {
                    "Repository": JOURNAL_GH_REPO, "File": EVENT_LEDGER_FILE,
                    "Số dòng": len(st.session_state.event_ledger), "Thời điểm": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Trạng thái": "SUCCESS" if sync_ok else "FAILED",
                    "Chi tiết": st.session_state.get("ledger_msg", "")
                }
                st.rerun()
            if st.session_state.get("last_outcome_audit_report"):
                st.markdown("#### Kết quả đối chiếu gần nhất")
                st.dataframe(pd.DataFrame([st.session_state["last_outcome_audit_report"]]), use_container_width=True, hide_index=True)
                if st.session_state["last_outcome_audit_report"].get("Đủ điều kiện đối chiếu trước chạy", 0) == 0:
                    st.info("Không có bản ghi SIGNAL_ đủ điều kiện để chấm điểm mới. Các bản ghi Legacy được giữ nguyên, không tự điền dữ liệu.")
            if st.session_state.get("last_event_sync_report"):
                st.markdown("#### Kết quả GitHub Sync gần nhất")
                st.dataframe(pd.DataFrame([st.session_state["last_event_sync_report"]]), use_container_width=True, hide_index=True)
            df_ev_disp = pd.DataFrame(st.session_state.event_ledger).drop(columns=["key"], errors="ignore")
            if not df_ev_disp.empty and "Outcome" in df_ev_disp.columns:
                show_legacy = st.checkbox("Hiển thị cả bản ghi Legacy chưa đủ dữ liệu", value=True, key="show_legacy_event_ledger")
                if not show_legacy:
                    df_ev_disp = df_ev_disp[df_ev_disp["Outcome"].astype(str).str.upper() != "LEGACY_INCOMPLETE"]
            st.dataframe(df_ev_disp, use_container_width=True, hide_index=True)


# ---------------- R9: operational audit surface ----------------
try:
    _paper_rows = st.session_state.get("nhat_ky_lenh", []) or []
    _ledger_rows = st.session_state.get("event_ledger", []) or []
    _decision_rows = st.session_state.get("rejected_signals", []) or []
    _paper_audit_rows = [v10_normalize_paper_order(x) for x in _paper_rows]
    _ledger_audit = v10_ledger_integrity_audit(_ledger_rows)
    _decision_audit_rows = []
    for _r in _decision_rows:
        _status = str(_r.get("Trạng thái", _r.get("status", "REJECTED"))).upper()
        _decision_audit_rows.append({"symbol": _r.get("Mã CP", _r.get("Symbol", "")), "status": _status, "included_in_top_picks": bool(_r.get("In_Top_Picks", False))})
    _decision_audit = v10_decision_audit_strict(_decision_audit_rows)
    _paper_state_counts = {k: sum(str(x.get("State", "")).upper()==k for x in _paper_audit_rows) for k in ("CREATED","PENDING","PARTIAL_FILL","FILLED","CLOSED","CANCELLED")}
    with st.expander("🛡️ V10.0.11-R9 — Decision / Ledger / Paper Audit", expanded=False):
        st.write({"Decision_Audit": _decision_audit, "Ledger_Integrity_Audit": _ledger_audit, "Paper_State_Counts": _paper_state_counts})
        if _decision_audit.get("status") != "PASS": st.error("Decision Audit phát hiện lỗi hoặc Gate Leak.")
        if _ledger_audit.get("status") != "PASS": st.error("Ledger Integrity Audit phát hiện lỗi.")
        if _decision_audit.get("status") == "PASS" and _ledger_audit.get("status") == "PASS": st.success("Hai kiểm toán cấu trúc hiện tại PASS; chưa thay thế EOD/SSI reconciliation.")
        if st.button("🔒 Đóng băng OOS Baseline Registry", key="r9_freeze_oos_baseline"):
            _new_registry = v10_core.baseline_registry_freeze(_ledger_rows, MODEL_VERSION, minimum_samples=100)
            st.session_state["v1010_baseline_registry"] = _new_registry
            st.session_state["v1010_baseline_registry_validation"] = v10_core.baseline_registry_validate(_new_registry)
            st.success("Đã tạo registry trong session. Chỉ horizon đủ 100 OOS WIN/LOSS mới có baseline Brier.")
        _br = st.session_state.get("v1010_baseline_registry")
        if isinstance(_br, dict):
            st.json({"validation": v10_core.baseline_registry_validate(_br), "registry": _br})
except Exception as _r9_audit_exc:
    st.error(f"R9 audit surface error: {str(_r9_audit_exc)[:240]}")


# ================= V11.0 — ISOLATED DIGITAL TWIN / RESEARCH TABS =================
# V11 is read-only: it does not alter V10's production gate, predictions, ledger or picks.
def _v11_load_live_ssi_snapshot():
    """Read-only fetch of the private SSI current snapshot; never writes to GitHub."""
    try:
        token = st.secrets.get("GITHUB_TOKEN", "")
        if not token:
            return None, {"status":"DATA_UNAVAILABLE","reason":"GITHUB_TOKEN_NOT_CONFIGURED"}
        headers = {"Authorization": f"token {token}", "Accept":"application/vnd.github.v3+json"}
        url = "https://api.github.com/repos/dinhvulong86/ai-stock-data-private/contents/realtime_ssi.csv"
        response = requests.get(url, headers=headers, timeout=8)
        if response.status_code != 200:
            return None, {"status":"DATA_UNAVAILABLE","reason":f"GITHUB_HTTP_{response.status_code}"}
        raw = base64.b64decode(response.json().get("content","")).decode("utf-8-sig")
        frame = pd.read_csv(io.StringIO(raw))
        audit = v11_twin.validate_ssi_snapshot(frame)
        return (frame if audit["status"]=="PASS" else None), audit
    except Exception as exc:
        return None, {"status":"DATA_UNAVAILABLE","reason":str(exc)[:240]}

def _v11_sector_lookup():
    """Build explicit symbol-to-sector lookup; unknown symbols remain UNKNOWN."""
    lookup = {}
    for _sector, _symbols in SECTOR_MAP.items():
        for _symbol in _symbols:
            lookup[str(_symbol).upper().strip()] = _sector
    return lookup


def _v11_list_archive_entries(max_sessions=90):
    """Read-only GitHub Contents API browser for realtime_archive/YYYYMMDD/*.csv.gz."""
    token = st.secrets.get("GITHUB_TOKEN", "")
    if not token:
        return [], "GITHUB_TOKEN_NOT_CONFIGURED"
    base = "https://api.github.com/repos/dinhvulong86/ai-stock-data-private"
    headers = {"Authorization": f"token {token}", "Accept": "application/vnd.github+json"}
    try:
        repo = requests.get(base, headers=headers, timeout=8)
        if repo.status_code != 200:
            return [], f"REPO_HTTP_{repo.status_code}"
        branch = repo.json().get("default_branch", "main")
        root = requests.get(base + "/contents/realtime_archive", params={"ref": branch}, headers=headers, timeout=10)
        if root.status_code != 200:
            return [], f"ARCHIVE_HTTP_{root.status_code}"
        dirs = [x for x in root.json() if x.get("type") == "dir"]
        dirs.sort(key=lambda x: x.get("name", ""), reverse=True)
        files = []
        for folder in dirs[:max_sessions]:
            page = 1
            while True:
                resp = requests.get(base + "/contents/" + folder["path"],
                                    params={"ref": branch, "per_page": 100, "page": page},
                                    headers=headers, timeout=10)
                if resp.status_code != 200:
                    return files, f"ARCHIVE_LIST_HTTP_{resp.status_code}"
                batch = resp.json()
                files.extend({"name": x.get("name"), "path": x.get("path"), "download_url": x.get("download_url"),
                              "session": folder.get("name")} for x in batch
                             if x.get("type") == "file" and x.get("name", "").endswith((".csv.gz", ".csv")))
                if len(batch) < 100: break
                page += 1
        files.sort(key=lambda x: (x.get("session", ""), x.get("name", "")), reverse=True)
        return files, "OK"
    except Exception as exc:
        return [], "ARCHIVE_BROWSER_ERROR:" + str(exc)[:160]


@st.cache_data(ttl=120, show_spinner=False)
def _v11_cached_archive_entries():
    return _v11_list_archive_entries(90)


with tab4:
    st.subheader("V11.0 — Digital Market Twin & Historical Replay")
    st.caption("Lớp nghiên cứu chỉ đọc. Không thay đổi Gate, Top Picks, dự báo hay Event Ledger của V10.")
    if "v11_job_manager" not in st.session_state:
        st.session_state["v11_job_manager"] = v11_twin.JobManager(
            backend=v11_twin.LocalComputeBackend(),
            queue=v11_twin.JobQueue(max_workers=3, max_pending=32),
            store=v11_twin.ResultStore(max_entries=128))
    _v11_jobs = st.session_state["v11_job_manager"]
    v11_live_df, v11_live_audit = _v11_load_live_ssi_snapshot()
    if v11_live_df is None:
        st.warning("Digital Twin chưa có snapshot hợp lệ: " + str(v11_live_audit.get("reason", v11_live_audit.get("reasons","UNKNOWN"))))
        st.info("V10 vẫn hoạt động độc lập. Kiểm tra GITHUB_TOKEN và realtime_ssi.csv; V11 không tự sửa dữ liệu nguồn.")
    else:
        _v11_sector_map = _v11_sector_lookup()
        _v11_sector_version = hashlib.sha256(json.dumps(SECTOR_MAP, sort_keys=True, ensure_ascii=False, default=list).encode("utf-8")).hexdigest()
        v11_state = v11_twin.market_state_snapshot(v11_live_df, {"source":"ai-stock-data-private/realtime_ssi.csv"}, _v11_sector_map, _v11_sector_version)
        st.success(f"Snapshot hợp lệ — {v11_state['session_date']} | {v11_state['rows']:,} dòng | ID {v11_state['input_snapshot_id'][:16]}")
        m1,m2,m3,m4 = st.columns(4)
        m1.metric("HOSE", f"{v11_state['exchange_counts'].get('HOSE',0):,}")
        m2.metric("UPCOM", f"{v11_state['exchange_counts'].get('UPCOM',0):,}")
        m3.metric("Tăng / Giảm", f"{v11_state['breadth']['advance']} / {v11_state['breadth']['decline']}")
        m4.metric("Tổng khối lượng", f"{v11_state['total_volume']:,.0f}")
        st.json({"Input_Snapshot_ID":v11_state["input_snapshot_id"],"Median_Return_%":v11_state["median_return_pct"],"Data_Status":v11_state["status"]})
        st.markdown("#### Sector Twin — breadth và thanh khoản theo ngành")
        st.caption(f"Sector_Map_Version: `{v11_state['sector_map_version'][:16]}` | Mã chưa có trong SECTOR_MAP được giữ là UNKNOWN, không tự suy đoán ngành.")
        if v11_state.get("sectors"):
            _v11_sector_df = pd.DataFrame([{"Ngành":k, **v} for k,v in v11_state["sectors"].items()])
            st.dataframe(_v11_sector_df.sort_values("total_volume",ascending=False),use_container_width=True,hide_index=True)
        st.markdown("#### Stock Twin — dữ liệu từng mã")
        v11_stock_view = v11_live_df.copy()
        v11_stock_view["Change_%"] = (pd.to_numeric(v11_stock_view["Gia"],errors="coerce") / pd.to_numeric(v11_stock_view["TC"],errors="coerce").replace(0,np.nan)-1)*100
        st.dataframe(v11_stock_view[["CK","Exchange","Gia","TC","Change_%","TongKL"]].sort_values("Change_%",ascending=False),use_container_width=True,hide_index=True)
        st.markdown("#### Scenario Simulation")
        sim_col1,sim_col2,sim_col3 = st.columns(3)
        sim_symbol = sim_col1.selectbox("Mã mô phỏng",v11_stock_view[v11_stock_view["Exchange"].isin(["HOSE","UPCOM"])]["CK"].astype(str).tolist(),key="v11_sim_symbol")
        sim_horizon = sim_col2.slider("Số phiên",1,20,10,key="v11_sim_horizon")
        sim_vol = sim_col3.number_input("Biến động ngày giả định (%)",min_value=0.1,max_value=20.0,value=2.0,step=0.1,key="v11_sim_vol")
        if st.button("▶️ Chạy Monte Carlo 1.000 paths",key="v11_run_mc"):
            px=float(v11_stock_view.loc[v11_stock_view["CK"].astype(str)==sim_symbol,"Gia"].iloc[0])
            _mc_key = "MONTE_CARLO:" + v11_twin.canonical_hash({"symbol":sim_symbol,"price":px,"vol":sim_vol,"horizon":sim_horizon,"paths":1000})
            _mc_job = _v11_jobs.run(v11_state["input_snapshot_id"], _mc_key,
                                    v11_twin.monte_carlo_scenarios, px, sim_vol, sim_horizon, 1000)
            st.session_state["v11_mc_result"] = _mc_job["result"]
            st.session_state["v11_mc_job_status"] = _mc_job["status"]
        if st.session_state.get("v11_mc_result"):
            st.caption("Compute job: " + str(st.session_state.get("v11_mc_job_status",{}).get("status","UNKNOWN")))
            st.json(st.session_state["v11_mc_result"])
            st.caption("Đây là mô phỏng cơ học theo giả định biến động, KHÔNG phải xác suất dự báo đã hiệu chuẩn.")
    st.markdown("#### Historical Replay — duyệt archive trên GitHub (chỉ đọc)")
    _v11_archives, _v11_archive_status = _v11_cached_archive_entries()
    if _v11_archive_status == "OK" and _v11_archives:
        _v11_archive_labels = {f"{x['session']} / {x['name']}": x for x in _v11_archives}
        _v11_selected_label = st.selectbox("Chọn phiên / snapshot", list(_v11_archive_labels), key="v11_archive_select")
        if st.button("↻ Nạp và Replay snapshot từ GitHub", key="v11_archive_load"):
            _v11_item = _v11_archive_labels[_v11_selected_label]
            try:
                _v11_download = requests.get(_v11_item["download_url"], headers={"Authorization": f"token {st.secrets.get('GITHUB_TOKEN','')}"}, timeout=15)
                _v11_download.raise_for_status()
                _v11_bytes = io.BytesIO(_v11_download.content)
                _v11_df = pd.read_csv(_v11_bytes, compression="gzip" if _v11_item["name"].endswith(".gz") else None)
                _v11_audit = v11_twin.validate_ssi_snapshot(_v11_df)
                if _v11_audit["status"] == "PASS":
                    _v11_replay_state = v11_twin.market_state_snapshot(_v11_df, {"source":_v11_item["path"]}, _v11_sector_lookup(), _v11_sector_version if v11_live_df is not None else None)
                    st.session_state["v11_archive_replay_result"] = _v11_replay_state
                else:
                    st.error("Archive không đạt Data Contract: " + str(_v11_audit["reasons"]))
            except Exception as _v11_archive_exc:
                st.error("Không tải được archive: " + str(_v11_archive_exc)[:200])
        if st.session_state.get("v11_archive_replay_result"):
            st.json(st.session_state["v11_archive_replay_result"])
    else:
        st.warning("GitHub Archive Browser chưa khả dụng: " + str(_v11_archive_status))
    st.markdown("#### Historical Replay — nạp file thủ công (dự phòng)")
    replay_file = st.file_uploader("Chọn snapshot .csv hoặc .csv.gz từ realtime_archive",type=["csv","gz"],key="v11_replay_upload")
    if replay_file is not None:
        try:
            _compression = "gzip" if replay_file.name.lower().endswith(".gz") else None
            _replay_df = pd.read_csv(replay_file,compression=_compression)
            _replay_audit = v11_twin.validate_ssi_snapshot(_replay_df)
            st.write({"Replay_Audit":_replay_audit})
            if _replay_audit["status"]=="PASS":
                st.json(v11_twin.market_state_snapshot(_replay_df,{"source":replay_file.name}))
            else:
                st.error("Snapshot archive không đạt Data Contract; không dựng lại trạng thái.")
        except Exception as _v11_replay_exc:
            st.error(f"Không đọc được archive: {str(_v11_replay_exc)[:200]}")

with tab5:
    st.subheader("V11.0 — Multi-Agent & Governance Lab")
    st.caption("Agent chỉ phản biện và cung cấp bằng chứng. Không được tự thay đổi V10 Master Gate hoặc production model.")
    _v11_agent_df, _v11_agent_audit = _v11_load_live_ssi_snapshot()
    if _v11_agent_df is None:
        st.warning("Không có snapshot hợp lệ để chạy Agent Review: " + str(_v11_agent_audit.get("reason",_v11_agent_audit.get("reasons","UNKNOWN"))))
    else:
        _v11_agent_state = v11_twin.market_state_snapshot(_v11_agent_df,{"source":"realtime_ssi.csv"})
        if st.button("🧠 Chạy Multi-Agent Review (On-Demand)",key="v11_agents_run"):
            _agent_job = _v11_jobs.run(_v11_agent_state["input_snapshot_id"], "AGENT_REVIEW_V1",
                                       v11_twin.agent_review, _v11_agent_state)
            st.session_state["v11_agent_review"] = _agent_job["result"]
            st.session_state["v11_agent_job_status"] = _agent_job["status"]
        if st.session_state.get("v11_agent_review"):
            st.caption("Compute job: " + str(st.session_state.get("v11_agent_job_status",{}).get("status","UNKNOWN")))
            st.json(st.session_state["v11_agent_review"])
        st.markdown("#### Counterfactual Scenario Lab")
        cf1,cf2,cf3,cf4=st.columns(4)
        cf_market=cf1.number_input("Market shock (%)",value=0.0,step=0.5,key="v11_cf_market")
        cf_fx=cf2.number_input("USD/VND shock (%)",value=0.0,step=0.5,key="v11_cf_fx")
        cf_oil=cf3.number_input("Oil shock (%)",value=0.0,step=0.5,key="v11_cf_oil")
        cf_liq=cf4.number_input("Liquidity shock (%)",value=0.0,step=0.5,key="v11_cf_liq")
        if st.button("🧪 Chạy Counterfactual (On-Demand)",key="v11_cf_run"):
            _cf_base = {"snapshot_id":_v11_agent_state["input_snapshot_id"],"breadth":_v11_agent_state["breadth"]}
            _cf_shocks = {"market_return_pct":cf_market,"fx_change_pct":cf_fx,"oil_change_pct":cf_oil,"liquidity_change_pct":cf_liq}
            _cf_key = "COUNTERFACTUAL:" + v11_twin.canonical_hash(_cf_shocks)
            _cf_job = _v11_jobs.run(_v11_agent_state["input_snapshot_id"], _cf_key,
                                    v11_twin.counterfactual_scenarios, _cf_base, _cf_shocks)
            st.session_state["v11_counterfactual"] = _cf_job["result"]
            st.session_state["v11_cf_job_status"] = _cf_job["status"]
        if st.session_state.get("v11_counterfactual"):
            st.caption("Compute job: " + str(st.session_state.get("v11_cf_job_status",{}).get("status","UNKNOWN")))
            st.json(st.session_state["v11_counterfactual"])
            st.caption("Counterfactual hiện là phép cộng cú sốc cơ học; chưa phải mô hình nhân quả hoặc dự báo giá.")
    st.markdown("#### Governance Boundary")
    st.info("V11 chỉ đọc dữ liệu V10. Không ghi vào Event Ledger, Prediction Ledger, Paper Trading, Master Gate hoặc mô hình production. Kết quả Agent/Counterfactual chỉ phục vụ nghiên cứu và cần người kiểm duyệt.")
