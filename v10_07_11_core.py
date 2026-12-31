"""Governed V10.0.7–V10.0.11 core helpers for AI Stock Market Simulator.
Pure functions; no network, UI, or trading execution side effects.
"""
from __future__ import annotations
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import pandas as pd
import numpy as np

BUILD = "V10.0.11-R6"
HORIZONS = ("T2", "T3", "T10")
ALLOWED_GATE = {"APPROVED", "WARNING"}


def parse_timestamp(value):
    if value is None or str(value).strip().lower() in {"", "none", "nan"}:
        raise ValueError("timestamp_missing")
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError("timestamp_invalid")
    tz = ZoneInfo("Asia/Ho_Chi_Minh")
    return ts.tz_localize(tz).to_pydatetime() if ts.tzinfo is None else ts.tz_convert(tz).to_pydatetime()


def validate_prediction_timestamps(data_timestamp, prediction_timestamp):
    try:
        data_ts, pred_ts = parse_timestamp(data_timestamp), parse_timestamp(prediction_timestamp)
        if data_ts > pred_ts:
            return {"valid": False, "status": "INVALID_TIMESTAMP", "reason": "DATA_AFTER_PREDICTION"}
        return {"valid": True, "status": "VALID", "data_timestamp": data_ts.isoformat(), "prediction_timestamp": pred_ts.isoformat()}
    except Exception as exc:
        return {"valid": False, "status": "LEGACY_INCOMPLETE", "reason": str(exc)}


def horizon_probability(row, horizon):
    h = str(horizon).upper().strip()
    if h not in HORIZONS:
        raise ValueError(f"Unsupported horizon: {h}")
    value = row.get(f"AI_Prob_{h}")
    if value is None or pd.isna(value):
        return None
    value = float(value)
    return value if 0 <= value <= 100 else None


def master_gate(row, horizon, warning_threshold=52.0):
    h = str(horizon).upper().strip()
    prob = horizon_probability(row, h)
    reasons = []
    if prob is None:
        reasons.append(f"MISSING_OR_INVALID_AI_Prob_{h}")
    for key in ("Data_Integrity_Status", "Snapshot_Status"):
        if str(row.get(key, "MISSING")).upper() not in {"VALID", "PASS", "OK", "NOT_REQUIRED"}:
            reasons.append(f"{key}_NOT_VALID")
    for key in ("Macro_Risk_Score", "News_Risk_Score"):
        if row.get(key) not in (None, ""):
            try:
                if not -100 <= float(row[key]) <= 100: reasons.append(f"{key}_OUT_OF_RANGE")
            except Exception: reasons.append(f"{key}_INVALID")
    if reasons: return {"decision": "REJECTED", "horizon": h, "probability": prob, "reasons": reasons}
    return {"decision": "WARNING" if prob >= warning_threshold else "REJECTED", "horizon": h,
            "probability": prob, "reasons": [] if prob >= warning_threshold else ["BELOW_WARNING_THRESHOLD"]}


def walk_forward_top15(frame, probability_col, fold_col, min_samples=10):
    if frame is None or frame.empty: return frame.copy() if isinstance(frame, pd.DataFrame) else pd.DataFrame()
    if probability_col not in frame or fold_col not in frame: raise ValueError("Missing probability/fold column")
    out=[]
    for fold, group in frame.groupby(fold_col, sort=True):
        g=group.copy(); p=pd.to_numeric(g[probability_col], errors="coerce"); p=p[np.isfinite(p)]
        if len(p)<min_samples:
            g["Validation_Status"]="INSUFFICIENT_FOLD_SAMPLE"; g["Top15_Benchmark"]=False
        else:
            threshold=float(p.quantile(.85)); g["Fold_Top15_Threshold"]=threshold
            g["Top15_Benchmark"]=pd.to_numeric(g[probability_col], errors="coerce")>=threshold
            g["Validation_Status"]="FOLD_LOCAL_TOP15"
        out.append(g)
    return pd.concat(out, ignore_index=True)


def calibration_5_bands(frame, prob_col, outcome_col):
    columns=["Band","N","Mean_Probability","Observed_Rate","Brier"]
    if frame is None or frame.empty: return pd.DataFrame(columns=columns)
    d=frame[[prob_col,outcome_col]].copy(); d[prob_col]=pd.to_numeric(d[prob_col],errors="coerce"); d[outcome_col]=pd.to_numeric(d[outcome_col],errors="coerce")
    d=d.dropna(); d=d[d[prob_col].between(0,100)&d[outcome_col].isin([0,1])]
    if d.empty: return pd.DataFrame(columns=columns)
    # Roadmap V10.0.7: <50, 50-60, 60-70, 70-80, >=80.
    d["Band"]=pd.cut(
        d[prob_col],
        [-0.001, 50, 60, 70, 80, 100],
        labels=["<50", "50-60", "60-70", "70-80", ">=80"],
        include_lowest=True,
        right=False
    )
    rows=[]
    for band,g in d.groupby("Band",observed=False):
        if len(g):
            p=g[prob_col]/100; rows.append({"Band":str(band),"N":len(g),"Mean_Probability":g[prob_col].mean(),"Observed_Rate":g[outcome_col].mean()*100,"Brier":float(np.mean((p-g[outcome_col])**2))})
    return pd.DataFrame(rows,columns=columns)


def snapshot_contract(frame, metadata, required=None, active_exchanges=("HOSE","UPCOM")):
    required=set(required or ["CK","Exchange","Gia","session_date","last_updated","sequence_id"])
    if not isinstance(frame,pd.DataFrame) or frame.empty: return {"status":"INVALID","reasons":["EMPTY_OR_NOT_DATAFRAME"]}
    missing=sorted(required-set(frame.columns)); exchanges=set(frame.get("Exchange",pd.Series(dtype=str)).astype(str).str.upper())
    missing_ex=sorted(set(active_exchanges)-exchanges); reasons=[]
    if missing: reasons.append("MISSING_COLUMNS:"+",".join(missing))
    if missing_ex: reasons.append("MISSING_ACTIVE_EXCHANGE:"+",".join(missing_ex))
    seq=pd.to_numeric(frame.get("sequence_id",pd.Series(dtype=float)),errors="coerce")
    if seq.empty or seq.isna().any(): reasons.append("INVALID_SEQUENCE_ID")
    if "session_date" in frame and frame["session_date"].nunique(dropna=True)!=1: reasons.append("MIXED_SESSION_DATES")
    if not metadata or not metadata.get("generated_at"): reasons.append("MISSING_GENERATED_AT")
    return {"status":"VALID" if not reasons else "INVALID","reasons":reasons,"missing_columns":missing,"missing_exchanges":missing_ex}


def paper_transition(record, action, now=None):
    transitions={"CREATED":{"SUBMIT":"PENDING"},"PENDING":{"PARTIAL_FILL":"PARTIAL_FILL","FILL":"FILLED","CANCEL":"CANCELLED"},"PARTIAL_FILL":{"FILL":"FILLED","CANCEL":"CANCELLED"},"FILLED":{"CLOSE":"CLOSED"}}
    row=dict(record or {}); state=str(row.get("State","CREATED")).upper(); target=transitions.get(state,{}).get(str(action).upper())
    if not target: raise ValueError(f"Invalid transition {state}->{action}")
    stamp=(now or datetime.now(timezone.utc)).isoformat(); row["State"]=target; row["State_Updated_At"]=stamp
    row.setdefault("Transition_History",[]).append({"from":state,"to":target,"at":stamp}); return row


def decision_audit(rows, horizons=HORIZONS):
    """Audit candidate inclusion against the corresponding horizon gate."""
    findings=[]
    for i,row in enumerate(rows or []):
        for h in horizons:
            h_short = str(h).replace("+", "")
            gate = str(row.get(f"Master Gate ({h})", row.get(f"Master Gate ({h_short})", ""))).upper()
            included = bool(row.get(f"In_Picks_{h_short}", row.get(f"In_Picks_{h}", False)))
            if included and gate not in ALLOWED_GATE:
                findings.append({"row":i,"horizon":h,"severity":"CRITICAL","issue":"GATE_LEAK"})
            prob = row.get(f"AI_Prob_{h_short}")
            if prob is None or pd.isna(prob):
                findings.append({"row":i,"horizon":h,"severity":"WARNING","issue":"MISSING_HORIZON_PROBABILITY"})
    return {"status":"FAIL" if any(x["severity"]=="CRITICAL" for x in findings) else "PASS",
            "rows_audited":len(rows or []),"findings":findings}



def retry_transition(record, now=None, max_retries=3, expiry_trading_days=10):
    """Fail-closed retry transition for outcome evaluation records."""
    row = dict(record or {})
    final_states = {"WIN", "LOSS", "NO_VALID_PRICE", "LEGACY_INCOMPLETE", "INVALID_COST_DATA", "EXPIRED_NO_DATA", "CLOSED_CORPORATE_ACTION", "INVALID_DATE"}
    state = str(row.get("Outcome", "PENDING")).upper()
    if state in final_states:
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
    count = int(row.get("Retry_Count") or 0) + 1
    row["Retry_Count"] = count
    row["Last_Retry_Timestamp"] = (now or datetime.now(timezone.utc)).isoformat()
    row["Outcome"] = "EXPIRED_NO_DATA" if age >= expiry_trading_days or count > max_retries else "EVALUATION_PENDING"
    return row

def release_acceptance(checks):
    required={"syntax","imports","unit_tests","snapshot_contract","gate_isolation","outcome_semantics","runtime_smoke"}
    missing=sorted(required-set((checks or {}).keys())); failed=sorted(k for k,v in (checks or {}).items() if v not in (True,"PASS"))
    return {"status":"PASS" if not missing and not failed else "NOT_ACCEPTED","missing_evidence":missing,"failed_checks":failed}


def oos_sample_counts(events=None, model_version=None):
    """Count completed binary OOS outcomes by horizon, optionally scoped to one model version.

    Rows with a different or missing Model_Version are excluded when a version is requested.
    Non-signal events and non-final outcomes never contribute to the sample count.
    """
    aliases = {"T2": "T+2", "T+2": "T+2", "T3": "T+3", "T+3": "T+3",
               "T10": "T+10", "T+10": "T+10"}
    counts = {"T+2": 0, "T+3": 0, "T+10": 0}
    target_version = str(model_version).strip() if model_version not in (None, "") else None
    for row in events or []:
        if not isinstance(row, dict):
            continue
        if target_version is not None:
            row_version = str(row.get("Model_Version", "")).strip()
            if row_version != target_version:
                continue
        outcome = str(row.get("Outcome", "")).strip().upper()
        horizon = aliases.get(str(row.get("Khung", row.get("Horizon", ""))).strip().upper())
        if outcome not in {"WIN", "LOSS"} or horizon is None:
            continue
        event_type = str(row.get("Loại sự kiện", "")).strip().upper()
        if event_type and not event_type.startswith("SIGNAL_"):
            continue
        counts[horizon] += 1
    return counts


# ---------------- V10.0.11-R5 audit helpers ----------------
MIGRATION_EFFECTIVE_DATE = "2026-12-28"
MIGRATED_HNX_SYMBOLS_ARE_HOSE = True

def exchange_as_of(symbol, session_date, migrated_symbols=None):
    """Return exchange applicable on a historical session, not today's exchange."""
    sym = str(symbol or "").strip().upper()
    dt = pd.Timestamp(session_date).date()
    migrated = set(str(x).strip().upper() for x in (migrated_symbols or []))
    if sym in migrated:
        return "HNX" if dt < pd.Timestamp(MIGRATION_EFFECTIVE_DATE).date() else "HOSE"
    return None

def price_band_pct(exchange, session_date, symbol=None, migrated_symbols=None):
    """Historical daily price band; explicit UNKNOWN when listing-specific exceptions apply."""
    ex = str(exchange or "").strip().upper()
    if symbol and migrated_symbols is not None and str(symbol).upper() in set(migrated_symbols):
        ex = exchange_as_of(symbol, session_date, migrated_symbols)
    if ex == "HOSE":
        return 7.0
    if ex == "HNX":
        return 10.0
    if ex == "UPCOM":
        return 15.0
    return None

def _is_unit_probability(value):
    try:
        number = float(str(value).replace("%", ""))
        return 0.0 <= number <= 1.0
    except Exception:
        return False


def brier_by_horizon(events, model_version=None):
    """Compute Brier from finalized, timestamped binary prediction outcomes only."""
    aliases = {"T2":"T+2","T+2":"T+2","T3":"T+3","T+3":"T+3","T10":"T+10","T+10":"T+10"}
    result = {h: {"brier": None, "sample_size": 0} for h in ("T+2","T+3","T+10")}
    buckets = {h: [] for h in result}
    for row in events or []:
        if not isinstance(row, dict):
            continue
        if model_version is not None and str(row.get("Model_Version","")).strip() != str(model_version).strip():
            continue
        if str(row.get("Outcome","")).upper() not in {"WIN","LOSS"}:
            continue
        event_type = str(row.get("Loại sự kiện","")).upper()
        if event_type and not event_type.startswith("SIGNAL_"):
            continue
        h = aliases.get(str(row.get("Khung", row.get("Horizon",""))).upper().strip())
        if h is None:
            continue
        if row.get("AI_Probability") not in (None, ""):
            raw_p = row.get("AI_Probability")
            scale = 100.0  # Canonical AI_Probability is stored in percentage points (0..100).
        elif row.get("AI_Prob") not in (None, ""):
            raw_p = row.get("AI_Prob")
            scale = 100.0
        else:
            raw_p = row.get("Probability")
            scale = 1.0 if str(raw_p).strip().endswith("%") is False and _is_unit_probability(raw_p) else 100.0
        try:
            p = float(str(raw_p).replace("%", "")) / scale
        except Exception:
            continue
        if not 0 <= p <= 1:
            continue
        y = 1.0 if str(row["Outcome"]).upper() == "WIN" else 0.0
        buckets[h].append((p-y)**2)
    for h, vals in buckets.items():
        result[h] = {"brier": float(np.mean(vals)) if vals else None, "sample_size": len(vals)}
    return result

def geopolitical_risk_score(events):
    """Independent event score; does not mutate or feed Macro_Risk_Score."""
    rows = list(events or [])
    if not rows:
        return {"Geopolitical_Risk": None, "status": "NO_VERIFIED_EVENTS", "event_count": 0}
    score = 0
    for item in rows:
        if isinstance(item, dict):
            severity = str(item.get("severity", item.get("risk_level",""))).upper()
            verified = bool(item.get("verified", item.get("source_verified", False)))
        else:
            severity, verified = "", False
        if not verified:
            continue
        score += {"CRITICAL": 35, "HIGH": 25, "MEDIUM": 12, "LOW": 5}.get(severity, 0)
    return {"Geopolitical_Risk": min(100, score), "status": "VERIFIED_EVENTS" if score else "NO_VERIFIED_EVENTS",
            "event_count": len(rows)}


def unified_decision_gate(simulation_input, policy_evaluator):
    """Single public entry point for production decisions.

    The App supplies its established nine-step policy evaluator (including portfolio
    and Monte Carlo context). This function applies fail-closed contract validation
    before invoking it, then normalizes the returned decision envelope.
    """
    data = dict(simulation_input or {})
    required = ("data_status", "market_status", "macro_status", "news_status",
                "horizon", "prediction", "risk_metrics", "data_timestamp")
    missing = [key for key in required if key not in data]
    horizon = str(data.get("horizon", "")).upper().strip()
    if horizon not in HORIZONS:
        missing.append("horizon_invalid")
    if missing:
        return {
            "symbol": data.get("symbol", ""),
            "status": "DATA_UNAVAILABLE",
            "scale": 0.0,
            "scenario": "NEUTRAL",
            "horizon": horizon or "UNKNOWN",
            "probabilities": {},
            "risk_flags": [],
            "rejection_reasons": ["FAIL_CLOSED_MISSING_CONTRACT:" + ",".join(missing)],
            "decision_reason": "DATA_UNAVAILABLE: thiếu hợp đồng dữ liệu bắt buộc",
            "gate_version": BUILD,
            "model_version": data.get("model_version", ""),
            "data_timestamp": data.get("data_timestamp"),
        }
    if not callable(policy_evaluator):
        raise TypeError("policy_evaluator must be callable")
    result = policy_evaluator(data)
    if not isinstance(result, dict):
        raise TypeError("policy_evaluator must return dict")
    result = dict(result)
    result["gate_version"] = BUILD
    result["gate_source"] = "CORE_UNIFIED_DECISION_GATE"
    return result


