"""Governed V10.0.7–V10.0.11 core helpers for AI Stock Market Simulator.
Pure functions; no network, UI, or trading execution side effects.
"""
from __future__ import annotations
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import json
import pandas as pd
import numpy as np

BUILD = "V10.0.11-R10"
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




# ---------------- V10.0.11-R7 consolidated reliability modules ----------------
from hashlib import sha256
from collections import defaultdict

MIGRATION_EFFECTIVE_DATE = "2026-12-28"


def exchange_continuity(symbol, session_date, security_master_exchange=None, migrated_symbols=None):
    """Date-aware exchange identity. Migrated symbols retain HNX history before cutover."""
    sym = str(symbol or "").strip().upper()
    if not sym:
        return {"exchange": "UNKNOWN", "status": "INVALID_SYMBOL"}
    try:
        day = pd.Timestamp(session_date).date()
    except Exception:
        return {"exchange": "UNKNOWN", "status": "INVALID_DATE"}
    migrated = {str(x).strip().upper() for x in (migrated_symbols or [])}
    if sym in migrated:
        return {"exchange": "HNX" if day < pd.Timestamp(MIGRATION_EFFECTIVE_DATE).date() else "HOSE",
                "status": "HISTORICAL_MIGRATION_RESOLVED", "effective_date": MIGRATION_EFFECTIVE_DATE}
    ex = str(security_master_exchange or "").upper().strip()
    if ex in {"HOSE", "HNX", "UPCOM"}:
        return {"exchange": ex, "status": "SECURITY_MASTER"}
    return {"exchange": "UNKNOWN", "status": "EXCHANGE_UNRESOLVED"}


def historical_price_band(symbol, session_date, security_master_exchange=None, migrated_symbols=None):
    ex = exchange_continuity(symbol, session_date, security_master_exchange, migrated_symbols)
    bands = {"HOSE": 7.0, "HNX": 10.0, "UPCOM": 15.0}
    return {**ex, "price_band_pct": bands.get(ex["exchange"])}


def normalize_paper_order(record):
    """Normalize legacy order without guessing missing historical fees or fills."""
    row = dict(record or {})
    legacy = not row.get("State")
    if legacy:
        life = str(row.get("Vòng đời", "")).upper()
        row["State"] = "CLOSED" if life == "CLOSED" else "FILLED" if life == "OPEN" else "LEGACY_INCOMPLETE"
    row.setdefault("Transition_History", [])
    row.setdefault("Order_ID", row.get("Order_ID") or sha256(
        f"{row.get('Mã CP','')}|{row.get('Ngày vào','')}|{row.get('Khối lượng','')}|{row.get('Giá vào (đ)','')}".encode()
    ).hexdigest()[:20])
    row["Legacy_Migration"] = bool(legacy)
    if row.get("roundtrip_cost_pct") in (None, ""):
        row["Cost_Status"] = "LEGACY_INCOMPLETE"
    else:
        try:
            cost = float(str(row["roundtrip_cost_pct"]).replace("%", ""))
            row["Cost_Status"] = "VALID" if 0 <= cost <= 5 else "INVALID_COST_DATA"
        except Exception:
            row["Cost_Status"] = "INVALID_COST_DATA"
    return row


def paper_order_transition(record, action, quantity=None, price=None, timestamp=None):
    row = normalize_paper_order(record)
    state = str(row.get("State", "CREATED")).upper()
    action = str(action).upper()
    transitions = {
        "CREATED": {"SUBMIT": "PENDING", "CANCEL": "CANCELLED"},
        "PENDING": {"PARTIAL_FILL": "PARTIAL_FILL", "FILL": "FILLED", "CANCEL": "CANCELLED"},
        "PARTIAL_FILL": {"PARTIAL_FILL": "PARTIAL_FILL", "FILL": "FILLED", "CANCEL": "CANCELLED"},
        "FILLED": {"CLOSE": "CLOSED"},
    }
    target = transitions.get(state, {}).get(action)
    if not target:
        raise ValueError(f"Invalid paper transition: {state}->{action}")
    stamp = parse_timestamp(timestamp or datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).isoformat()).isoformat()
    entry = {"from": state, "to": target, "action": action, "at": stamp}
    if quantity is not None:
        q = int(quantity)
        if q <= 0: raise ValueError("quantity_must_be_positive")
        entry["quantity"] = q
        row["Filled_Quantity"] = int(row.get("Filled_Quantity", 0) or 0) + q if action in {"FILL", "PARTIAL_FILL"} else int(row.get("Filled_Quantity", 0) or 0)
    if price is not None:
        p = float(price)
        if p <= 0: raise ValueError("price_must_be_positive")
        entry["price"] = p
    row["State"] = target
    row["State_Updated_At"] = stamp
    row["Transition_History"].append(entry)
    return row


def paper_nav_audit(cash, positions, price_map, initial_cash=None):
    """NAV = cash + marked open positions; unknown prices make NAV incomplete."""
    cash_value = float(cash)
    market_value = 0.0
    missing = []
    for pos in positions or []:
        if str(pos.get("State", "FILLED")).upper() not in {"FILLED", "PARTIAL_FILL"}:
            continue
        sym = str(pos.get("Symbol", pos.get("Mã CP", ""))).upper()
        qty = int(pos.get("Open_Quantity", pos.get("Khối lượng", 0)) or 0)
        px = price_map.get(sym)
        if px is None or float(px) <= 0:
            missing.append(sym); continue
        market_value += qty * float(px)
    nav = cash_value + market_value
    return {"status": "INCOMPLETE" if missing else "PASS", "cash": cash_value,
            "market_value": market_value, "nav": nav, "missing_prices": sorted(set(missing)),
            "initial_cash": initial_cash, "reconciled": not missing}


def verify_geopolitical_events(events, as_of=None):
    """Only independently verified, time-valid events contribute to the separate score."""
    cutoff = parse_timestamp(as_of or datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).isoformat())
    verified, excluded = [], []
    weights = {"LOW": 5, "MEDIUM": 12, "HIGH": 25, "CRITICAL": 35}
    for raw in events or []:
        item = dict(raw or {})
        try:
            event_ts = parse_timestamp(item.get("event_timestamp"))
            verified_flag = item.get("source_verified") is True and bool(item.get("source_url")) and bool(item.get("verification_method"))
            severity = str(item.get("severity", "")).upper()
            if not verified_flag or event_ts > cutoff or severity not in weights:
                excluded.append({"event_id": item.get("event_id"), "reason": "UNVERIFIED_OR_INVALID"})
                continue
            item["event_timestamp"] = event_ts.isoformat()
            verified.append(item)
        except Exception:
            excluded.append({"event_id": item.get("event_id"), "reason": "INVALID_TIMESTAMP_OR_SCHEMA"})
    raw_score = sum(weights[x["severity"].upper()] for x in verified)
    score = min(100, raw_score) if verified else None
    return {"Geopolitical_Risk": score, "status": "VERIFIED_EVENTS" if verified else "NO_VERIFIED_EVENTS",
            "verified_events": verified, "excluded_events": excluded, "event_count": len(verified)}


def decision_audit_strict(rows, allowed_statuses=("APPROVED", "WARNING")):
    """Read-only final-output audit; reject unknown/missing gate state and any rejected leak."""
    findings=[]
    for i, row in enumerate(rows or []):
        status = str(row.get("status", row.get("Master Gate", ""))).upper()
        included = bool(row.get("included_in_top_picks", row.get("In_Top_Picks", False)))
        if included and status not in set(allowed_statuses):
            findings.append({"row": i, "issue": "GATE_LEAK", "gate_status": status or "MISSING"})
        if included and not row.get("symbol", row.get("Mã CP")):
            findings.append({"row": i, "issue": "MISSING_SYMBOL"})
    leaks = sum(x["issue"] == "GATE_LEAK" for x in findings)
    return {"status": "FAIL" if findings else "PASS", "rows_audited": len(rows or []),
            "gate_leak": leaks, "findings": findings}


def ledger_integrity_audit(events):
    findings=[]; seen=set()
    finals={"WIN","LOSS","NO_VALID_PRICE","LEGACY_INCOMPLETE","INVALID_COST_DATA","EXPIRED_NO_DATA","CLOSED_CORPORATE_ACTION","INVALID_DATE"}
    for i,row in enumerate(events or []):
        key=row.get("Dedupe_Key")
        if key:
            if key in seen: findings.append({"row":i,"issue":"DUPLICATE_DEDUPE_KEY","key":key})
            seen.add(key)
        outcome=str(row.get("Outcome", "PENDING")).upper()
        if outcome in finals and outcome in {"PENDING","EVALUATION_PENDING"}:
            findings.append({"row":i,"issue":"FINAL_OUTCOME_OVERWRITE"})
        ts=validate_prediction_timestamps(row.get("Data_Timestamp"), row.get("Prediction_Timestamp"))
        if row.get("Data_Timestamp") and row.get("Prediction_Timestamp") and not ts["valid"]:
            findings.append({"row":i,"issue":"TIMESTAMP_INTEGRITY"})
    return {"status":"FAIL" if findings else "PASS","rows_audited":len(events or []),"findings":findings}


def drift_monitor(events, model_version=None, minimum_oos=30):
    counts=oos_sample_counts(events, model_version=model_version)
    return {h:{"completed_oos":n,"required_oos":minimum_oos,"status":"READY_FOR_REVIEW" if n>=minimum_oos else "INSUFFICIENT_OOS","remaining":max(0,minimum_oos-n)} for h,n in counts.items()}


def eod_reconciliation(snapshot, expected_session_date, required_exchanges=("HOSE","UPCOM")):
    if not isinstance(snapshot, pd.DataFrame) or snapshot.empty:
        return {"status":"FAIL","reasons":["EMPTY_EOD_SNAPSHOT"]}
    reasons=[]
    if "session_date" not in snapshot or set(snapshot["session_date"].astype(str).str[:10]) != {str(expected_session_date)[:10]}:
        reasons.append("SESSION_DATE_MISMATCH")
    if "Exchange" not in snapshot:
        reasons.append("EXCHANGE_FIELD_MISSING")
    else:
        present=set(snapshot["Exchange"].astype(str).str.upper())
        for ex in required_exchanges:
            if ex not in present: reasons.append(f"MISSING_EXCHANGE:{ex}")
    if "CK" in snapshot and snapshot["CK"].astype(str).str.upper().duplicated().any():
        reasons.append("DUPLICATE_SYMBOLS")
    if "Gia" in snapshot and pd.to_numeric(snapshot["Gia"],errors="coerce").isna().any():
        reasons.append("INVALID_PRICE_ROWS")
    return {"status":"PASS" if not reasons else "FAIL","rows":len(snapshot),"reasons":reasons,
            "session_date":str(expected_session_date)[:10]}


class ApiCircuitBreaker:
    """Small in-process breaker. Persist state externally if cross-session durability is required."""
    def __init__(self, threshold=3, cooldown_seconds=300):
        self.threshold=int(threshold); self.cooldown_seconds=int(cooldown_seconds)
        self.failures=0; self.opened_at=None
    def allow(self, now=None):
        current=float(now if now is not None else datetime.now(timezone.utc).timestamp())
        if self.opened_at is None: return True
        if current-self.opened_at >= self.cooldown_seconds:
            self.opened_at=None; self.failures=0; return True
        return False
    def record(self, status_code=None, now=None):
        current=float(now if now is not None else datetime.now(timezone.utc).timestamp())
        if status_code in (403,429) or (status_code is not None and int(status_code)>=500):
            self.failures+=1
            if self.failures>=self.threshold and self.opened_at is None: self.opened_at=current
        elif status_code is not None and 200<=int(status_code)<400:
            self.failures=0; self.opened_at=None
        return {"state":"OPEN" if self.opened_at is not None else "CLOSED","failures":self.failures,"opened_at":self.opened_at}


def github_retry_plan(http_status, attempt, max_retries=2):
    """409/422 require GET->MERGE->PUT retry; caller must reload latest remote SHA each attempt."""
    status=int(http_status)
    if status in (409,422) and int(attempt)<max_retries:
        return {"action":"RELOAD_MERGE_RETRY","retry":True,"next_attempt":int(attempt)+1}
    if status in (409,422): return {"action":"CONFLICT_EXHAUSTED","retry":False,"next_attempt":int(attempt)}
    if status in (403,429): return {"action":"CIRCUIT_BREAKER_COOLDOWN","retry":False,"next_attempt":int(attempt)}
    return {"action":"SUCCESS" if 200<=status<300 else "FAIL", "retry":False,"next_attempt":int(attempt)}


# ---------------- R8: Core-owned nine-step production decision policy ----------------
def evaluate_nine_step_policy(simulation_input: dict, simulation_fn, model_version="V10.0.11-R9", default_roundtrip_cost_pct=0.60) -> dict:
    # Cong kiem soat 9 buoc duy nhat (V10.0.7: Khoa doc lap T2/T3/T10 + RSS 4 trang thai + Nguong thu nghiem WARNING 52% + Chi phi dong bo)
    WARNING_TEST_THRESHOLD = 52.0
    sym = simulation_input.get("symbol", "")
    d_stat = simulation_input.get("data_status", "UNTRUSTED")
    d_ts = simulation_input.get("data_timestamp", None)
    mkt_stat = simulation_input.get("market_status", "DATA_UNAVAILABLE")
    mkt_scale = float(simulation_input.get("market_scale", 0.0))
    mkt_high_vol = bool(simulation_input.get("market_high_vol", False))
    mac_stat = simulation_input.get("macro_status", "DATA_UNAVAILABLE")
    mac_score = int(simulation_input.get("macro_risk_score", -50))
    news_stat = simulation_input.get("news_status", "NEWS_UNAVAILABLE")
    news_score = simulation_input.get("news_risk_score")
    geo_score = simulation_input.get("geopolitical_risk_score")
    geo_status = str(simulation_input.get("geopolitical_risk_status", "NO_VERIFIED_EVENTS")).upper()
    ai_st2 = simulation_input.get("ai_status_t2", "DISABLED")
    ai_st3 = simulation_input.get("ai_status_t3", "DISABLED")
    ai_st10 = simulation_input.get("ai_status_t10", "DISABLED")
    pred = simulation_input.get("prediction", {})
    risk_m = simulation_input.get("risk_metrics", {})
    m_ver = simulation_input.get("model_version", model_version)
    horizon = simulation_input.get("horizon", "T3")
    is_reb = bool(simulation_input.get("is_t3_rebound", False))
    cost_pct = float(simulation_input.get("roundtrip_cost_pct", default_roundtrip_cost_pct))
    sm_tradable = bool(simulation_input.get("sm_tradable", True))
    sm_trading_st = str(simulation_input.get("sm_trading_status", "ACTIVE_TRADABLE"))
    sm_gap_reason = str(simulation_input.get("sm_gap_reason", "NONE"))
    sm_scope_allowed = bool(simulation_input.get("sm_scope_allowed", True))
    rejections, risk_flags = [], []
    if not sm_tradable:
        gap_note = f" | Nguyên nhân: {sm_gap_reason}" if sm_gap_reason and sm_gap_reason != "NONE" else ""
        rejections.append(f"Security Master chưa xác minh điều kiện giao dịch ({sm_trading_st}{gap_note})")
    elif not sm_scope_allowed:
        rejections.append("Phạm vi sàn của mã chưa được Security Master xác minh đủ điều kiện Top Picks (Scope Permission)")
    # Buoc 1 & 2: Kiem tra chat luong & tuoi du lieu
    if d_stat in ["DATA_UNAVAILABLE", "UNTRUSTED"]:
        rejections.append("Dữ liệu lịch sử không đáng tin cậy (DATA_UNAVAILABLE)")
    elif d_stat in ["DATA_WARNING", "DEGRADED"]:
        risk_flags.append("Dữ liệu lịch sử có độ trễ hoặc thiếu trường phụ (DATA_WARNING)")
    # Buoc 3: Kiem tra trang thai thi truong & Bien dong cao (HIGH_VOLATILITY)
    if mkt_stat in ["DATA_UNAVAILABLE", "CRASH"]:
        rejections.append(f"Thị trường chung ở trạng thái {mkt_stat} (Khóa giao dịch)")
    elif mkt_scale <= 0.0 and not is_reb:
        rejections.append(f"Xu hướng thị trường chung xấu ({mkt_stat}, scale = 0%)")
    if mkt_high_vol:
        risk_flags.append("Biến động chỉ số cao (HIGH_VOLATILITY — Giới hạn tối đa 50% NAV)")
    # Buoc 4: Kiem tra Macro Risk (Khoa cung DATA_UNAVAILABLE, khong ngoai le BULL)
    if mac_stat == "DATA_UNAVAILABLE":
        rejections.append("Thiếu dữ liệu vĩ mô trọng yếu (DATA_UNAVAILABLE — Khóa giải ngân)")
    elif (mac_stat == "HIGH_RISK" or mac_score <= -40) and mkt_stat != "BULL":
        rejections.append(f"Rủi ro vĩ mô 3 tầng cao ({mac_stat} | Macro Score: {mac_score:+d}/100)")
    elif mac_stat == "CAUTION" or mac_score < 0 or mac_stat == "HIGH_RISK":
        risk_flags.append(f"Vĩ mô thận trọng (Macro Score: {mac_score:+d}/100 — Giới hạn tối đa 50% NAV)")
    # Buoc 5: Kiem tra News Risk (4 trang thai chuan: NEWS_GOOD / NEWS_CLEAR / NEWS_BAD / NEWS_UNAVAILABLE)
    if news_stat in ["NEWS_BAD", "BAD"] or (news_score is not None and news_score <= -50):
        rejections.append(f"Rủi ro tin tức doanh nghiệp tiêu cực ({news_stat} | Score: {news_score})")
    elif news_stat == "NEWS_UNAVAILABLE":
        risk_flags.append("Không truy cập được nguồn tin doanh nghiệp (NEWS_UNAVAILABLE — Hạ tối đa 50% NAV)")
    elif news_score is not None and news_score < 0:
        risk_flags.append(f"Tin tức doanh nghiệp cần lưu ý (News Score: {news_score:+d}/100)")
    # Geopolitical_Risk is an independent risk axis; never fold it into Macro_Risk_Score.
    if geo_status in {"DATA_UNAVAILABLE", "UNVERIFIED_EVENTS"}:
        risk_flags.append("Địa chính trị chưa xác minh đầy đủ — không suy diễn thành rủi ro bằng 0")
    elif geo_score is not None:
        try:
            if not 0 <= float(geo_score) <= 100:
                rejections.append("Geopolitical_Risk ngoài phạm vi 0..100")
            elif float(geo_score) >= 70:
                rejections.append(f"Rủi ro địa chính trị nghiêm trọng ({float(geo_score):.0f}/100)")
            elif float(geo_score) >= 40:
                risk_flags.append(f"Rủi ro địa chính trị cao ({float(geo_score):.0f}/100 — giới hạn tỷ trọng)")
        except Exception:
            rejections.append("Geopolitical_Risk không hợp lệ")
    # Buoc 6 & 7: Khoa doc lap 3 chan troi AI (Tuyet doi khong fallback cheo) & Kiem tra R:R
    target_ai_st = ai_st2 if horizon == "T2" else (ai_st3 if horizon == "T3" else ai_st10)
    p2_val = pred.get("p2")
    p3_val = pred.get("p3")
    p10_val = pred.get("p10")
    rr_val = float(risk_m.get("rr_ratio", 0.0))
    if target_ai_st not in ["ACTIVE", "WARNING"]:
        rejections.append(f"Mô hình AI khung {horizon} không khả dụng ({target_ai_st})")
    elif target_ai_st == "WARNING":
        risk_flags.append(f"AI {horizon} ở trạng thái WARNING (Áp dụng ngưỡng thử nghiệm >= {WARNING_TEST_THRESHOLD:.0f}% & giới hạn 50% NAV)")
    if horizon == "T2":
        min_p2 = WARNING_TEST_THRESHOLD if target_ai_st == "WARNING" else 50.0
        if p2_val is None or p2_val < min_p2:
            rejections.append(f"Xác suất AI T+2 độc lập không đạt ({p2_val if p2_val is not None else 'N/A'}% < {min_p2:.0f}%)")
    elif horizon == "T3":
        min_p3 = WARNING_TEST_THRESHOLD if target_ai_st == "WARNING" else 50.0
        if p3_val is None or p3_val < min_p3:
            rejections.append(f"Xác suất AI T+3 độc lập không đạt ({p3_val if p3_val is not None else 'N/A'}% < {min_p3:.0f}%)")
    elif horizon == "T10":
        # Keep the same probability floors across independent horizons.
        min_p10 = WARNING_TEST_THRESHOLD if target_ai_st == "WARNING" else 50.0
        if p10_val is None or p10_val < min_p10:
            rejections.append(f"Xác suất AI T+10 độc lập không đạt ({p10_val if p10_val is not None else 'N/A'}% < {min_p10:.0f}%)")
    if rr_val < 1.3:
        rejections.append(f"Tỷ lệ Lợi nhuận/Rủi ro thấp (R:R {rr_val}:1 < 1.3:1)")
    # Buoc 8: Tong hop kich ban tuong lai & du bao T+2 (Truyen dung horizon & roundtrip_cost_pct)
    sim_mc = simulation_fn(
        curr_p=float(risk_m.get("curr_p", 0.0)),
        atr_val=float(risk_m.get("atr_val", 0.0)),
        sl_p=float(risk_m.get("sl_p", 0.0)),
        tp_p=float(risk_m.get("tp_p", 0.0)),
        p3=p3_val, p10=p10_val, p2=p2_val,
        horizon=horizon, roundtrip_cost_pct=cost_pct
    )
    if sim_mc["uncertainty"] == "HIGH":
        risk_flags.append("Độ biến động tương lai cao (Uncertainty: HIGH)")
    # Buoc 9: Quyet dinh cuoi cung & ty trong von (Chuan 4 trang thai V10.0.7 + Decision Trace)
    if d_stat in ["DATA_UNAVAILABLE", "UNTRUSTED"] or mkt_stat == "DATA_UNAVAILABLE" or mac_stat == "DATA_UNAVAILABLE":
        status = "DATA_UNAVAILABLE"
        scale = 0.0
        scenario = "NEUTRAL"
        decision_reason = "DATA_UNAVAILABLE: " + (" | ".join(rejections) if rejections else "Thiếu dữ liệu lõi")
    elif rejections:
        status = "REJECTED"
        scale = 0.0
        scenario = "BEARISH" if mkt_stat in ["BEAR", "CRASH"] else "NEUTRAL"
        decision_reason = "REJECTED: " + " | ".join(rejections)
    else:
        scale = 0.25 if (mkt_scale <= 0.0 and is_reb) else mkt_scale
        if mac_stat in ["CAUTION", "HIGH_RISK"] or mkt_high_vol or news_stat == "NEWS_UNAVAILABLE":
            scale = min(scale, 0.5)
        if target_ai_st == "WARNING" or d_stat in ["DATA_WARNING", "DEGRADED"]:
            scale = min(scale, 0.5)
        port_risk = simulation_input.get("portfolio_risk")
        if isinstance(port_risk, dict):
            scale = min(scale, float(port_risk.get("scale_cap", 1.0)))
            for pf in port_risk.get("flags", list()):
                if pf not in risk_flags:
                    risk_flags.append(pf)
        status = "APPROVED" if (scale >= 1.0 and not risk_flags) else "WARNING"
        scenario = "BULLISH" if (sim_mc["tp_first_prob"] >= 45.0 and sim_mc["expected_ret_10d"] > 0) else "NEUTRAL"
        if status == "APPROVED":
            decision_reason = f"APPROVED (100% NAV): Đạt chuẩn Gate, Thị trường {mkt_stat}, R:R {rr_val}:1"
        else:
            decision_reason = f"WARNING ({int(scale*100)}% NAV): " + (" | ".join(risk_flags) if risk_flags else f"Hạ tỷ trọng theo {mkt_stat}")
    return {
        "symbol": sym,
        "status": status,
        "scale": scale,
        "scenario": scenario,
        "horizon": horizon,
        "probabilities": {"p2": p2_val, "p3": p3_val, "p10": p10_val, "tp_first": sim_mc["tp_first_prob"], "sl_first": sim_mc["sl_first_prob"], "mc_prob_up_t2": sim_mc["mc_prob_up_t2"] if horizon == "T2" else None, "mc_prob_loss_t2": sim_mc["mc_prob_loss_t2"] if horizon == "T2" else None},
        "expected_return": sim_mc["expected_ret_10d"],
        "expected_ret_t2": sim_mc["expected_ret_t2"] if horizon == "T2" else None,
        "risk_range_t2": sim_mc["risk_range_t2"] if horizon == "T2" else None,
        "scen_probs": sim_mc["scen_probs"],
        "uncertainty": sim_mc["uncertainty"],
        "mc_paths": sim_mc,
        "risk_flags": risk_flags,
        "rejection_reasons": rejections,
        "decision_reason": decision_reason,
        "roundtrip_cost_pct": cost_pct,
        "gate_version": "GATE_V10.0.7",
        "model_version": m_ver,
        "data_timestamp": d_ts
    }

def unified_decision_engine(simulation_input, simulation_fn, model_version="V10.0.11-R9", default_roundtrip_cost_pct=0.60):
    """Single Core-owned Gate: fail-closed contract validation then canonical nine-step policy."""
    data = dict(simulation_input or {})
    required = ("data_status", "market_status", "macro_status", "news_status", "horizon", "prediction", "risk_metrics", "data_timestamp")
    missing = [k for k in required if k not in data]
    if str(data.get("horizon", "")).upper().strip() not in HORIZONS: missing.append("horizon_invalid")
    if missing:
        return {"symbol": data.get("symbol", ""), "status": "DATA_UNAVAILABLE", "scale": 0.0, "scenario": "NEUTRAL", "horizon": data.get("horizon", "UNKNOWN"), "probabilities": {}, "risk_flags": [], "rejection_reasons": ["FAIL_CLOSED_MISSING_CONTRACT:" + ",".join(missing)], "decision_reason": "DATA_UNAVAILABLE: thiếu hợp đồng dữ liệu bắt buộc", "gate_version": BUILD, "model_version": data.get("model_version", model_version), "data_timestamp": data.get("data_timestamp")}
    if not callable(simulation_fn): raise TypeError("simulation_fn must be callable")
    result = evaluate_nine_step_policy(data, simulation_fn, model_version, default_roundtrip_cost_pct)
    result["gate_version"] = BUILD
    result["gate_source"] = "CORE_UNIFIED_DECISION_ENGINE"
    return result


# ---------------- R9: immutable OOS baseline registry ----------------
def baseline_registry_freeze(events, model_version, created_at=None, minimum_samples=100):
    """Build a reproducible baseline from finalized OOS WIN/LOSS only; caller persists the returned record."""
    rows = [dict(x) for x in (events or []) if str(x.get("Model_Version", "")) == str(model_version)
            and str(x.get("Outcome", "")).upper() in {"WIN", "LOSS"}
            and str(x.get("Loại sự kiện", "")).startswith("SIGNAL_")]
    result = {"schema_version": 1, "model_version": str(model_version),
              "created_at": parse_timestamp(created_at or datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).isoformat()).isoformat(),
              "source": "FINALIZED_OOS_LEDGER", "immutable": True, "horizons": {}}
    for h in ("T+2", "T+3", "T+10"):
        vals=[]
        for row in rows:
            if str(row.get("Khung", "")).upper().replace(" ", "") != h.upper().replace(" ", ""):
                continue
            p=row.get("AI_Probability", row.get("AI_Prob", row.get("Probability")))
            try:
                p=float(str(p).replace("%", "")); p=p/100.0 if p>1 else p
                if not 0<=p<=1: continue
                y=1.0 if str(row.get("Outcome", "")).upper()=="WIN" else 0.0
                vals.append((p-y)**2)
            except Exception: continue
        result["horizons"][h]={"sample_size":len(vals), "baseline_brier":(sum(vals)/len(vals) if len(vals)>=minimum_samples else None),
                               "status":"FROZEN" if len(vals)>=minimum_samples else "INSUFFICIENT_OOS", "minimum_samples":int(minimum_samples)}
    payload=json.dumps(result,sort_keys=True,ensure_ascii=False,separators=(",",":"))
    result["registry_id"]=sha256(payload.encode("utf-8")).hexdigest()
    return result

def baseline_registry_validate(record):
    if not isinstance(record,dict) or not record.get("immutable") or record.get("source")!="FINALIZED_OOS_LEDGER":
        return {"status":"FAIL","reason":"INVALID_BASELINE_PROVENANCE"}
    expected=dict(record); rid=expected.pop("registry_id",None)
    payload=json.dumps(expected,sort_keys=True,ensure_ascii=False,separators=(",",":"))
    valid=bool(rid) and sha256(payload.encode("utf-8")).hexdigest()==rid
    return {"status":"PASS" if valid else "FAIL","registry_id":rid,"reason":"OK" if valid else "HASH_MISMATCH"}
