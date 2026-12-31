"""
V11.0 Integrated Digital Market Twin — isolated research layer.
Read-only with respect to V10. No production gate, ledger, or model mutation.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Protocol
from abc import ABC, abstractmethod
from collections import OrderedDict, deque
from threading import RLock
import hashlib, json, math, uuid
import numpy as np
import pandas as pd

V11_BUILD = "V11.0.0"
V11_SCHEMA = "V11_TWIN_SNAPSHOT_V1"
ACTIVE_EXCHANGES = ("HOSE", "UPCOM")
MAX_WORKERS = 3
DEFAULT_MC_PATHS = 1000
MAX_TWIN_SESSIONS = 90
REQUIRED_SSI = {"CK","Exchange","Gia","TC","Cao","Thap","TongKL","session_date","last_updated"}

def _jsonable(value):
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,)): return float(value)
    if isinstance(value, (np.bool_,)): return bool(value)
    if isinstance(value, (pd.Timestamp, datetime)): return value.isoformat()
    if pd.isna(value): return None
    return value

def canonical_hash(payload: dict) -> str:
    raw=json.dumps(payload,ensure_ascii=False,sort_keys=True,separators=(",",":"),default=str).encode()
    return hashlib.sha256(raw).hexdigest()

def validate_ssi_snapshot(frame: pd.DataFrame) -> dict:
    if not isinstance(frame,pd.DataFrame) or frame.empty:
        return {"status":"INVALID","reasons":["EMPTY_OR_NOT_DATAFRAME"]}
    missing=sorted(REQUIRED_SSI-set(frame.columns))
    reasons=[]
    if missing: reasons.append("MISSING_COLUMNS:"+",".join(missing))
    if "CK" in frame:
        if frame["CK"].astype(str).str.strip().eq("").any(): reasons.append("EMPTY_SYMBOL")
        if frame["CK"].astype(str).str.upper().duplicated().any(): reasons.append("DUPLICATE_SYMBOL")
    if "Exchange" in frame:
        ex=set(frame["Exchange"].astype(str).str.upper())
        for required in ACTIVE_EXCHANGES:
            if required not in ex: reasons.append("MISSING_EXCHANGE:"+required)
    if "Gia" in frame:
        p=pd.to_numeric(frame["Gia"],errors="coerce")
        if p.isna().any() or (p<=0).any(): reasons.append("INVALID_PRICE")
    if {"Cao","Thap","Gia"}.issubset(frame.columns):
        hi=pd.to_numeric(frame["Cao"],errors="coerce"); lo=pd.to_numeric(frame["Thap"],errors="coerce")
        px=pd.to_numeric(frame["Gia"],errors="coerce")
        if ((hi<lo)|(px>hi)|(px<lo)).fillna(True).any(): reasons.append("PRICE_OUTSIDE_HIGH_LOW")
    dates=frame["session_date"].astype(str).str[:10].unique().tolist() if "session_date" in frame else []
    if len(dates)!=1: reasons.append("MIXED_OR_MISSING_SESSION_DATE")
    if "sequence_id" in frame:
        seq=pd.to_numeric(frame["sequence_id"],errors="coerce")
        if seq.isna().any() or seq.nunique()!=1: reasons.append("INVALID_SEQUENCE_ID")
    return {"status":"PASS" if not reasons else "INVALID","reasons":reasons,
            "rows":int(len(frame)),"session_date":dates[0] if len(dates)==1 else None,
            "exchange_counts":frame["Exchange"].astype(str).str.upper().value_counts().to_dict() if "Exchange" in frame else {}}

def market_state_snapshot(frame: pd.DataFrame, metadata: dict|None=None, sector_map: dict|None=None, sector_map_version: str|None=None) -> dict:
    audit=validate_ssi_snapshot(frame)
    if audit["status"]!="PASS":
        return {"schema":V11_SCHEMA,"status":"DATA_UNAVAILABLE","audit":audit}
    d=frame.copy()
    d["Gia"]=pd.to_numeric(d["Gia"],errors="coerce")
    d["TC"]=pd.to_numeric(d["TC"],errors="coerce")
    d["TongKL"]=pd.to_numeric(d["TongKL"],errors="coerce").fillna(0)
    eq=d[~d["Exchange"].astype(str).str.upper().eq("INDEX")]
    ret=(eq["Gia"]/eq["TC"].replace(0,np.nan)-1)*100
    breadth={"advance":int((ret>0).sum()),"decline":int((ret<0).sum()),"unchanged":int((ret==0).sum())}
    sectors={}
    if sector_map is not None:
        d["_sector"] = d["CK"].astype(str).str.upper().str.strip().map(
            {str(k).upper().strip(): str(v) for k,v in sector_map.items()}
        ).fillna("UNKNOWN")
        eq_sector = eq.copy()
        eq_sector["_sector"] = d.loc[eq_sector.index, "_sector"]
        for sector, group in eq_sector.groupby("_sector", dropna=False):
            gret = (pd.to_numeric(group["Gia"],errors="coerce") /
                    pd.to_numeric(group["TC"],errors="coerce").replace(0,np.nan)-1)*100
            sectors[str(sector)] = {
                "symbols": int(group["CK"].astype(str).str.upper().nunique()),
                "advance": int((gret>0).sum()), "decline": int((gret<0).sum()),
                "unchanged": int((gret==0).sum()),
                "mean_return_pct": float(gret.mean()) if gret.notna().any() else None,
                "total_volume": float(pd.to_numeric(group["TongKL"],errors="coerce").fillna(0).sum())
            }
    sector_version = sector_map_version or (canonical_hash(sector_map) if sector_map is not None else "NOT_PROVIDED")
    snap={"schema":V11_SCHEMA,"status":"VALID","build":V11_BUILD,
          "session_date":audit["session_date"],"generated_at":str(d["last_updated"].iloc[0]),
          "rows":len(d),"equity_rows":len(eq),"exchange_counts":audit["exchange_counts"],
          "breadth":breadth,"median_return_pct":float(ret.median()) if ret.notna().any() else None,
          "total_volume":float(eq["TongKL"].sum()),"sectors":sectors,"sector_map_version":sector_version,"metadata":metadata or {}}
    snap["input_snapshot_id"]=canonical_hash(snap)
    return snap

def build_stock_twin_rows(frame: pd.DataFrame, snapshot_id: str) -> pd.DataFrame:
    if validate_ssi_snapshot(frame)["status"]!="PASS": raise ValueError("SSI snapshot invalid")
    d=frame.copy()
    d["Input_Snapshot_ID"]=snapshot_id
    d["Twin_Build"]=V11_BUILD
    d["Twin_Created_At"]=datetime.now(timezone.utc).isoformat()
    return d

def replay_snapshots(frames: Iterable[pd.DataFrame]) -> pd.DataFrame:
    rows=[]
    for frame in frames:
        state=market_state_snapshot(frame)
        rows.append({"session_date":state.get("session_date"),"status":state["status"],
                     "input_snapshot_id":state.get("input_snapshot_id"),
                     "rows":state.get("rows"),"breadth_advance":state.get("breadth",{}).get("advance"),
                     "breadth_decline":state.get("breadth",{}).get("decline")})
    return pd.DataFrame(rows)

def monte_carlo_scenarios(last_price: float, daily_vol_pct: float, horizon_sessions: int=10,
                          paths: int=DEFAULT_MC_PATHS, seed: int=11) -> dict:
    p=float(last_price); vol=float(daily_vol_pct)
    if not math.isfinite(p) or p<=0 or not math.isfinite(vol) or vol<0:
        raise ValueError("Invalid price or volatility")
    if not 1<=int(paths)<=10000 or not 1<=int(horizon_sessions)<=60: raise ValueError("Simulation bounds exceeded")
    rng=np.random.default_rng(seed)
    # Geometric random walk with zero drift: scenario mechanics, not calibrated prediction.
    shocks=rng.normal(-0.5*(vol/100)**2, (vol/100), size=(int(paths),int(horizon_sessions)))
    terminal=p*np.exp(shocks.sum(axis=1))
    qs=np.quantile(terminal,[.10,.25,.50,.75,.90])
    return {"status":"SIMULATED_NOT_CALIBRATED","paths":int(paths),"horizon_sessions":int(horizon_sessions),
            "last_price":p,"daily_vol_pct":vol,
            "P10":float(qs[0]),"P25":float(qs[1]),"P50":float(qs[2]),"P75":float(qs[3]),"P90":float(qs[4]),
            "prob_up_pct":float((terminal>p).mean()*100),"seed":int(seed)}

def counterfactual_scenarios(base: dict, shocks: dict) -> dict:
    allowed={"market_return_pct","fx_change_pct","oil_change_pct","liquidity_change_pct"}
    unknown=set(shocks)-allowed
    if unknown: raise ValueError("Unsupported shock fields: "+",".join(sorted(unknown)))
    out={"base":dict(base),"assumptions":dict(shocks),"status":"MECHANICAL_SCENARIO_NOT_CAUSAL"}
    out["mechanical_adjustment_pct"]=float(sum(float(v) for v in shocks.values()))
    return out

def agent_review(snapshot: dict) -> dict:
    if snapshot.get("status")!="VALID": return {"status":"DATA_UNAVAILABLE","agents":[]}
    breadth=snapshot.get("breadth",{})
    a=int(breadth.get("advance",0)); d=int(breadth.get("decline",0))
    agents=[
      {"agent":"Market Structure","finding":"ADVANCE_DOMINANT" if a>d else ("DECLINE_DOMINANT" if d>a else "BALANCED"),"evidence":{"advance":a,"decline":d}},
      {"agent":"Data Integrity","finding":"PASS","evidence":{"snapshot_id":snapshot.get("input_snapshot_id"),"rows":snapshot.get("rows")}},
      {"agent":"Risk Review","finding":"REQUIRES_HUMAN_REVIEW","evidence":{"model_action":"NO_CHANGE_TO_V10_GATE"}}
    ]
    return {"status":"RESEARCH_ONLY","agents":agents,"consensus":"NO_AUTOMATIC_PRODUCTION_ACTION"}

def attribution_stub(prediction: dict, realized: dict|None=None) -> dict:
    return {"status":"INSUFFICIENT_EVIDENCE" if not realized else "DESCRIPTIVE_ONLY",
            "prediction":prediction or {},"realized":realized or {},
            "causal_claim":"NOT_ESTABLISHED"}

# ---------------- Compute plug-in contract (V11 local/session backend) ----------------
@dataclass
class ComputeStatus:
    job_id: str
    state: str = "PENDING"
    detail: str = ""
    created_at: str = ""
    updated_at: str = ""
    input_snapshot_id: str = ""

    def as_dict(self) -> dict:
        return {"job_id":self.job_id,"status":self.state,"detail":self.detail[:500],
                "created_at":self.created_at,"updated_at":self.updated_at,
                "input_snapshot_id":self.input_snapshot_id,"compute_backend":"LOCAL_SESSION"}

class ComputeInterface(ABC):
    """Swappable execution backend contract; V11 defaults to local in-memory execution."""
    @abstractmethod
    def submit(self, fn, *args, **kwargs): ...

class LocalComputeBackend(ComputeInterface):
    def submit(self, fn, *args, **kwargs):
        return fn(*args, **kwargs)

class JobQueue:
    def __init__(self, max_workers: int = MAX_WORKERS, max_pending: int = 32):
        self.max_workers = min(MAX_WORKERS, max(1, int(max_workers)))
        self._queue = deque(maxlen=max(1,int(max_pending)))
        self._lock = RLock()
    def put(self, job_id: str) -> bool:
        with self._lock:
            if len(self._queue) >= self._queue.maxlen: return False
            self._queue.append(str(job_id)); return True
    def get(self):
        with self._lock: return self._queue.popleft() if self._queue else None
    def __len__(self):
        with self._lock: return len(self._queue)

class ResultStore:
    def __init__(self, max_entries: int = 128):
        self.max_entries=max(1,int(max_entries)); self._data=OrderedDict(); self._lock=RLock()
    def get(self, snapshot_id: str, task_key: str):
        key=(str(snapshot_id),str(task_key))
        with self._lock:
            value=self._data.get(key)
            if value is not None: self._data.move_to_end(key)
            return value
    def put(self, snapshot_id: str, task_key: str, result):
        key=(str(snapshot_id),str(task_key))
        with self._lock:
            self._data[key]=result; self._data.move_to_end(key)
            while len(self._data)>self.max_entries: self._data.popitem(last=False)
    def __len__(self): return len(self._data)

class JobManager:
    def __init__(self, backend: ComputeInterface|None=None, queue: JobQueue|None=None, store: ResultStore|None=None):
        self.backend=backend or LocalComputeBackend(); self.queue=queue or JobQueue()
        self.store=store or ResultStore(); self.jobs={}; self._lock=RLock()
    def run(self, input_snapshot_id: str, task_key: str, fn, *args, **kwargs) -> dict:
        if not input_snapshot_id: raise ValueError("Input_Snapshot_ID is required")
        cached=self.store.get(input_snapshot_id,task_key)
        job_id=str(uuid.uuid4())
        now=datetime.now(timezone.utc).isoformat()
        if cached is not None:
            status=ComputeStatus(job_id,"SUCCEEDED","CACHE_HIT",now,now,input_snapshot_id)
            with self._lock: self.jobs[job_id]=status
            return {"status":status.as_dict(),"result":cached,"cache_hit":True}
        status=ComputeStatus(job_id,"PENDING","",now,now,input_snapshot_id)
        if not self.queue.put(job_id):
            status.state="REJECTED"; status.detail="QUEUE_FULL"
            with self._lock: self.jobs[job_id]=status
            return {"status":status.as_dict(),"result":None,"cache_hit":False}
        with self._lock: self.jobs[job_id]=status
        try:
            status.state="RUNNING"; status.updated_at=datetime.now(timezone.utc).isoformat()
            result=self.backend.submit(fn,*args,**kwargs)
            self.store.put(input_snapshot_id,task_key,result)
            status.state="SUCCEEDED"; status.detail="COMPLETED"
            return {"status":status.as_dict(),"result":result,"cache_hit":False}
        except Exception as exc:
            status.state="FAILED"; status.detail=str(exc)[:500]
            return {"status":status.as_dict(),"result":None,"cache_hit":False}
        finally:
            status.updated_at=datetime.now(timezone.utc).isoformat()
            self.queue.get()

def compute_job_status(job_id: str, status: str, detail: str="") -> dict:
    return {"job_id":str(job_id),"status":str(status).upper(),"detail":str(detail)[:500],
            "compute_backend":"LOCAL_SESSION","plugin_ready":True}
