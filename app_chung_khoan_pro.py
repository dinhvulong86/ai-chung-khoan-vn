raw_code = r"""
import streamlit as st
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
MODEL_VERSION = "V10.0.8.2-Stage1-R2"
st.set_page_config(page_title="Hệ Thống AI Chứng Khoán VN (V10.0.8.2-R2 - Market Coverage & Data Integrity)", layout="wide")
st.title("🚀 Hệ Thống Mô Phỏng & Dự Báo Cổ Phiếu Định Lượng (V10.0.8.2-Stage1-R2)")
st.markdown("Phiên bản **V10.0.8.2-Stage1-R2 – Market Coverage Intelligence**: **Per-Symbol Cross-Source • Strict Status Mapping • 5-Bucket SEC • Dual Breadth & 15:00 EOD Sync**.")
def http_request_with_retry(method: str, url: str, max_retries: int = 2, base_delay: float = 0.35, **kwargs):
____last_exc = None
____for attempt in range(max_retries + 1):
________try:
____________if method.upper() == "POST":
________________resp = requests.post(url, **kwargs)
____________else:
________________resp = requests.get(url, **kwargs)
____________if resp.status_code == 200:
________________return resp
____________if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
________________sleep_s = base_delay * (2 ** attempt) + random.uniform(0.05, 0.25)
________________time.sleep(sleep_s)
________________continue
____________return resp
________except requests.exceptions.RequestException as e:
____________last_exc = e
____________if attempt < max_retries:
________________sleep_s = base_delay * (2 ** attempt) + random.uniform(0.05, 0.25)
________________time.sleep(sleep_s)
________________continue
____________raise last_exc
____return None
cost_col1, cost_col2 = st.columns((1.6, 3.4))
ROUNDTRIP_COST_PCT = cost_col1.selectbox(
____"⚙️ Chi phí khứ hồi giả định (Phí mua + Bán/Thuế + Trượt giá):",
____options=[0.30, 0.60, 0.90, 1.20],
____index=1,
____format_func=lambda x: f"{x:.2f}% (Mua {x*0.25:.2f}% + Bán/Thuế {x*0.50:.2f}% + Trượt giá {x*0.25:.2f}%)"
)
cost_col2.caption("📌 **Đồng bộ toàn hệ thống:** Mức chi phí này được áp dụng nhất quán cho nhãn huấn luyện AI, kiểm định OOS, mô phỏng Monte Carlo T+2, Historical Analogs và đóng băng theo từng bản ghi Event Ledger.")
if st.button("🔄 Làm mới dữ liệu trực tiếp (Xóa Cache & Cập nhật giá mới nhất)"):
____st.cache_data.clear()
____st.cache_resource.clear()
____st.session_state.pop("scan_kq", None)
____st.rerun()
GLOBAL_SYS_WARNINGS = []
GLOBAL_API_HEALTH = {}
if "sys_warnings" not in st.session_state:
____st.session_state.sys_warnings = GLOBAL_SYS_WARNINGS
if "api_health" not in st.session_state:
____st.session_state.api_health = GLOBAL_API_HEALTH
def record_api_status(provider: str, ok: bool, detail: str = ""):
____try:
________h = GLOBAL_API_HEALTH.setdefault(provider, {"ok": 0, "fail": 0, "last_status": "INIT", "last_time": "", "last_err": ""})
________now_t = (datetime.utcnow() + timedelta(hours=7)).strftime("%H:%M:%S")
________if ok:
____________h["ok"] += 1
____________h["last_status"] = "OK"
____________h["last_time"] = now_t
________else:
____________h["fail"] += 1
____________h["last_status"] = "ERROR"
____________h["last_time"] = now_t
____________h["last_err"] = detail[:120]
____________warn_msg = f"[{now_t}] {provider}: {detail[:100]}"
____________if warn_msg not in GLOBAL_SYS_WARNINGS:
________________GLOBAL_SYS_WARNINGS.append(warn_msg)
____except Exception:
________pass
import base64, io
JOURNAL_GH_REPO = "dinhvulong86/ai-chung-khoan-vn"
JOURNAL_GH_FILE = "nhat_ky_giao_dich.csv"
def load_journal_from_github() -> tuple:
____try:
________token = st.secrets.get("GITHUB_TOKEN", "")
________if not token:
____________record_api_status("GitHub_Journal", False, "Thiếu GITHUB_TOKEN trong Secrets")
____________return [], "MISSING_TOKEN", "Chưa cấu hình GITHUB_TOKEN — Sổ cái chỉ lưu tạm trong phiên."
________api_url = "https://api." + "github.com" + f"/repos/{JOURNAL_GH_REPO}/contents/{JOURNAL_GH_FILE}"
________headers = {"Authorization": f"token {token}", "Accept": "application/vnd.github.v3+json"}
________r = requests.get(api_url, headers=headers, timeout=6)
________if r.status_code == 200:
____________raw_csv = base64.b64decode(r.json()["content"]).decode("utf-8-sig")
____________df_j = pd.read_csv(io.StringIO(raw_csv))
____________record_api_status("GitHub_Journal", True)
____________if df_j.empty:
________________return [], "EMPTY", "Sổ cái trên GitHub hiện đang trống (0 lệnh)."
____________df_j["Ngày đóng"] = df_j["Ngày đóng"].fillna("").astype(str)
____________df_j["Ghi chú"] = df_j["Ghi chú"].fillna("").astype(str)
____________return df_j.to_dict("records"), "OK", f"Đã đồng bộ {len(df_j)} lệnh từ GitHub."
________elif r.status_code == 404:
____________record_api_status("GitHub_Journal", True)
____________return [], "EMPTY", "Chưa có file sổ cái trên GitHub (sẽ tự tạo khi lưu lệnh đầu tiên)."
________else:
____________err_txt = f"HTTP {r.status_code}"
____________record_api_status("GitHub_Journal", False, err_txt)
____________return [], "ERROR", f"Lỗi tải sổ cái từ GitHub ({err_txt}) — Đã khóa ghi đè để bảo vệ dữ liệu gốc!"
____except Exception as e:
________record_api_status("GitHub_Journal", False, str(e))
________return [], "ERROR", f"Mất kết nối GitHub ({e}) — Đã khóa ghi đè để bảo vệ dữ liệu gốc!"
def save_journal_to_github(records: list) -> bool:
____if st.session_state.get("journal_status") == "ERROR":
________st.error("⛔ Không thể lưu vì lần tải sổ cái trước đang bị lỗi kết nối GitHub (tránh ghi đè mất dữ liệu cũ).")
________return False
____try:
________token = st.secrets.get("GITHUB_TOKEN", "")
________if not token:
____________st.error("⚠️ Chưa tìm thấy GITHUB_TOKEN trong Secrets!")
____________return False
________api_url = "https://api." + "github.com" + f"/repos/{JOURNAL_GH_REPO}/contents/{JOURNAL_GH_FILE}"
________headers = {"Authorization": f"token {token}", "Accept": "application/vnd.github.v3+json"}
________sha = None
________r_get = requests.get(api_url, headers=headers, timeout=8)
________if r_get.status_code == 200:
____________sha = r_get.json().get("sha")
________csv_str = pd.DataFrame(records).to_csv(index=False)
________payload = {
____________"message": f"Update nhat_ky_lenh ({datetime.now().strftime('%Y-%m-%d %H:%M')})",
____________"content": base64.b64encode(csv_str.encode("utf-8-sig")).decode("utf-8")
________}
________if sha:
____________payload["sha"] = sha
________r_put = requests.put(api_url, json=payload, headers=headers, timeout=10)
________if r_put.status_code in (200, 201):
____________st.session_state.journal_status = "OK"
____________return True
________else:
____________st.error(f"❌ Lỗi lưu GitHub ({r_put.status_code}): {r_put.text}")
____________return False
____except Exception as e:
________st.error(f"❌ Lỗi kết nối GitHub: {e}")
________return False
EVENT_LEDGER_FILE = "event_ledger.csv"
def load_event_ledger_from_github() -> tuple:
____try:
________token = st.secrets.get("GITHUB_TOKEN", "")
________if not token:
____________return list(), "SYNC_ERROR", "Thiếu GITHUB_TOKEN"
________api_url = "https://api." + "github.com" + f"/repos/{JOURNAL_GH_REPO}/contents/{EVENT_LEDGER_FILE}"
________headers = {"Authorization": f"token {token}", "Accept": "application/vnd.github.v3+json"}
________r = requests.get(api_url, headers=headers, timeout=6)
________if r.status_code == 200:
____________raw_csv = base64.b64decode(r.json()["content"]).decode("utf-8-sig")
____________df_ev = pd.read_csv(io.StringIO(raw_csv))
____________record_api_status("GitHub_EventLedger", True)
____________if df_ev.empty:
________________return list(), "SYNCED", "Event Ledger trên GitHub hiện trống."
____________return df_ev.to_dict("records"), "SYNCED", f"Đã đồng bộ {len(df_ev)} sự kiện đối chứng từ GitHub."
________elif r.status_code == 404:
____________record_api_status("GitHub_EventLedger", True)
____________return list(), "SYNCED", "Sẵn sàng tạo mới event_ledger.csv trên GitHub."
________else:
____________record_api_status("GitHub_EventLedger", False, f"HTTP {r.status_code}")
____________return list(), "SYNC_ERROR", f"Lỗi tải Event Ledger (HTTP {r.status_code})"
____except Exception as e:
________record_api_status("GitHub_EventLedger", False, str(e)[:80])
________return list(), "SYNC_ERROR", f"Mất kết nối Event Ledger ({str(e)[:60]})"
def save_event_ledger_to_github(events: list) -> bool:
____if not events:
________return True
____try:
________token = st.secrets.get("GITHUB_TOKEN", "")
________if not token:
____________st.session_state.ledger_status = "SYNC_ERROR"
____________return False
________api_url = "https://api." + "github.com" + f"/repos/{JOURNAL_GH_REPO}/contents/{EVENT_LEDGER_FILE}"
________headers = {"Authorization": f"token {token}", "Accept": "application/vnd.github.v3+json"}
________sha = None
________r_get = requests.get(api_url, headers=headers, timeout=8)
________if r_get.status_code == 200:
____________sha = r_get.json().get("sha")
________df_save = pd.DataFrame(events).drop_duplicates(subset=["key"], keep="last")
________csv_str = df_save.to_csv(index=False)
________payload = {
____________"message": f"Sync event_ledger ({datetime.now().strftime('%Y-%m-%d %H:%M')})",
____________"content": base64.b64encode(csv_str.encode("utf-8-sig")).decode("utf-8")
________}
________if sha:
____________payload["sha"] = sha
________r_put = requests.put(api_url, json=payload, headers=headers, timeout=10)
________if r_put.status_code in (200, 201):
____________st.session_state.ledger_status = "SYNCED"
____________st.session_state.ledger_msg = f"Đã đồng bộ {len(df_save)} sự kiện lên GitHub ({datetime.now().strftime('%H:%M:%S')})."
____________record_api_status("GitHub_EventLedger", True)
____________return True
________st.session_state.ledger_status = "SYNC_ERROR"
________record_api_status("GitHub_EventLedger", False, f"HTTP {r_put.status_code}")
________return False
____except Exception as e:
________st.session_state.ledger_status = "SYNC_ERROR"
________record_api_status("GitHub_EventLedger", False, str(e)[:80])
________return False
if "nhat_ky_lenh" not in st.session_state:
____j_rows, j_stat, j_msg = load_journal_from_github()
____st.session_state.nhat_ky_lenh = j_rows
____st.session_state.journal_status = j_stat
____st.session_state.journal_msg = j_msg
if "event_ledger" not in st.session_state:
____ev_rows, ev_stat, ev_msg = load_event_ledger_from_github()
____st.session_state.event_ledger = ev_rows
____st.session_state.ledger_status = ev_stat
____st.session_state.ledger_msg = ev_msg
def evaluate_pending_ledger_outcomes(events: list) -> tuple:
____# Bo tu dong doi chieu ket qua thuc te (Chong cham 2 lan theo cap Prediction_ID+Horizon, xac thuc ngay, khong fallback chi phi, tach SUSPENDED vs NO_VALID_PRICE)
____if not events:
________return events, 0
____updated_cnt = 0
____final_states = {"WIN", "LOSS", "NO_VALID_PRICE", "NO_VOLUME_DATA", "SUSPENDED", "LEGACY_INCOMPLETE", "INVALID_COST_DATA"}
____evaluated_pairs = set()
____for ev in events:
________ev_type = str(ev.get("Loại sự kiện", ""))
________if not ev_type.startswith("SIGNAL_"):
____________continue
________pid_raw = str(ev.get("Prediction_ID", ev.get("key", ""))).strip()
________horizon = str(ev.get("Khung", "")).upper().strip()
________pair_key = (pid_raw, horizon) if pid_raw else None
________curr_out = str(ev.get("Outcome", "PENDING")).strip().upper()
________if curr_out in final_states:
____________if pair_key:
________________evaluated_pairs.add(pair_key)
____________continue
________if pair_key and pair_key in evaluated_pairs:
____________continue
________sym = str(ev.get("Mã CP", "")).upper().strip()
________try:
____________entry_p = float(ev.get("Giá", 0) or 0)
________except Exception:
____________entry_p = 0.0
________if not sym or entry_p <= 0 or horizon not in ("T2", "T3", "T10"):
____________ev["Outcome"] = "LEGACY_INCOMPLETE"
____________updated_cnt += 1
____________if pair_key: evaluated_pairs.add(pair_key)
____________continue
________# 1. Bat buoc ca Data_Timestamp lan Prediction_Timestamp ton tai, parse hop le va dt_data <= dt_pred
________raw_data_ts = ev.get("Data_Timestamp")
________data_ts = str(raw_data_ts).strip()[:10] if (raw_data_ts is not None and pd.notna(raw_data_ts) and str(raw_data_ts).strip().lower() not in ("", "nan", "none")) else ""
________raw_pred_ts = ev.get("Prediction_Timestamp")
________if raw_pred_ts is None or (isinstance(raw_pred_ts, float) and np.isnan(raw_pred_ts)) or str(raw_pred_ts).strip().lower() in ("", "nan", "none"):
____________raw_pred_ts = ev.get("Thời gian")
________pred_ts = str(raw_pred_ts).strip()[:10] if (raw_pred_ts is not None and pd.notna(raw_pred_ts) and str(raw_pred_ts).strip().lower() not in ("", "nan", "none")) else ""
________try:
____________if len(data_ts) != 10 or len(pred_ts) != 10:
________________raise ValueError("Missing Data_Timestamp or Prediction_Timestamp")
____________dt_data = datetime.strptime(data_ts, "%Y-%m-%d").date()
____________dt_pred = datetime.strptime(pred_ts, "%Y-%m-%d").date()
____________if dt_data > dt_pred:
________________raise ValueError("Data_Timestamp > Prediction_Timestamp")
________except Exception:
____________ev["Outcome"] = "LEGACY_INCOMPLETE"
____________updated_cnt += 1
____________if pair_key: evaluated_pairs.add(pair_key)
____________continue
________# 2. Xac thuc roundtrip_cost_pct (%) bat bien — chi doc duy nhat roundtrip_cost_pct, thieu la LEGACY_INCOMPLETE
________raw_cost = ev.get("roundtrip_cost_pct")
________if raw_cost is None or (isinstance(raw_cost, float) and np.isnan(raw_cost)) or str(raw_cost).strip().lower() in ("", "nan", "none"):
____________ev["Outcome"] = "LEGACY_INCOMPLETE"
____________updated_cnt += 1
____________if pair_key: evaluated_pairs.add(pair_key)
____________continue
________try:
____________frozen_cost_pct = float(str(raw_cost).replace("%", "").strip())
________except Exception:
____________ev["Outcome"] = "INVALID_COST_DATA"
____________updated_cnt += 1
____________if pair_key: evaluated_pairs.add(pair_key)
____________continue
________if not (0.0 < frozen_cost_pct <= 5.0):
____________ev["Outcome"] = "INVALID_COST_DATA"
____________updated_cnt += 1
____________if pair_key: evaluated_pairs.add(pair_key)
____________continue
________cost_dec = frozen_cost_pct / 100.0
________req_bars = 2 if horizon == "T2" else (5 if horizon == "T3" else 10)
________try:
____________df_h = get_stock_data(sym, days=60)
____________if df_h.empty:
________________if curr_out != "EVALUATION_PENDING":
____________________ev["Outcome"] = "EVALUATION_PENDING"
____________________updated_cnt += 1
________________continue
____________df_after = df_h[df_h["time"] > data_ts].reset_index(drop=True)
____________if len(df_after) < req_bars:
________________continue
____________sub_w = df_after.iloc[:req_bars]
____________ev_date = str(sub_w["time"].iloc[-1])
____________ev["Evaluation_Date"] = ev_date
____________# 3. Gan nhan trung thuc NO_VOLUME_DATA khi volume <= 0 (khong ket luan dinh chi giao dich)
____________if (sub_w["volume"] <= 0).any():
________________ev["Realized_Return"] = "N/A"
________________ev["Outcome"] = "NO_VOLUME_DATA"
________________updated_cnt += 1
________________if pair_key: evaluated_pairs.add(pair_key)
________________continue
____________# 4. Tinh ket qua khop 100% quy uoc phien cua nhan huan luyen (T+2, T+3, T+10)
____________if horizon == "T2":
________________c_t2 = float(sub_w["close"].iloc[1])
________________m_t2 = (float(sub_w["open"].iloc[1]) + c_t2) * 0.5
________________exec_p = min(c_t2, m_t2)
________________min_low = float(sub_w["low"].min())
________________ret_net = ((exec_p - entry_p) / entry_p) - cost_dec
________________is_win = (ret_net >= 0.010) and (((min_low - entry_p) / entry_p) > -0.045)
____________elif horizon == "T3":
________________max_h = float(sub_w["high"].iloc[1:5].max())
________________min_low = float(sub_w["low"].min())
________________ret_net = ((max_h - entry_p) / entry_p) - cost_dec
________________is_win = (ret_net >= 0.022) and (((min_low - entry_p) / entry_p) > -0.045)
____________else:
________________max_h = float(sub_w["high"].iloc[2:10].max())
________________min_low = float(sub_w["low"].min())
________________ret_net = ((max_h - entry_p) / entry_p) - cost_dec
________________is_win = (ret_net >= 0.055) and (((min_low - entry_p) / entry_p) > -0.060)
____________ev["Realized_Return"] = round(ret_net * 100.0, 2)
____________ev["Outcome"] = "WIN" if is_win else "LOSS"
____________updated_cnt += 1
____________if pair_key: evaluated_pairs.add(pair_key)
________except Exception:
____________if curr_out != "EVALUATION_PENDING":
________________ev["Outcome"] = "EVALUATION_PENDING"
________________updated_cnt += 1
____return events, updated_cnt
def round_vn_tick(price: float, exchange: str = "HOSE") -> float:
____if price <= 0:
________return 0.0
____ex = exchange.upper()
____if ex in ["HNX", "UPCOM"]:
________tick = 100.0
____else:
________if price < 10000:
____________tick = 10.0
________elif price < 50000:
____________tick = 50.0
________else:
____________tick = 100.0
____return round(round(price / tick) * tick, 0)
def parse_ssi_iboard_csv(uploaded_files) -> dict:
____iboard_map = {}
____if not uploaded_files:
________return iboard_map
____for f in uploaded_files:
________try:
____________f.seek(0)
____________df_raw = pd.read_csv(f, skiprows=1)
____________for _, r in df_raw.iterrows():
________________ck_raw = str(r.get("CK", "")).strip()
________________if not ck_raw or ck_raw == "nan":
____________________continue
________________sym = ck_raw.split()[0].strip().upper()
________________if len(sym) != 3:
____________________continue
________________gia_khop = pd.to_numeric(r.get("Giá"), errors="coerce")
________________tc_val = pd.to_numeric(r.get("TC"), errors="coerce")
________________gia_tt = float(gia_khop) if pd.notna(gia_khop) and gia_khop > 0 else (float(tc_val) if pd.notna(tc_val) else 0.0)
________________if gia_tt <= 0:
____________________continue
________________cao_v = pd.to_numeric(r.get("Cao"), errors="coerce")
________________thap_v = pd.to_numeric(r.get("Thấp"), errors="coerce")
________________tkl_v = pd.to_numeric(r.get("Tổng KL"), errors="coerce")
________________nn_mua = pd.to_numeric(r.get("NN mua"), errors="coerce")
________________nn_ban = pd.to_numeric(r.get("NN bán"), errors="coerce")
________________nn_net = (float(nn_mua) if pd.notna(nn_mua) else 0.0) - (float(nn_ban) if pd.notna(nn_ban) else 0.0)
________________bid_vol = sum(float(pd.to_numeric(r.get(c), errors="coerce") or 0) for c in ("KL 1", "KL 2", "KL 3"))
________________ask_vol = sum(float(pd.to_numeric(r.get(c), errors="coerce") or 0) for c in ("KL 1.1", "KL 2.1", "KL 3.1"))
________________iboard_map[sym] = {
____________________"close": gia_tt,
____________________"tc": float(tc_val) if pd.notna(tc_val) else gia_tt,
____________________"high": float(cao_v) if pd.notna(cao_v) and cao_v > 0 else gia_tt,
____________________"low": float(thap_v) if pd.notna(thap_v) and thap_v > 0 else gia_tt,
____________________"volume": float(tkl_v) if pd.notna(tkl_v) else 0.0,
____________________"nn_mua": float(nn_mua) if pd.notna(nn_mua) else 0.0,
____________________"nn_ban": float(nn_ban) if pd.notna(nn_ban) else 0.0,
____________________"nn_net": nn_net,
____________________"bid_ask_ratio": round(bid_vol / max(ask_vol, 1.0), 2),
____________________"status": str(r.get("Phiên", "LO")).strip(),
____________________"source": "CSV"
________________}
________except Exception:
____________pass
____return iboard_map
VN_EXTRA_HOLIDAYS = {
____"2025-01-01", "2025-01-27", "2025-01-28", "2025-01-29", "2025-01-30", "2025-01-31",
____"2025-04-07", "2025-04-30", "2025-05-01", "2025-05-02", "2025-09-01", "2025-09-02",
____"2026-01-01", "2026-01-02", "2026-02-16", "2026-02-17", "2026-02-18", "2026-02-19", "2026-02-20",
____"2026-04-26", "2026-04-27", "2026-04-30", "2026-05-01", "2026-09-02"
}
def is_vn_trading_day(d_obj) -> bool:
____if d_obj.weekday() >= 5:
________return False
____md = (d_obj.month, d_obj.day)
____if md in ((1, 1), (4, 30), (5, 1), (9, 2)):
________return False
____if d_obj.strftime("%Y-%m-%d") in VN_EXTRA_HOLIDAYS:
________return False
____return True
def get_last_vn_trading_date(ref_dt: datetime):
____cur_d = ref_dt.date()
____mins = ref_dt.hour * 60 + ref_dt.minute
____if not is_vn_trading_day(cur_d) or mins < 540:
________cur_d = cur_d - timedelta(days=1)
____for _ in range(15):
________if is_vn_trading_day(cur_d):
____________return cur_d
________cur_d = cur_d - timedelta(days=1)
____return None
def classify_ssi_freshness(commit_dt_vn: datetime, now_vn: datetime) -> tuple:
____if commit_dt_vn is None:
________return "DATA_UNAVAILABLE", "Không xác định được thời gian cập nhật", False
____last_tr_date = get_last_vn_trading_date(now_vn)
____if last_tr_date is None:
________return "STALE_DATA", "Thận trọng: Không xác định được phiên giao dịch gần nhất", False
____c_date = commit_dt_vn.date()
____c_mins = commit_dt_vn.hour * 60 + commit_dt_vn.minute
____n_mins = now_vn.hour * 60 + now_vn.minute
____in_session_now = is_vn_trading_day(now_vn.date()) and (540 <= n_mins < 900)
____age_min = max((now_vn - commit_dt_vn).total_seconds() / 60.0, 0.0)
____if in_session_now:
________if c_date == now_vn.date() and age_min <= 15.0:
____________return "REALTIME", f"Đang cập nhật trong phiên ({int(age_min)} phút trước)", True
________elif c_date == now_vn.date() and age_min <= 180.0:
____________return "STALE_DATA", f"Trễ dữ liệu trong phiên ({int(age_min)} phút trước > 15p)", False
________else:
____________return "STALE_DATA", f"Dữ liệu phiên cũ ({commit_dt_vn.strftime('%Y-%m-%d %H:%M')})", False
____else:
________if c_date == last_tr_date and c_mins >= 900:
____________return "LAST_SESSION_DATA", f"Dữ liệu đóng cửa 15:00 phiên gần nhất ({last_tr_date.strftime('%d/%m')})", True
________elif c_date == last_tr_date and c_mins >= 540:
____________return "STALE_DATA", f"Dữ liệu trong phiên {last_tr_date.strftime('%d/%m')} lúc {commit_dt_vn.strftime('%H:%M')} (Chưa có giá chốt 15:00)", False
________else:
____________return "STALE_DATA", f"Quá hạn so với phiên gần nhất ({last_tr_date.strftime('%d/%m')})", False
@st.cache_data(ttl=45, show_spinner=False)
def _fetch_tier1_ssi_local_snapshot() -> tuple:
____now_vn = (datetime.now(timezone.utc) + timedelta(hours=7)).replace(tzinfo=None)
____commit_dt_vn = None
____commit_time_str = "N/A"
____try:
________gh_tok_m = st.secrets.get("GITHUB_TOKEN", "")
________hdr_meta = {'User-Agent': 'Mozilla/5.0', 'Accept': 'application/vnd.github.v3+json'}
________if gh_tok_m:
____________hdr_meta['Authorization'] = f"token {gh_tok_m}"
________meta_url = "https://api." + "github.com" + "/repos/dinhvulong86/ai-chung-khoan-vn/commits?path=realtime_ssi.csv&page=1&per_page=1"
________r_m = http_request_with_retry("GET", meta_url, max_retries=1, headers=hdr_meta, timeout=5)
________if r_m is not None and r_m.status_code == 200:
____________meta_res = r_m.json()
____________if isinstance(meta_res, list) and len(meta_res) > 0:
________________commit_date_str = meta_res[0]["commit"]["committer"]["date"]
________________commit_dt_utc = datetime.strptime(commit_date_str, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
________________commit_dt_vn = (commit_dt_utc + timedelta(hours=7)).replace(tzinfo=None)
________________commit_time_str = commit_dt_vn.strftime("%Y-%m-%d %H:%M:%S")
____except Exception:
________pass
____try:
________gh_tok = st.secrets.get("GITHUB_TOKEN", "")
________hdr_gh = {'User-Agent': 'Mozilla/5.0', 'Accept': 'application/vnd.github.v3+json'}
________if gh_tok:
____________hdr_gh['Authorization'] = f"token {gh_tok}"
________url_gh = "https://api." + "github.com" + "/repos/dinhvulong86/ai-chung-khoan-vn/contents/realtime_ssi.csv"
________r_csv = http_request_with_retry("GET", url_gh, max_retries=2, headers=hdr_gh, timeout=6)
________if r_csv is None or r_csv.status_code != 200:
____________code_e = r_csv.status_code if r_csv is not None else "CONN_ERR"
____________return {}, {"ok": False, "err": f"GitHub CSV HTTP {code_e}", "freshness_code": "DATA_UNAVAILABLE", "is_fresh": False}
________raw_ssi_txt = base64.b64decode(r_csv.json()["content"]).decode("utf-8-sig")
________df_gh = pd.read_csv(io.StringIO(raw_ssi_txt))
________if df_gh.empty or len(df_gh) < 20:
____________return {}, {"ok": False, "err": "File realtime_ssi.csv rỗng (< 20 mã)", "freshness_code": "DATA_UNAVAILABLE", "is_fresh": False}
________has_row_ts = ("last_updated" in df_gh.columns) and ("generated_at" in df_gh.columns)
________seq_id_val = int(pd.to_numeric(df_gh["sequence_id"], errors="coerce").dropna().max()) if "sequence_id" in df_gh.columns and pd.to_numeric(df_gh["sequence_id"], errors="coerce").notna().any() else 0
________gen_at_str = str(df_gh["generated_at"].dropna().iloc[0]).strip() if "generated_at" in df_gh.columns and df_gh["generated_at"].notna().any() else commit_time_str
________last_upd_str = str(df_gh["last_updated"].dropna().iloc[0]).strip() if "last_updated" in df_gh.columns and df_gh["last_updated"].notna().any() else gen_at_str
________sess_date_str = str(df_gh["session_date"].dropna().iloc[0]).strip() if "session_date" in df_gh.columns and df_gh["session_date"].notna().any() else last_upd_str[:10]
________eval_dt = None
________for cand_ts in (last_upd_str, gen_at_str):
____________try:
________________eval_dt = datetime.strptime(cand_ts[:19], "%Y-%m-%d %H:%M:%S")
________________break
____________except Exception:
________________pass
________if eval_dt is None:
____________eval_dt = commit_dt_vn
________f_code, f_desc, f_usable = classify_ssi_freshness(eval_dt, now_vn)
________if not has_row_ts:
____________f_desc = f"{f_desc} [Thiếu cột timestamp nội bộ CSV — Dùng GitHub commit]"
________snap_map = {}
________for _, r_gh in df_gh.iterrows():
____________sym_gh = str(r_gh.get('CK', '')).strip().upper()
____________if not sym_gh or sym_gh == "NAN":
________________continue
____________if len(sym_gh) != 3 and sym_gh not in ("VNINDEX", "HNXINDEX"):
________________continue
____________gia_gh = float(r_gh.get('Gia') or 0)
____________if gia_gh <= 0:
________________continue
____________nn_buy_gh = float(r_gh.get('NNMua') or 0)
____________nn_sell_gh = float(r_gh.get('NNBan') or 0)
____________bid_v_gh = float(r_gh.get('BidVol') or 0)
____________ask_v_gh = float(r_gh.get('AskVol') or 0)
____________row_upd = str(r_gh.get('last_updated') or last_upd_str).strip()
____________row_gen = str(r_gh.get('generated_at') or gen_at_str).strip()
____________snap_map[sym_gh] = {
________________"close": gia_gh, "tc": float(r_gh.get('TC') or gia_gh),
________________"high": float(r_gh.get('Cao') or gia_gh), "low": float(r_gh.get('Thap') or gia_gh),
________________"volume": float(r_gh.get('TongKL') or 0),
________________"nn_mua": nn_buy_gh, "nn_ban": nn_sell_gh, "nn_net": nn_buy_gh - nn_sell_gh,
________________"bid_ask_ratio": round(bid_v_gh / max(ask_v_gh, 1.0), 2),
________________"status": str(r_gh.get('Phien', 'LO')),
________________"source": "SSI_LOCAL_PRIMARY",
________________"generated_at": row_gen,
________________"last_updated": row_upd,
________________"commit_time": commit_time_str,
________________"session_date": sess_date_str,
________________"sequence_id": seq_id_val,
________________"freshness_code": f_code
____________}
________return snap_map, {
____________"ok": len(snap_map) >= 20,
____________"tier": "TIER_1_SSI_LOCAL",
____________"source": "SSI_LOCAL_PRIMARY",
____________"generated_at": gen_at_str,
____________"last_updated": last_upd_str,
____________"commit_time": commit_time_str,
____________"session_date": sess_date_str,
____________"sequence_id": seq_id_val,
____________"has_row_ts": has_row_ts,
____________"freshness_code": f_code,
____________"freshness": f"{f_code} ({f_desc})",
____________"is_fresh": f_usable,
____________"count": len(snap_map),
____________"err": ""
________}
____except Exception as e:
________return {}, {"ok": False, "err": str(e)[:80], "freshness_code": "DATA_UNAVAILABLE", "is_fresh": False}
@st.cache_data(ttl=45, show_spinner=False)
def _fetch_tier2_ssi_public_snapshot() -> tuple:
____# Tang 2 Failover: SSI iBoard Public API (Snapshot doc lap, khong tron voi Tier 1)
____now_vn = datetime.now(timezone.utc) + timedelta(hours=7)
____now_ts = now_vn.strftime("%Y-%m-%d %H:%M:%S")
____sess_date = now_vn.strftime("%Y-%m-%d")
____headers_ssi = {'User-Agent': 'Mozilla/5.0', 'Accept': 'application/json', 'Origin': 'https://ssi.com.vn', 'Referer': 'https://ssi.com.vn'}
____snap_map = {}
____errs = []
____for fl_s in ("hose", "hnx", "upcom"):
________try:
____________url_s = "https://iboard-query." + f"ssi.com.vn/stock/exchange/{fl_s}"
____________r_s = http_request_with_retry("GET", url_s, max_retries=1, headers=headers_ssi, timeout=5)
____________if r_s is None or r_s.status_code != 200:
________________errs.append(f"{fl_s.upper()}:HTTP {r_s.status_code if r_s is not None else 'CONN_ERR'}")
________________time.sleep(random.uniform(0.6, 1.2))
________________continue
____________for it_s in r_s.json().get("data", []):
________________sym_s = str(it_s.get("stockSymbol") or it_s.get("code") or "").strip().upper()
________________if not sym_s or classify_asset_type(sym_s) != "STOCK":
____________________continue
________________gia_s = float(it_s.get("matchedPrice") or it_s.get("refPrice") or 0)
________________if gia_s <= 0:
____________________continue
________________nn_b_s = float(it_s.get("buyForeignQtty") or 0)
________________nn_s_s = float(it_s.get("sellForeignQtty") or 0)
________________snap_map[sym_s] = {
____________________"close": gia_s, "tc": float(it_s.get("refPrice") or gia_s),
____________________"high": float(it_s.get("highest") or gia_s), "low": float(it_s.get("lowest") or gia_s),
____________________"volume": float(it_s.get("nmTotalTradedQty") or 0),
____________________"nn_mua": nn_b_s, "nn_ban": nn_s_s, "nn_net": nn_b_s - nn_s_s,
____________________"bid_ask_ratio": 1.0,
____________________"status": str(it_s.get("tradingSessionId") or "LO"),
____________________"source": "SSI_PUBLIC_API",
____________________"generated_at": now_ts,
____________________"last_updated": now_ts,
____________________"session_date": sess_date,
____________________"sequence_id": 0,
____________________"freshness_code": "REALTIME"
________________}
________except Exception as e:
____________errs.append(f"{fl_s.upper()}:{str(e)[:35]}")
____in_sess = is_vn_trading_day(now_vn.date()) and (540 <= (now_vn.hour * 60 + now_vn.minute) <= 900)
____f_code = "REALTIME" if in_sess else "LAST_SESSION_DATA"
____ok_s = len(snap_map) >= 50
____record_api_status("Realtime_Tier2_SSIPublic", ok_s, "" if ok_s else " | ".join(errs))
____return snap_map, {
________"ok": ok_s,
________"tier": "TIER_2_SSI_PUBLIC",
________"source": "SSI_PUBLIC_API",
________"generated_at": now_ts,
________"last_updated": now_ts,
________"session_date": sess_date,
________"sequence_id": 0,
________"has_row_ts": True,
________"freshness_code": f_code if ok_s else "DATA_UNAVAILABLE",
________"freshness": f"{f_code} (SSI Public API Failover)" if ok_s else "DATA_UNAVAILABLE",
________"is_fresh": ok_s,
________"count": len(snap_map),
________"err": " | ".join(errs)
____}
@st.cache_data(ttl=45, show_spinner=False)
def _fetch_tier3_tcbs_fallback_snapshot() -> tuple:
____# Tang 3 Failover: TCBS Public API (Snapshot doc lap, khong tron voi Tier 1/2)
____now_vn = datetime.now(timezone.utc) + timedelta(hours=7)
____now_ts = now_vn.strftime("%Y-%m-%d %H:%M:%S")
____sess_date = now_vn.strftime("%Y-%m-%d")
____headers_tcbs = {'User-Agent': 'Mozilla/5.0', 'Accept': 'application/json'}
____snap_map = {}
____try:
________url_tcbs = "https://apipubaws." + "tcbs.com.vn/stock-insight/v1/stock/second-tc-price"
________res_tcbs = requests.get(url_tcbs, headers=headers_tcbs, timeout=6).json()
________for item_tcbs in res_tcbs.get("data", []):
____________sym_tcbs = str(item_tcbs.get("ticker", "")).strip().upper()
____________if not sym_tcbs or classify_asset_type(sym_tcbs) != "STOCK":
________________continue
____________gia_tcbs = float(item_tcbs.get("cp") or item_tcbs.get("rp") or 0)
____________if gia_tcbs <= 0:
________________continue
____________nn_b_tcbs = float(item_tcbs.get("fbv") or 0)
____________nn_s_tcbs = float(item_tcbs.get("fsv") or 0)
____________snap_map[sym_tcbs] = {
________________"close": gia_tcbs, "tc": float(item_tcbs.get("rp") or gia_tcbs),
________________"high": float(item_tcbs.get("hp") or gia_tcbs), "low": float(item_tcbs.get("lp") or gia_tcbs),
________________"volume": float(item_tcbs.get("tv") or 0),
________________"nn_mua": nn_b_tcbs, "nn_ban": nn_s_tcbs, "nn_net": nn_b_tcbs - nn_s_tcbs,
________________"bid_ask_ratio": 1.0,
________________"status": "LO",
________________"source": "TCBS_FALLBACK_API",
________________"generated_at": now_ts,
________________"last_updated": now_ts,
________________"session_date": sess_date,
________________"sequence_id": 0,
________________"freshness_code": "REALTIME"
____________}
________in_sess = is_vn_trading_day(now_vn.date()) and (540 <= (now_vn.hour * 60 + now_vn.minute) <= 900)
________f_code = "REALTIME" if in_sess else "LAST_SESSION_DATA"
________ok_t = len(snap_map) >= 20
________record_api_status("Realtime_Tier3_TCBS", ok_t, "" if ok_t else "TCBS trả về < 20 mã")
________return snap_map, {
____________"ok": ok_t,
____________"tier": "TIER_3_TCBS_FALLBACK",
____________"source": "TCBS_FALLBACK_API",
____________"generated_at": now_ts,
____________"last_updated": now_ts,
____________"session_date": sess_date,
____________"sequence_id": 0,
____________"has_row_ts": True,
____________"freshness_code": f_code if ok_t else "DATA_UNAVAILABLE",
____________"freshness": f"{f_code} (TCBS Failover API)" if ok_t else "DATA_UNAVAILABLE",
____________"is_fresh": ok_t,
____________"count": len(snap_map),
____________"err": "" if ok_t else "Empty TCBS"
________}
____except Exception as e:
________record_api_status("Realtime_Tier3_TCBS", False, str(e)[:80])
________return {}, {"ok": False, "tier": "TIER_3_TCBS_FALLBACK", "source": "TCBS_FALLBACK_API", "freshness_code": "DATA_UNAVAILABLE", "is_fresh": False, "err": str(e)[:80]}
def get_auto_realtime_iboard() -> dict:
____# Primary Realtime Data & Automatic Failover Engine (Heartbeat + Anti-Flapping Hysteresis + Single-Source Snapshot Integrity)
____now_vn = datetime.now(timezone.utc) + timedelta(hours=7)
____now_ts = now_vn.strftime("%Y-%m-%d %H:%M:%S")
____fo_state = st.session_state.setdefault("rt_failover_state", {
________"active_tier": "TIER_1_SSI_LOCAL",
________"consecutive_failures": 0,
________"consecutive_recoveries": 0,
________"last_heartbeat_ts": "N/A",
________"last_sequence_id": 0,
________"failover_reason": "NONE"
____})
____t1_map, t1_meta = _fetch_tier1_ssi_local_snapshot()
____t1_healthy = t1_meta.get("ok", False) and t1_meta.get("is_fresh", False)
____if t1_healthy:
________prev_seq = int(fo_state.get("last_sequence_id") or 0)
________cur_seq = int(t1_meta.get("sequence_id") or 0)
________seq_advanced = (cur_seq > prev_seq) and (cur_seq > 0)
________fo_state["consecutive_failures"] = 0
________fo_state["consecutive_recoveries"] = int(fo_state.get("consecutive_recoveries") or 0) + 1
________fo_state["last_heartbeat_ts"] = now_ts
________if cur_seq > 0:
____________fo_state["last_sequence_id"] = cur_seq
________# Quy tac phuc hoi chong dao dong: Quay lai Tier 1 ngay neu dang o Tier 1, hoac sau >= 2 lan khoe lien tiep / tang sequence_id
________if fo_state.get("active_tier") == "TIER_1_SSI_LOCAL" or fo_state["consecutive_recoveries"] >= 2 or seq_advanced:
____________fo_state["active_tier"] = "TIER_1_SSI_LOCAL"
____________fo_state["failover_reason"] = "NONE"
____________record_api_status("Realtime_Primary_SSILocal", True)
____________meta_out = dict(t1_meta)
____________meta_out["failover_state"] = dict(fo_state)
____________meta_out["snapshot_integrity"] = "SINGLE_SOURCE_PURE (SSI_LOCAL_PRIMARY)"
____________st.session_state["ssi_meta"] = meta_out
____________st.session_state["rt_last_good_snapshot"] = t1_map
____________st.session_state["rt_last_good_meta"] = meta_out
____________return t1_map
____else:
________fo_state["consecutive_recoveries"] = 0
________fo_state["consecutive_failures"] = int(fo_state.get("consecutive_failures") or 0) + 1
________err_why = t1_meta.get("err") or t1_meta.get("freshness") or "SSI Local quá hạn/mất kết nối"
________fo_state["failover_reason"] = err_why
________record_api_status("Realtime_Primary_SSILocal", False, f"Fail #{fo_state['consecutive_failures']}: {err_why}")
________# Chong nhay nguon: Neu moi loi lan dau (consecutive_failures == 1) va co snapshot hop le gan nhat thi giu tam snapshot do truoc khi chuyen API
________if fo_state["consecutive_failures"] < 2 and st.session_state.get("rt_last_good_snapshot"):
____________hold_map = st.session_state["rt_last_good_snapshot"]
____________hold_meta = dict(st.session_state.get("rt_last_good_meta", {}))
____________hold_meta["freshness"] = f"HOLD_DEBOUNCE (Chờ xác nhận lỗi lần 2: {err_why})"
____________hold_meta["failover_state"] = dict(fo_state)
____________hold_meta["snapshot_integrity"] = "SINGLE_SOURCE_HELD (Anti-Flapping)"
____________st.session_state["ssi_meta"] = hold_meta
____________return hold_map
____# Kich hoat Failover sang Tier 2 (SSI Public API)
____t2_map, t2_meta = _fetch_tier2_ssi_public_snapshot()
____if t2_meta.get("ok", False):
________fo_state["active_tier"] = "TIER_2_SSI_PUBLIC"
________fo_state["last_heartbeat_ts"] = now_ts
________meta_out = dict(t2_meta)
________meta_out["failover_state"] = dict(fo_state)
________meta_out["snapshot_integrity"] = "SINGLE_SOURCE_PURE (SSI_PUBLIC_API)"
________st.session_state["ssi_meta"] = meta_out
________st.session_state["rt_last_good_snapshot"] = t2_map
________st.session_state["rt_last_good_meta"] = meta_out
________return t2_map
____# Kich hoat Failover sang Tier 3 (TCBS Fallback API)
____t3_map, t3_meta = _fetch_tier3_tcbs_fallback_snapshot()
____if t3_meta.get("ok", False):
________fo_state["active_tier"] = "TIER_3_TCBS_FALLBACK"
________fo_state["last_heartbeat_ts"] = now_ts
________meta_out = dict(t3_meta)
________meta_out["failover_state"] = dict(fo_state)
________meta_out["snapshot_integrity"] = "SINGLE_SOURCE_PURE (TCBS_FALLBACK_API)"
________st.session_state["ssi_meta"] = meta_out
________st.session_state["rt_last_good_snapshot"] = t3_map
________st.session_state["rt_last_good_meta"] = meta_out
________return t3_map
____# Tier 4: Cache gan nhat (co canh bao STALE_DATA) hoac SAFE_DATA_MODE
____cached_rt = st.session_state.get("rt_last_good_snapshot")
____cached_rt_meta = st.session_state.get("rt_last_good_meta")
____if isinstance(cached_rt, dict) and len(cached_rt) >= 20:
________fo_state["active_tier"] = "TIER_4_STALE_CACHE"
________stale_out = dict(cached_rt_meta) if isinstance(cached_rt_meta, dict) else {}
________stale_out["source"] = f"STALE_CACHE ({stale_out.get('source', 'UNKNOWN')})"
________stale_out["freshness_code"] = "STALE_DATA"
________stale_out["freshness"] = f"STALE_DATA (Dùng lại bản chụp lúc {stale_out.get('last_updated', 'N/A')} — Tất cả nguồn RT lỗi)"
________stale_out["is_fresh"] = False
________stale_out["failover_state"] = dict(fo_state)
________stale_out["snapshot_integrity"] = "STALE_SNAPSHOT_CACHE"
________st.session_state["ssi_meta"] = stale_out
________return cached_rt
____fo_state["active_tier"] = "SAFE_DATA_MODE"
____st.session_state["ssi_meta"] = {
________"ok": False,
________"tier": "SAFE_DATA_MODE",
________"source": "NONE",
________"generated_at": "N/A",
________"last_updated": "N/A",
________"session_date": "N/A",
________"sequence_id": 0,
________"freshness_code": "DATA_UNAVAILABLE",
________"freshness": "DATA_UNAVAILABLE (SAFE DATA MODE — Khóa chức năng phụ thuộc Realtime)",
________"is_fresh": False,
________"count": 0,
________"failover_state": dict(fo_state),
________"snapshot_integrity": "NO_SNAPSHOT_SAFE_MODE"
____}
____return {}
import time
@st.cache_data(ttl=300, show_spinner=False)
def _cached_fetch_ohlc(sym: str, orig_sym: str, is_index: bool, days: int, end_ts: int, start_ts: int, today_str: str) -> tuple:
____time.sleep(0.05)
____df = pd.DataFrame()
____errs = []
____def _has_dividend_anomaly(df_check: pd.DataFrame) -> bool:
________if df_check.empty or len(df_check) < 5 or is_index:
____________return False
________rets = df_check['close'].pct_change().abs().dropna()
________return bool((rets > 0.165).any())
____try:
________url_vci = "https://trading." + "vietcap.com.vn/api/chart/OHLCChart/gap"
________payload_vci = {"timeFrame": "ONE_DAY", "symbols": [sym], "to": end_ts, "countBack": min(int(days * 0.75), 1000)}
________headers_vci = {'User-Agent': 'Mozilla/5.0', 'Content-Type': 'application/json', 'Origin': 'https://vietcap.com.vn', 'Referer': 'https://vietcap.com.vn'}
________r_vci = http_request_with_retry("POST", url_vci, max_retries=2, json=payload_vci, headers=headers_vci, timeout=8)
________res_vci = r_vci.json() if (r_vci is not None and r_vci.status_code == 200) else None
________if isinstance(res_vci, list) and len(res_vci) > 0:
____________d = res_vci[0]
____________if isinstance(d, dict) and d.get('t') and len(d.get('t')) >= 30:
________________df_tmp = pd.DataFrame({
____________________'time': pd.to_datetime(pd.to_numeric(d.get('t')), unit='s').strftime('%Y-%m-%d'),
____________________'open': pd.to_numeric(d.get('o'), errors='coerce'),
____________________'high': pd.to_numeric(d.get('h'), errors='coerce'),
____________________'low': pd.to_numeric(d.get('l'), errors='coerce'),
____________________'close': pd.to_numeric(d.get('c'), errors='coerce'),
____________________'volume': pd.to_numeric(d.get('v'), errors='coerce')
________________})
________________if not is_index:
____________________for col in ['open', 'high', 'low', 'close']:
________________________if df_tmp[col].iloc[-1] < 1000:
____________________________df_tmp[col] = df_tmp[col] * 1000
________________df_tmp = df_tmp.dropna().sort_values('time').reset_index(drop=True)
________________if not _has_dividend_anomaly(df_tmp):
____________________df = df_tmp
____except Exception as e:
________errs.append(f"VCI:{str(e)[:40]}")
____if df.empty:
________try:
____________ep_dnse = "/chart-api/v2/ohlcs/index" if is_index else "/chart-api/v2/ohlcs/stock"
____________url_dnse = "https://services." + "entrade.com.vn" + ep_dnse
____________params_dnse = {"symbol": sym, "resolution": "1D", "from": start_ts, "to": end_ts}
____________r_dnse = http_request_with_retry("GET", url_dnse, max_retries=2, params=params_dnse, headers={'User-Agent': 'Mozilla/5.0'}, timeout=8)
____________res_dnse = r_dnse.json() if (r_dnse is not None and r_dnse.status_code == 200) else None
____________if isinstance(res_dnse, dict) and res_dnse.get('t') and len(res_dnse.get('t')) >= 30:
________________df_tmp = pd.DataFrame({
____________________'time': pd.to_datetime(pd.to_numeric(res_dnse.get('t')), unit='s').strftime('%Y-%m-%d'),
____________________'open': pd.to_numeric(res_dnse.get('o'), errors='coerce'),
____________________'high': pd.to_numeric(res_dnse.get('h'), errors='coerce'),
____________________'low': pd.to_numeric(res_dnse.get('l'), errors='coerce'),
____________________'close': pd.to_numeric(res_dnse.get('c'), errors='coerce'),
____________________'volume': pd.to_numeric(res_dnse.get('v'), errors='coerce')
________________})
________________if not is_index:
____________________for col in ['open', 'high', 'low', 'close']:
________________________if df_tmp[col].iloc[-1] < 1000:
____________________________df_tmp[col] = df_tmp[col] * 1000
________________df_tmp = df_tmp.dropna().sort_values('time').reset_index(drop=True)
________________if not _has_dividend_anomaly(df_tmp):
____________________df = df_tmp
________except Exception as e:
____________errs.append(f"DNSE:{str(e)[:40]}")
____if df.empty and not is_index:
________try:
____________url_sim = "https://api." + f"simplize.vn/api/historical/quote/prices/{sym}?page=0&size={min(int(days * 0.75), 1000)}"
____________r_sim = http_request_with_retry("GET", url_sim, max_retries=2, headers={'User-Agent': 'Mozilla/5.0'}, timeout=8)
____________res_sim = r_sim.json() if (r_sim is not None and r_sim.status_code == 200) else {}
____________items = res_sim.get('data', [])
____________if isinstance(items, list) and len(items) >= 30:
________________raw_df = pd.DataFrame(items)
________________df_tmp = pd.DataFrame({
____________________'time': pd.to_datetime(raw_df.get('date'), unit='s').dt.strftime('%Y-%m-%d'),
____________________'open': pd.to_numeric(raw_df.get('priceOpen'), errors='coerce'),
____________________'high': pd.to_numeric(raw_df.get('priceHigh'), errors='coerce'),
____________________'low': pd.to_numeric(raw_df.get('priceLow'), errors='coerce'),
____________________'close': pd.to_numeric(raw_df.get('priceClose'), errors='coerce'),
____________________'volume': pd.to_numeric(raw_df.get('totalVolume'), errors='coerce')
________________})
________________for col in ['open', 'high', 'low', 'close']:
____________________if df_tmp[col].iloc[-1] < 1000:
________________________df_tmp[col] = df_tmp[col] * 1000
________________df_tmp = df_tmp.dropna().sort_values('time').reset_index(drop=True)
________________df = df_tmp
________except Exception as e:
____________errs.append(f"SIM:{str(e)[:40]}")
____if df.empty and not is_index:
________try:
____________start_date = (datetime.strptime(today_str, '%Y-%m-%d') - timedelta(days=days)).strftime('%Y-%m-%d')
____________url_vnd = "https://finfo-api." + f"vndirect.com.vn/v4/stock_prices?sort=date&q=code:{sym}~date:gte:{start_date}&size={min(int(days * 0.75), 1000)}"
____________r_vnd = http_request_with_retry("GET", url_vnd, max_retries=2, headers={'User-Agent': 'Mozilla/5.0'}, timeout=8)
____________res_vnd = r_vnd.json() if (r_vnd is not None and r_vnd.status_code == 200) else {}
____________items = res_vnd.get('data', [])
____________if isinstance(items, list) and len(items) >= 30:
________________raw_df = pd.DataFrame(items)
________________df_tmp = pd.DataFrame({
____________________'time': raw_df['date'].astype(str).str[:10],
____________________'open': pd.to_numeric(raw_df['open'], errors='coerce'),
____________________'high': pd.to_numeric(raw_df['high'], errors='coerce'),
____________________'low': pd.to_numeric(raw_df['low'], errors='coerce'),
____________________'close': pd.to_numeric(raw_df['close'], errors='coerce'),
____________________'volume': pd.to_numeric(raw_df['nmVolume'], errors='coerce')
________________})
________________for col in ['open', 'high', 'low', 'close']:
____________________if df_tmp[col].iloc[-1] < 1000:
________________________df_tmp[col] = df_tmp[col] * 1000
________________df = df_tmp.dropna().sort_values('time').reset_index(drop=True)
________except Exception as e:
____________errs.append(f"VND:{str(e)[:40]}")
____if df.empty and is_index:
________try:
____________start_date = (datetime.strptime(today_str, '%Y-%m-%d') - timedelta(days=days)).strftime('%Y-%m-%d')
____________end_date = (datetime.strptime(today_str, '%Y-%m-%d') + timedelta(days=1)).strftime('%Y-%m-%d')
____________ticker_vn = "^VNINDEX" if orig_sym == "VNINDEX" else "^HNX"
____________df_yf = yf.download(ticker_vn, start=start_date, end=end_date, progress=False, auto_adjust=True)
____________if df_yf is not None and not df_yf.empty:
________________if isinstance(df_yf.columns, pd.MultiIndex):
____________________df_yf.columns = df_yf.columns.get_level_values(0)
________________df_yf = df_yf.reset_index()
________________df_yf = df_yf.loc[:, ('Date', 'Open', 'High', 'Low', 'Close', 'Volume')].copy()
________________df_yf.columns = ['time', 'open', 'high', 'low', 'close', 'volume']
________________df_yf['time'] = pd.to_datetime(df_yf['time']).dt.strftime('%Y-%m-%d')
________________for col in ['open', 'high', 'low', 'close', 'volume']:
____________________df_yf[col] = pd.to_numeric(df_yf[col], errors='coerce')
________________df = df_yf.dropna().sort_values('time').reset_index(drop=True)
________except Exception as e:
____________errs.append(f"YF:{str(e)[:40]}")
____return df, " | ".join(errs)
def get_stock_data(symbol: str, days: int = 550) -> pd.DataFrame:
____now_vn = datetime.now(timezone.utc) + timedelta(hours=7)
____today_str = now_vn.strftime('%Y-%m-%d')
____end_ts = int(now_vn.timestamp())
____start_ts = int((now_vn - timedelta(days=days)).timestamp())
____sym = symbol.upper().strip()
____orig_sym = sym
____is_index = sym in ["VNINDEX", "HNXINDEX", "HNX", "VN30", "HNX30"]
____if sym == "HNXINDEX": sym = "HNX"
____df, err_detail = _cached_fetch_ohlc(sym, orig_sym, is_index, days, end_ts, start_ts, today_str)
____if df.empty:
________record_api_status("Historical_OHLC", False, f"{orig_sym}: {err_detail or 'Trống dữ liệu'}")
________return df
____df = df.drop_duplicates(subset=['time'], keep='last').sort_values('time').reset_index(drop=True)
____df = df[(df['close'] > 0) & (df['high'] >= df['low'])].reset_index(drop=True)
____record_api_status("Historical_OHLC", True)
____return df
def get_stock_data_checked(symbol: str, days: int = 550, min_bars: int = 55) -> dict:
____df = get_stock_data(symbol, days=days)
____if df.empty:
________return {"df": df, "status": "DATA_UNAVAILABLE", "legacy_status": "UNTRUSTED", "data_score": 0, "data_issues": ["EMPTY_DATA"], "reason": f"Không có dữ liệu lịch sử cho {symbol}", "last_time": None, "age_days": 999, "bars": 0}
____last_t = str(df['time'].iloc[-1])
____now_vn = datetime.now(timezone.utc) + timedelta(hours=7)
____try:
________dt_last = datetime.strptime(last_t, "%Y-%m-%d")
________age_days = max((now_vn.date() - dt_last.date()).days, 0)
____except Exception as e:
________record_api_status("Data_Integrity", False, f"{symbol} sai định dạng ngày {last_t}: {e}")
________return {"df": df, "status": "DATA_UNAVAILABLE", "legacy_status": "UNTRUSTED", "data_score": 0, "data_issues": ["INVALID_DATE"], "reason": f"Sai định dạng thời gian phiên cuối ({last_t})", "last_time": last_t, "age_days": 999, "bars": len(df)}
____if len(df) < min_bars:
________return {"df": df, "status": "DATA_UNAVAILABLE", "legacy_status": "UNTRUSTED", "data_score": 0, "data_issues": [f"INSUFFICIENT_BARS({len(df)}/{min_bars})"], "reason": f"Thiếu số phiên tối thiểu ({len(df)}/{min_bars} phiên)", "last_time": last_t, "age_days": age_days, "bars": len(df)}
____invalid_ohlc = int(((df['close'] <= 0) | (df['high'] < df['low']) | (df['volume'] < 0)).sum())
____if invalid_ohlc > 0:
________record_api_status("Data_Integrity", False, f"{symbol} có {invalid_ohlc} nến OHLCV bất thường")
________return {"df": df, "status": "DATA_UNAVAILABLE", "legacy_status": "UNTRUSTED", "data_score": 0, "data_issues": [f"INVALID_OHLCV({invalid_ohlc})"], "reason": f"Phát hiện {invalid_ohlc} phiên lỗi cấu trúc giá/khối lượng", "last_time": last_t, "age_days": age_days, "bars": len(df)}
____issues = []
____score = 100
____zero_vol_cnt = int((df['volume'].tail(30) == 0).sum())
____if zero_vol_cnt >= 5:
________issues.append(f"LOW_LIQ_BARS({zero_vol_cnt}/30)")
________score -= 10
____if age_days > 5:
________issues.append(f"STALE_DATA({age_days}d)")
________score = max(40, score - min(45, (age_days - 5) * 8))
________return {"df": df, "status": "DATA_WARNING", "legacy_status": "DEGRADED", "data_score": score, "data_issues": issues, "reason": f"Dữ liệu lịch sử trễ {age_days} ngày (Phiên cuối: {last_t})", "last_time": last_t, "age_days": age_days, "bars": len(df)}
____if age_days >= 3 and now_vn.weekday() < 5:
________issues.append(f"MINOR_LAG({age_days}d)")
________score -= 5
____return {"df": df, "status": "DATA_OK", "legacy_status": "TRUSTED", "data_score": max(score, 60), "data_issues": issues, "reason": "OK", "last_time": last_t, "age_days": age_days, "bars": len(df)}
def get_intraday_vol_multiplier() -> float:
____# Tinh he so phong dai khoi luong du phong ca ngay theo dung gio khop lenh HOSE/HNX/KRX (240 phut: 09:15-11:30 & 13:00-14:45)
____now_vn = datetime.now(timezone.utc) + timedelta(hours=7)
____if now_vn.weekday() >= 5:
________return 1.0
____mins_from_midnight = now_vn.hour * 60 + now_vn.minute
____if mins_from_midnight < 555 or mins_from_midnight >= 885:
________return 1.0
____elif 555 <= mins_from_midnight <= 690:
________elapsed = max(mins_from_midnight - 555, 10)
____elif 690 < mins_from_midnight < 780:
________elapsed = 135
____else:
________elapsed = 135 + (mins_from_midnight - 780)
____raw_mult = 240.0 / float(elapsed)
____return round(min(raw_mult * 0.85, 3.5), 2) if elapsed < 60 else round(min(raw_mult, 3.0), 2)
@st.cache_data(ttl=300, show_spinner=False)
def merge_realtime_iboard(df_hist: pd.DataFrame, symbol: str, iboard_data: dict) -> tuple:
____if df_hist.empty or not iboard_data or symbol not in iboard_data:
________return df_hist, None
____rt = dict(iboard_data[symbol])
____df = df_hist.copy()
____today_str = (datetime.now(timezone.utc) + timedelta(hours=7)).strftime('%Y-%m-%d')
____is_idx_sym = symbol.upper() in ("VNINDEX", "HNXINDEX", "VN30", "HNX30")
____gia_tt = float(rt["close"])
____if gia_tt <= 0:
________return df_hist, None
____# Dong bo don vi dong/nghin dong giua tram SSI-Live va lich su OHLC
____if not is_idx_sym and gia_tt < 1000.0 and float(df['close'].iloc[-1]) >= 1000.0:
________for k_p in ("close", "tc", "high", "low", "open"):
____________if float(rt.get(k_p, 0) or 0) > 0:
________________rt[k_p] = float(rt[k_p]) * 1000.0
________gia_tt = float(rt["close"])
____tc_tt = float(rt["tc"]) if float(rt["tc"]) > 0 else float(df['close'].iloc[-1])
____open_tt = float(rt.get("open", 0) or 0)
____if open_tt <= 0:
________open_tt = float(df['open'].iloc[-1]) if str(df['time'].iloc[-1]) == today_str else tc_tt
____cao_tt = max(float(rt["high"]), gia_tt, open_tt)
____thap_raw = float(rt["low"]) if float(rt["low"]) > 0 else gia_tt
____thap_tt = min(thap_raw, gia_tt, open_tt)
____vol_tt = float(rt["volume"])
____if str(df['time'].iloc[-1]) == today_str:
________df.loc[df.index[-1], 'open'] = open_tt
________df.loc[df.index[-1], 'close'] = gia_tt
________df.loc[df.index[-1], 'high'] = max(float(df['high'].iloc[-1]), cao_tt)
________df.loc[df.index[-1], 'low'] = min(float(df['low'].iloc[-1]), thap_tt)
________if vol_tt > 0:
____________df.loc[df.index[-1], 'volume'] = max(float(df['volume'].iloc[-1]), vol_tt)
____else:
________new_row = pd.DataFrame([{
____________'time': today_str, 'open': open_tt, 'high': cao_tt,
____________'low': thap_tt, 'close': gia_tt,
____________'volume': vol_tt if vol_tt > 0 else 0.0
________}])
________df = pd.concat([df, new_row], ignore_index=True)
____return df, rt
HOSE_KNOWN = {'AAA','AAM','AAT','ABR','ABS','ABT','ACB','ACC','ACG','ACL','ADG','ADP','ADS','AGG','AGM','AGR','ANV','APG','APH','ASG','ASM','ASP','AST','BAF','BBC','BCE','BCG','BCM','BFC','BHN','BIC','BID','BKG','BMC','BMI','BMP','BRC','BSI','BTP','BTT','BVH','BWE','C32','C47','CCI','CCL','CDC','CHP','CIG','CII','CKG','CLC','CLL','CLW','CMG','CMV','CMX','CNG','COM','CRC','CRE','CSM','CSV','CTD','CTF','CTG','CTI','CTR','CTS','CVT','D2D','DAH','DAT','DBC','DBD','DBT','DC4','DCL','DCM','DGC','DGW','DHA','DHC','DHG','DHM','DIG','DLG','DMC','DPG','DPM','DPR','DQC','DRC','DRH','DRL','DSN','DTA','DTL','DTT','DVP','DXG','DXS','DXV','EIB','ELC','EMC','EVE','EVF','EVG','FCM','FCN','FDC','FIR','FIT','FMC','FPT','FRT','FTS','GAS','GDT','GEG','GEX','GIL','GMC','GMD','GMH','GSP','GTA','GVR','HAG','HAH','HAI','HAP','HAR','HAS','HAX','HBC','HCD','HCM','HDB','HDC','HDG','HHP','HHS','HHV','HID','HII','HMC','HNA','HNG','HPG','HPX','HQC','HRC','HSG','HSL','HT1','HTG','HTI','HTL','HTN','HTV','HU1','HU3','HUB','HVH','HVN','HVX','ICT','IDI','IJC','ILB','IMP','ITA','ITC','ITD','JVC','KBC','KDC','KDH','KHG','KHP','KMR','KOS','KPF','KSB','L10','LAF','LBM','LCG','LCM','LDG','LEC','LGC','LGL','LHG','LIX','LM8','LPB','LSS','MBB','MCM','MCP','MDG','MHC','MIG','MSB','MSH','MSN','MWG','NAF','NAV','NBB','NCT','NHA','NHH','NHT','NKG','NLG','NNC','NO1','NSC','NT2','NTL','NVL','NVT','OCB','OGC','OPC','ORS','PAC','PAN','PC1','PDN','PDR','PET','PGC','PGD','PGI','PGV','PHC','PHR','PIT','PJT','PLP','PLX','PMG','PNC','PNJ','POM','POW','PPC','PSH','PTB','PTC','PTL','PVD','PVP','PVT','QBS','QCG','RAL','RDP','REE','S4A','SAB','SAM','SAV','SBA','SBT','SBV','SC5','SCD','SCR','SCS','SFC','SFG','SFI','SGN','SGR','SGT','SHA','SHB','SHI','SHP','SIP','SJD','SJF','SJS','SKG','SMA','SMB','SMC','SPM','SRC','SRF','SSB','SSC','SSI','ST8','STB','STG','STK','SVC','SVD','SVI','SVT','SZC','SZL','TBC','TCB','TCD','TCH','TCI','TCL','TCM','TCO','TCR','TCT','TCX','TDC','TDG','TDH','TDM','TDP','TDW','TEG','THG','THI','TIP','TIX','TLD','TLG','TLH','TMP','TMS','TMT','TN1','TNA','TNC','TNH','TNI','TNT','TPB','TPC','TRA','TRC','TSC','TTA','TTB','TTE','TTF','TV2','TVB','TVS','TVT','TYA','UIC','VAF','VCA','VCB','VCF','VCG','VCI','VCK','VCP','VDS','VFG','VGC','VHC','VHM','VIB','VIC','VID','VIP','VIX','VJC','VMD','VND','VNE','VNG','VNL','VNM','VNS','VOS','VPB','VPD','VPG','VPH','VPI','VPL','VPS','VRC','VRE','VSC','VSH','VSI','VTB','VTO','VTP','YBM','YEG'}
HNX_KNOWN = {'AAV','ADC','ALT','AMC','AME','AMV','API','APP','APS','ARM','ART','ATS','BAB','BAX','BBS','BCC','BCF','BDB','BED','BKC','BLF','BNA','BPC','BSC','BST','BTS','BTW','BVS','BXH','C69','CAG','CAN','CAP','CAR','CCM','CEO','CET','CIA','CJC','CKV','CLH','CLM','CMC','CMS','CPC','CSC','CTB','CTC','CTM','CTP','CTT','CX8','D11','DAD','DAE','DC2','DDG','DHP','DHT','DIH','DL1','DNC','DNM','DNP','DP3','DPC','DS3','DST','DTD','DTG','DTK','DVG','DVM','DXP','DZM','EBS','ECI','EID','EVS','FID','GDW','GIC','GKM','GLT','GMA','GMX','HAD','HAT','HBS','HCC','HCT','HDA','HEV','HGM','HHC','HJS','HKT','HLC','HLD','HMH','HMR','HOM','HTC','HUT','HVT','ICG','IDC','IDJ','IDV','INC','INN','IPA','ITQ','IVS','KDM','KHS','KKC','KLF','KMT','KSD','KSF','KSQ','KST','KSV','KTS','KTT','L14','L18','L40','L43','L61','L62','LAS','LBE','LCD','LDP','LHC','LIG','MAC','MAS','MBG','MBS','MCC','MCF','MCO','MDC','MED','MEL','MIM','MKV','MST','MVB','NAG','NAP','NBC','NBP','NBW','NDN','NDX','NET','NFC','NHC','NRC','NSH','NST','NTH','NTP','NVB','OCH','ONE','PBP','PCE','PCG','PCH','PCT','PDB','PEN','PGN','PGS','PGT','PHN','PIA','PIC','PJC','PLC','PMB','PMC','PMP','PMS','POT','PPE','PPP','PPS','PPT','PPY','PRC','PRE','PSC','PSD','PSE','PSI','PSW','PTD','PTI','PTS','PV2','PVB','PVC','PVG','PVI','PVL','PVS','PXK','QHD','QST','QTC','RCL','S55','S99','SAF','SCG','SCI','SD5','SD6','SD9','SDA','SDC','SDG','SDN','SDU','SEB','SED','SFN','SGC','SGD','SGH','SHE','SHN','SHS','SJ1','SJE','SLS','SMN','SMT','SPC','SPI','SRA','SSM','STC','STP','SVN','SZB','TA9','TAR','TBX','TC6','TDN','TDT','TET','TFC','THB','THD','THS','THT','TIG','TJC','TKC','TKU','TMB','TMC','TMX','TNG','TOT','TPH','TPP','TSB','TTC','TTH','TTL','TTT','TV3','TV4','TVC','TVD','TXM','UNI','V12','V21','VC1','VC2','VC3','VC6','VC7','VC9','VCC','VCM','VCS','VDL','VE1','VE3','VE4','VE8','VFS','VGP','VGS','VHE','VHL','VIF','VIG','VIT','VLA','VMC','VMS','VNC','VNF','VNR','VNT','VSA','VSM','VTC','VTH','VTJ','VTV','VTZ','WCS','WSS','X20'}
UPCOM_KNOWN = {'AAH','AAS','AAV','ABB','ABI','ACV','AGP','AGX','AMS','APF','AVC','BCR','BDG','BGE','BLI','BMJ','BOT','BSH','BSR','BVB','C4G','DDV','FOX','G36','GDA','HNG','KLB','LTG','MCH','MML','MSR','MVN','NAB','OIL','PGB','PHP','QNS','QTP','SGP','TVN','VAB','VEA','VGI','VGT','VOC','VTP'}
ETF_KNOWN = {'E1VFVN30','FUEVFVND','FUESSVFL','FUESSV30','FUESSV50','FUEMAV30','FUEMAVND','FUEKIV30','FUEKIVFS','FUEIP100','FUEFCV50','FUEBFVND'}
INDEX_KNOWN = {'VNINDEX','HNXINDEX','HNX','VN30','HNX30','UPINDEX'}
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
    exchange = fl if fl in ("HOSE", "HNX", "UPCOM") else "UNKNOWN"
    api_t = str(it.get("type", "")).upper().strip()
    refined_type = classify_asset_type(sym, api_t)
    raw_st_val = it.get("status")
    raw_st = str(raw_st_val).upper().strip() if (raw_st_val is not None and pd.notna(raw_st_val)) else ""
    if not raw_st or raw_st in ("NAN", "NONE"):
        listing_status = "UNVERIFIED"
        trading_status = "DATA_GAP_UNVERIFIED"
    elif raw_st in ("LISTED", "ACTIVE", "NORMAL"):
        listing_status = "LISTED"
        if refined_type == "STOCK" and exchange in ("HOSE", "HNX", "UPCOM"):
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
    is_tradable = (refined_type == "STOCK") and (exchange in ("HOSE", "HNX", "UPCOM")) and (trading_status == "ACTIVE_TRADABLE")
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
EXPECTED_EXCHANGE_MIN = {"HOSE": 350, "HNX": 280, "UPCOM": 700}
SSI_STATUS_ACTIVE_SET = {"N", "NORMAL", "LISTED", "ACTIVE", "A", "0"}
SSI_STATUS_HALTED_SET = {"H", "HALT", "HALTED", "SUSPEND", "SUSPENDED", "RESTRICT", "RESTRICTED", "STOP", "STOPPED", "T"}
SSI_STATUS_DELISTED_SET = {"DELIST", "DELISTED", "CANCEL", "CANCELLED", "EXPIRE", "EXPIRED"}
def _evaluate_sm_universe_quality(master_map: dict, source_name: str, generated_ts: str, epoch_val: float, err_type: str = "NONE", err_detail: str = "", has_explicit_status: bool = True) -> tuple:
____ex_total_counts = {"HOSE": 0, "HNX": 0, "UPCOM": 0, "UNKNOWN": 0}
____ex_stock_counts = {"HOSE": 0, "HNX": 0, "UPCOM": 0}
____ex_tradable_counts = {"HOSE": 0, "HNX": 0, "UPCOM": 0}
____type_counts = {}
____verified_stocks = 0
____verified_listing_cnt = 0
____verified_cross_cnt = 0
____missing_status_cnt = 0
____for rec in master_map.values():
________ex_k = rec.get("Exchange", "UNKNOWN")
________tp_k = rec.get("Asset_Type", "OTHER")
________ex_total_counts[ex_k] = ex_total_counts.get(ex_k, 0) + 1
________type_counts[tp_k] = type_counts.get(tp_k, 0) + 1
________if tp_k == "STOCK" and ex_k in ex_stock_counts:
____________ex_stock_counts[ex_k] += 1
________if rec.get("Listing_Status") == "LISTED":
____________verified_listing_cnt += 1
________if bool(rec.get("in_vci", False)):
____________verified_cross_cnt += 1
________if rec.get("Trading_Status") == "DATA_GAP_UNVERIFIED" or rec.get("Listing_Status") == "UNVERIFIED":
____________missing_status_cnt += 1
________if rec.get("is_tradable"):
____________verified_stocks += 1
____________if ex_k in ex_tradable_counts:
________________ex_tradable_counts[ex_k] += 1
____missing_floors = [fl for fl in ("HOSE", "HNX", "UPCOM") if ex_stock_counts.get(fl, 0) < 100]
____has_3_floors = (len(missing_floors) == 0)
____has_asset_types = (type_counts.get("STOCK", 0) >= 800) and ((type_counts.get("ETF", 0) + type_counts.get("CW", 0)) >= 1)
____has_status_field = has_explicit_status and (missing_status_cnt < max(len(master_map) * 0.25, 1))
____meets_5_criteria = (len(master_map) >= 1000) and has_3_floors and has_asset_types and has_status_field
____if len(master_map) == 0:
________u_stat = "EMPTY"
____elif meets_5_criteria:
________u_stat = "COMPLETE_UNIVERSE"
____elif has_status_field and not has_3_floors and verified_stocks > 0:
________u_stat = "PARTIAL_UNIVERSE"
____elif verified_cross_cnt >= 800 and has_3_floors:
________u_stat = "DEGRADED_CROSS"
____else:
________u_stat = "PARTIAL_VERIFICATION"
____final_map = {}
____for sym_k, rec_v in master_map.items():
________r_c = dict(rec_v)
________row_cross = bool(r_c.get("in_vci", False))
________cross_tag = "YES (SSI+VIETCAP)" if row_cross else ("YES (CACHE)" if source_name == "GITHUB_CACHE" else "NO (SINGLE_SOURCE)")
________if u_stat in ("PARTIAL_VERIFICATION", "DEGRADED_CROSS"):
____________r_c["Trading_Status"] = "DATA_GAP_UNVERIFIED"
____________r_c["is_tradable"] = False
____________if r_c.get("Listing_Status") == "LISTED" and row_cross and bool(r_c.get("has_recent_trade", False)):
________________v_lvl = "VERIFIED_LISTING_CROSS"
________________v_conf = "MEDIUM"
____________elif r_c.get("Listing_Status") == "LISTED":
________________v_lvl = "VERIFIED_LISTING"
________________v_conf = "MEDIUM"
____________else:
________________v_lvl = "PARTIAL_VERIFICATION"
________________v_conf = "LOW"
________else:
____________if r_c.get("is_tradable"):
________________v_lvl = "VERIFIED_TRADING"
________________v_conf = "HIGH"
____________elif r_c.get("Listing_Status") == "LISTED":
________________v_lvl = "VERIFIED_LISTING"
________________v_conf = "MEDIUM"
____________else:
________________v_lvl = "PARTIAL_VERIFICATION"
________________v_conf = "LOW"
________r_c["Verification_Source"] = r_c.get("Source", source_name)
________r_c["Verification_Timestamp"] = generated_ts
________r_c["Verification_Level"] = v_lvl
________r_c["Verification_Evidence"] = f"Listing={r_c.get('Listing_Status')} | Trading={r_c.get('Trading_Status')} | CrossCheck={cross_tag}"
________r_c["Verification_Confidence"] = v_conf
________final_map[sym_k] = r_c
____if u_stat in ("PARTIAL_VERIFICATION", "DEGRADED_CROSS"):
________verified_stocks = 0
________ex_tradable_counts = {"HOSE": 0, "HNX": 0, "UPCOM": 0}
____allowed_scopes = []
____if u_stat in ("COMPLETE_UNIVERSE", "PARTIAL_UNIVERSE"):
________for fl in ("HOSE", "HNX", "UPCOM"):
____________if ex_tradable_counts.get(fl, 0) >= 100 and (ex_tradable_counts.get(fl, 0) / max(ex_stock_counts.get(fl, 1), 1)) >= 0.70:
________________allowed_scopes.append(fl)
____scope_label = "ALL_3_EXCHANGES" if len(allowed_scopes) == 3 else (" + ".join(allowed_scopes) if allowed_scopes else ("DEGRADED_CROSS (READ_ONLY)" if u_stat == "DEGRADED_CROSS" else "NONE"))
____umc_by_ex = {}
____for fl in ("HOSE", "HNX", "UPCOM"):
________exp_n = max(ex_stock_counts.get(fl, 0), EXPECTED_EXCHANGE_MIN[fl])
________ver_n = ex_tradable_counts.get(fl, 0)
________umc_by_ex[fl] = {"expected": exp_n, "listed": ex_stock_counts.get(fl, 0), "verified_tradable": ver_n, "umc_pct": round((ver_n / max(exp_n, 1)) * 100.0, 1)}
____tot_exp_all = sum(umc_by_ex[fl]["expected"] for fl in ("HOSE", "HNX", "UPCOM"))
____umc_total_pct = round((verified_stocks / max(tot_exp_all, 1)) * 100.0, 1)
____meta = {
________"schema_version": SM_SCHEMA_VERSION,
________"source": source_name,
________"status": u_stat,
________"total": len(final_map),
________"verified_listing": verified_listing_cnt,
________"verified_cross": verified_cross_cnt,
________"verified_stocks": verified_stocks,
________"exchanges": ex_total_counts,
________"stock_by_exchange": ex_stock_counts,
________"tradable_by_exchange": ex_tradable_counts,
________"umc_by_exchange": umc_by_ex,
________"umc_total_pct": umc_total_pct,
________"allowed_scopes": allowed_scopes,
________"scope_label": scope_label,
________"types": type_counts,
________"missing_floors": missing_floors,
________"generated_at": generated_ts,
________"last_verified_at": generated_ts,
________"cache_loaded_at": None,
________"epoch": epoch_val,
________"error_type": err_type,
________"api_error": err_detail,
________"meets_5_criteria": meets_5_criteria
____}
____return final_map, meta
@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_tier1_vndirect_master() -> tuple:
____vnd_map = {}
____now_dt = datetime.now(timezone.utc) + timedelta(hours=7)
____now_ts = now_dt.strftime("%Y-%m-%d %H:%M:%S")
____page = 1
____page_size = 1000
____max_pages = 8
____try:
________while page <= max_pages:
____________url_bulk = "https://finfo-api." + f"vndirect.com.vn/v4/stocks?q=floor:HOSE,HNX,UPCOM&size={page_size}&page={page}"
____________r_vnd = http_request_with_retry("GET", url_bulk, max_retries=2, headers={'User-Agent': 'Mozilla/5.0', 'Accept': 'application/json'}, timeout=6)
____________if r_vnd is None or r_vnd.status_code != 200:
________________err_d = f"HTTP {r_vnd.status_code if r_vnd is not None else 'CONN_ERR'}"
________________record_api_status("SecurityMaster_Tier1_VNDirect", False, f"QUERY_OR_HTTP_ERROR: {err_d}")
________________return _evaluate_sm_universe_quality({}, "VNDIRECT_API", now_ts, now_dt.timestamp(), "QUERY_OR_HTTP_ERROR", err_d)
____________res_vnd = r_vnd.json()
____________items_vnd = res_vnd.get("data", [])
____________if not isinstance(items_vnd, list) or len(items_vnd) == 0:
________________if page == 1:
____________________err_d = "API kết nối thành công nhưng trả về danh mục rỗng (data=[])"
____________________record_api_status("SecurityMaster_Tier1_VNDirect", False, f"QUERY_OR_EMPTY_ERROR: {err_d}")
____________________return _evaluate_sm_universe_quality({}, "VNDIRECT_API", now_ts, now_dt.timestamp(), "QUERY_OR_EMPTY_ERROR", err_d)
________________break
____________for it_vnd in items_vnd:
________________rec_vnd = _parse_vndirect_security_record(it_vnd, source_tag="VNDIRECT_API", updated_ts=now_ts)
________________if rec_vnd["Symbol"]:
____________________rec_vnd["in_vci"] = False
____________________rec_vnd["has_recent_trade"] = True
____________________vnd_map[rec_vnd["Symbol"]] = rec_vnd
____________tot_pages = int(res_vnd.get("totalPages") or 0)
____________if (tot_pages > 0 and page >= tot_pages) or len(items_vnd) < page_size:
________________break
____________page += 1
____except requests.exceptions.RequestException as e:
________err_d = f"CONNECTION_ERROR: {str(e)[:75]}"
________record_api_status("SecurityMaster_Tier1_VNDirect", False, err_d)
________return _evaluate_sm_universe_quality({}, "VNDIRECT_API", now_ts, now_dt.timestamp(), "CONNECTION_ERROR", err_d)
____except Exception as e:
________err_d = f"PARSE_ERROR: {str(e)[:75]}"
________record_api_status("SecurityMaster_Tier1_VNDirect", False, err_d)
________return _evaluate_sm_universe_quality({}, "VNDIRECT_API", now_ts, now_dt.timestamp(), "PARSE_ERROR", err_d)
____f_map, meta = _evaluate_sm_universe_quality(vnd_map, "VNDIRECT_API", now_ts, now_dt.timestamp(), "NONE", "", has_explicit_status=True)
____record_api_status("SecurityMaster_Tier1_VNDirect", meta["status"] == "COMPLETE_UNIVERSE", "" if meta["status"] == "COMPLETE_UNIVERSE" else f"{meta['status']}: {meta['total']} mã | Sàn: {meta['exchanges']}")
____return f_map, meta
@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_tier2_cross_source_master() -> tuple:
____ssi_map = {}
____vci_listing_map = {}
____now_dt = datetime.now(timezone.utc) + timedelta(hours=7)
____now_ts = now_dt.strftime("%Y-%m-%d %H:%M:%S")
____headers_ssi = {'User-Agent': 'Mozilla/5.0', 'Accept': 'application/json', 'Origin': 'https://iboard.ssi.com.vn', 'Referer': 'https://iboard.ssi.com.vn/'}
____has_status_field = False
____errs = []
____try:
________url_vci_all = "https://trading." + "vietcap.com.vn/api/price/symbols/getAll"
________r_vci_all = http_request_with_retry("GET", url_vci_all, max_retries=2, headers={'User-Agent': 'Mozilla/5.0', 'Accept': 'application/json', 'Origin': 'vietcap.com.vn', 'Referer': 'vietcap.com.vn'}, timeout=6)
________if r_vci_all is not None and r_vci_all.status_code == 200:
____________vci_items = r_vci_all.json()
____________if isinstance(vci_items, list):
________________for it_v in vci_items:
____________________sym_v = str(it_v.get("symbol") or it_v.get("code") or "").upper().strip()
____________________bd_v = str(it_v.get("board") or it_v.get("floor") or "").upper().strip()
____________________tp_v = str(it_v.get("type") or "").upper().strip()
____________________if sym_v and bd_v in ("HOSE", "HNX", "UPCOM"):
________________________vci_listing_map[sym_v] = {"exchange": bd_v, "type": classify_asset_type(sym_v, tp_v)}
____________record_api_status("SecurityMaster_Tier2_Vietcap", len(vci_listing_map) > 0, "" if len(vci_listing_map) > 0 else "Vietcap trả về 0 mã")
________else:
____________record_api_status("SecurityMaster_Tier2_Vietcap", False, f"HTTP {r_vci_all.status_code if r_vci_all is not None else 'CONN_ERR'}")
____except Exception as e:
________record_api_status("SecurityMaster_Tier2_Vietcap", False, str(e)[:70])
____for fl_ssi in ("hose", "hnx", "upcom"):
________try:
____________url_ssi = "https://iboard-query." + f"ssi.com.vn/stock/exchange/{fl_ssi}"
____________r_s = http_request_with_retry("GET", url_ssi, max_retries=2, headers=headers_ssi, timeout=6)
____________if r_s is None or r_s.status_code != 200:
________________errs.append(f"{fl_ssi.upper()}:HTTP {r_s.status_code if r_s is not None else 'CONN_ERR'}")
________________continue
____________data_s = r_s.json().get("data", [])
____________if not isinstance(data_s, list) or len(data_s) == 0:
________________errs.append(f"{fl_ssi.upper()}:EMPTY")
________________continue
____________for it_s in data_s:
________________sym_s = str(it_s.get("stockSymbol") or it_s.get("code") or "").upper().strip()
________________if not sym_s:
____________________continue
________________st_type_raw = str(it_s.get("stockType") or it_s.get("type") or "").upper().strip()
________________refined_type = classify_asset_type(sym_s, st_type_raw)
________________in_vci = (sym_s in vci_listing_map) and (vci_listing_map[sym_s]["exchange"] == fl_ssi.upper())
________________px_s = float(it_s.get("matchedPrice") or it_s.get("refPrice") or 0)
________________vol_s = float(it_s.get("nmTotalTradedQty") or 0)
________________has_recent_trade = (px_s > 0) and (vol_s > 0)
________________raw_st_val = it_s.get("stockStatus") if it_s.get("stockStatus") is not None else it_s.get("tradingStatus")
________________raw_st = str(raw_st_val).upper().strip() if (raw_st_val is not None and pd.notna(raw_st_val)) else ""
________________if raw_st and raw_st not in ("NAN", "NONE"):
____________________has_status_field = True
____________________if raw_st in SSI_STATUS_ACTIVE_SET:
________________________l_stat = "LISTED"
________________________t_stat = "ACTIVE_TRADABLE" if refined_type == "STOCK" else "DATA_GAP_UNVERIFIED"
____________________elif raw_st in SSI_STATUS_HALTED_SET:
________________________l_stat = raw_st
________________________t_stat = "OFFICIAL_HALTED"
____________________elif raw_st in SSI_STATUS_DELISTED_SET:
________________________l_stat = raw_st
________________________t_stat = "HALTED_OR_DELISTED"
____________________else:
________________________l_stat = raw_st
________________________t_stat = "UNKNOWN_STATUS"
________________else:
____________________l_stat = "LISTED" if (in_vci and has_recent_trade) else "UNVERIFIED"
____________________t_stat = "DATA_GAP_UNVERIFIED"
________________is_tr = (refined_type == "STOCK") and (t_stat == "ACTIVE_TRADABLE")
________________src_lbl = "SSI+VIETCAP_CROSS_VERIFIED" if in_vci else "SSI_EXCHANGE_MASTER"
________________ssi_map[sym_s] = {
____________________"Symbol": sym_s,
____________________"Exchange": fl_ssi.upper(),
____________________"Asset_Type": refined_type,
____________________"Listing_Status": l_stat,
____________________"Source": src_lbl,
____________________"Last_Updated": now_ts,
____________________"Trading_Status": t_stat,
____________________"in_vci": in_vci,
____________________"has_recent_trade": has_recent_trade,
____________________"is_tradable": is_tr
________________}
________except Exception as e:
____________errs.append(f"{fl_ssi.upper()}:{str(e)[:35]}")
____err_str = " | ".join(errs)
____src_summary = "SSI+VIETCAP_CROSS_SOURCE" if len(vci_listing_map) > 0 else "SSI_EXCHANGE_MASTER"
____f_map, meta = _evaluate_sm_universe_quality(ssi_map, src_summary, now_ts, now_dt.timestamp(), "PARTIAL_OR_CONN_ERR" if err_str else "NONE", err_str, has_explicit_status=has_status_field)
____record_api_status("SecurityMaster_Tier2_CrossSource", meta["status"] in ("COMPLETE_UNIVERSE", "PARTIAL_UNIVERSE"), "" if meta["status"] in ("COMPLETE_UNIVERSE", "PARTIAL_UNIVERSE") else f"{meta['status']}: {meta['total']} mã (Cross-Verified: {meta['verified_cross']}) | {err_str}")
____return f_map, meta
def save_sm_cache_to_github(master_map: dict, meta: dict) -> bool:
____if not master_map or len(master_map) < 500 or meta.get("status") not in ("COMPLETE_UNIVERSE", "PARTIAL_UNIVERSE"):
________return False
____try:
________token = st.secrets.get("GITHUB_TOKEN", "")
________if not token:
____________return False
________api_url = "https://api." + "github.com" + f"/repos/{JOURNAL_GH_REPO}/contents/{SM_CACHE_GH_FILE}"
________headers = {"Authorization": f"token {token}", "Accept": "application/vnd.github.v3+json"}
________sha = None
________r_get = requests.get(api_url, headers=headers, timeout=6)
________if r_get.status_code == 200:
____________sha = r_get.json().get("sha")
________import json
________cache_doc = {
____________"schema_version": SM_SCHEMA_VERSION,
____________"source": meta.get("source", "UNKNOWN"),
____________"status": meta.get("status", "PARTIAL_UNIVERSE"),
____________"generated_at": meta.get("generated_at", ""),
____________"last_verified_at": meta.get("last_verified_at", ""),
____________"epoch": meta.get("epoch", 0),
____________"coverage_scope": meta.get("exchanges", {}),
____________"stock_by_exchange": meta.get("stock_by_exchange", {}),
____________"tradable_by_exchange": meta.get("tradable_by_exchange", {}),
____________"allowed_scopes": meta.get("allowed_scopes", []),
____________"verified_stocks": meta.get("verified_stocks", 0),
____________"records": master_map
________}
________json_str = json.dumps(cache_doc, ensure_ascii=False)
________payload = {
____________"message": f"Persist Security Master Cache ({meta.get('generated_at', '')})",
____________"content": base64.b64encode(json_str.encode("utf-8")).decode("utf-8")
________}
________if sha:
____________payload["sha"] = sha
________r_put = requests.put(api_url, json=payload, headers=headers, timeout=10)
________return r_put.status_code in (200, 201)
____except Exception:
________return False
@st.cache_data(ttl=1800, show_spinner=False)
def load_sm_cache_from_github() -> tuple:
____try:
________token = st.secrets.get("GITHUB_TOKEN", "")
________headers = {"Accept": "application/vnd.github.v3+json"}
________if token:
____________headers["Authorization"] = f"token {token}"
________api_url = "https://api." + "github.com" + f"/repos/{JOURNAL_GH_REPO}/contents/{SM_CACHE_GH_FILE}"
________r = requests.get(api_url, headers=headers, timeout=6)
________if r.status_code != 200:
____________return {}, None
________import json
________raw_json = base64.b64decode(r.json()["content"]).decode("utf-8")
________doc = json.loads(raw_json)
________if not isinstance(doc, dict) or doc.get("schema_version") != SM_SCHEMA_VERSION:
____________return {}, None
________recs = doc.get("records", {})
________if not isinstance(recs, dict) or len(recs) < 500:
____________return {}, None
________gen_at = doc.get("generated_at", "UNKNOWN")
________ver_at = doc.get("last_verified_at", gen_at)
________f_map, meta = _evaluate_sm_universe_quality(recs, doc.get("source", "GITHUB_CACHE"), gen_at, float(doc.get("epoch") or 0), "NONE", "", has_explicit_status=True)
________meta["last_verified_at"] = ver_at
________return f_map, meta
____except Exception:
________return {}, None
def get_bulk_security_master() -> tuple:
____CACHE_TTL_SEC = 24 * 3600
____now_dt = datetime.now(timezone.utc) + timedelta(hours=7)
____now_ts = now_dt.strftime("%Y-%m-%d %H:%M:%S")
____t1_map, t1_meta = _fetch_tier1_vndirect_master()
____if t1_map and t1_meta.get("status") in ("COMPLETE_UNIVERSE", "PARTIAL_UNIVERSE") and t1_meta.get("verified_stocks", 0) > 0:
________m_out = dict(t1_meta)
________m_out["operating_mode"] = "NORMAL"
________m_out["active_tier"] = "TIER_1_VNDIRECT"
________m_out["cache_status"] = f"FRESH_API (Xác minh lúc {now_ts})"
________m_out["cache_updated_at"] = now_ts
________if st.session_state.get("sm_persisted_epoch") != m_out["epoch"]:
____________if save_sm_cache_to_github(t1_map, m_out):
________________st.session_state["sm_persisted_epoch"] = m_out["epoch"]
________st.session_state["sm_last_good_map"] = t1_map
________st.session_state["sm_last_good_meta"] = m_out
________return t1_map, m_out
____t2_map, t2_meta = _fetch_tier2_cross_source_master()
____t1_err_txt = f"VNDirect [{t1_meta.get('error_type', 'ERR')}]: {t1_meta.get('api_error', '')}"
____if t2_map and t2_meta.get("status") in ("COMPLETE_UNIVERSE", "PARTIAL_UNIVERSE") and t2_meta.get("verified_stocks", 0) > 0:
________m_out = dict(t2_meta)
________m_out["operating_mode"] = "NORMAL"
________m_out["active_tier"] = "TIER_2_CROSS_VERIFIED"
________m_out["api_error"] = f"{t1_err_txt} -> Chuyển Tầng 2 đạt chuẩn ({m_out['scope_label']})"
________m_out["cache_status"] = f"FRESH_TIER2 (Xác minh lúc {now_ts})"
________m_out["cache_updated_at"] = now_ts
________if st.session_state.get("sm_persisted_epoch") != m_out["epoch"]:
____________if save_sm_cache_to_github(t2_map, m_out):
________________st.session_state["sm_persisted_epoch"] = m_out["epoch"]
________st.session_state["sm_last_good_map"] = t2_map
________st.session_state["sm_last_good_meta"] = m_out
________return t2_map, m_out
____cached_map = st.session_state.get("sm_last_good_map")
____cached_meta = st.session_state.get("sm_last_good_meta")
____if not cached_map or not cached_meta:
________gh_map, gh_meta = load_sm_cache_from_github()
________if gh_map and gh_meta:
____________cached_map, cached_meta = gh_map, gh_meta
____________st.session_state["sm_last_good_map"] = gh_map
____________st.session_state["sm_last_good_meta"] = gh_meta
____t2_err_txt = f"Tier2 [{t2_meta.get('status', 'ERR')}]: {t2_meta.get('verified_cross', 0)} mã xác minh chéo SSI+VCI, thiếu trạng thái giao dịch"
____combined_api_err = f"{t1_err_txt} | {t2_err_txt}"
____if isinstance(cached_map, dict) and len(cached_map) > 0 and isinstance(cached_meta, dict):
________orig_epoch = float(cached_meta.get("epoch") or 0)
________orig_gen_at = cached_meta.get("generated_at", "UNKNOWN")
________orig_ver_at = cached_meta.get("last_verified_at", orig_gen_at)
________age_sec = max(now_dt.timestamp() - orig_epoch, 0.0) if orig_epoch > 0 else 999999.0
________if age_sec <= CACHE_TTL_SEC:
____________deg_map = {}
____________for sym_k, rec_v in cached_map.items():
________________r_copy = dict(rec_v)
________________r_copy["Source"] = f"PERSISTENT_CACHE ({cached_meta.get('source', 'CACHE')})"
________________r_copy["Last_Updated"] = orig_gen_at
________________deg_map[sym_k] = r_copy
____________deg_meta = dict(cached_meta)
____________deg_meta["operating_mode"] = "DEGRADED"
____________deg_meta["active_tier"] = "TIER_3_PERSISTENT_CACHE"
____________deg_meta["generated_at"] = orig_gen_at
____________deg_meta["last_verified_at"] = orig_ver_at
____________deg_meta["cache_loaded_at"] = now_ts
____________deg_meta["cache_status"] = f"VALID_CACHE (Tạo: {orig_gen_at} | Xác minh: {orig_ver_at} | Đọc lại: {now_ts} | Tuổi: {age_sec/3600:.1f}h)"
____________deg_meta["cache_updated_at"] = orig_gen_at
____________deg_meta["api_error"] = combined_api_err
____________return deg_map, deg_meta
________else:
____________safe_meta = dict(t2_meta if t2_map else t1_meta)
____________safe_meta["operating_mode"] = "SAFE_MODE"
____________safe_meta["active_tier"] = "NONE_SAFE_MODE"
____________safe_meta["cache_loaded_at"] = now_ts
____________safe_meta["cache_status"] = f"EXPIRED_CACHE (Tạo: {orig_gen_at} | Quá hạn {age_sec/3600:.1f}h > 24h)"
____________safe_meta["cache_updated_at"] = orig_gen_at
____________safe_meta["api_error"] = combined_api_err
____________return {}, safe_meta
____safe_base_map = t2_map if isinstance(t2_map, dict) else {}
____safe_meta = dict(t2_meta if t2_map else t1_meta)
____safe_meta["operating_mode"] = "SAFE_MODE"
____safe_meta["active_tier"] = "DEGRADED_CROSS_READONLY" if t2_meta.get("status") == "DEGRADED_CROSS" else ("TIER_2_LISTING_ONLY" if safe_base_map else "NONE_SAFE_MODE")
____safe_meta["cache_loaded_at"] = now_ts
____safe_meta["cache_status"] = "NO_CACHE (Chưa có bản lưu đệm VERIFIED_TRADING hợp lệ)"
____safe_meta["cache_updated_at"] = "N/A"
____safe_meta["api_error"] = combined_api_err
____return safe_base_map, safe_meta
@st.cache_data(ttl=3600, show_spinner=False)
def get_security_master(symbol: str) -> dict:
____# Security Master 6 truong chuan + 5 truong truy xuat xac minh (08.2.1)
____sym = symbol.upper().strip()
____bulk_map, bulk_meta = get_bulk_security_master()
____op_mode = bulk_meta.get("operating_mode", "SAFE_MODE") if isinstance(bulk_meta, dict) else "SAFE_MODE"
____u_stat = bulk_meta.get("status", "EMPTY") if isinstance(bulk_meta, dict) else "EMPTY"
____if sym in bulk_map:
________rec = dict(bulk_map[sym])
________if rec.get("is_tradable"):
____________rec["Gap_Reason"] = "NONE"
________elif rec.get("Verification_Level") == "VERIFIED_LISTING":
____________rec["Gap_Reason"] = "MISSING_TRADING_STATUS"
________else:
____________rec["Gap_Reason"] = "SM_UNREACHABLE" if op_mode == "SAFE_MODE" else "MISSING_TRADING_STATUS"
________return rec
____now_ts = (datetime.now(timezone.utc) + timedelta(hours=7)).strftime("%Y-%m-%d %H:%M:%S")
____if op_mode == "NORMAL" and u_stat == "COMPLETE_UNIVERSE":
________gap_reason = "UNVERIFIED_LISTING"
____elif op_mode in ("NORMAL", "DEGRADED") and u_stat in ("PARTIAL_UNIVERSE", "PARTIAL_VERIFICATION"):
________gap_reason = "PARTIAL_UNIVERSE_OUT_OF_SCOPE"
____else:
________gap_reason = "SM_UNREACHABLE"
____asset_type = classify_asset_type(sym)
____known_ex = "HOSE" if sym in HOSE_KNOWN else ("HNX" if sym in HNX_KNOWN else ("UPCOM" if sym in UPCOM_KNOWN else "UNKNOWN"))
____return {
________"Symbol": sym,
________"Exchange": known_ex,
________"Asset_Type": asset_type,
________"Listing_Status": "UNVERIFIED",
________"Source": "STATIC_PARTIAL_FALLBACK",
________"Last_Updated": now_ts,
________"Trading_Status": "DATA_GAP_UNVERIFIED",
________"Gap_Reason": gap_reason,
________"Verification_Source": "STATIC_PARTIAL_FALLBACK",
________"Verification_Timestamp": now_ts,
________"Verification_Level": "PARTIAL_VERIFICATION",
________"Verification_Evidence": "Not found in verified exchange master",
________"Verification_Confidence": "LOW",
________"is_tradable": False
____}
@st.cache_data(ttl=3600, show_spinner=False)
def get_fundamental_ratios(symbol: str) -> dict:
____sym = symbol.upper().strip()
____sm_info = get_security_master(sym)
____ex_safe = sm_info["Exchange"] if sm_info["Exchange"] in ("HOSE", "HNX", "UPCOM") else "HOSE"
____res = {
________"roe": None, "pe": None, "pb": None, "de": None, "cr": None,
________"exchange": ex_safe,
________"raw_exchange": sm_info["Exchange"],
________"asset_type": sm_info["Asset_Type"],
________"listing_status": sm_info["Listing_Status"],
________"trading_status": sm_info["Trading_Status"],
________"master_source": sm_info["Source"],
________"last_updated": sm_info["Last_Updated"],
________"is_tradable": sm_info["is_tradable"],
________"fund_status": "DATA_WARNING"
____}
____if sm_info["Asset_Type"] != "STOCK":
________return res
____try:
________url = "https://apipubaws." + f"tcbs.com.vn/tcanalysis/v1/finance/{sym}/financialratio?yearly=0&isAll=false"
________r_f = http_request_with_retry("GET", url, max_retries=1, headers={'User-Agent': 'Mozilla/5.0'}, timeout=5)
________data = r_f.json() if (r_f is not None and r_f.status_code == 200) else list()
________if isinstance(data, list) and len(data) > 0:
____________latest = data[0]
____________if latest.get("roe") is not None: res["roe"] = round(float(latest["roe"]) * 100, 1)
____________if latest.get("priceToEarning") is not None: res["pe"] = round(float(latest["priceToEarning"]), 1)
____________if latest.get("priceToBook") is not None: res["pb"] = round(float(latest["priceToBook"]), 2)
____________if latest.get("debtOnEquity") is not None: res["de"] = round(float(latest["debtOnEquity"]), 2)
____________if latest.get("currentPayment") is not None: res["cr"] = round(float(latest["currentPayment"]), 2)
____________res["fund_status"] = "DATA_OK"
____________record_api_status("Fundamental_TCBS", True)
________else:
____________record_api_status("Fundamental_TCBS", False, f"{sym}: Danh sách chỉ số cơ bản trống")
____except Exception as e:
________record_api_status("Fundamental_TCBS", False, f"{sym}: {str(e)[:80]}")
____return res
@st.cache_data(ttl=600, show_spinner=False)
def get_foreign_flow_api(symbol: str) -> float:
____sym = symbol.upper().strip()
____try:
________url = "https://apipubaws." + f"tcbs.com.vn/stock-insight/v1/intraday/{sym}/investor/his/paging?page=0&size=5&headIndex=-1"
________r_ff = http_request_with_retry("GET", url, max_retries=1, headers={'User-Agent': 'Mozilla/5.0'}, timeout=4)
________res = r_ff.json() if (r_ff is not None and r_ff.status_code == 200) else {}
________items = res.get("data", list())
________if items and isinstance(items, list):
____________buy_v = float(items[0].get("foreignBuyVolume") or 0)
____________sell_v = float(items[0].get("foreignSellVolume") or 0)
____________record_api_status("ForeignFlow_TCBS", True)
____________return buy_v - sell_v
________record_api_status("ForeignFlow_TCBS", False, f"{sym}: Dữ liệu khối ngoại trống")
____except Exception as e:
________record_api_status("ForeignFlow_TCBS", False, f"{sym}: {str(e)[:80]}")
____return 0.0
@st.cache_data(ttl=3600, show_spinner=False)
def _cached_capm_by_symbol(sym_capm: str, last_date_capm: str, exchange: str = "HOSE") -> dict:
____try:
________df_stock = get_stock_data(sym_capm, days=400)
________if df_stock.empty or len(df_stock) < 60:
____________return {"beta": 1.0, "rs_20d": 0.0, "idx_sym": "VNINDEX"}
________ex_up = exchange.upper()
________idx_sym = "HNXINDEX" if ex_up == "HNX" else "VNINDEX"
________df_mkt = get_stock_data(idx_sym, days=400)
________if df_mkt.empty or len(df_mkt) < 60:
____________df_mkt = get_stock_data("VNINDEX", days=400)
________if df_mkt.empty or len(df_mkt) < 60:
____________return {"beta": 1.0, "rs_20d": 0.0, "idx_sym": idx_sym}
________merged = pd.merge(df_stock[['time', 'close']], df_mkt[['time', 'close']], on='time', suffixes=('_s', '_m'))
________if len(merged) < 60:
____________return {"beta": 1.0, "rs_20d": 0.0, "idx_sym": idx_sym}
________ret_s = merged['close_s'].pct_change().dropna()
________ret_m = merged['close_m'].pct_change().dropna()
________cov = np.cov(ret_s, ret_m).item(1)
________var_m = np.var(ret_m)
________beta = round(float(cov / var_m), 2) if var_m > 0 else 1.0
________s_20 = (merged['close_s'].iloc[-1] / merged['close_s'].iloc[-21] - 1) * 100 if len(merged) >= 21 else 0.0
________m_20 = (merged['close_m'].iloc[-1] / merged['close_m'].iloc[-21] - 1) * 100 if len(merged) >= 21 else 0.0
________return {"beta": beta, "rs_20d": round(float(s_20 - m_20), 1), "idx_sym": idx_sym}
____except Exception:
________return {"beta": 1.0, "rs_20d": 0.0, "idx_sym": "VNINDEX"}
def calculate_capm_metrics(df_stock: pd.DataFrame, exchange: str = "HOSE", symbol: str = "") -> dict:
____lat_d = str(df_stock['time'].iloc[-1]) if not df_stock.empty else ""
____if symbol:
________return _cached_capm_by_symbol(symbol.upper().strip(), lat_d, exchange=exchange)
____try:
________ex_up = exchange.upper()
________idx_sym = "HNXINDEX" if ex_up == "HNX" else "VNINDEX"
________df_mkt = get_stock_data(idx_sym, days=400)
________if df_mkt.empty or len(df_mkt) < 60:
____________df_mkt = get_stock_data("VNINDEX", days=400)
________if df_mkt.empty or len(df_mkt) < 60:
____________return {"beta": 1.0, "rs_20d": 0.0, "idx_sym": idx_sym}
________merged = pd.merge(df_stock[['time', 'close']], df_mkt[['time', 'close']], on='time', suffixes=('_s', '_m'))
________if len(merged) < 60:
____________return {"beta": 1.0, "rs_20d": 0.0, "idx_sym": idx_sym}
________ret_s = merged['close_s'].pct_change().dropna()
________ret_m = merged['close_m'].pct_change().dropna()
________cov = np.cov(ret_s, ret_m).item(1)
________var_m = np.var(ret_m)
________beta = round(float(cov / var_m), 2) if var_m > 0 else 1.0
________s_20 = (merged['close_s'].iloc[-1] / merged['close_s'].iloc[-21] - 1) * 100 if len(merged) >= 21 else 0.0
________m_20 = (merged['close_m'].iloc[-1] / merged['close_m'].iloc[-21] - 1) * 100 if len(merged) >= 21 else 0.0
________return {"beta": beta, "rs_20d": round(float(s_20 - m_20), 1), "idx_sym": idx_sym}
____except Exception:
________return {"beta": 1.0, "rs_20d": 0.0, "idx_sym": "VNINDEX"}
@st.cache_data(ttl=900, show_spinner=False)
def get_global_macro_regime(nn_total_bil: float = 0.0, nn_source_cnt: int = 0) -> dict:
____macro = {
________"dxy": 0.0, "dxy_chg": 0.0,
________"us10y": 0.0, "us10y_chg": 0.0,
________"sp500_chg": 0.0,
________"nikkei_chg": 0.0, "hsi_chg": 0.0,
________"usdvnd": 0.0, "usdvnd_chg": 0.0,
________"oil": 0.0, "oil_chg": 0.0,
________"gold": 0.0, "gold_chg": 0.0,
________"nn_total_bil": round(float(nn_total_bil), 1),
________"nn_source_cnt": int(nn_source_cnt),
________"macro_risk_score": -100,
________"data_status": "DATA_UNAVAILABLE",
________"stale_sources": list(),
________"last_updated": "",
________"risk_level": "DATA_UNAVAILABLE",
________"geo_alerts": list(), "vn_alerts": list(),
________"summary": "Đang kiểm tra tính toàn vẹn dữ liệu vĩ mô..."
____}
____tickers = {
________"dxy": "DX-Y.NYB", "us10y": "^TNX",
________"sp500": "^GSPC",
________"nikkei": "^N225", "hsi": "^HSI",
________"usdvnd": "VND=X",
________"oil": "BZ=F", "gold": "GC=F"
____}
____now_utc = datetime.now(timezone.utc)
____macro["last_updated"] = (now_utc + timedelta(hours=7)).strftime("%Y-%m-%d %H:%M")
____fresh_map = {}
____for k, tk in tickers.items():
________try:
____________df_m = yf.download(tk, period="7d", progress=False)
____________if df_m is not None and len(df_m) >= 2:
________________if isinstance(df_m.columns, pd.MultiIndex):
____________________df_m.columns = df_m.columns.get_level_values(0)
________________last_dt = pd.to_datetime(df_m.index[-1]).tz_localize(None)
________________age_days = max((now_utc.replace(tzinfo=None).date() - last_dt.date()).days, 0)
________________if age_days > 5:
____________________macro["stale_sources"].append(f"{k.upper()} (trễ {age_days}N)")
____________________fresh_map[k] = False
____________________record_api_status(f"Macro_{k.upper()}", False, f"Dữ liệu quá hạn {age_days} ngày ({last_dt.strftime('%Y-%m-%d')})")
____________________continue
________________c_now = float(df_m["Close"].iloc[-1])
________________c_prev = float(df_m["Close"].iloc[-2])
________________if c_now <= 0 or c_prev <= 0:
____________________fresh_map[k] = False
____________________record_api_status(f"Macro_{k.upper()}", False, "Giá đóng cửa <= 0")
____________________continue
________________chg = ((c_now - c_prev) / c_prev) * 100.0
________________if k in ("dxy", "us10y", "oil", "gold"):
____________________macro[k] = round(c_now, 2)
________________elif k == "usdvnd":
____________________macro[k] = round(c_now, 0)
________________macro[f"{k}_chg"] = round(chg, 2)
________________fresh_map[k] = True
________________record_api_status(f"Macro_{k.upper()}", True)
____________else:
________________fresh_map[k] = False
________________record_api_status(f"Macro_{k.upper()}", False, "Thiếu nến lịch sử (< 2 phiên)")
________except Exception as e:
____________fresh_map[k] = False
____________record_api_status(f"Macro_{k.upper()}", False, str(e)[:80])
____geo_keywords_neg = ("chiến tranh", "xung đột", "tên lửa", "trừng phạt", "thuế quan", "suy thoái", "fed tăng lãi suất", "vỡ nợ", "khủng hoảng", "bán tháo", "thiên tai", "bão lớn")
____try:
________rss_world = base64.b64decode("aHR0cHM6Ly9uZXdzLmdvb2dsZS5jb20vcnNzL2hlYWRsaW5lcy9zZWN0aW9uL3RvcGljL1dPUkxEP2hsPXZpJmdsPVZOJmNlaWQ9Vk46dmk=").decode()
________res_w = requests.get(rss_world, headers={"User-Agent": "Mozilla/5.0"}, timeout=5)
________if res_w.status_code == 200:
____________root_w = ET.fromstring(res_w.text)
____________for item in root_w.findall(".//item")[:15]:
________________title = (item.findtext("title") or "").strip()
________________t_low = title.lower()
________________if any(kw in t_low for kw in geo_keywords_neg):
____________________clean_t = title.split(" - ")[0]
____________________if clean_t not in macro["geo_alerts"]:
________________________macro["geo_alerts"].append(clean_t)
________________if len(macro["geo_alerts"]) >= 3:
____________________break
____________record_api_status("RSS_World_News", True)
________else:
____________record_api_status("RSS_World_News", False, f"HTTP {res_w.status_code}")
____except Exception as e:
________record_api_status("RSS_World_News", False, str(e)[:80])
____vn_keywords_watch = ("ngân hàng nhà nước", "nhnn", "lãi suất", "tỷ giá", "tín phiếu", "omo", "tín dụng", "trái phiếu", "đầu tư công", "chứng khoán", "ủy ban chứng khoán", "nâng hạng", "bán ròng", "giải chấp")
____try:
________rss_vn = base64.b64decode("aHR0cHM6Ly9uZXdzLmdvb2dsZS5jb20vcnNzL2hlYWRsaW5lcy9zZWN0aW9uL3RvcGljL0JVU0lORVNTP2hsPXZpJmdsPVZOJmNlaWQ9Vk46dmk=").decode()
________res_v = requests.get(rss_vn, headers={"User-Agent": "Mozilla/5.0"}, timeout=5)
________if res_v.status_code == 200:
____________root_v = ET.fromstring(res_v.text)
____________for item in root_v.findall(".//item")[:18]:
________________title = (item.findtext("title") or "").strip()
________________t_low = title.lower()
________________if any(kw in t_low for kw in vn_keywords_watch):
____________________clean_t = title.split(" - ")[0]
____________________if clean_t not in macro["vn_alerts"]:
________________________macro["vn_alerts"].append(clean_t)
________________if len(macro["vn_alerts"]) >= 3:
____________________break
____________record_api_status("RSS_VN_Business", True)
________else:
____________record_api_status("RSS_VN_Business", False, f"HTTP {res_v.status_code}")
____except Exception as e:
________record_api_status("RSS_VN_Business", False, str(e)[:80])
____core_ok = fresh_map.get("usdvnd", False) and fresh_map.get("dxy", False)
____aux_cnt = sum(1 for k in ("us10y", "sp500", "nikkei", "hsi", "oil", "gold") if fresh_map.get(k, False))
____if not core_ok or aux_cnt < 3:
________macro["data_status"] = "DATA_UNAVAILABLE"
________macro["risk_level"] = "DATA_UNAVAILABLE"
________miss_note = f" | Nguồn trễ/lỗi: {', '.join(macro['stale_sources'])}" if macro["stale_sources"] else ""
________macro["summary"] = f"⛔ DATA_UNAVAILABLE (Vĩ mô): Thiếu nguồn thiết yếu USD/VND, DXY hoặc dữ liệu quốc tế ({aux_cnt}/6){miss_note} — Khóa giải ngân mới!"
________return macro
____macro["data_status"] = "DATA_WARNING" if (aux_cnt < 5 or len(macro["stale_sources"]) > 0 or nn_source_cnt < 10) else "DATA_OK"
____risk_pts = 0
____reasons = []
____if macro["dxy"] >= 106.0 or macro["dxy_chg"] >= 0.75:
________risk_pts += 2
________reasons.append(f"DXY tăng nóng ({macro['dxy']} | {macro['dxy_chg']:+.2f}%)")
____if macro["us10y"] >= 4.50 or macro["us10y_chg"] >= 2.5:
________risk_pts += 2
________reasons.append(f"Lợi suất US10Y căng ({macro['us10y']}% | {macro['us10y_chg']:+.2f}%)")
____if macro["usdvnd_chg"] >= 0.35:
________risk_pts += 2
________reasons.append(f"Tỷ giá USD/VND căng ({macro['usdvnd']:,.0f}đ | {macro['usdvnd_chg']:+.2f}%)")
____if macro["sp500_chg"] <= -1.8:
________risk_pts += 2
________reasons.append(f"S&P 500 lao dốc ({macro['sp500_chg']:+.2f}%)")
____if macro["nikkei_chg"] <= -2.0 or macro["hsi_chg"] <= -2.0:
________risk_pts += 2
________reasons.append(f"Châu Á giảm sâu (Nikkei {macro['nikkei_chg']:+.1f}% | HSI {macro['hsi_chg']:+.1f}%)")
____if abs(macro["oil_chg"]) >= 4.5:
________risk_pts += 1
________reasons.append(f"Dầu Brent biến động mạnh ({macro['oil_chg']:+.2f}%)")
____if nn_source_cnt >= 10 and macro["nn_total_bil"] <= -600.0:
________risk_pts += 2
________reasons.append(f"Khối ngoại bán ròng mạnh toàn sàn ({macro['nn_total_bil']:+,.0f} tỷ)")
____elif nn_source_cnt >= 10 and macro["nn_total_bil"] <= -250.0:
________risk_pts += 1
________reasons.append(f"Khối ngoại bán ròng ({macro['nn_total_bil']:+,.0f} tỷ)")
____if len(macro["geo_alerts"]) >= 2:
________risk_pts += 2
________reasons.append(f"Tin địa chính trị nóng ({len(macro['geo_alerts'])} tin)")
____# Quy doi Macro_Risk_Score ve thang chuan -100 (cuc ky rui ro) den +100 (thuan loi toi da)
____pos_bonus = 0
____if macro["dxy"] > 0 and macro["dxy"] < 103.5 and macro["dxy_chg"] <= 0:
________pos_bonus += 12
____if macro["us10y"] > 0 and macro["us10y"] < 4.10 and macro["us10y_chg"] <= 0:
________pos_bonus += 10
____if macro["usdvnd_chg"] <= 0:
________pos_bonus += 15
____if macro["sp500_chg"] >= 0.5:
________pos_bonus += 12
____if macro["nikkei_chg"] >= 0.3 and macro["hsi_chg"] >= 0.3:
________pos_bonus += 8
____if nn_source_cnt >= 10 and macro["nn_total_bil"] >= 200.0:
________pos_bonus += 12
____raw_macro_score = 35 + pos_bonus - (risk_pts * 20) - (12 if macro["data_status"] == "DATA_WARNING" else 0)
____macro["macro_risk_score"] = int(np.clip(raw_macro_score, -100, 100))
____warn_suffix = f" [⚠️ {macro['data_status']}]" if macro["data_status"] == "DATA_WARNING" else ""
____score_tag = f" [Macro Score: {macro['macro_risk_score']:+d}/100]"
____if risk_pts >= 3 or macro["macro_risk_score"] <= -40:
________macro["risk_level"] = "HIGH_RISK"
________macro["summary"] = "🚨 RỦI RO VĨ MÔ 3 TẦNG CAO: " + " | ".join(reasons) + score_tag + warn_suffix
____elif risk_pts >= 1 or macro["data_status"] == "DATA_WARNING" or macro["macro_risk_score"] < 0:
________macro["risk_level"] = "CAUTION"
________c_txt = " | ".join(reasons) if reasons else "Thiếu một phần dữ liệu phụ trợ quốc tế/khối ngoại"
________macro["summary"] = f"⚠️ VĨ MÔ THẬN TRỌNG: {c_txt}{score_tag}{warn_suffix}"
____else:
________macro["risk_level"] = "NORMAL"
________macro["summary"] = f"🟢 VĨ MÔ 3 TẦNG ({macro['data_status']}) ỔN ĐỊNH{score_tag}: Tỷ giá, DXY, US10Y & dòng vốn ngoại tích cực."
____return macro
@st.cache_data(ttl=1800, show_spinner=False)
def get_stock_news_sentiment(symbol: str) -> dict:
____sym = symbol.upper().strip()
____neg_kw = ("khởi tố", "bắt tạm giam", "đình chỉ", "hủy niêm yết", "cảnh báo", "kiểm soát", "lỗ ròng", "thua lỗ", "vi phạm", "phạt", "bán chui", "giải chấp", "call margin", "thanh tra", "vỡ nợ", "phá sản")
____pos_kw = ("lãi kỷ lục", "tăng trưởng mạnh", "chia cổ tức", "trúng thầu", "ký hợp đồng", "mua lại cổ phiếu", "nâng hạng", "vượt kế hoạch", "lợi nhuận tăng", "mua ròng")
____headlines = list()
____score = 0
____rss_ok = False
____checked_ts = (datetime.now(timezone.utc) + timedelta(hours=7)).strftime("%Y-%m-%d %H:%M")
____try:
________rss_base = base64.b64decode("aHR0cHM6Ly9uZXdzLmdvb2dsZS5jb20vcnNzL3NlYXJjaD9xPQ==").decode()
________rss_url = f"{rss_base}co+phieu+{sym}+when:5d&hl=vi&gl=VN&ceid=VN:vi"
________res = requests.get(rss_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=4)
________if res.status_code == 200:
____________root = ET.fromstring(res.text)
____________rss_ok = True
____________for item in root.findall(".//item")[:8]:
________________title = (item.findtext("title") or "").strip()
________________if sym not in title.upper():
____________________continue
________________clean_t = title.split(" - ")[0]
________________t_low = clean_t.lower()
________________if any(k in t_low for k in neg_kw):
____________________score -= 2
____________________headlines.append(f"🔴 {clean_t}")
________________elif any(k in t_low for k in pos_kw):
____________________score += 1
____________________headlines.append(f"🟢 {clean_t}")
________________else:
____________________headlines.append(f"⚪ {clean_t}")
________________if len(headlines) >= 4:
____________________break
____________record_api_status("News_Stock_RSS", True)
________else:
____________record_api_status("News_Stock_RSS", False, f"{sym}: HTTP {res.status_code}")
____except Exception as e:
________record_api_status("News_Stock_RSS", False, f"{sym}: {str(e)[:80]}")
____if not rss_ok:
________return {"status": "NEWS_UNAVAILABLE", "score": 0, "news_risk_score": None, "rss_ok": False, "checked_ts": checked_ts, "headlines": headlines}
____news_risk_score = int(np.clip(score * 35, -100, 100))
____if score <= -2 or news_risk_score <= -50:
________status = "NEWS_BAD"
____elif score >= 2 or news_risk_score >= 50:
________status = "NEWS_GOOD"
____else:
________status = "NEWS_CLEAR"
____return {"status": status, "score": score, "news_risk_score": news_risk_score, "rss_ok": True, "checked_ts": checked_ts, "headlines": headlines}
def get_vnindex_regime(exchange: str = "HOSE") -> dict:
____idx_sym = "HNXINDEX" if exchange.upper() == "HNX" else "VNINDEX"
____idx_name = "HNX-INDEX" if idx_sym == "HNXINDEX" else "VN-INDEX"
____try:
________chk = get_stock_data_checked(idx_sym, days=350, min_bars=55)
________df_vn = chk["df"]
________if chk["status"] == "DATA_UNAVAILABLE" or df_vn.empty:
____________record_api_status(f"Index_{idx_sym}", False, chk["reason"])
____________return {"status": "DATA_UNAVAILABLE", "data_status": "DATA_UNAVAILABLE", "high_vol": False, "atr_pct": 0.0, "label": f"⛔ {idx_name}: DATA_UNAVAILABLE", "desc": f"Fail-Closed (scale = 0%): Không xác minh được {idx_name} — {chk['reason']}", "scale": 0.0, "mkt_ret": 0.0, "last_time": chk["last_time"]}
________df_vn, _ = merge_realtime_iboard(df_vn, idx_sym, get_auto_realtime_iboard())
________df_vn = add_technical_indicators(df_vn).dropna()
________if len(df_vn) < 25:
____________record_api_status("Index_" + idx_sym, False, "Thiếu nến sau khi tính chỉ báo")
____________return {"status": "DATA_UNAVAILABLE", "data_status": "DATA_UNAVAILABLE", "high_vol": False, "atr_pct": 0.0, "label": f"⛔ {idx_name}: LỖI CHỈ BÁO CHỈ SỐ", "desc": "Fail-Closed (scale = 0%): Thiếu dữ liệu chỉ báo thị trường.", "scale": 0.0, "mkt_ret": 0.0, "last_time": chk["last_time"]}
________record_api_status("Index_" + idx_sym, True)
________last = df_vn.iloc[-1]
________vn_close = float(last['close'])
________vn_ma20 = float(last['MA20'])
________vn_st = int(last['ST_Dir'])
________vn_adx = float(last['ADX'])
________vn_atr_pct = round((float(last['ATR']) / max(vn_close, 1.0)) * 100.0, 2)
________intraday_rng_pct = ((float(last['high']) - float(last['low'])) / max(vn_close, 1.0)) * 100.0
________is_high_vol = (vn_atr_pct >= 1.65) or (intraday_rng_pct >= 2.20)
________vol_tag = f" [⚠️ HIGH_VOLATILITY: ATR {vn_atr_pct:.2f}%]" if is_high_vol else ""
________mkt_ret_150 = ((df_vn['close'].iloc[-1] / df_vn['close'].iloc[-min(150, len(df_vn))]) - 1) * 100
________vn_prev_close = float(df_vn['close'].iloc[-2])
________vn_chg_pct = ((vn_close - vn_prev_close) / vn_prev_close) * 100
________scale_cap = 0.5 if (chk["status"] == "DATA_WARNING" or is_high_vol) else 1.0
________if vn_chg_pct <= -1.5:
____________return {"status": "CRASH", "data_status": chk["status"], "high_vol": True, "atr_pct": vn_atr_pct, "label": f"🚨 BÃO THỊ TRƯỜNG: {idx_name} GIẢM SÂU {vn_chg_pct:.2f}% ({vn_close:,.2f} điểm)", "desc": "Rủi ro hệ thống cực cao — Khóa toàn bộ điểm mua mới (scale = 0%), ưu tiên giữ tiền mặt!", "scale": 0.0, "mkt_ret": round(float(mkt_ret_150), 2), "last_time": chk["last_time"]}
________if vn_st == 1 and vn_close > vn_ma20 and vn_adx >= 20:
____________return {"status": "BULL", "data_status": chk["status"], "high_vol": is_high_vol, "atr_pct": vn_atr_pct, "label": f"🟢 LA BÀN {idx_name} [{chk['status']}]: UPTREND ({vn_close:,.2f} điểm){vol_tag}", "desc": "Thị trường chung ủng hộ xu hướng tăng — Ưu tiên cổ phiếu Momentum/Breakout.", "scale": min(1.0, scale_cap), "mkt_ret": round(float(mkt_ret_150), 2), "last_time": chk["last_time"]}
________elif vn_st == -1 and vn_close < vn_ma20:
____________if vn_chg_pct >= 0.5:
________________return {"status": "REBOUND", "data_status": chk["status"], "high_vol": is_high_vol, "atr_pct": vn_atr_pct, "label": f"🟠 LA BÀN {idx_name} [{chk['status']}]: NHỊP HỒI KỸ THUẬT ({vn_close:,.2f} điểm | +{vn_chg_pct:.2f}%){vol_tag}", "desc": "Nhịp hồi trong xu hướng giảm — Chỉ thăm dò tối đa 25% vốn ở các mã RS > 0.", "scale": min(0.25, scale_cap), "mkt_ret": round(float(mkt_ret_150), 2), "last_time": chk["last_time"]}
____________return {"status": "BEAR", "data_status": chk["status"], "high_vol": is_high_vol, "atr_pct": vn_atr_pct, "label": f"🔴 LA BÀN {idx_name} [{chk['status']}]: RỦI RO CAO ({vn_close:,.2f} điểm | Thủng MA20){vol_tag}", "desc": "Thị trường điều chỉnh — Khóa mở mua mới thông thường (scale = 0%).", "scale": 0.0, "mkt_ret": round(float(mkt_ret_150), 2), "last_time": chk["last_time"]}
________else:
____________return {"status": "SIDEWAY", "data_status": chk["status"], "high_vol": is_high_vol, "atr_pct": vn_atr_pct, "label": f"🟡 LA BÀN {idx_name} [{chk['status']}]: ĐI NGANG / PHÂN HÓA ({vn_close:,.2f} điểm | ADX {vn_adx:.0f}){vol_tag}", "desc": "Dòng tiền phân hóa — Giảm 50% quy mô vốn, ưu tiên Pullback sát hỗ trợ.", "scale": min(0.5, scale_cap), "mkt_ret": round(float(mkt_ret_150), 2), "last_time": chk["last_time"]}
____except Exception as e:
________record_api_status("Index_" + idx_sym, False, str(e)[:80])
________return {"status": "DATA_UNAVAILABLE", "data_status": "DATA_UNAVAILABLE", "high_vol": False, "atr_pct": 0.0, "label": f"⛔ {idx_name}: LỖI KẾT NỐI DỮ LIỆU", "desc": f"Fail-Closed (scale = 0%): Lỗi tải dữ liệu chỉ số — {e}", "scale": 0.0, "mkt_ret": 0.0, "last_time": None}
@st.cache_data(ttl=600, show_spinner=False)
def get_market_context_series(exchange: str = "HOSE", days: int = 550) -> pd.DataFrame:
____# Lay chuoi boi canh chi so dung san (VNINDEX cho HOSE, HNXINDEX cho HNX, to hop cho UPCOM)
____ex_up = exchange.upper()
____df_vn = get_stock_data("VNINDEX", days=days)
____if ex_up == "HOSE" or df_vn.empty:
________df_idx = df_vn
____elif ex_up == "HNX":
________df_hnx = get_stock_data("HNXINDEX", days=days)
________df_idx = df_hnx if not df_hnx.empty else df_vn
____else:
________df_hnx = get_stock_data("HNXINDEX", days=days)
________if not df_hnx.empty and not df_vn.empty:
____________m = pd.merge(df_vn[['time', 'close']], df_hnx[['time', 'close']], on='time', suffixes=('_v', '_h'))
____________m['close'] = 0.6 * m['close_v'] + 0.4 * m['close_h']
____________df_idx = m[['time', 'close']]
________else:
____________df_idx = df_vn
____if df_idx.empty or len(df_idx) < 30:
________return pd.DataFrame(columns=['time', 'Mkt_Ret5', 'Mkt_Dist_MA20'])
____df_idx = df_idx.copy()
____df_idx['Mkt_MA20'] = df_idx['close'].rolling(20).mean()
____df_idx['Mkt_Ret5'] = df_idx['close'].pct_change(5).fillna(0.0) * 100
____df_idx['Mkt_Dist_MA20'] = ((df_idx['close'] - df_idx['Mkt_MA20']) / df_idx['Mkt_MA20'].replace(0, np.nan)).fillna(0.0) * 100
____return df_idx[['time', 'Mkt_Ret5', 'Mkt_Dist_MA20']]
BASE_AI_FEATURES = ['Ret_1D', 'Dist_MA20_Pct', 'Vol_Ratio', 'RSI', 'MFI', 'ADX', 'Z_Score', 'CMF_Safe', 'Close_Pos', 'Mkt_Ret5', 'Mkt_Dist_MA20', 'RS_5D']
ADAPTIVE_INTERACTION_FEATURES = ['Flow_RS_Synergy', 'Compression_Edge', 'Absorption_Power', 'Trend_Velocity', 'Regime_Alpha_Spread']
AI_FEATURES = BASE_AI_FEATURES + ADAPTIVE_INTERACTION_FEATURES
def extract_adaptive_pattern_features(df_m: pd.DataFrame) -> pd.DataFrame:
____# Stock Intelligence Engine (V10.0.3): Tao cac to hop dac trung tuong tac phi tuyen de AI tu kham pha quy luat an
____df_out = df_m.copy()
____atr_pct = ((df_out['ATR'] / df_out['close'].replace(0, np.nan)) * 100.0).fillna(2.0).clip(lower=0.5)
____range_20_safe = df_out['Range_20_Pct'].fillna(12.0).clip(lower=1.5)
____vol_norm = (df_out['Vol_Ratio'].fillna(100.0) / 100.0).clip(0.1, 5.0)
____# 1. Cong huong dong tien lon & suc manh tuong doi vuot thi truong
____df_out['Flow_RS_Synergy'] = (df_out['CMF_Safe'] * df_out['RS_5D']).clip(-25.0, 25.0)
____# 2. Do nen bien dong chat tren nen thanh khoan (phat hien VCP / Gom nen kin)
____df_out['Compression_Edge'] = ((15.0 / range_20_safe) * np.where(df_out['CMF_Safe'] > 0, 1.0 + df_out['CMF_Safe'], 0.5)).clip(0.0, 10.0)
____# 3. Luc hap thu cau chu dong: Vi tri dong cua cao kem dot bien khoi luong
____df_out['Absorption_Power'] = ((df_out['Close_Pos'].fillna(0.5) - 0.5) * 2.0 * vol_norm).clip(-5.0, 5.0)
____# 4. Van toc xu huong chuan hoa theo bien do bien dong ATR
____df_out['Trend_Velocity'] = ((df_out['Dist_MA20_Pct'].fillna(0.0) / atr_pct) * (df_out['ADX'].fillna(20.0) / 25.0)).clip(-8.0, 8.0)
____# 5. Do lech xung luc co phieu so voi do cang cua thi truong chung
____df_out['Regime_Alpha_Spread'] = (df_out['RS_5D'] - df_out['Mkt_Dist_MA20']).clip(-30.0, 30.0)
____return df_out
def _prepare_ai_feature_df(df_clean: pd.DataFrame, exchange: str = "HOSE") -> pd.DataFrame:
____df_ctx = get_market_context_series(exchange=exchange, days=max(len(df_clean) + 120, 450))
____df_m = pd.merge(df_clean, df_ctx, on='time', how='left')
____df_m['Mkt_Ret5'] = df_m['Mkt_Ret5'].fillna(0.0)
____df_m['Mkt_Dist_MA20'] = df_m['Mkt_Dist_MA20'].fillna(0.0)
____df_m['Stock_Ret5'] = df_m['close'].pct_change(5).fillna(0.0) * 100
____df_m['RS_5D'] = df_m['Stock_Ret5'] - df_m['Mkt_Ret5']
____df_m['CMF_Safe'] = df_m['CMF_20'].fillna(0.0)
____df_m = extract_adaptive_pattern_features(df_m)
____return df_m
@st.cache_resource(ttl=3600, show_spinner=False)
def train_global_cross_sectional_ai(model_version: str = MODEL_VERSION, latest_date: str = "", roundtrip_cost_pct: float = 0.60):
____# Validation Engine (V10.0.7): Dong bo chi phi khu hoi + Walk-Forward 3 cua so + Calibration 5 dai chi tiet
____cost_dec = float(roundtrip_cost_pct) / 100.0
____anchor_tickers = (
________'SSI','VCI','HCM','MBS','SHS','VIX','FTS','BSI','CTS','AGR','ORS','BVS',
________'MBB','TCB','ACB','CTG','BID','STB','VPB','HDB','SHB','VCB','MSB','TPB','OCB','EIB','LPB',
________'HPG','HSG','NKG','VCS','VGS','HT1',
________'VHM','KBC','DIG','PDR','DXG','NLG','VPI','IDC','SZC','KDH','CEO','HDC','HDG','NVL',
________'BSR','PVD','PVS','POW','GAS','PLX','PVT','GEX','PC1','NT2','REE','OIL',
________'FPT','CMG','CTR','VGI','ELC',
________'DGC','DCM','DPM','CSV','LAS','DRC',
________'MWG','MSN','PNJ','DGW','FRT','VNM','SAB','PAN','QNS',
________'GMD','HAH','VSC','HHV','VCG','CTD','DBC','BAF','VHC','ANV','TNG','PTB'
____)
____rows_2, rows_3, rows_10 = list(), list(), list()
____loaded_syms = list()
____def _collect_one(sym: str):
________try:
____________df_s = get_stock_data(sym, days=650)
____________if df_s.empty or len(df_s) < 160:
________________return None
____________ex = "HNX" if sym in HNX_KNOWN else ("UPCOM" if sym in UPCOM_KNOWN else "HOSE")
____________sec_name = get_stock_sector(sym)
____________df_s = add_technical_indicators(df_s).dropna().copy()
____________if len(df_s) < 90:
________________return None
____________df_m = _prepare_ai_feature_df(df_s, exchange=ex)
____________# 1. Nhan Phien Chieu T+2 Than trong (Execution-Aware): Lay gia thap hon giua Close T+2 va TB(Open+Close)/2 T+2, tru 0.60% phi/truot gia
____________fut_close_t2 = df_m['close'].shift(-2)
____________fut_mid_t2 = (df_m['open'].shift(-2) + df_m['close'].shift(-2)) * 0.5
____________fut_exec_t2 = np.minimum(fut_close_t2, fut_mid_t2)
____________fut_min_t2 = df_m['low'].rolling(2).min().shift(-2)
____________ret2_net = ((fut_exec_t2 - df_m['close']) / df_m['close']) - cost_dec
____________y2 = ((ret2_net >= 0.010) & ((fut_min_t2 - df_m['close']) / df_m['close'] > -0.045)).astype(int)
____________# 2. Cua so chot loi ngan han T+2 den T+5
____________fut_max_2_5 = df_m['high'].rolling(4).max().shift(-5)
____________fut_min_1_5 = df_m['low'].rolling(5).min().shift(-5)
____________ret3_net = ((fut_max_2_5 - df_m['close']) / df_m['close']) - cost_dec
____________y3 = ((ret3_net >= 0.022) & ((fut_min_1_5 - df_m['close']) / df_m['close'] > -0.045)).astype(int)
____________# 3. Cua so song trung han T+3 den T+10
____________fut_max_3_10 = df_m['high'].rolling(8).max().shift(-10)
____________fut_min10 = df_m['low'].rolling(10).min().shift(-10)
____________ret10_net = ((fut_max_3_10 - df_m['close']) / df_m['close']) - cost_dec
____________y10 = ((ret10_net >= 0.055) & ((fut_min10 - df_m['close']) / df_m['close'] > -0.06)).astype(int)
____________active_setup = (df_m['Vol_Ratio'] >= 95.0) & ((df_m['Dist_MA20_Pct'] >= -3.5) | (df_m['Z_Score'] <= -1.2))
____________m2 = df_m[AI_FEATURES].notna().all(axis=1) & fut_close_t2.notna() & active_setup
____________m3 = df_m[AI_FEATURES].notna().all(axis=1) & fut_max_2_5.notna() & active_setup
____________m10 = df_m[AI_FEATURES].notna().all(axis=1) & fut_max_3_10.notna() & active_setup
____________def _build_sub(mask_s, y_s, ret_s):
________________d_sub = df_m.loc[mask_s, ['time'] + AI_FEATURES].copy()
________________d_sub['y'] = y_s.loc[mask_s].values
________________d_sub['ret_net'] = ret_s.loc[mask_s].values * 100.0
________________d_sub['sector'] = sec_name
________________d_sub['regime'] = np.where(df_m.loc[mask_s, 'Mkt_Dist_MA20'] > 0.5, 'BULL', np.where(df_m.loc[mask_s, 'Mkt_Dist_MA20'] < -0.5, 'BEAR', 'SIDEWAY'))
________________d_sub['base_trend'] = ((df_m.loc[mask_s, 'Dist_MA20_Pct'] > 0) & (df_m.loc[mask_s, 'RS_5D'] > 0)).astype(int)
________________return d_sub
____________return (sym, _build_sub(m2, y2, ret2_net), _build_sub(m3, y3, ret3_net), _build_sub(m10, y10, ret10_net))
________except Exception:
____________return None
____with ThreadPoolExecutor(max_workers=4) as ex:
________for res in ex.map(_collect_one, anchor_tickers):
____________if res is not None:
________________loaded_syms.append(res[0])
________________rows_2.append(res[1])
________________rows_3.append(res[2])
________________rows_10.append(res[3])
____if not rows_2 or not rows_3 or not rows_10:
________return None
____df_all_2 = pd.concat(rows_2, ignore_index=True).sort_values('time').reset_index(drop=True)
____df_all_3 = pd.concat(rows_3, ignore_index=True).sort_values('time').reset_index(drop=True)
____df_all_10 = pd.concat(rows_10, ignore_index=True).sort_values('time').reset_index(drop=True)
____def _fit_walk_forward_horizon(df_h: pd.DataFrame, purge_days: int):
________uniq_dates = sorted(df_h['time'].unique())
________n_d = len(uniq_dates)
________if n_d < 90:
____________return None
________windows = [(0.50, 0.66), (0.66, 0.82), (0.82, 1.00)]
________oos_records = list()
________wf_folds = list()
________fold_briers = list()
________last_sc, last_hgb, last_lr, last_cal = None, None, None, None
________last_sel_idx = list(range(len(AI_FEATURES)))
________last_top_patterns = list()
________for f_idx, (tr_end_r, te_end_r) in enumerate(windows, 1):
____________tr_cut = int(n_d * tr_end_r)
____________te_end = min(int(n_d * te_end_r), n_d - 1)
____________tr_end_date = uniq_dates[max(tr_cut - purge_days, 15)]
____________te_start_date = uniq_dates[min(tr_cut, n_d - 10)]
____________te_end_date = uniq_dates[te_end]
____________tr_df = df_h[df_h['time'] <= tr_end_date]
____________te_df = df_h[(df_h['time'] >= te_start_date) & (df_h['time'] <= te_end_date)]
____________if len(tr_df) < 300 or len(te_df) < 80 or tr_df['y'].nunique() < 2 or te_df['y'].nunique() < 2:
________________continue
____________X_tr_raw, y_tr = tr_df[AI_FEATURES].values, tr_df['y'].values
____________X_te_raw, y_te = te_df[AI_FEATURES].values, te_df['y'].values
____________mi_scores = mutual_info_classif(X_tr_raw, y_tr, random_state=42)
____________top_k_idx = sorted(np.argsort(mi_scores)[::-1][:12].tolist())
____________X_tr = X_tr_raw[:, top_k_idx]
____________X_te = X_te_raw[:, top_k_idx]
____________sc = StandardScaler().fit(X_tr)
____________X_tr_s, X_te_s = sc.transform(X_tr), sc.transform(X_te)
____________hgb = HistGradientBoostingClassifier(max_iter=120, max_depth=4, learning_rate=0.04, l2_regularization=2.5, random_state=42).fit(X_tr_s, y_tr)
____________lr = LogisticRegression(C=0.4, max_iter=300, random_state=42).fit(X_tr_s, y_tr)
____________lr_only_te = lr.predict_proba(X_te_s)[:, 1]
____________raw_te = 0.7 * hgb.predict_proba(X_te_s)[:, 1] + 0.3 * lr_only_te
____________# Chia Calibration vs Evaluation theo ngay giao dich (khong cat ngang cung 1 phien, khong fallback chia theo dong)
____________te_dates = sorted(te_df['time'].unique())
____________if len(te_dates) < 6:
________________continue
____________cal_dates_set = set(te_dates[:len(te_dates) // 2])
____________cal_mask = te_df['time'].isin(cal_dates_set).values
____________eval_mask = ~cal_mask
____________y_cal = y_te[cal_mask]
____________y_eval = y_te[eval_mask]
____________if len(y_cal) < 25 or len(y_eval) < 25 or len(np.unique(y_cal)) < 2 or len(np.unique(y_eval)) < 2:
________________continue
____________cal_lr = LogisticRegression(C=1.0).fit(raw_te[cal_mask].reshape(-1, 1), y_cal)
____________eval_df = te_df.loc[eval_mask].copy()
____________oos_p = cal_lr.predict_proba(raw_te[eval_mask].reshape(-1, 1))[:, 1]
____________q85_fold = float(np.quantile(oos_p, 0.85))
____________eval_df['prob'] = oos_p
____________eval_df['prob_lr'] = lr_only_te[eval_mask]
____________eval_df['is_top15'] = (oos_p >= q85_fold).astype(int)
____________# Tinh Top 15% doc lap ben trong tung nhom (Fold x Regime), chi xep hang khi Regime trong Fold co >= 5 mau
____________top15_reg_flags = np.zeros(len(eval_df), dtype=int)
____________for reg_k in eval_df['regime'].unique():
________________reg_mask = (eval_df['regime'].values == reg_k)
________________if int(reg_mask.sum()) >= 5:
____________________q85_reg_fold = float(np.quantile(oos_p[reg_mask], 0.85))
____________________top15_reg_flags[reg_mask] = (oos_p[reg_mask] >= q85_reg_fold).astype(int)
____________eval_df['is_top15_reg'] = top15_reg_flags
____________oos_records.append(eval_df[['prob', 'prob_lr', 'is_top15', 'is_top15_reg', 'base_trend', 'y', 'ret_net', 'regime', 'sector']])
____________b_fold = float(brier_score_loss(eval_df['y'].values, oos_p))
____________fold_briers.append(b_fold)
____________wf_folds.append({"Cửa sổ WF": f"Fold {f_idx} ({te_start_date} -> {te_end_date})", "Số mẫu OOS": len(eval_df), "Brier Score": round(b_fold, 4), "Tỷ lệ thắng thực": f"{eval_df['y'].mean()*100:.1f}%"})
____________last_sc, last_hgb, last_lr, last_cal = sc, hgb, lr, cal_lr
____________last_sel_idx = top_k_idx
____________ranked_mi = sorted([(AI_FEATURES[i], round(float(mi_scores[i]), 4)) for i in top_k_idx], key=lambda x: x[1], reverse=True)
____________last_top_patterns = [f"{fn} (MI={sc_v})" for fn, sc_v in ranked_mi[:5]]
________if not oos_records or last_sc is None:
____________return None
________df_oos = pd.concat(oos_records, ignore_index=True)
________brier = float(brier_score_loss(df_oos['y'].values, df_oos['prob'].values))
________brier_lr = float(brier_score_loss(df_oos['y'].values, df_oos['prob_lr'].values))
________base_rate_all = float(df_oos['y'].mean())
________base_prob_const = np.full(len(df_oos), base_rate_all)
________brier_base = float(brier_score_loss(df_oos['y'].values, base_prob_const))
________preds_hi = (df_oos['prob'].values >= 0.50).astype(int)
________prec = float(precision_score(df_oos['y'].values, preds_hi, zero_division=0)) if preds_hi.sum() > 0 else base_rate_all
________oos_ret_hi = round(float(df_oos.loc[df_oos['prob'] >= 0.50, 'ret_net'].mean()), 2) if (df_oos['prob'] >= 0.50).sum() > 0 else round(float(df_oos['ret_net'].mean()), 2)
________# Benchmark Challenger Table (So sanh HGB+LR Ensemble vs Top 15% WF vs Logistic Regression vs Baseline)
________sub_ens = df_oos[df_oos['prob'] >= 0.50]
________sub_top15 = df_oos[df_oos['is_top15'] == 1]
________sub_lr = df_oos[df_oos['prob_lr'] >= 0.50]
________sub_tr = df_oos[df_oos['base_trend'] == 1]
________wr_top15 = float(sub_top15['y'].mean()) if len(sub_top15) > 0 else 0.0
________lift_top15 = round(wr_top15 / max(base_rate_all, 1e-6), 2) if len(sub_top15) > 0 else 0.0
________benchmark_rows = [
____________{"Mô hình Đối Chứng": "1. HGB + LR Ensemble (>= 50%)", "Brier Score (Thấp=Tốt)": round(brier, 4), "Số kèo chọn": len(sub_ens), "Tỷ lệ thắng OOS": f"{sub_ens['y'].mean()*100:.1f}%" if len(sub_ens) > 0 else "N/A", "Lift vs Base": f"{(sub_ens['y'].mean()/max(base_rate_all,1e-6)):.2f}x" if len(sub_ens) > 0 else "N/A", "Lãi/Lỗ TB sau phí": f"{sub_ens['ret_net'].mean():+.2f}%" if len(sub_ens) > 0 else "N/A"},
____________{"Mô hình Đối Chứng": f"2. HGB + LR Top 15% WF (Base {base_rate_all*100:.1f}%)", "Brier Score (Thấp=Tốt)": round(brier, 4), "Số kèo chọn": len(sub_top15), "Tỷ lệ thắng OOS": f"{wr_top15*100:.1f}%" if len(sub_top15) > 0 else "N/A", "Lift vs Base": f"{lift_top15:.2f}x" if len(sub_top15) > 0 else "N/A", "Lãi/Lỗ TB sau phí": f"{sub_top15['ret_net'].mean():+.2f}%" if len(sub_top15) > 0 else "N/A"},
____________{"Mô hình Đối Chứng": "3. Logistic Regression Thuần (>= 50%)", "Brier Score (Thấp=Tốt)": round(brier_lr, 4), "Số kèo chọn": len(sub_lr), "Tỷ lệ thắng OOS": f"{sub_lr['y'].mean()*100:.1f}%" if len(sub_lr) > 0 else "N/A", "Lift vs Base": f"{(sub_lr['y'].mean()/max(base_rate_all,1e-6)):.2f}x" if len(sub_lr) > 0 else "N/A", "Lãi/Lỗ TB sau phí": f"{sub_lr['ret_net'].mean():+.2f}%" if len(sub_lr) > 0 else "N/A"},
____________{"Mô hình Đối Chứng": "4. Baseline Theo Xu Hướng", "Brier Score (Thấp=Tốt)": round(brier_base, 4), "Số kèo chọn": len(sub_tr), "Tỷ lệ thắng OOS": f"{sub_tr['y'].mean()*100:.1f}%" if len(sub_tr) > 0 else "N/A", "Lift vs Base": f"{(sub_tr['y'].mean()/max(base_rate_all,1e-6)):.2f}x" if len(sub_tr) > 0 else "N/A", "Lãi/Lỗ TB sau phí": f"{sub_tr['ret_net'].mean():+.2f}%" if len(sub_tr) > 0 else "N/A"}
________]
________# Dong bo 5 dai chia giua ECE va bang Calibration (0-50%, 50-60%, 60-70%, 70-80%, >=80%)
________ece_val = 0.0
________n_tot = len(df_oos)
________cal_bins = [
____________("1. Dưới 50% (< 50%)", 0.0, 0.50),
____________("2. Vùng 50% – 60%", 0.50, 0.60),
____________("3. Vùng 60% – 70%", 0.60, 0.70),
____________("4. Vùng 70% – 80%", 0.70, 0.80),
____________("5. Từ 80% trở lên (>= 80%)", 0.80, 1.01)
________]
________bucket_rows = list()
________for b_lbl, b_low, b_high in cal_bins:
____________sub_b = df_oos[(df_oos['prob'] >= b_low) & (df_oos['prob'] < b_high)]
____________n_sb = len(sub_b)
____________if n_sb > 0:
________________ece_val += (n_sb / n_tot) * abs(float(sub_b['prob'].mean()) - float(sub_b['y'].mean()))
____________sample_note = f"{n_sb} (⚠️ Ít mẫu <20)" if (0 < n_sb < 20) else str(n_sb)
____________bucket_rows.append({
________________"Dải Xác Suất AI": b_lbl,
________________"Số mẫu OOS": sample_note,
________________"Xác suất AI TB": f"{sub_b['prob'].mean()*100:.1f}%" if n_sb > 0 else "N/A",
________________"Tỷ lệ thắng thực tế": f"{sub_b['y'].mean()*100:.1f}%" if n_sb > 0 else "N/A",
________________"Lãi/Lỗ TB sau phí": f"{sub_b['ret_net'].mean():+.2f}%" if n_sb > 0 else "N/A"
____________})
________ece_pct = round(ece_val * 100.0, 2)
________# Giam sat suy giam mo hinh theo thoi gian (Drift Monitoring: so sanh Brier Fold cuoi voi TB cac Fold truoc)
________drift_alert = False
________drift_msg = "Ổn định qua các cửa sổ Walk-Forward"
________if len(fold_briers) >= 2:
____________prev_b = float(np.mean(fold_briers[:-1]))
____________last_b = float(fold_briers[-1])
____________if last_b > prev_b + 0.045:
________________drift_alert = True
________________drift_msg = f"Cảnh báo suy giảm độ chính xác gần đây (Brier Fold cuối {last_b:.4f} tăng mạnh so với {prev_b:.4f})"
________regime_rows = list()
________for reg_name in ["BULL", "SIDEWAY", "BEAR"]:
____________sub_reg_all = df_oos[df_oos['regime'] == reg_name]
____________n_reg_tot = len(sub_reg_all)
____________base_r = float(sub_reg_all['y'].mean()) if n_reg_tot > 0 else 0.0
____________b_reg = round(float(brier_score_loss(sub_reg_all['y'].values, sub_reg_all['prob'].values)), 4) if n_reg_tot >= 10 else "Ít mẫu"
____________sub_r_top15 = sub_reg_all[sub_reg_all['is_top15_reg'] == 1]
____________n_r15 = len(sub_r_top15)
____________if n_r15 < 5:
________________top15_cnt_lbl = f"{n_r15} (INSUFFICIENT_SAMPLE)"
________________wr_r15_lbl = "N/A"
________________lift_r15_lbl = "N/A"
________________ret_r15_lbl = "N/A"
____________else:
________________wr_r15 = float(sub_r_top15['y'].mean())
________________lift_r15 = round(wr_r15 / max(base_r, 1e-6), 2)
________________top15_cnt_lbl = f"{n_r15} (⚠️ <20 mẫu)" if n_r15 < 20 else str(n_r15)
________________wr_r15_lbl = f"{wr_r15*100:.1f}%"
________________lift_r15_lbl = f"{lift_r15:.2f}x"
________________ret_r15_lbl = f"{sub_r_top15['ret_net'].mean():+.2f}%"
____________regime_rows.append({
________________"Trạng thái Thị trường": reg_name,
________________"Tổng mẫu Regime": n_reg_tot,
________________"Brier (OOS)": b_reg,
________________"Base Rate": f"{base_r*100:.1f}%" if n_reg_tot > 0 else "N/A",
________________"Mẫu Top 15% (Fold×Regime)": top15_cnt_lbl,
________________"Thắng Top 15%": wr_r15_lbl,
________________"Lift": lift_r15_lbl,
________________"Lãi TB Top 15%": ret_r15_lbl
____________})
________sector_rows = list()
________for sec_n, grp_s in df_oos.groupby('sector'):
____________if len(grp_s) < 20:
________________continue
____________b_sec = float(brier_score_loss(grp_s['y'].values, grp_s['prob'].values))
____________sector_rows.append({
________________"Nhóm Ngành": sec_n,
________________"Mẫu OOS": len(grp_s),
________________"Brier Ngành": round(b_sec, 4),
________________"Tỷ lệ thắng thực": f"{grp_s['y'].mean()*100:.1f}%",
________________"Lãi/Lỗ TB sau phí": f"{grp_s['ret_net'].mean():+.2f}%"
____________})
________sector_rows = sorted(sector_rows, key=lambda x: x["Brier Ngành"])
________beats_base = (brier <= brier_base + 0.005)
________if brier <= 0.245 and prec >= 0.45 and beats_base and not drift_alert:
____________status = "ACTIVE"
________elif brier <= 0.27:
____________status = "WARNING"
________else:
____________status = "DISABLED"
________return {"sc": last_sc, "hgb": last_hgb, "lr": last_lr, "cal": last_cal, "sel_idx": last_sel_idx, "top_patterns": last_top_patterns, "brier": round(brier, 4), "ece": ece_pct, "drift_alert": drift_alert, "drift_msg": drift_msg, "prec": round(prec * 100, 1), "oos_mean_ret": oos_ret_hi, "status": status, "n_oos": len(df_oos), "wf_folds": wf_folds, "benchmark_report": benchmark_rows, "bucket_report": bucket_rows, "regime_report": regime_rows, "sector_report": sector_rows}
____m2_bundle = _fit_walk_forward_horizon(df_all_2, purge_days=3)
____m3_bundle = _fit_walk_forward_horizon(df_all_3, purge_days=6)
____m10_bundle = _fit_walk_forward_horizon(df_all_10, purge_days=11)
____if m2_bundle is None or m3_bundle is None or m10_bundle is None:
________return None
____return {"m2": m2_bundle, "m3": m3_bundle, "m10": m10_bundle, "n_samples": len(df_all_3), "n_tickers": len(loaded_syms), "total_universe": len(anchor_tickers), "model_version": model_version, "latest_date": latest_date}
def predict_global_ai_probs(df_clean: pd.DataFrame, exchange: str = "HOSE", roundtrip_cost_pct: float = 0.60) -> dict:
____lat_d = str(df_clean['time'].iloc[-1]) if not df_clean.empty else ""
____bundle = train_global_cross_sectional_ai(model_version=MODEL_VERSION, latest_date=lat_d, roundtrip_cost_pct=roundtrip_cost_pct)
____if bundle is None:
________record_api_status("Global_AI_Model", False, "Không đủ mẫu huấn luyện Global AI")
________return {"p2": None, "p3": None, "p10": None, "ok2": False, "ok3": False, "ok10": False, "status2": "DISABLED", "status3": "DISABLED", "status10": "DISABLED", "brier2": None, "brier3": None, "prec3": None, "oos_ret2": 0.0, "oos_ret3": 0.0, "lbl2": "⛔ AI T+2 DISABLED", "lbl3": "⛔ AI DISABLED", "lbl10": "⛔ AI DISABLED", "model_version": MODEL_VERSION}
____try:
________df_m = _prepare_ai_feature_df(df_clean, exchange=exchange)
________X_lat_full = df_m[AI_FEATURES].iloc[[-1]].values
________if np.isnan(X_lat_full).any():
____________return {"p2": None, "p3": None, "p10": None, "ok2": False, "ok3": False, "ok10": False, "status2": "ERROR", "status3": "ERROR", "status10": "ERROR", "brier2": None, "brier3": None, "prec3": None, "oos_ret2": 0.0, "oos_ret3": 0.0, "lbl2": "⚠️ AI FEATURE_NAN", "lbl3": "⚠️ AI FEATURE_NAN", "lbl10": "⚠️ AI FEATURE_NAN", "model_version": MODEL_VERSION}
________def _infer_one_horizon(m_b: dict, tag_h: str):
____________if m_b["status"] == "DISABLED":
________________return None, False, f"⛔ AI {tag_h} DISABLED"
____________X_sub = X_lat_full[:, m_b.get("sel_idx", list(range(len(AI_FEATURES))))]
____________X_s = m_b["sc"].transform(X_sub)
____________p_ens = 0.7 * float(m_b["hgb"].predict_proba(X_s).ravel()[-1]) + 0.3 * float(m_b["lr"].predict_proba(X_s).ravel()[-1])
____________p_cal = float(m_b["cal"].predict_proba(np.array([[p_ens]])).ravel()[-1])
____________p_val = round(float(np.clip(p_cal * 100.0, 8.0, 92.0)), 1)
____________ok_v = (m_b["status"] == "ACTIVE")
____________st_tag = "" if m_b["status"] == "ACTIVE" else f" [{m_b['status']}]"
____________lbl_v = (f"🔥 {p_val:.0f}% {tag_h}" if p_val >= 65.0 else (f"🟢 {p_val:.0f}% {tag_h}" if p_val >= 55.0 else f"⚪ {p_val:.0f}% {tag_h}")) + st_tag
____________return p_val, ok_v, lbl_v
________m2, m3, m10 = bundle["m2"], bundle["m3"], bundle["m10"]
________p2, ok2, lbl2 = _infer_one_horizon(m2, "T+2")
________p3, ok3, lbl3 = _infer_one_horizon(m3, "T+3")
________p10, ok10, lbl10 = _infer_one_horizon(m10, "T+10")
________record_api_status("Global_AI_Model", True)
________return {"p2": p2, "p3": p3, "p10": p10, "ok2": ok2, "ok3": ok3, "ok10": ok10, "status2": m2["status"], "status3": m3["status"], "status10": m10["status"], "brier2": m2["brier"], "brier3": m3["brier"], "prec3": m3["prec"], "oos_ret2": m2.get("oos_mean_ret", 0.0), "oos_ret3": m3.get("oos_mean_ret", 0.0), "lbl2": lbl2, "lbl3": lbl3, "lbl10": lbl10, "model_version": MODEL_VERSION}
____except Exception as e:
________record_api_status("Global_AI_Model", False, str(e))
________return {"p2": None, "p3": None, "p10": None, "ok2": False, "ok3": False, "ok10": False, "status2": "ERROR", "status3": "ERROR", "status10": "ERROR", "brier2": None, "brier3": None, "prec3": None, "oos_ret2": 0.0, "oos_ret3": 0.0, "lbl2": "⚠️ AI ERROR", "lbl3": "⚠️ AI ERROR", "lbl10": "⚠️ AI ERROR", "model_version": MODEL_VERSION}
def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
____df = df.copy()
____df['MA20'] = df['close'].rolling(window=20).mean()
____df['MA50'] = df['close'].rolling(window=50).mean()
____df['MA150'] = df['close'].rolling(window=150, min_periods=100).mean()
____df['MA200'] = df['close'].rolling(window=200, min_periods=120).mean()
____df['STD20'] = df['close'].rolling(window=20).std()
____df['BB_Upper'] = df['MA20'] + (2 * df['STD20'])
____df['BB_Lower'] = df['MA20'] - (2 * df['STD20'])
____df['Z_Score'] = (df['close'] - df['MA20']) / df['STD20'].replace(0, np.nan)
____df['Vol_MA20'] = df['volume'].rolling(window=20).mean()
____df['Vol_Ratio'] = (df['volume'] / df['Vol_MA20'].replace(0, np.nan)) * 100
____# Phóng đại khối lượng phiên hiện tại (Intraday Projected Volume) nếu đang trong giờ giao dịch
____today_str = (datetime.utcnow() + timedelta(hours=7)).strftime('%Y-%m-%d')
____if not df.empty and str(df['time'].iloc[-1]) == today_str:
________vol_mult = get_intraday_vol_multiplier()
________if vol_mult > 1.0:
____________df.loc[df.index[-1], 'Vol_Ratio'] = float(df['Vol_Ratio'].iloc[-1]) * vol_mult
____df['Val_Bil'] = (df['close'] * df['volume']) / 1e9
____df['Avg_Val_20_Bil'] = df['Val_Bil'].rolling(window=20).mean()
____df['Ret_1D'] = df['close'].pct_change().fillna(0.0) * 100
____df['Dist_MA20_Pct'] = ((df['close'] - df['MA20']) / df['MA20'].replace(0, np.nan)) * 100
____hl_diff = (df['high'] - df['low']).replace(0, np.nan)
____mf_mult = (((df['close'] - df['low']) - (df['high'] - df['close'])) / hl_diff).fillna(0.0)
____mf_vol = mf_mult * df['volume']
____df['CMF_20'] = mf_vol.rolling(window=20).sum() / df['volume'].rolling(window=20).sum().replace(0, np.nan)
____df['AD_Line'] = mf_vol.cumsum()
____df['AD_MA20'] = df['AD_Line'].rolling(window=20).mean()
____rng_20 = (df['high'].rolling(20).max() - df['low'].rolling(20).min()) / df['low'].rolling(20).min().replace(0, np.nan)
____rng_10 = (df['high'].rolling(10).max() - df['low'].rolling(10).min()) / df['low'].rolling(10).min().replace(0, np.nan)
____rng_5 = (df['high'].rolling(5).max() - df['low'].rolling(5).min()) / df['low'].rolling(5).min().replace(0, np.nan)
____vol_5_avg = df['volume'].rolling(5).mean()
____high_250_tmp = df['high'].rolling(window=250, min_periods=60).max()
____is_vcp_uptrend = (df['close'] > df['MA50']) & (df['MA50'] > df['MA150']) & (df['close'] >= high_250_tmp * 0.75)
____df['VCP_Tight'] = is_vcp_uptrend & (rng_5 < rng_10 * 0.75) & (rng_10 < rng_20 * 0.85) & (rng_5 < 0.08) & (vol_5_avg < df['Vol_MA20'] * 0.9)
____df['Bottom_Base'] = (df['close'] < df['MA150']) & (rng_20 <= 0.10) & (df['CMF_20'] >= 0.05) & (df['AD_Line'] > df['AD_MA20'])
____df['Spread'] = df['high'] - df['low']
____df['Spread_MA20'] = df['Spread'].rolling(window=20).mean()
____df['Close_Pos'] = ((df['close'] - df['low']) / hl_diff).fillna(0.5)
____tr1 = df['high'] - df['low']
____tr2 = (df['high'] - df['close'].shift(1)).abs()
____tr3 = (df['low'] - df['close'].shift(1)).abs()
____df['TR'] = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
____df['ATR'] = df['TR'].ewm(alpha=1/14, min_periods=14, adjust=False).mean()
____up_move = df['high'] - df['high'].shift(1)
____down_move = df['low'].shift(1) - df['low']
____plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
____minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
____atr_14 = df['ATR'].replace(0, np.nan)
____df['Plus_DI'] = 100 * (pd.Series(plus_dm, index=df.index).ewm(alpha=1/14, min_periods=14, adjust=False).mean() / atr_14)
____df['Minus_DI'] = 100 * (pd.Series(minus_dm, index=df.index).ewm(alpha=1/14, min_periods=14, adjust=False).mean() / atr_14)
____di_sum = (df['Plus_DI'] + df['Minus_DI']).replace(0, np.nan)
____dx = 100 * ((df['Plus_DI'] - df['Minus_DI']).abs() / di_sum)
____df['ADX'] = dx.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
____st_atr = df['TR'].ewm(alpha=1/10, min_periods=1, adjust=False).mean()
____hl2 = (df['high'] + df['low']) / 2
____basic_ub = (hl2 + 3.0 * st_atr).fillna(df['close']).values
____basic_lb = (hl2 - 3.0 * st_atr).fillna(df['close']).values
____close_vals = df['close'].values
____n = len(df)
____final_ub = np.zeros(n)
____final_lb = np.zeros(n)
____supertrend = np.zeros(n)
____st_dir = np.ones(n, dtype=int)
____for i in range(n):
________if i == 0:
____________final_ub[i] = basic_ub[i]
____________final_lb[i] = basic_lb[i]
____________supertrend[i] = basic_lb[i]
____________continue
________final_ub[i] = basic_ub[i] if (basic_ub[i] < final_ub[i-1] or close_vals[i-1] > final_ub[i-1]) else final_ub[i-1]
________final_lb[i] = basic_lb[i] if (basic_lb[i] > final_lb[i-1] or close_vals[i-1] < final_lb[i-1]) else final_lb[i-1]
________if st_dir[i-1] == 1:
____________if close_vals[i] < final_lb[i]:
________________st_dir[i] = -1
________________supertrend[i] = final_ub[i]
____________else:
________________st_dir[i] = 1
________________supertrend[i] = final_lb[i]
________else:
____________if close_vals[i] > final_ub[i]:
________________st_dir[i] = 1
________________supertrend[i] = final_lb[i]
____________else:
________________st_dir[i] = -1
________________supertrend[i] = final_ub[i]
____df['SuperTrend'] = supertrend
____df['ST_Dir'] = st_dir
____low_14 = df['low'].rolling(window=14).min()
____high_14 = df['high'].rolling(window=14).max()
____denom_stoch = (high_14 - low_14).replace(0, np.nan)
____fast_k = (100 * ((df['close'] - low_14) / denom_stoch)).fillna(50.0)
____df['Stoch_K'] = fast_k.rolling(window=3, min_periods=1).mean()
____df['Stoch_D'] = df['Stoch_K'].rolling(window=3, min_periods=1).mean()
____df['Tenkan'] = (df['high'].rolling(9).max() + df['low'].rolling(9).min()) / 2
____df['Kijun'] = (df['high'].rolling(26).max() + df['low'].rolling(26).min()) / 2
____df['Span_A_Raw'] = (df['Tenkan'] + df['Kijun']) / 2
____df['Span_B_Raw'] = (df['high'].rolling(52).max() + df['low'].rolling(52).min()) / 2
____df['Senkou_A'] = df['Span_A_Raw'].shift(26)
____df['Senkou_B'] = df['Span_B_Raw'].shift(26)
____df['High_20'] = df['high'].rolling(window=20).max()
____df['Low_20'] = df['low'].rolling(window=20).min()
____df['High_60'] = df['high'].rolling(window=60, min_periods=30).max()
____df['High_250'] = df['high'].rolling(window=250, min_periods=60).max()
____df['Low_250'] = df['low'].rolling(window=250, min_periods=60).min()
____df['Range_20_Pct'] = ((df['High_20'] - df['Low_20']) / df['Low_20'].replace(0, np.nan)) * 100
____delta = df['close'].diff()
____gain = delta.where(delta > 0, 0.0)
____loss = -delta.where(delta < 0, 0.0)
____avg_gain = gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
____avg_loss = loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
____rsi_vals = np.where((avg_gain == 0) & (avg_loss == 0), 50.0, np.where(avg_loss == 0, 100.0, 100.0 - (100.0 / (1.0 + (avg_gain / avg_loss.replace(0, np.nan))))))
____df['RSI'] = pd.Series(rsi_vals, index=df.index)
____tp = (df['high'] + df['low'] + df['close']) / 3
____raw_mf = tp * df['volume']
____pos_mf = pd.Series(np.where(tp > tp.shift(1), raw_mf, 0.0), index=df.index)
____neg_mf = pd.Series(np.where(tp < tp.shift(1), raw_mf, 0.0), index=df.index)
____pos_sum = pos_mf.rolling(window=14).sum()
____neg_sum = neg_mf.rolling(window=14).sum()
____mfi_vals = np.where((pos_sum == 0) & (neg_sum == 0), 50.0, np.where(neg_sum == 0, 100.0, np.where(pos_sum == 0, 0.0, 100.0 - (100.0 / (1.0 + (pos_sum / neg_sum.replace(0, np.nan)))))))
____df['MFI'] = pd.Series(mfi_vals, index=df.index)
____exp1 = df['close'].ewm(span=12, adjust=False).mean()
____exp2 = df['close'].ewm(span=26, adjust=False).mean()
____df['MACD'] = exp1 - exp2
____df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
____return df
def detect_rsi_divergence(df_clean: pd.DataFrame, lookback: int = 30):
____if len(df_clean) < lookback + 5:
________return False, False
____sub = df_clean.tail(lookback)
____half = lookback // 2
____first_half = sub.iloc[:half]
____second_half = sub.iloc[half:]
____p1_high, rsi1_high = float(first_half['high'].max()), float(first_half['RSI'].max())
____p2_high, rsi2_high = float(second_half['high'].max()), float(second_half['RSI'].max())
____curr_p, curr_rsi = float(sub['close'].iloc[-1]), float(sub['RSI'].iloc[-1])
____p1_low, rsi1_low = float(first_half['low'].min()), float(first_half['RSI'].min())
____p2_low, rsi2_low = float(second_half['low'].min()), float(second_half['RSI'].min())
____bearish_div = (p2_high > p1_high * 1.01) and (curr_p >= p2_high * 0.985) and (rsi2_high < rsi1_high - 5.0) and (rsi1_high > 62.0)
____bullish_div = (p2_low < p1_low * 0.99) and (curr_p <= p2_low * 1.015) and (rsi2_low > rsi1_low + 5.0) and (rsi1_low < 38.0)
____return bearish_div, bullish_div
def detect_smart_money_footprint(df_clean: pd.DataFrame, rt_info: dict = None) -> tuple:
____# Nhan dien 4 giai doan hanh dong cua dong tien lon: Gom hang kin -> Ru bo Spring -> Day gia -> Xa hang
____if len(df_clean) < 25:
________return "➖ Chưa rõ", 0.0
____last = df_clean.iloc[-1]
____prev = df_clean.iloc[-2]
____sub20 = df_clean.iloc[-20:-1]
____curr_p = float(last['close'])
____low_p = float(last['low'])
____high_p = float(last['high'])
____open_p = float(last['open'])
____vol_r = float(last['Vol_Ratio'])
____cmf = float(last['CMF_20']) if pd.notna(last['CMF_20']) else 0.0
____close_pos = float(last['Close_Pos']) if pd.notna(last['Close_Pos']) else 0.5
____range_20 = float(last['Range_20_Pct']) if pd.notna(last['Range_20_Pct']) else 15.0
____ad_now = float(last['AD_Line'])
____ad_max_prev = float(sub20['AD_Line'].max())
____low_20_prev = float(sub20['Low_20'].min())
____high_20_prev = float(sub20['High_20'].max())
____# Tinh ty le trung binh Vol phien xanh vs Vol phien do trong 15 phien gan nhat
____sub15 = df_clean.tail(15)
____green_days = sub15[sub15['close'] >= sub15['open']]
____red_days = sub15[sub15['close'] < sub15['open']]
____avg_vol_g = float(green_days['volume'].mean()) if not green_days.empty else 1.0
____avg_vol_r = float(red_days['volume'].mean()) if not red_days.empty else 1.0
____vol_skew = avg_vol_g / max(avg_vol_r, 1.0)
____bid_ask = float(rt_info.get("bid_ask_ratio", 1.0)) if rt_info else 1.0
____# 1. Canh bao Xa hang / Phan phoi kin (Gia keo xanh hoac di ngang nhung CMF am sau, Vol do ap dao)
____if (cmf <= -0.08 and vol_skew < 0.75) or (vol_r >= 165.0 and close_pos < 0.35 and curr_p < open_p):
________return "⚠️ XẢ HÀNG / PHÂN PHỐI", -15.0
____# 2. Giai doan 3: Day gia (SOS Breakout) - Bung Vol >= 145%, vuot dinh 20P, dong cua sat cao nhat phien
____if (curr_p >= high_20_prev * 0.995) and (vol_r >= 145.0) and (close_pos >= 0.70) and (cmf > 0.03):
________return "🚀 ĐẨY GIÁ (SOS BREAKOUT)", 14.0
____# 3. Giai doan 2: Cu ru bo cuoi cung (Wyckoff Spring) - Dap thung day 20P trong phien roi keo rut chan dong cua cao
____if (low_p < low_20_prev) and (curr_p >= low_20_prev) and (close_pos >= 0.65) and (vol_r >= 95.0):
________return "🪝 RŨ BỎ SPRING (CHUẨN BỊ ĐÁNH)", 12.0
____# 4. Giai doan 1: Gom hang kin (Stealth Accumulation) - Gia di ngang bien hep < 9.5% nhung AD_Line vuot dinh & Vol xanh > Vol do
____is_ad_breakout = (ad_now >= ad_max_prev * 0.998)
____if (range_20 <= 9.5) and (cmf >= 0.07) and is_ad_breakout and (vol_skew >= 1.25):
________extra_rt = " + Kê mua đỡ" if bid_ask >= 1.3 else ""
________return f"🕵️ GOM HÀNG KÍN (Wyckoff{extra_rt})", 10.0
____# 5. Dang thu gom nhe / Can cung cho danh len
____if (cmf >= 0.05) and (vol_skew >= 1.15) and (curr_p >= float(last['MA20'])):
________return "🔵 THU GOM TÍCH CỰC", 5.0
____return "➖ Trung tính", 0.0
def detect_vsa_and_candles(df_clean: pd.DataFrame) -> str:
____last = df_clean.iloc[-1]
____prev = df_clean.iloc[-2]
____o, h, l, c = float(last['open']), float(last['high']), float(last['low']), float(last['close'])
____po, pc = float(prev['open']), float(prev['close'])
____vol_r = float(last['Vol_Ratio'])
____spread = float(last['Spread'])
____spread_ma = float(last['Spread_MA20'])
____close_pos = float(last['Close_Pos'])
____body = abs(c - o)
____lower_wick = min(o, c) - l
____upper_wick = h - max(o, c)
____if (c >= pc) and (vol_r < 70.0) and (spread < spread_ma * 0.75) and (close_pos >= 0.5):
________return "VSA No Supply (Cạn cung)"
____if (c > o) and (vol_r >= 145.0) and (spread > spread_ma * 1.15) and (close_pos >= 0.70):
________return "VSA SOS (Dấu hiệu sức mạnh)"
____if (vol_r >= 170.0) and (upper_wick > body * 1.8) and (close_pos < 0.35):
________return "⚠️ VSA Upthrust / Nến Sao Băng"
____if (lower_wick > body * 2.0) and (upper_wick < body * 0.5) and (close_pos >= 0.65):
________return "🕯️ Nến Búa (Hammer rút chân)"
____if (c > o) and (pc < po) and (c >= po) and (o <= pc) and (vol_r >= 100.0):
________return "🕯️ Nhấn chìm Tăng (Bullish Engulfing)"
____if (c < o) and (pc > po) and (c <= po) and (o >= pc) and (vol_r >= 110.0):
________return "⚠️ Nhấn chìm Giảm (Bearish Engulfing)"
____return "Trung tính"
SECTOR_MAP = {
____"Chứng khoán": ('MBS','SHS','SSI','VND','VCI','HCM','FTS','BSI','CTS','AGR','VIX','ORS','BVS'),
____"Ngân hàng": ('ACB','BID','CTG','EIB','HDB','LPB','MBB','MSB','NAB','OCB','SHB','SSB','STB','TCB','TPB','VCB','VIB','VPB'),
____"BĐS & KCN": ('CEO','DIG','DXG','HDC','HDG','HUT','IDC','KBC','KDH','NLG','NVL','PDR','SZC','TCH','VHM','VIC','VPI','VRE','PHR','GVR'),
____"Thép & Vật liệu": ('HPG','HSG','NKG','VGS','KSB','HT1','VCS'),
____"Dầu khí & Năng lượng": ('BSR','GAS','OIL','PLX','POW','PVD','PVS','PVC','PVT','GEG','NT2','PC1','REE','GEX'),
____"Công nghệ & Viễn thông": ('FPT','CMG','ELC','CTR','VGI'),
____"Hóa chất & Phân bón": ('DGC','DCM','DPM','CSV','LAS','DRC'),
____"Bán lẻ & Tiêu dùng": ('MWG','MSN','PNJ','DGW','FRT','VNM','SAB','KDC','MCH','PAN'),
____"Nông nghiệp & Thủy sản": ('DBC','BAF','HAG','ANV','VHC'),
____"Cảng biển & Vận tải": ('GMD','HAH','VSC','VOS','VJC','HVN'),
____"Xây dựng & Đầu tư công": ('CTD','VCG','HHV','LCG','FCN','CII'),
____"Dệt may & Gỗ": ('TNG','VGT','MSH','PTB')
}
def get_stock_sector(symbol: str) -> str:
____sym = symbol.upper().strip()
____for sec, tickers in SECTOR_MAP.items():
________if sym in tickers:
____________return sec
____return "Khác"
@st.cache_data(ttl=900, show_spinner=False)
def get_dynamic_top_tickers(fallback_tuple: tuple, iboard_data: dict = None, max_tickers: int = 150) -> tuple:
____# Pheu tang 1 (V10.0.8.1-R3): Tach bach Quyen lay du lieu vs Quyen xac minh Top Picks
____hose_pool, hnx_pool, upcom_pool = {}, {}, {}
____bulk_sm, bulk_meta = get_bulk_security_master()
____op_mode = bulk_meta.get("operating_mode", "SAFE_MODE") if isinstance(bulk_meta, dict) else "SAFE_MODE"
____def _route_candidate(sym: str, score_v: float):
________s_up = sym.upper().strip()
________if classify_asset_type(s_up) != "STOCK":
____________return
________if op_mode in ("NORMAL", "DEGRADED") and bulk_sm:
____________rec = bulk_sm.get(s_up)
____________if not rec or not rec.get("is_tradable", False):
________________return
____________ex_std = rec.get("Exchange", "UNKNOWN")
________else:
____________if s_up in HOSE_KNOWN: ex_std = "HOSE"
____________elif s_up in HNX_KNOWN: ex_std = "HNX"
____________elif s_up in UPCOM_KNOWN: ex_std = "UPCOM"
____________else: return
________if ex_std == "HOSE":
____________hose_pool[s_up] = max(hose_pool.get(s_up, 0.0), score_v)
________elif ex_std == "HNX":
____________hnx_pool[s_up] = max(hnx_pool.get(s_up, 0.0), score_v)
________elif ex_std == "UPCOM":
____________upcom_pool[s_up] = max(upcom_pool.get(s_up, 0.0), score_v)
____if iboard_data:
________for sym, d in iboard_data.items():
____________if classify_asset_type(sym) == "STOCK":
________________val = float(d.get("volume", 0)) * float(d.get("close", 0))
________________nn_abs = abs(float(d.get("nn_net", 0))) * float(d.get("close", 0)) * 0.5
________________min_v = 0.8e9 if (sym in HNX_KNOWN or sym in UPCOM_KNOWN) else 2.0e9
________________if val >= min_v:
____________________ _route_candidate(sym, val + nn_abs)
____if (len(hose_pool) + len(hnx_pool) + len(upcom_pool)) < 60:
________try:
____________url = "https://apipubaws." + "tcbs.com.vn/stock-insight/v1/stock/second-tc-price"
____________r_dyn = http_request_with_retry("GET", url, max_retries=1, headers={'User-Agent': 'Mozilla/5.0'}, timeout=6)
____________res = r_dyn.json() if (r_dyn is not None and r_dyn.status_code == 200) else {}
____________for it in res.get("data", []):
________________t = str(it.get("ticker", "")).strip().upper()
________________if classify_asset_type(t) != "STOCK":
____________________continue
________________cp = float(it.get("cp") or 0)
________________val = float(it.get("tv") or 0) * cp
________________min_v = 0.8e9 if (t in HNX_KNOWN or t in UPCOM_KNOWN) else 2.0e9
________________if val >= min_v:
____________________ _route_candidate(t, val)
________except Exception:
____________pass
____if op_mode in ("NORMAL", "DEGRADED") and bulk_sm:
________for sym_m, rec_m in bulk_sm.items():
____________if rec_m.get("is_tradable", False):
________________ex_m = rec_m.get("Exchange")
________________if ex_m == "HNX": hnx_pool.setdefault(sym_m, 1.0)
________________elif ex_m == "UPCOM": upcom_pool.setdefault(sym_m, 1.0)
________________elif ex_m == "HOSE": hose_pool.setdefault(sym_m, 1.0)
____else:
________for h_sym in ('ACB','BVS','CEO','DTD','DXP','HUT','IDC','IDJ','L14','L18','LAS','LHC','MBS','NBC','NDN','NTP','NVB','PLC','PVC','PVI','PVS','SHS','SLS','TAR','TNG','VC3','VCS','VGS','VIG','VNR'):
____________if h_sym in HNX_KNOWN: hnx_pool.setdefault(h_sym, 1.0)
________for u_sym in ('AAS','ABB','ACV','AGP','BCR','BSR','C4G','DDV','FOX','G36','MCH','MSR','OIL','QNS','QTP','SGP','VAB','VEA','VGI','VGT','VOC','VTP'):
____________if u_sym in UPCOM_KNOWN: upcom_pool.setdefault(u_sym, 1.0)
____top_hose = [x[0] for x in sorted(hose_pool.items(), key=lambda x: x[1], reverse=True)[:90]]
____top_hnx = [x[0] for x in sorted(hnx_pool.items(), key=lambda x: x[1], reverse=True)[:40]]
____top_upcom = [x[0] for x in sorted(upcom_pool.items(), key=lambda x: x[1], reverse=True)[:20]]
____combined = top_hose + [m for m in top_hnx if m not in top_hose] + [m for m in top_upcom if m not in top_hose and m not in top_hnx]
____if len(combined) >= 40:
________return combined[:max_tickers], bulk_meta
____fb_stocks = [m for m in fallback_tuple if classify_asset_type(m) == "STOCK"]
____return fb_stocks, bulk_meta
def evaluate_stock_signals(df_clean: pd.DataFrame, ai_pct_change: float = 0.0, ai_is_reliable: bool = False, fund_info: dict = None, min_liq_bil: float = 10.0, rt_info: dict = None, beta_val: float = 1.0, market_regime: str = "BULL", ai_prob_t3: float = 50.0, rs_20d: float = 0.0, ai_prob_t10: float = 50.0):
____if fund_info is None:
________fund_info = {"roe": None, "pe": None, "pb": None, "de": None, "cr": None, "exchange": "HOSE"}
____exchange = fund_info.get("exchange", "HOSE")
____last = df_clean.iloc[-1]
____prev = df_clean.iloc[-2]
____curr_p = float(last['close'])
____prev_p = float(prev['close'])
____vol_ratio = float(last['Vol_Ratio'])
____vol_ma20 = max(float(last['Vol_MA20']), 1.0)
____avg_val_20_bil = float(last['Avg_Val_20_Bil'])
____atr_val = float(last['ATR'])
____rsi_val = float(last['RSI'])
____mfi_val = float(last['MFI'])
____cmf_val = float(last['CMF_20']) if pd.notna(last['CMF_20']) else 0.0
____close_pos = float(last['Close_Pos']) if pd.notna(last['Close_Pos']) else 0.5
____is_vcp = bool(last['VCP_Tight']) or bool(prev['VCP_Tight'])
____is_bottom_base = bool(last['Bottom_Base']) or bool(prev['Bottom_Base'])
____ma20_val = float(last['MA20'])
____ma50_val = float(last['MA50'])
____ma150_val = float(last['MA150'])
____ma200_val = float(last['MA200'])
____ma200_20d_ago = float(df_clean['MA200'].iloc[-min(20, len(df_clean))])
____low_250 = float(last['Low_250'])
____high_250 = float(last['High_250'])
____high_60 = float(last['High_60'])
____z_score = float(last['Z_Score']) if pd.notna(last['Z_Score']) else 0.0
____kijun_val = float(last['Kijun'])
____bb_upper = float(last['BB_Upper'])
____high_20 = float(last['High_20'])
____low_20 = float(last['Low_20'])
____cloud_top = max(float(last['Senkou_A']), float(last['Senkou_B']))
____cloud_bot = min(float(last['Senkou_A']), float(last['Senkou_B']))
____range_20 = float(last['Range_20_Pct'])
____adx_val = float(last['ADX'])
____plus_di = float(last['Plus_DI'])
____minus_di = float(last['Minus_DI'])
____st_val = float(last['SuperTrend'])
____st_dir = int(last['ST_Dir'])
____ad_bull = float(last['AD_Line']) > float(last['AD_MA20'])
____money_flow_confirmed = (cmf_val > 0.05) and ad_bull
____bearish_div, bullish_div = detect_rsi_divergence(df_clean, lookback=30)
____vsa_pattern = detect_vsa_and_candles(df_clean)
____radar_label, radar_bonus = detect_smart_money_footprint(df_clean, rt_info=rt_info)
____is_sepa_stage2 = (curr_p > ma150_val) and (curr_p > ma200_val) and (ma50_val > ma150_val) and (ma150_val > ma200_val) and (ma200_val >= ma200_20d_ago * 0.995) and (curr_p >= low_250 * 1.20) and (curr_p >= high_250 * 0.75)
____dist_ma20_pct = ((curr_p - ma20_val) / ma20_val) * 100
____is_good_entry = (-1.5 <= dist_ma20_pct <= 5.5) and (z_score <= 2.2)
____is_short_entry = (-1.0 <= dist_ma20_pct <= 3.5) and (z_score <= 2.0)
____is_pullback_entry = (-1.5 <= dist_ma20_pct <= 2.5) and (42.0 <= rsi_val <= 58.0)
____is_overextended = (dist_ma20_pct > 6.5) or (z_score > 2.4)
____is_liquid = (avg_val_20_bil >= min_liq_bil)
____limit_pct = 0.07 if exchange == "HOSE" else (0.10 if exchange == "HNX" else 0.15)
____ceil_price = round_vn_tick(prev_p * (1 + limit_pct), exchange)
____dist_to_ceil_pct = ((ceil_price - curr_p) / prev_p) * 100
____is_near_ceiling = (dist_to_ceil_pct <= 1.2)
____near_res_60 = (curr_p < high_60 * 0.998) and (((high_60 - curr_p) / curr_p) * 100 < 2.5)
____under_falling_ma200 = (curr_p < ma200_val) and (((ma200_val - curr_p) / curr_p) * 100 < 3.0) and (ma200_val < ma200_20d_ago)
____has_overhead_res = near_res_60 or under_falling_ma200
____supports = [ma20_val, kijun_val]
____if st_dir == 1:
________supports.append(st_val)
____valid_supports = [s for s in supports if s < curr_p]
____support_level = max(valid_supports) if valid_supports else (curr_p - 1.5 * atr_val)
____raw_sl = max(support_level - 0.5 * atr_val, curr_p - 2.5 * atr_val)
____if raw_sl >= curr_p * 0.985:
________raw_sl = curr_p - 1.5 * atr_val
____# Mo rong du dia chot loi khi co phieu chuan bi vuot dinh High_20 hoac dat SEPA Stage 2
____is_breakout_zone = (curr_p >= high_20 * 0.985) or is_sepa_stage2
____raw_tp = max(high_60, curr_p + 3.5 * atr_val) if is_breakout_zone else max(bb_upper, high_20, curr_p + 3.0 * atr_val)
____raw_tp_swing = max(high_60 * 1.05, curr_p + 5.0 * atr_val)
____raw_sl_swing = min(raw_sl, ma50_val * 0.985) if ma50_val < curr_p else (curr_p - 3.0 * atr_val)
____stop_loss = round_vn_tick(raw_sl, exchange)
____take_profit = round_vn_tick(raw_tp, exchange)
____max_sl_swing_pct = 0.09 if exchange == "HOSE" else (0.12 if exchange == "HNX" else 0.16)
____sl_swing = round_vn_tick(max(raw_sl_swing, curr_p * (1.0 - max_sl_swing_pct)), exchange)
____tp_swing = round_vn_tick(raw_tp_swing, exchange)
____risk_per_share = max(curr_p - stop_loss, 10.0)
____reward_per_share = max(take_profit - curr_p, 0.0)
____rr_ratio = round(reward_per_share / risk_per_share, 2)
____is_st_green = (st_dir == 1)
____is_adx_strong = (adx_val >= 22.0) and (plus_di > minus_di)
____is_vsa_bearish = ("Upthrust" in vsa_pattern) or ("Nhấn chìm Giảm" in vsa_pattern)
____mandatory_buy_gate = is_st_green and is_adx_strong and (not bearish_div) and (not is_vsa_bearish) and is_liquid and (not is_near_ceiling)
____is_uptrend = (curr_p > ma20_val) and (curr_p > cloud_top) and is_st_green and (ma20_val >= ma50_val * 0.98)
____is_sideway = ((range_20 < 9.5) and (abs(dist_ma20_pct) < 2.5)) or (adx_val < 18.0 and abs(dist_ma20_pct) < 3.0)
____is_bull_trap = ((curr_p > prev_p * 1.02) and (vol_ratio < 75.0) and (rsi_val > 65)) or is_vsa_bearish
____is_vol_breakout = (curr_p > prev_p * 1.015) and (vol_ratio >= 150.0) and is_uptrend and mandatory_buy_gate and (not is_bull_trap)
____nn_net = float(rt_info["nn_net"]) if rt_info else 0.0
____nn_pct_vol = (nn_net / vol_ma20) * 100.0
____bid_ask = float(rt_info["bid_ask_ratio"]) if rt_info else 1.0
____has_rt = (rt_info is not None) and (rt_info.get("volume", 0) > 0 or abs(nn_net) > 0)
____nn_note = f" + NN mua {nn_net/1000:,.0f}k ({nn_pct_vol:+.1f}% Vol)" if nn_pct_vol >= 3.0 else (f" | ⚠️ NN bán {nn_net/1000:,.0f}k ({nn_pct_vol:+.1f}% Vol)" if nn_pct_vol <= -5.0 else "")
____buy_score = (1 if (is_uptrend and last['MACD'] > last['Signal_Line']) else 0) + (1 if mandatory_buy_gate else 0) + (1 if (vol_ratio >= 105.0 and curr_p >= prev_p and mfi_val >= 45 and money_flow_confirmed) else 0) + (1 if is_good_entry else 0) + (1 if rr_ratio >= 1.5 else 0) + (1 if is_sepa_stage2 else 0)
____sell_score = (1 if last['MACD'] < last['Signal_Line'] else 0) + (1 if curr_p < ma20_val else 0) + (1 if (curr_p < cloud_bot or st_dir == -1) else 0) + (1 if (bearish_div or is_vsa_bearish) else 0) + (2 if (z_score > 2.5 or (rsi_val > 76 and mfi_val > 80 and not is_uptrend)) else (1 if (rsi_val > 80 or mfi_val > 85) else 0))
____# 0. BO LOC BAT DAY HOI KY THUAT T+3 (MEAN REVERSION KHI THI TRUONG XAU)
____has_reversal_candle = any(k in vsa_pattern for k in ["Nhấn chìm Tăng", "Nến Búa", "VSA SOS"]) or ("RŨ BỎ SPRING" in radar_label)
____is_oversold = (z_score <= -1.10) or (rsi_val <= 38.0) or (ai_is_reliable and ai_prob_t3 >= 68.0 and curr_p < ma20_val)
____is_heavy_nn_sell = (nn_pct_vol <= -15.0) or (nn_net <= -500000.0)
____is_t3_rebound = (
________is_oversold and
________has_reversal_candle and
________(vol_ratio >= 115.0) and
________(nn_pct_vol >= 2.5 or (ai_is_reliable and ai_prob_t3 >= 60.0)) and
________is_liquid and
________(not is_vsa_bearish) and
________(not is_heavy_nn_sell)
____)
____if is_t3_rebound:
________reb_tp = round_vn_tick(min(ma20_val * 0.995, curr_p * 1.075), exchange)
________reb_sl = round_vn_tick(float(last['low']) * 0.99, exchange)
________if reb_sl >= curr_p * 0.985:
____________reb_sl = round_vn_tick(curr_p * 0.96, exchange)
________reb_risk = max(curr_p - reb_sl, 10.0)
________reb_reward = max(reb_tp - curr_p, 0.0)
________reb_rr = round(reb_reward / reb_risk, 2)
________if reb_rr >= 1.3:
____________stop_loss, take_profit, rr_ratio = reb_sl, reb_tp, reb_rr
____# 1. CHAM DIEM CHUYEN BIET SONG NGAN T+3 - T+5 (Score_Short)
____s_short = 0.0
____if is_t3_rebound and rr_ratio >= 1.3:
________s_short += 48.0
________if has_reversal_candle: s_short += 12.0
________if nn_pct_vol >= 3.0: s_short += 12.0
________if ai_is_reliable and ai_prob_t3 >= 60.0: s_short += 16.0
________if rr_ratio >= 1.8: s_short += 8.0
____else:
________if is_st_green: s_short += 14.0
________if is_adx_strong: s_short += 10.0
________if vol_ratio >= 150.0 and curr_p > prev_p: s_short += 18.0
________elif vol_ratio >= 120.0 and curr_p >= prev_p: s_short += 10.0
________if close_pos >= 0.75: s_short += 10.0
________if cmf_val >= 0.08: s_short += 12.0
________elif cmf_val > 0.03: s_short += 6.0
________if is_short_entry: s_short += 12.0
________if rr_ratio >= 1.5: s_short += 8.0
________if ai_is_reliable and ai_prob_t3 >= 65.0: s_short += 16.0
________elif ai_is_reliable and ai_prob_t3 >= 56.0: s_short += 8.0
________if nn_pct_vol >= 5.0: s_short += 8.0
________elif nn_pct_vol <= -6.0: s_short -= 12.0
________if (not is_short_entry) or has_overhead_res or bearish_div or is_bull_trap or is_near_ceiling or (not mandatory_buy_gate):
____________s_short -= 35.0
________s_short += radar_bonus
____score_short = int(np.clip(round(s_short), 0, 100))
____# 2. CHAM DIEM CHUYEN BIET TRUNG HAN 3 TUAN - VAI THANG (Score_Swing)
____s_swing = 0.0
____if is_sepa_stage2: s_swing += 26.0
____if is_vcp: s_swing += 14.0
____if is_bottom_base: s_swing += 10.0
____if is_st_green and (curr_p > ma50_val): s_swing += 14.0
____if is_adx_strong: s_swing += 10.0
____if money_flow_confirmed: s_swing += 10.0
____if rs_20d >= 3.0: s_swing += 10.0
____elif rs_20d > 0: s_swing += 5.0
____if "No Supply" in vsa_pattern or "Hammer" in vsa_pattern or is_pullback_entry: s_swing += 8.0
____if ai_prob_t10 >= 65.0: s_swing += 14.0
____elif ai_prob_t10 >= 56.0: s_swing += 7.0
____if fund_info.get("roe") is not None and fund_info["roe"] >= 12.0: s_swing += 8.0
____if fund_info.get("roe") is not None and fund_info["roe"] < 5.0: s_swing -= 20.0
____if fund_info.get("de") is not None and fund_info["de"] > 2.2: s_swing -= 12.0
____if bearish_div or is_bull_trap or (not is_liquid) or is_overextended:
________s_swing -= 35.0
____s_swing += radar_bonus
____score_swing = int(np.clip(round(s_swing), 0, 100))
____# 3. ALPHA SCORE TONG HOP
____raw_alpha = max(float(score_short) * 0.85, 0.55 * score_short + 0.45 * score_swing) if is_t3_rebound else (0.55 * score_short + 0.45 * score_swing)
____fa_warn = ""
____if fund_info.get("roe") is not None and fund_info["roe"] < 0:
________fa_warn += f" | ⚠️ Lỗ (ROE {fund_info['roe']}%)"
____if fund_info.get("de") is not None and fund_info["de"] > 2.5:
________fa_warn += f" | ⚠️ Nợ cao (D/E {fund_info['de']})"
____if beta_val > 1.8:
________fa_warn += f" | ⚠️ Biến động gắt (Beta {beta_val})"
____if has_overhead_res and not is_t3_rebound:
________fa_warn += " | ⚠️ Sát kháng cự cứng"
____alpha_score = int(np.clip(round(raw_alpha), 0, 100))
____ai_note = f" | AI T+3: {ai_prob_t3:.0f}%" if ai_is_reliable else ""
____vcp_note = " + Nén VCP" if is_vcp else (" + Tạo nền đáy" if is_bottom_base else "")
____if is_bull_trap:
________trang_thai = "🚨 CẢNH BÁO BẪY GIÁ / UPTHRUST"
________ly_do = f"Tín hiệu phân phối/bẫy giá ({vsa_pattern}, Vol {vol_ratio:.0f}%, RSI {rsi_val:.0f}){nn_note}{fa_warn}"
____elif is_t3_rebound and rr_ratio >= 1.3 and score_short >= 68:
________trang_thai = "⚡ SĂN NHỊP HỒI T+3 (BẮT ĐÁY)"
________sig_txt = vsa_pattern if vsa_pattern != "Trung tính" else radar_label
________ly_do = f"Quá bán (Z={z_score:+.1f}, RSI {rsi_val:.0f}) + {sig_txt}, Vol {vol_ratio:.0f}%, Mục tiêu hồi MA20 (R:R {rr_ratio}:1){nn_note}{ai_note}{fa_warn}"
____elif is_vol_breakout and is_good_entry and rr_ratio >= 1.5 and sell_score <= 1:
________trang_thai = "🔥 BÙNG NỔ VOL + ĐIỂM MUA CHUẨN"
________ly_do = f"ST Xanh + ADX {adx_val:.0f}{vcp_note}, Vol {vol_ratio:.0f}% ({avg_val_20_bil:.1f} tỷ/P), R:R {rr_ratio}:1{nn_note}{ai_note}{fa_warn}"
____elif bearish_div and is_uptrend:
________trang_thai = "⚠️ PHÂN KỲ ÂM (CHẶN MUA MỚI)"
________ly_do = f"Giá tạo đỉnh mới nhưng RSI suy yếu -> Rủi ro đảo chiều{nn_note}{fa_warn}"
____elif is_near_ceiling and is_uptrend:
________trang_thai = "⏳ SÁT GIÁ TRẦN (CHẶN ĐU ĐỈNH)"
________ly_do = f"Giá sát trần ({curr_p:,.0f}đ / Trần {ceil_price:,.0f}đ) -> Không đua lệnh giá trần{fa_warn}"
____elif is_overextended and is_uptrend:
________trang_thai = "⏳ QUA ĐIỂM MUA (CHỜ CHỈNH)"
________ly_do = f"Uptrend khỏe nhưng giá kéo căng xa MA20 (+{dist_ma20_pct:.1f}%, Z={z_score:+.1f}) -> Chờ kéo ngược{nn_note}{fa_warn}"
____elif is_sideway:
________trang_thai = "⏸️ SIDEWAY (ĐI NGANG)"
________ly_do = f"Xu hướng yếu (ADX {adx_val:.0f}), biên độ 20P {range_20:.1f}% ({low_20:,.0f}–{high_20:,.0f}đ){nn_note}{fa_warn}"
____elif sell_score >= 3:
________trang_thai = "🔴 CẢNH BÁO BÁN / CHỐT LỜI"
________ly_do = f"Gãy hỗ trợ MA20/ST Đỏ hoặc quá căng (Z={z_score:+.1f}, RSI {rsi_val:.0f}){nn_note}{ai_note}{fa_warn}"
____elif mandatory_buy_gate and buy_score >= 4 and rr_ratio >= 1.5 and sell_score <= 1 and ("XẢ HÀNG" not in radar_label):
________trang_thai = "🟢 TÍN HIỆU MUA ĐẸP (R:R TỐT)"
________ly_do = f"ST Xanh + ADX {adx_val:.0f}{vcp_note}, CMF {cmf_val:+.2f}, R:R {rr_ratio}:1{nn_note}{ai_note}{fa_warn}"
____elif buy_score >= 3 and sell_score <= 2:
________trang_thai = "🟡 NẮM GIỮ / THEO DÕI"
________ly_do = f"Giữ xu hướng{vcp_note}, ADX {adx_val:.0f}, R:R {rr_ratio}:1{nn_note}{ai_note}{fa_warn}"
____else:
________trang_thai = "⚪ ĐỨNG NGOÀI QUAN SÁT"
________if "THU GOM" in radar_label and not is_st_green:
____________ly_do = f"Có dấu hiệu thu gom nhẹ nhưng ST vẫn Đỏ (ADX {adx_val:.0f}) -> Chờ xác nhận, chưa mua{nn_note}{fa_warn}"
________else:
____________ly_do = f"Chưa đạt chuẩn xu hướng (ST {'Xanh' if is_st_green else 'Đỏ'}, ADX {adx_val:.0f}){nn_note}{fa_warn}"
____return {"trang_thai": trang_thai, "ly_do": ly_do, "buy_score": buy_score, "sell_score": sell_score, "alpha_score": alpha_score, "score_short": score_short, "score_swing": score_swing, "cat_lo": stop_loss, "chot_loi": take_profit, "sl_swing": sl_swing, "tp_swing": tp_swing, "rr_ratio": rr_ratio, "dist_ma20_pct": dist_ma20_pct, "ma20": round_vn_tick(ma20_val, exchange), "z_score": round(z_score, 2), "is_sepa_stage2": is_sepa_stage2, "is_vcp": is_vcp, "is_bottom_base": is_bottom_base, "vsa_pattern": vsa_pattern, "radar_label": radar_label, "avg_val_20_bil": round(avg_val_20_bil, 1), "is_liquid": is_liquid, "adx": adx_val, "plus_di": plus_di, "minus_di": minus_di, "st_val": st_val, "st_dir": st_dir, "exchange": exchange, "is_t3_rebound": is_t3_rebound}
def run_strategy_backtest(df_clean: pd.DataFrame, mkt_ret_150: float = 0.0, beta_val: float = 1.0, exchange: str = "HOSE", lookback_bars: int = 500):
____# Backtest Engine Bao Thu (V10.0.6): 500 phien, uu tien kiem tra Stop Loss truoc Take Profit, chan mua tran & mo phong khoa san
____df_bt = df_clean.tail(lookback_bars).copy().reset_index(drop=True)
____n_bars = len(df_bt)
____ex_up = exchange.upper()
____limit_pct = 0.07 if ex_up == "HOSE" else (0.10 if ex_up == "HNX" else 0.15)
____in_pos = False
____trade_mode = "TREND"
____entry_p, sl_p, tp_p, atr_entry, days_held = 0.0, 0.0, 0.0, 0.0, 0
____trades, hold_days_list, equity_curve, daily_strat_rets = list(), list(), [1.0], list()
____blocked_ceil_cnt, locked_floor_cnt = 0, 0
____SIDE_COST = 0.0030
____for i in range(1, n_bars):
________row = df_bt.iloc[i]
________prev = df_bt.iloc[i-1]
________curr_eq = equity_curve[-1]
________o_p, h_p, l_p, c_p = float(row['open']), float(row['high']), float(row['low']), float(row['close'])
________prev_c = float(prev['close'])
________ceil_p = prev_c * (1.0 + limit_pct - 0.002)
________floor_p = prev_c * (1.0 - limit_pct + 0.002)
________is_locked_floor = (o_p <= floor_p) and (h_p <= floor_p) and (c_p <= floor_p)
________if not in_pos:
____________dist_ma20 = ((prev_c - float(prev['MA20'])) / max(float(prev['MA20']), 1.0)) * 100
____________cloud_top_prev = max(float(prev['Senkou_A']), float(prev['Senkou_B']))
____________cmf_ok = float(prev['CMF_20']) > 0.05 if pd.notna(prev['CMF_20']) else True
____________ad_ok = float(prev['AD_Line']) > float(prev['AD_MA20'])
____________cond_trend = (prev['MACD'] > prev['Signal_Line']) and (prev['ST_Dir'] == 1) and (prev['ADX'] >= 22.0) and (prev['Plus_DI'] > prev['Minus_DI']) and (prev_c > float(prev['MA50'])) and (prev_c > cloud_top_prev)
____________prev_z = float(prev['Z_Score']) if pd.notna(prev['Z_Score']) else 0.0
____________prev_rsi = float(prev['RSI']) if pd.notna(prev['RSI']) else 50.0
____________prev_cpos = float(prev['Close_Pos']) if pd.notna(prev['Close_Pos']) else 0.5
____________cond_rebound = ((prev_z <= -1.3) or (prev_rsi <= 35.0)) and (prev['Vol_Ratio'] >= 115.0) and (prev_cpos >= 0.65) and (prev_c >= float(prev['open']))
____________entered = False
____________want_buy = (cond_trend and cmf_ok and ad_ok and (-1.5 <= dist_ma20 <= 5.0) and (prev['Vol_Ratio'] >= 110)) or cond_rebound
____________if want_buy and (o_p >= ceil_p or is_locked_floor):
________________blocked_ceil_cnt += 1
____________elif cond_trend and cmf_ok and ad_ok and (-1.5 <= dist_ma20 <= 5.0) and (prev['Vol_Ratio'] >= 110):
________________in_pos, trade_mode, days_held, entered = True, "TREND", 0, True
________________entry_p = o_p * (1.0 + SIDE_COST)
________________atr_entry = float(prev['ATR'])
________________sl_p = o_p - 2.0 * atr_entry
________________tp_p = o_p + 3.5 * atr_entry
____________elif cond_rebound:
________________in_pos, trade_mode, days_held, entered = True, "REBOUND", 0, True
________________entry_p = o_p * (1.0 + SIDE_COST)
________________atr_entry = float(prev['ATR'])
________________sl_p = min(float(prev['low']) * 0.99, o_p * 0.955)
________________tp_p = min(float(prev['MA20']) * 0.995, o_p * 1.07)
____________if entered and entry_p > 0:
________________day_ret = (c_p - entry_p) / entry_p
________________equity_curve.append(curr_eq * (1.0 + day_ret))
________________daily_strat_rets.append(day_ret)
____________else:
________________equity_curve.append(curr_eq)
________________daily_strat_rets.append(0.0)
________else:
____________days_held += 1
____________exited = False
____________exit_raw_p = c_p
____________# Quy tac bao thu V10.0.6: Chi ban duoc tu T+2, kiem tra Stop Loss TRUOC Take Profit, khoa ban neu trang ben mua (san cung)
____________if days_held >= 2:
________________if is_locked_floor:
____________________locked_floor_cnt += 1
________________else:
____________________if o_p <= sl_p:
________________________exit_raw_p = o_p
________________________exited = True
____________________elif l_p <= sl_p:
________________________exit_raw_p = max(sl_p, floor_p)
________________________exited = True
____________________elif o_p >= tp_p:
________________________exit_raw_p = o_p
________________________exited = True
____________________elif h_p >= tp_p:
________________________exit_raw_p = tp_p
________________________exited = True
____________________elif trade_mode == "REBOUND" and days_held >= 5:
________________________exit_raw_p = c_p
________________________exited = True
____________________elif trade_mode == "TREND" and ((row['ST_Dir'] == -1) or ((row['MACD'] < row['Signal_Line']) and (c_p < float(row['MA20'])))):
________________________exit_raw_p = c_p
________________________exited = True
____________# Cap nhat Trailing Stop cuoi phien neu chua thoat lenh
____________if not exited and trade_mode == "TREND":
________________if h_p >= entry_p + 2.2 * atr_entry:
____________________sl_p = max(sl_p, h_p - 1.5 * atr_entry)
________________elif h_p >= entry_p + 1.5 * atr_entry:
____________________sl_p = max(sl_p, entry_p * 1.005)
____________if exited:
________________net_exit_p = exit_raw_p * (1.0 - SIDE_COST)
________________day_ret = (net_exit_p - prev_c) / max(prev_c, 1.0)
________________equity_curve.append(curr_eq * (1.0 + day_ret))
________________daily_strat_rets.append(day_ret)
________________trades.append((net_exit_p - entry_p) / entry_p)
________________hold_days_list.append(days_held)
________________in_pos = False
____________else:
________________day_ret = (c_p - prev_c) / max(prev_c, 1.0)
________________equity_curve.append(curr_eq * (1.0 + day_ret))
________________daily_strat_rets.append(day_ret)
____if in_pos and n_bars > 0:
________last_c = float(df_bt.iloc[-1]['close'])
________mtm_exit_p = last_c * (1.0 - SIDE_COST)
________trades.append((mtm_exit_p - entry_p) / entry_p)
________hold_days_list.append(max(days_held, 1))
________equity_curve[-1] = equity_curve[-1] * (1.0 - SIDE_COST)
____eq_series = pd.Series(equity_curve)
____max_dd = float(((eq_series - eq_series.cummax()) / eq_series.cummax()).min()) * 100
____net_profit = (equity_curve[-1] - 1.0) * 100
____rets_arr = np.array(daily_strat_rets)
____excess_rets = rets_arr - (0.05 / 252.0)
____std_all = float(np.std(excess_rets))
____downside_rets = excess_rets[excess_rets < 0]
____std_down = float(np.std(downside_rets)) if len(downside_rets) > 0 else 0.0
____sharpe_ratio = round((float(np.mean(excess_rets)) / std_all) * np.sqrt(252), 2) if std_all > 1e-6 else 0.0
____sortino_ratio = round((float(np.mean(excess_rets)) / std_down) * np.sqrt(252), 2) if std_down > 1e-6 else 0.0
____recovery_factor = round(net_profit / abs(max_dd), 2) if abs(max_dd) > 0.1 else 0.0
____rf_period = 5.0 * (float(max(n_bars, 1)) / 252.0)
____mkt_scaled = mkt_ret_150 * (float(max(n_bars, 1)) / 150.0)
____jensen_alpha = round(net_profit - (rf_period + beta_val * (mkt_scaled - rf_period)), 2)
____if trades:
________wins = [t for t in trades if t > 0]
________losses = [abs(t) for t in trades if t <= 0]
________win_rate = (len(wins) / len(trades)) * 100
________profit_factor = (sum(wins) / sum(losses)) if sum(losses) > 0 else (9.99 if sum(wins) > 0 else 0.0)
________avg_hold_days = round(float(np.mean(hold_days_list)), 1)
____else:
________win_rate, profit_factor, avg_hold_days = 0.0, 0.0, 0.0
____return {"total_trades": len(trades), "win_rate": win_rate, "net_profit": net_profit, "profit_factor": profit_factor, "max_dd": max_dd, "avg_hold_days": avg_hold_days, "sharpe": sharpe_ratio, "sortino": sortino_ratio, "recovery": recovery_factor, "alpha": jensen_alpha, "bars_used": n_bars, "blocked_ceil": blocked_ceil_cnt, "locked_floor": locked_floor_cnt}
def simulate_future_scenarios(curr_p: float, atr_val: float, sl_p: float, tp_p: float, p3: float = None, p10: float = None, p2: float = None, horizon: str = "T3", roundtrip_cost_pct: float = 0.60, n_paths: int = 1000, horizon_days: int = 10) -> dict:
____# Mo phong 1.000 kich ban duong gia tuong lai (Khoa doc lap 3 chan troi + Chi phi dong bo + Tach bach AI vs MC)
____if curr_p <= 0:
________return {"paths_p10": [], "paths_p50": [], "paths_p75": [], "paths_p90": [], "tp_first_prob": 0.0, "sl_first_prob": 0.0, "expected_ret_10d": 0.0, "mc_prob_up_t2": 0.0, "mc_prob_loss_t2": 0.0, "expected_ret_t2": 0.0, "risk_range_t2": "0% -> 0%", "scen_probs": {"BULLISH": 0.0, "NEUTRAL": 100.0, "BEARISH": 0.0}, "uncertainty": "HIGH"}
____daily_vol = max(atr_val / curr_p, 0.012)
____ai_edge = 0.0
____h_up = str(horizon).upper()
____if h_up == "T2" and p2 is not None:
________ai_edge = ((p2 - 50.0) / 100.0) * 0.007
____elif h_up == "T3" and p3 is not None:
________ai_edge = ((p3 - 50.0) / 100.0) * 0.006
____elif h_up == "T10" and p10 is not None:
________ai_edge = ((p10 - 50.0) / 100.0) * 0.008
____rng = np.random.default_rng(int(curr_p) % 10000 + 42)
____shocks = rng.normal(loc=ai_edge - 0.5 * (daily_vol ** 2), scale=daily_vol, size=(n_paths, horizon_days))
____cum_rets = np.exp(np.cumsum(shocks, axis=1))
____price_paths = curr_p * cum_rets
____paths_p10 = np.percentile(price_paths, 10, axis=0).round(0).tolist()
____paths_p50 = np.percentile(price_paths, 50, axis=0).round(0).tolist()
____paths_p75 = np.percentile(price_paths, 75, axis=0).round(0).tolist()
____paths_p90 = np.percentile(price_paths, 90, axis=0).round(0).tolist()
____# Chi tinh va cong bo chi so T+2 khi horizon == "T2" (tranh dung nham cho T+3/T+10)
____if h_up == "T2":
________t2_prices = price_paths[:, 1] if horizon_days >= 2 else price_paths[:, -1]
________t2_net_rets = ((t2_prices - curr_p) / curr_p) * 100.0 - float(roundtrip_cost_pct)
________mc_prob_up_t2 = round(float((t2_net_rets > 0.0).mean() * 100.0), 1)
________mc_prob_loss_t2 = round(float((t2_net_rets <= 0.0).mean() * 100.0), 1)
________expected_ret_t2 = round(float(np.median(t2_net_rets)), 2)
________t2_p10_ret = round(float(np.percentile(t2_net_rets, 10)), 1)
________t2_p90_ret = round(float(np.percentile(t2_net_rets, 90)), 1)
________risk_range_t2 = f"{t2_p10_ret:+.1f}% đến {t2_p90_ret:+.1f}%"
____else:
________mc_prob_up_t2, mc_prob_loss_t2, expected_ret_t2, risk_range_t2 = None, None, None, None
____end_rets = ((price_paths[:, -1] - curr_p) / curr_p) * 100.0
____p_bull = round(float((end_rets >= 3.0).mean() * 100.0), 1)
____p_bear = round(float((end_rets <= -3.0).mean() * 100.0), 1)
____p_neut = round(max(0.0, 100.0 - p_bull - p_bear), 1)
____tp_first, sl_first = 0, 0
____for path in price_paths:
________hit_tp = np.where(path >= tp_p)[0]
________hit_sl = np.where(path <= sl_p)[0]
________t_tp = int(hit_tp[0]) if len(hit_tp) > 0 else 999
________t_sl = int(hit_sl[0]) if len(hit_sl) > 0 else 999
________if t_sl <= t_tp and t_sl < 999:
____________sl_first += 1
________elif t_tp < t_sl and t_tp < 999:
____________tp_first += 1
____spread_pct = ((paths_p90[-1] - paths_p10[-1]) / curr_p) * 100.0
____unc_lvl = "LOW" if spread_pct < 16.0 else ("MEDIUM" if spread_pct < 28.0 else "HIGH")
____exp_ret = round(((paths_p50[-1] - curr_p) / curr_p) * 100.0, 2)
____return {
________"paths_p10": paths_p10, "paths_p50": paths_p50, "paths_p75": paths_p75, "paths_p90": paths_p90,
________"tp_first_prob": round((tp_first / n_paths) * 100.0, 1),
________"sl_first_prob": round((sl_first / n_paths) * 100.0, 1),
________"expected_ret_10d": exp_ret,
________"mc_prob_up_t2": mc_prob_up_t2,
________"mc_prob_loss_t2": mc_prob_loss_t2,
________"expected_ret_t2": expected_ret_t2,
________"risk_range_t2": risk_range_t2,
________"scen_probs": {"BULLISH": p_bull, "NEUTRAL": p_neut, "BEARISH": p_bear},
________"uncertainty": unc_lvl
____}
def evaluate_portfolio_risk(symbol: str, nav_total: float) -> dict:
____sym = symbol.upper().strip()
____sec_target = get_stock_sector(sym)
____records = st.session_state.get("nhat_ky_lenh", list())
____nav_safe = max(float(nav_total), 1000000.0)
____open_risk_vnd = 0.0
____sector_val_vnd = 0.0
____open_syms = list()
____for r in records:
________mc = str(r.get("Mã CP", "")).upper().strip()
________gv = float(r.get("Giá vào (đ)", 0) or 0)
________sh = int(r.get("Khối lượng", 0) or 0)
________gdt = float(r.get("Giá đóng tay (đ)", 0) or 0)
________if not mc or gv <= 0 or sh <= 0 or gdt > 0 or str(r.get("Vòng đời", "OPEN")) == "CLOSED":
____________continue
________sl = float(r.get("Cắt lỗ (đ)", gv * 0.93) or (gv * 0.93))
________pos_val = gv * sh
________pos_risk = max(gv - sl, 0.0) * sh
________open_risk_vnd += pos_risk
________open_syms.append(mc)
________if get_stock_sector(mc) == sec_target:
____________sector_val_vnd += pos_val
____open_risk_pct = round((open_risk_vnd / nav_safe) * 100.0, 2)
____sector_pct = round((sector_val_vnd / nav_safe) * 100.0, 1)
____already_held = (sym in open_syms)
____flags = list()
____scale_cap = 1.0
____if open_risk_pct >= 6.0:
________flags.append(f"Tổng rủi ro danh mục đang mở cao ({open_risk_pct:.1f}% >= 6.0% NAV) — Hạ quy mô giải ngân mới")
________scale_cap = min(scale_cap, 0.5)
____if sec_target != "Khác" and sector_pct >= 35.0:
________flags.append(f"Tỷ trọng ngành {sec_target} trong danh mục đã đạt {sector_pct:.0f}% NAV — Tránh tập trung quá mức")
________scale_cap = min(scale_cap, 0.5)
____if already_held:
________flags.append(f"Mã {sym} đã có vị thế đang mở trong Sổ cái Tab 3 — Chỉ gia tăng khi có lãi đệm")
____return {"open_risk_pct": open_risk_pct, "sector_pct": sector_pct, "already_held": already_held, "scale_cap": scale_cap, "flags": flags, "open_count": len(open_syms)}
def run_master_simulation(simulation_input: dict) -> dict:
____# Cong kiem soat 9 buoc duy nhat (V10.0.7: Khoa doc lap T2/T3/T10 + RSS 4 trang thai + Nguong thu nghiem WARNING 52% + Chi phi dong bo)
____WARNING_TEST_THRESHOLD = 52.0
____sym = simulation_input.get("symbol", "")
____d_stat = simulation_input.get("data_status", "UNTRUSTED")
____d_ts = simulation_input.get("data_timestamp", None)
____mkt_stat = simulation_input.get("market_status", "DATA_UNAVAILABLE")
____mkt_scale = float(simulation_input.get("market_scale", 0.0))
____mkt_high_vol = bool(simulation_input.get("market_high_vol", False))
____mac_stat = simulation_input.get("macro_status", "DATA_UNAVAILABLE")
____mac_score = int(simulation_input.get("macro_risk_score", -50))
____news_stat = simulation_input.get("news_status", "NEWS_UNAVAILABLE")
____news_score = simulation_input.get("news_risk_score")
____ai_st2 = simulation_input.get("ai_status_t2", "DISABLED")
____ai_st3 = simulation_input.get("ai_status_t3", "DISABLED")
____ai_st10 = simulation_input.get("ai_status_t10", "DISABLED")
____pred = simulation_input.get("prediction", {})
____risk_m = simulation_input.get("risk_metrics", {})
____m_ver = simulation_input.get("model_version", MODEL_VERSION)
____horizon = simulation_input.get("horizon", "T3")
____is_reb = bool(simulation_input.get("is_t3_rebound", False))
____cost_pct = float(simulation_input.get("roundtrip_cost_pct", ROUNDTRIP_COST_PCT))
____sm_tradable = bool(simulation_input.get("sm_tradable", True))
____sm_trading_st = str(simulation_input.get("sm_trading_status", "ACTIVE_TRADABLE"))
____sm_gap_reason = str(simulation_input.get("sm_gap_reason", "NONE"))
____sm_scope_allowed = bool(simulation_input.get("sm_scope_allowed", True))
____rejections, risk_flags = [], []
____if not sm_tradable:
________gap_note = f" | Nguyên nhân: {sm_gap_reason}" if sm_gap_reason and sm_gap_reason != "NONE" else ""
________rejections.append(f"Security Master chưa xác minh điều kiện giao dịch ({sm_trading_st}{gap_note})")
____elif not sm_scope_allowed:
________rejections.append("Phạm vi sàn của mã chưa được Security Master xác minh đủ điều kiện Top Picks (Scope Permission)")
____# Buoc 1 & 2: Kiem tra chat luong & tuoi du lieu
____if d_stat in ["DATA_UNAVAILABLE", "UNTRUSTED"]:
________rejections.append("Dữ liệu lịch sử không đáng tin cậy (DATA_UNAVAILABLE)")
____elif d_stat in ["DATA_WARNING", "DEGRADED"]:
________risk_flags.append("Dữ liệu lịch sử có độ trễ hoặc thiếu trường phụ (DATA_WARNING)")
____# Buoc 3: Kiem tra trang thai thi truong & Bien dong cao (HIGH_VOLATILITY)
____if mkt_stat in ["DATA_UNAVAILABLE", "CRASH"]:
________rejections.append(f"Thị trường chung ở trạng thái {mkt_stat} (Khóa giao dịch)")
____elif mkt_scale <= 0.0 and not is_reb:
________rejections.append(f"Xu hướng thị trường chung xấu ({mkt_stat}, scale = 0%)")
____if mkt_high_vol:
________risk_flags.append("Biến động chỉ số cao (HIGH_VOLATILITY — Giới hạn tối đa 50% NAV)")
____# Buoc 4: Kiem tra Macro Risk (Khoa cung DATA_UNAVAILABLE, khong ngoai le BULL)
____if mac_stat == "DATA_UNAVAILABLE":
________rejections.append("Thiếu dữ liệu vĩ mô trọng yếu (DATA_UNAVAILABLE — Khóa giải ngân)")
____elif (mac_stat == "HIGH_RISK" or mac_score <= -40) and mkt_stat != "BULL":
________rejections.append(f"Rủi ro vĩ mô 3 tầng cao ({mac_stat} | Macro Score: {mac_score:+d}/100)")
____elif mac_stat == "CAUTION" or mac_score < 0 or mac_stat == "HIGH_RISK":
________risk_flags.append(f"Vĩ mô thận trọng (Macro Score: {mac_score:+d}/100 — Giới hạn tối đa 50% NAV)")
____# Buoc 5: Kiem tra News Risk (4 trang thai chuan: NEWS_GOOD / NEWS_CLEAR / NEWS_BAD / NEWS_UNAVAILABLE)
____if news_stat in ["NEWS_BAD", "BAD"] or (news_score is not None and news_score <= -50):
________rejections.append(f"Rủi ro tin tức doanh nghiệp tiêu cực ({news_stat} | Score: {news_score})")
____elif news_stat == "NEWS_UNAVAILABLE":
________risk_flags.append("Không truy cập được nguồn tin doanh nghiệp (NEWS_UNAVAILABLE — Hạ tối đa 50% NAV)")
____elif news_score is not None and news_score < 0:
________risk_flags.append(f"Tin tức doanh nghiệp cần lưu ý (News Score: {news_score:+d}/100)")
____# Buoc 6 & 7: Khoa doc lap 3 chan troi AI (Tuyet doi khong fallback cheo) & Kiem tra R:R
____target_ai_st = ai_st2 if horizon == "T2" else (ai_st3 if horizon == "T3" else ai_st10)
____p2_val = pred.get("p2")
____p3_val = pred.get("p3")
____p10_val = pred.get("p10")
____rr_val = float(risk_m.get("rr_ratio", 0.0))
____if target_ai_st not in ["ACTIVE", "WARNING"]:
________rejections.append(f"Mô hình AI khung {horizon} không khả dụng ({target_ai_st})")
____elif target_ai_st == "WARNING":
________risk_flags.append(f"AI {horizon} ở trạng thái WARNING (Áp dụng ngưỡng thử nghiệm >= {WARNING_TEST_THRESHOLD:.0f}% & giới hạn 50% NAV)")
____if horizon == "T2":
________min_p2 = WARNING_TEST_THRESHOLD if target_ai_st == "WARNING" else 50.0
________if p2_val is None or p2_val < min_p2:
____________rejections.append(f"Xác suất AI T+2 độc lập không đạt ({p2_val if p2_val is not None else 'N/A'}% < {min_p2:.0f}%)")
____elif horizon == "T3":
________min_p3 = WARNING_TEST_THRESHOLD if target_ai_st == "WARNING" else 50.0
________if p3_val is None or p3_val < min_p3:
____________rejections.append(f"Xác suất AI T+3 độc lập không đạt ({p3_val if p3_val is not None else 'N/A'}% < {min_p3:.0f}%)")
____elif horizon == "T10":
________min_p10 = 42.0 if target_ai_st == "WARNING" else 40.0
________if p10_val is None or p10_val < min_p10:
____________rejections.append(f"Xác suất AI T+10 độc lập không đạt ({p10_val if p10_val is not None else 'N/A'}% < {min_p10:.0f}%)")
____if rr_val < 1.3:
________rejections.append(f"Tỷ lệ Lợi nhuận/Rủi ro thấp (R:R {rr_val}:1 < 1.3:1)")
____# Buoc 8: Tong hop kich ban tuong lai & du bao T+2 (Truyen dung horizon & roundtrip_cost_pct)
____sim_mc = simulate_future_scenarios(
________curr_p=float(risk_m.get("curr_p", 0.0)),
________atr_val=float(risk_m.get("atr_val", 0.0)),
________sl_p=float(risk_m.get("sl_p", 0.0)),
________tp_p=float(risk_m.get("tp_p", 0.0)),
________p3=p3_val, p10=p10_val, p2=p2_val,
________horizon=horizon, roundtrip_cost_pct=cost_pct
____)
____if sim_mc["uncertainty"] == "HIGH":
________risk_flags.append("Độ biến động tương lai cao (Uncertainty: HIGH)")
____# Buoc 9: Quyet dinh cuoi cung & ty trong von (Chuan 4 trang thai V10.0.7 + Decision Trace)
____if d_stat in ["DATA_UNAVAILABLE", "UNTRUSTED"] or mkt_stat == "DATA_UNAVAILABLE" or mac_stat == "DATA_UNAVAILABLE":
________status = "DATA_UNAVAILABLE"
________scale = 0.0
________scenario = "NEUTRAL"
________decision_reason = "DATA_UNAVAILABLE: " + (" | ".join(rejections) if rejections else "Thiếu dữ liệu lõi")
____elif rejections:
________status = "REJECTED"
________scale = 0.0
________scenario = "BEARISH" if mkt_stat in ["BEAR", "CRASH"] else "NEUTRAL"
________decision_reason = "REJECTED: " + " | ".join(rejections)
____else:
________scale = 0.25 if (mkt_scale <= 0.0 and is_reb) else mkt_scale
________if mac_stat in ["CAUTION", "HIGH_RISK"] or mkt_high_vol or news_stat == "NEWS_UNAVAILABLE":
____________scale = min(scale, 0.5)
________if target_ai_st == "WARNING" or d_stat in ["DATA_WARNING", "DEGRADED"]:
____________scale = min(scale, 0.5)
________port_risk = simulation_input.get("portfolio_risk")
________if isinstance(port_risk, dict):
____________scale = min(scale, float(port_risk.get("scale_cap", 1.0)))
____________for pf in port_risk.get("flags", list()):
________________if pf not in risk_flags:
____________________risk_flags.append(pf)
________status = "APPROVED" if (scale >= 1.0 and not risk_flags) else "WARNING"
________scenario = "BULLISH" if (sim_mc["tp_first_prob"] >= 45.0 and sim_mc["expected_ret_10d"] > 0) else "NEUTRAL"
________if status == "APPROVED":
____________decision_reason = f"APPROVED (100% NAV): Đạt chuẩn Gate, Thị trường {mkt_stat}, R:R {rr_val}:1"
________else:
____________decision_reason = f"WARNING ({int(scale*100)}% NAV): " + (" | ".join(risk_flags) if risk_flags else f"Hạ tỷ trọng theo {mkt_stat}")
____return {
________"symbol": sym,
________"status": status,
________"scale": scale,
________"scenario": scenario,
________"horizon": horizon,
________"probabilities": {"p2": p2_val, "p3": p3_val, "p10": p10_val, "tp_first": sim_mc["tp_first_prob"], "sl_first": sim_mc["sl_first_prob"], "mc_prob_up_t2": sim_mc["mc_prob_up_t2"] if horizon == "T2" else None, "mc_prob_loss_t2": sim_mc["mc_prob_loss_t2"] if horizon == "T2" else None},
________"expected_return": sim_mc["expected_ret_10d"],
________"expected_ret_t2": sim_mc["expected_ret_t2"] if horizon == "T2" else None,
________"risk_range_t2": sim_mc["risk_range_t2"] if horizon == "T2" else None,
________"scen_probs": sim_mc["scen_probs"],
________"uncertainty": sim_mc["uncertainty"],
________"mc_paths": sim_mc,
________"risk_flags": risk_flags,
________"rejection_reasons": rejections,
________"decision_reason": decision_reason,
________"roundtrip_cost_pct": cost_pct,
________"gate_version": "GATE_V10.0.7",
________"model_version": m_ver,
________"data_timestamp": d_ts
____}
def find_historical_analogs(df_clean: pd.DataFrame, exchange: str = "HOSE", top_k: int = 8, roundtrip_cost_pct: float = 0.60) -> dict:
____# Tim cac phien trong qua khu (2 nam) tren chinh ma nay co trang thai ky thuat tuong tu phien hien tai
____if len(df_clean) < 60:
________return {"rows": [], "win_3d": 0.0, "avg_3d": 0.0, "win_10d": 0.0, "avg_10d": 0.0, "count": 0}
____df_m = _prepare_ai_feature_df(df_clean, exchange=exchange).copy()
____df_m['Ret_3D_Net'] = ((df_m['close'].shift(-3) - df_m['close']) / df_m['close']) * 100.0 - float(roundtrip_cost_pct)
____df_m['Ret_10D_Net'] = ((df_m['close'].shift(-10) - df_m['close']) / df_m['close']) * 100.0 - float(roundtrip_cost_pct)
____hist = df_m.iloc[:-11].dropna(subset=['Dist_MA20_Pct', 'RSI', 'Vol_Ratio', 'ST_Dir', 'Ret_3D_Net', 'Ret_10D_Net']).copy()
____if hist.empty:
________return {"rows": [], "win_3d": 0.0, "avg_3d": 0.0, "win_10d": 0.0, "avg_10d": 0.0, "count": 0}
____cur = df_m.iloc[-1]
____c_st = int(cur['ST_Dir'])
____c_dist = float(cur['Dist_MA20_Pct'])
____c_rsi = float(cur['RSI'])
____c_vol = float(cur['Vol_Ratio'])
____# Tinh khoang cach chuan hoa giua phien hien tai va tung phien qua khu cung xu huong SuperTrend
____same_trend = hist[hist['ST_Dir'] == c_st].copy()
____if len(same_trend) < 5:
________same_trend = hist.copy()
____same_trend['sim_dist'] = (
________((same_trend['Dist_MA20_Pct'] - c_dist).abs() / 3.0) +
________((same_trend['RSI'] - c_rsi).abs() / 12.0) +
________((same_trend['Vol_Ratio'] - c_vol).abs() / 50.0)
____)
____analogs = same_trend.sort_values('sim_dist').head(top_k).sort_values('time', ascending=False)
____rows = []
____for _, r in analogs.iterrows():
________r3 = float(r['Ret_3D_Net'])
________r10 = float(r['Ret_10D_Net'])
________rows.append({
____________"Ngày xuất hiện": str(r['time']),
____________"Giá lúc đó": f"{float(r['close']):,.0f} đ",
____________"Cách MA20": f"{float(r['Dist_MA20_Pct']):+.1f}%",
____________"RSI / Vol": f"RSI {float(r['RSI']):.0f} | Vol {float(r['Vol_Ratio']):.0f}%",
____________"Sau 3 phiên (T+3)": f"{r3:+.2f}%",
____________"Sau 10 phiên (T+10)": f"{r10:+.2f}%",
____________"Diễn biến thực tế": "🟢 Tăng tốt" if (r3 >= 2.0 or r10 >= 5.0) else ("🔴 Giảm thêm" if (r3 <= -2.0 and r10 <= -3.0) else "🟡 Đi ngang / Phân hóa")
________})
____w3 = round(float((analogs['Ret_3D_Net'] > 0).mean() * 100.0), 1)
____a3 = round(float(analogs['Ret_3D_Net'].mean()), 2)
____w10 = round(float((analogs['Ret_10D_Net'] > 0).mean() * 100.0), 1)
____a10 = round(float(analogs['Ret_10D_Net'].mean()), 2)
____return {"rows": rows, "win_3d": w3, "avg_3d": a3, "win_10d": w10, "avg_10d": a10, "count": len(analogs)}
def analyze_one_stock(symbol: str, days_history: int, nav_von: float, risk_pct: float, iboard_data: dict = None, macro_info: dict = None):
____if macro_info is None:
________macro_info = get_global_macro_regime()
____sm_chk = get_security_master(symbol)
____if sm_chk["Asset_Type"] != "STOCK" or sm_chk["Exchange"] == "UNKNOWN" or sm_chk["Trading_Status"] in ("OFFICIAL_HALTED", "HALTED_OR_DELISTED"):
________st.error(f"⛔ Từ chối phân tích {symbol}: Loại `{sm_chk['Asset_Type']}` | Sàn `{sm_chk['Exchange']}` | Niêm yết `{sm_chk['Listing_Status']}` | Giao dịch `{sm_chk['Trading_Status']}` (Nguồn: `{sm_chk['Source']}` | Cập nhật: `{sm_chk['Last_Updated']}`).")
________return
____chk_data = get_stock_data_checked(symbol, days=days_history, min_bars=120)
____if not chk_data["df"].empty and int((chk_data["df"]['volume'].tail(5) <= 0).sum()) >= 3:
________sm_chk["Trading_Status"] = "ILLIQUID_ZERO_VOL"
________sm_chk["is_tradable"] = False
____if not sm_chk["is_tradable"]:
________st.warning(f"⚠️ **Chế độ Tham Khảo Fail-Closed (`{sm_chk['Trading_Status']}` | Nguồn: `{sm_chk['Source']}` | Cập nhật: `{sm_chk['Last_Updated']}`):** Mã **{symbol}** chưa đủ điều kiện xác minh giao dịch bình thường (`Listing_Status: {sm_chk['Listing_Status']}`). Hiển thị dữ liệu tham khảo nhưng **khóa giải ngân mới (0 CP)**.")
____df = chk_data["df"]
____if chk_data["status"] in ["DATA_UNAVAILABLE", "UNTRUSTED"] or df.empty:
________st.error(f"⛔ Từ chối phân tích {symbol}: {chk_data['reason']}")
________return
____df, rt_info = merge_realtime_iboard(df, symbol, iboard_data)
____df = add_technical_indicators(df)
____df_clean = df.dropna().copy()
____if len(df_clean) < 45:
________st.error(f"Dữ liệu sau khi tính chỉ báo quá ít cho mã {symbol}.")
________return
____fund_info = get_fundamental_ratios(symbol)
____exchange = fund_info["exchange"]
____capm = calculate_capm_metrics(df_clean, exchange=exchange)
____beta_val = capm["beta"]
____vn_regime = get_vnindex_regime(exchange)
____current_price = float(df_clean['close'].iloc[-1])
____ai_res = predict_global_ai_probs(df_clean, exchange=exchange, roundtrip_cost_pct=ROUNDTRIP_COST_PCT)
____ai_prob_t3 = ai_res["p3"] if ai_res["p3"] is not None else 0.0
____ai_prob_t10 = ai_res["p10"] if ai_res["p10"] is not None else 0.0
____ai_is_reliable, ai_lbl = ai_res["ok3"], f"{ai_res['lbl3']} | {ai_res['lbl10']}"
____ai_pseudo_pct = 1.5 if (ai_is_reliable and ai_prob_t3 >= 65.0) else (0.6 if (ai_is_reliable and ai_prob_t3 >= 55.0) else 0.0)
____sig = evaluate_stock_signals(df_clean, ai_pct_change=ai_pseudo_pct, ai_is_reliable=ai_is_reliable, fund_info=fund_info, rt_info=rt_info, beta_val=beta_val, market_regime=vn_regime["status"], ai_prob_t3=ai_prob_t3, rs_20d=capm["rs_20d"], ai_prob_t10=ai_prob_t10)
____bt = run_strategy_backtest(df_clean, mkt_ret_150=vn_regime["mkt_ret"], beta_val=beta_val, exchange=exchange, lookback_bars=500)
____news_info = get_stock_news_sentiment(symbol)
____gia_cat_lo, gia_chot_loi = sig["cat_lo"], sig["chot_loi"]
____is_buy_sig = any(k in sig["trang_thai"] for k in ["BÙNG NỔ", "MUA ĐẸP", "SĂN NHỊP HỒI"])
____sim_res = run_master_simulation({
________"symbol": symbol,
________"sm_tradable": sm_chk["is_tradable"],
________"sm_trading_status": sm_chk["Trading_Status"],
________"sm_gap_reason": sm_chk.get("Gap_Reason", "NONE"),
________"data_status": chk_data["status"],
________"data_timestamp": str(df_clean['time'].iloc[-1]),
________"market_status": vn_regime["status"],
________"market_scale": vn_regime["scale"],
________"market_high_vol": vn_regime.get("high_vol", False),
________"macro_status": macro_info["risk_level"],
________"macro_risk_score": macro_info.get("macro_risk_score", 0),
________"news_status": news_info["status"],
________"news_risk_score": news_info.get("news_risk_score", 0),
________"ai_status_t3": ai_res.get("status3", "DISABLED"),
________"ai_status_t10": ai_res.get("status10", "DISABLED"),
________"prediction": {"p3": ai_res["p3"], "p10": ai_res["p10"]},
________"risk_metrics": {"curr_p": current_price, "atr_val": float(df_clean['ATR'].iloc[-1]), "sl_p": gia_cat_lo, "tp_p": gia_chot_loi, "rr_ratio": sig["rr_ratio"]},
________"horizon": "T3",
________"is_t3_rebound": sig.get("is_t3_rebound", False),
________"portfolio_risk": evaluate_portfolio_risk(symbol, nav_von),
________"model_version": MODEL_VERSION
____})
____effective_nav = nav_von * (sim_res["scale"] if (is_buy_sig and sm_chk["is_tradable"]) else 0.0)
____recommended_shares = min((int((effective_nav * (risk_pct / 100.0)) / max(current_price - gia_cat_lo, 10.0)) // 100) * 100, (int(effective_nav / current_price) // 100) * 100) if effective_nav > 0 else 0
____st.divider()
____m1, m2, m3, m4, m5, m6 = st.columns(6)
____m1.metric(f"Giá hiện tại ({exchange})", f"{current_price:,.0f} đ", f"Vol: {float(df_clean['Vol_Ratio'].iloc[-1]):.0f}% | TB: {sig['avg_val_20_bil']} tỷ")
____sepa_lbl = ("✅ SEPA S2" + (" + VCP" if sig["is_vcp"] else "")) if sig["is_sepa_stage2"] else ("🎯 VCP" if sig["is_vcp"] else ("⚓ TẠO NỀN ĐÁY" if sig.get("is_bottom_base") else "⚠️ Chưa đạt SEPA"))
____m2.metric("Alpha Score & SEPA/VCP", f"{sig['alpha_score']} / 100 đ", sepa_lbl, delta_color="off")
____m3.metric(f"ST ({'🟢 XANH' if sig['st_dir']==1 else '🔴 ĐỎ'}) & ADX", f"ADX: {sig['adx']:.1f}", f"+DI: {sig['plus_di']:.1f} | -DI: {sig['minus_di']:.1f}", delta_color="off")
____nn_src_lbl = f"NN ({rt_info.get('source','RT')}): {rt_info['nn_net']/1000:+,.0f}k" if rt_info else "Chưa có DL RT"
____m4.metric("Tỷ lệ R:R & Khối ngoại", f"{sig['rr_ratio']} : 1", nn_src_lbl, delta_color="off")
____m5.metric(f"Cơ bản & Beta ({capm.get('idx_sym','VNINDEX')})", f"ROE: {fund_info['roe']}% | P/E: {fund_info['pe']}", f"Beta: {beta_val} | RS20: {capm['rs_20d']:+.1f}%", delta_color="off")
____ai_val_disp = f"{ai_res['p3']:.1f}%" if ai_res["p3"] is not None else ai_res.get("status3", "DISABLED")
____brier_disp = ai_res.get("brier3") if ai_res.get("brier3") is not None else "N/A"
____prec_disp = f"{ai_res.get('prec3')}%" if ai_res.get("prec3") is not None else "N/A"
____m6.metric(f"AI ({ai_res.get('status3','DISABLED')} | Brier {brier_disp})", f"Ước lượng: {ai_val_disp}", f"{ai_lbl} | Prec: {prec_disp}", delta_color="off")
____if is_buy_sig and sim_res["status"] in ["REJECTED", "DATA_UNAVAILABLE"]:
________final_headline = f"⛔ {sim_res['status']} (KHÓA MUA) — Mẫu hình gốc: {sig['trang_thai']}"
____elif is_buy_sig and sim_res["status"] == "WARNING":
________final_headline = f"⚠️ WARNING (GIẢM VỐN {int(sim_res['scale']*100)}%) — {sig['trang_thai']}"
____else:
________final_headline = sig['trang_thai']
____st.subheader(f"🤖 Kết Luận Đồng Nhất: {final_headline}")
____st.caption(f"Chi tiết phân tích: {sig['ly_do']}")
____mc_p = sim_res["mc_paths"]
____with st.expander(f"🔮 MÔ PHỎNG 1.000 KỊCH BẢN GIÁ TƯƠNG LAI (10 PHIÊN) — Kịch bản: {sim_res['scenario']} | Kỳ vọng: {sim_res['expected_return']:+.2f}% | Bất định: {sim_res['uncertainty']}", expanded=True):
________sc1, sc2, sc3, sc4 = st.columns(4)
________sc1.metric("Xác suất Chạm Chốt Lời trước", f"{mc_p['tp_first_prob']}%", f"Mục tiêu: {gia_chot_loi:,.0f} đ", delta_color="off")
________sc2.metric("Xác suất Chạm Cắt Lỗ trước", f"{mc_p['sl_first_prob']}%", f"Cắt lỗ: {gia_cat_lo:,.0f} đ", delta_color="off")
________sc3.metric("Kịch bản Trung vị (T+10)", f"{mc_p['paths_p50'][-1]:,.0f} đ", f"Lạc quan (P90): {mc_p['paths_p90'][-1]:,.0f} đ", delta_color="off")
________sc4.metric("Kịch bản Rủi ro (P10)", f"{mc_p['paths_p10'][-1]:,.0f} đ", f"Phiên DL: {sim_res['data_timestamp']} | {sim_res['model_version']}", delta_color="off")
________if mc_p["paths_p50"]:
____________x_days = [f"T+{i}" for i in range(0, len(mc_p["paths_p50"]) + 1)]
____________y_p90 = [current_price] + mc_p["paths_p90"]
____________y_p50 = [current_price] + mc_p["paths_p50"]
____________y_p10 = [current_price] + mc_p["paths_p10"]
____________fig_mc = go.Figure()
____________fig_mc.add_trace(go.Scatter(x=x_days, y=y_p90, line=dict(color='rgba(0, 160, 80, 0.7)', width=1.5, dash='dot'), name='Vùng Lạc quan (P90)'))
____________fig_mc.add_trace(go.Scatter(x=x_days, y=y_p10, line=dict(color='rgba(220, 50, 50, 0.7)', width=1.5, dash='dot'), fill='tonexty', fillcolor='rgba(100, 180, 255, 0.14)', name='Vùng Rủi ro (10%)'))
____________fig_mc.add_trace(go.Scatter(x=x_days, y=y_p50, line=dict(color='#1f77b4', width=2.5), name='Kịch bản Trung vị (50%)'))
____________fig_mc.add_hline(y=gia_chot_loi, line_dash="dash", line_color="green", annotation_text=f"Chốt lời {gia_chot_loi:,.0f}đ")
____________fig_mc.add_hline(y=gia_cat_lo, line_dash="dash", line_color="red", annotation_text=f"Cắt lỗ {gia_cat_lo:,.0f}đ")
____________fig_mc.update_layout(height=260, margin=dict(l=10, r=10, t=25, b=10), hovermode='x unified', title=f"Biểu đồ quạt dự báo 10 phiên tới ({symbol}) — Macro Score: {macro_info.get('macro_risk_score', 0):+d}/100 | News Score: {news_info.get('news_risk_score', 0):+d}/100")
____________st.plotly_chart(fig_mc, use_container_width=True)
________if sim_res["rejection_reasons"]:
____________st.warning("🚫 **Lý do Master Simulation Engine từ chối mở lệnh:** " + " • ".join(sim_res["rejection_reasons"]))
________if sim_res["risk_flags"]:
____________st.info("⚠️ **Lưu ý quản trị rủi ro (Risk Flags):** " + " • ".join(sim_res["risk_flags"]))
____analog_res = find_historical_analogs(df_clean, exchange=exchange, top_k=8, roundtrip_cost_pct=ROUNDTRIP_COST_PCT)
____if analog_res["count"] > 0:
________with st.expander(f"🕰️ LỊCH SỬ {analog_res['count']} LẦN XUẤT HIỆN TÍN HIỆU TƯƠNG TỰ TRÊN MÃ {symbol} — T+3 Thắng: {analog_res['win_3d']}% (TB {analog_res['avg_3d']:+.2f}%) | T+10 Thắng: {analog_res['win_10d']}% (TB {analog_res['avg_10d']:+.2f}%)", expanded=True):
____________st.dataframe(pd.DataFrame(analog_res["rows"]), use_container_width=True, hide_index=True)
____if news_info["status"] == "NEWS_BAD":
________st.error(f"🚨 CẢNH BÁO TIN XẤU DOANH NGHIỆP ({symbol}): Phát hiện tin tức bất lợi trong 5 ngày qua — Tự động khóa điểm mua mới!")
____if news_info["headlines"]:
________with st.expander(f"📰 Tin tức mới nhất liên quan đến {symbol} ({len(news_info['headlines'])} tin)", expanded=(news_info["status"] == "NEWS_BAD")):
____________for hl in news_info["headlines"]:
________________st.write(hl)
____st.markdown("#### 🎯 Kế hoạch giao dịch, Bước giá chuẩn KRX & Phân bổ vốn (Position Sizing):")
____p1, p2, p3, p4 = st.columns(4)
____p1.info(f"Vùng mua hợp lý:\n\n**{sig['ma20']:,.0f} đ – {round_vn_tick(sig['ma20']*1.035, exchange):,.0f} đ**")
____p2.success(f"Mục tiêu Chốt lời:\n\n**{gia_chot_loi:,.0f} đ ({((gia_chot_loi-current_price)/current_price)*100:+.1f}%)**")
____p3.error(f"Mốc Cắt lỗ chuẩn:\n\n**Thủng {gia_cat_lo:,.0f} đ ({((gia_cat_lo-current_price)/current_price)*100:+.1f}%)**")
____p4.warning(f"Khối lượng đi vốn ({risk_pct}% rủi ro):\n\n{recommended_shares:,} CP (~{(recommended_shares*current_price)/1e6:,.1f} triệu đ)")
____if effective_nav == 0:
________block_why = " • ".join(sim_res["rejection_reasons"]) if sim_res["rejection_reasons"] else f"Chưa kích hoạt tín hiệu mua mới ({sig['trang_thai']})"
________st.error(f"🚨 MASTER GATE (0 CP): Không giải ngân mới — {block_why}")
____st.markdown(f"#### 📊 AI Kiểm Chứng & Backtest Bảo Thủ {bt.get('bars_used', 500)} Phiên (Ưu tiên SL trước TP • Phí/Thuế 0.60% • Chặn mua trần {bt.get('blocked_ceil', 0)} lần • Trễ thoát sàn {bt.get('locked_floor', 0)} phiên):")
____b1, b2, b3, b4, b5, b6 = st.columns(6)
____b1.metric("Số lệnh / Win Rate", f"{bt['total_trades']} lệnh", f"Thắng: {bt['win_rate']:.1f}% | Giữ TB {bt['avg_hold_days']}P", delta_color="off")
____b2.metric(f"Lợi nhuận ròng {bt.get('bars_used', 500)}P", f"{bt['net_profit']:+.2f}%", f"Alpha: {bt['alpha']:+.2f}%")
____b3.metric("Sharpe / Sortino", f"{bt['sharpe']} / {bt['sortino']}", delta_color="off")
____b4.metric("Profit Factor", f"{bt['profit_factor']:.2f}", delta_color="off")
____b5.metric("Recovery Factor", f"{bt['recovery']:.2f}", delta_color="off")
____b6.metric("Max Drawdown", f"{bt['max_dd']:.2f}%", delta_color="inverse")
____ngay_moi_nhat = df_clean['time'].iloc[-1]
____st.subheader(f"📈 Biểu đồ kỹ thuật 3 tầng {symbol} — Giá, Khối lượng & RSI + MACD (Đến ngày: {ngay_moi_nhat})")
____df_plot = df_clean.tail(100).copy().reset_index(drop=True)
____fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.5, 0.2, 0.3], specs=[[{"secondary_y": False}], [{"secondary_y": False}], [{"secondary_y": True}]], subplot_titles=("Giá nến, MA20, MA200 & SuperTrend", "Khối lượng giao dịch (Volume)", "Động lượng RSI (14) & MACD"))
____fig.add_trace(go.Candlestick(x=df_plot['time'], open=df_plot['open'], high=df_plot['high'], low=df_plot['low'], close=df_plot['close'], name='Giá'), row=1, col=1)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['MA20'], line=dict(color='orange', width=1.5), name='MA20'), row=1, col=1)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['MA200'], line=dict(color='purple', width=1.5), name='MA200'), row=1, col=1)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=np.where(df_plot['ST_Dir']==1, df_plot['SuperTrend'], np.nan), line=dict(color='green', width=2), name='ST Tăng'), row=1, col=1)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=np.where(df_plot['ST_Dir']==-1, df_plot['SuperTrend'], np.nan), line=dict(color='red', width=2), name='ST Giảm'), row=1, col=1)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['Senkou_A'], line=dict(color='rgba(0, 180, 0, 0.35)', width=1), name='Mây Senkou A'), row=1, col=1)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['Senkou_B'], line=dict(color='rgba(220, 0, 0, 0.35)', width=1), fill='tonexty', fillcolor='rgba(150, 200, 150, 0.18)', name='Mây Ichimoku'), row=1, col=1)
____fig.add_trace(go.Bar(x=df_plot['time'], y=df_plot['volume'], name='Volume'), row=2, col=1)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['MACD'], line=dict(color='blue'), name='MACD'), row=3, col=1, secondary_y=False)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['Signal_Line'], line=dict(color='orange'), name='Signal'), row=3, col=1, secondary_y=False)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['RSI'], line=dict(color='purple'), name='RSI'), row=3, col=1, secondary_y=True)
____fig.update_xaxes(type='category', tickangle=-45, nticks=30)
____fig.update_layout(xaxis_rangeslider_visible=False, height=600, hovermode='x unified')
____st.plotly_chart(fig, use_container_width=True)
def quick_ai_next_session(df_clean: pd.DataFrame, exchange: str = "HOSE", roundtrip_cost_pct: float = 0.60) -> dict:
____return predict_global_ai_probs(df_clean, exchange=exchange, roundtrip_cost_pct=roundtrip_cost_pct)
def scan_single_stock(ma: str, min_liq_bil: float = 10.0, iboard_data: dict = None, market_regime: str = "BULL", roundtrip_cost_pct: float = 0.60):
____ohlcv_ready = False
____try:
________sm_m = get_security_master(ma)
________if sm_m.get("Asset_Type") != "STOCK" or sm_m.get("Trading_Status") in ("OFFICIAL_HALTED", "HALTED_OR_DELISTED"):
____________return {"__sec_bucket__": "Excluded_Non_Tradable", "__sym__": ma, "__reason__": f"{sm_m.get('Asset_Type')}/{sm_m.get('Trading_Status')}"}
________chk_m = get_stock_data_checked(ma, days=400, min_bars=60)
________df_ma = chk_m["df"]
________if df_ma.empty:
____________return {"__sec_bucket__": "API_Error", "__sym__": ma, "__reason__": chk_m.get("reason", "EMPTY_DATA")}
________if chk_m["status"] in ["DATA_UNAVAILABLE", "UNTRUSTED"] or len(df_ma) < 60:
____________return {"__sec_bucket__": "Insufficient_Bars", "__sym__": ma, "__reason__": chk_m.get("reason", f"bars={len(df_ma)}<60")}
________if int((df_ma['volume'].tail(5) <= 0).sum()) >= 3:
____________sm_m["Trading_Status"] = "ILLIQUID_ZERO_VOL"
____________sm_m["is_tradable"] = False
________df_ma, rt_info = merge_realtime_iboard(df_ma, ma, iboard_data)
________df_ma = add_technical_indicators(df_ma).dropna()
________if len(df_ma) < 45:
____________return {"__sec_bucket__": "Insufficient_Bars", "__sym__": ma, "__reason__": f"valid_indicator_bars={len(df_ma)}<45"}
________ohlcv_ready = True
________fund_info = get_fundamental_ratios(ma)
________exchange = fund_info["exchange"]
________capm = calculate_capm_metrics(df_ma, exchange=exchange, symbol=ma)
________last, prev = df_ma.iloc[-1], df_ma.iloc[-2]
________curr_p, prev_p = float(last['close']), float(prev['close'])
________bt = run_strategy_backtest(df_ma, beta_val=capm["beta"], exchange=exchange, lookback_bars=500)
________ai_res = quick_ai_next_session(df_ma, exchange=exchange, roundtrip_cost_pct=roundtrip_cost_pct)
________ai_prob_t2 = ai_res["p2"] if ai_res["p2"] is not None else 0.0
________ai_prob_t3 = ai_res["p3"] if ai_res["p3"] is not None else 0.0
________ai_prob_t10 = ai_res["p10"] if ai_res["p10"] is not None else 0.0
________ai_ok, ai_lbl = ai_res["ok3"], f"{ai_res['lbl3']} | {ai_res['lbl10']}"
________ai_pseudo_pct = 1.5 if (ai_ok and ai_prob_t3 >= 65.0) else (0.6 if (ai_ok and ai_prob_t3 >= 55.0) else 0.0)
________is_bt_good = (bt['net_profit'] >= -2.0) and (bt['win_rate'] >= 33.0 and bt['total_trades'] > 0)
________nn_net_val = float(rt_info["nn_net"]) if rt_info else get_foreign_flow_api(ma)
________nn_k = nn_net_val / 1000.0
________src_tag = rt_info.get("source", "RT") if rt_info else "API"
________nn_txt = f"🟢 +{nn_k:,.0f}k ({src_tag})" if nn_k >= 30 else (f"🔴 {nn_k:,.0f}k ({src_tag})" if nn_k <= -30 else f"⚪ {nn_k:+.0f}k ({src_tag})")
________rt_merged = rt_info if rt_info else {"nn_net": nn_net_val, "bid_ask_ratio": 1.0, "volume": 0.0}
________sig = evaluate_stock_signals(df_ma, ai_pct_change=ai_pseudo_pct, ai_is_reliable=ai_ok, fund_info=fund_info, min_liq_bil=min_liq_bil, rt_info=rt_merged, beta_val=capm["beta"], market_regime=market_regime, ai_prob_t3=ai_prob_t3, rs_20d=capm["rs_20d"], ai_prob_t10=ai_prob_t10)
________# Tinh chuoi phien tang gia lien tiep (Win_Streak) tinh den phien moi nhat
________win_streak = 0
________for k_i in range(len(df_ma) - 1, 0, -1):
____________if float(df_ma['close'].iloc[k_i]) > float(df_ma['close'].iloc[k_i - 1]):
________________win_streak += 1
____________else:
________________break
________if win_streak >= 1:
____________start_idx_st = max(len(df_ma) - win_streak, 1)
____________base_p_st = float(df_ma['close'].iloc[start_idx_st - 1])
____________streak_gain = round(((curr_p - base_p_st) / max(base_p_st, 1.0)) * 100.0, 2)
____________d_start_st = "/".join(str(df_ma['time'].iloc[start_idx_st]).split("-")[1:][::-1])
____________d_end_st = "/".join(str(df_ma['time'].iloc[-1]).split("-")[1:][::-1])
____________streak_range = f"{d_start_st} → {d_end_st}"
____________streak_lbl = f"🔥 {win_streak}P ({streak_range} | {streak_gain:+.1f}%)" if win_streak >= 3 else f"{win_streak}P ({streak_gain:+.1f}%)"
________else:
____________streak_gain = 0.0
____________streak_range = "-"
____________streak_lbl = "0P"
________p_2d_ago = float(df_ma['close'].iloc[-3]) if len(df_ma) >= 3 else prev_p
________ret_2d = round(((curr_p - p_2d_ago) / max(p_2d_ago, 1.0)) * 100.0, 2)
________# Tinh Mom_Quality (0-100d chuan hoa tung bien, kep bien 0-100, gan co MISSING_MOM_INPUT neu thieu)
________cpos_raw = last.get('Close_Pos')
________cmf_raw = last.get('CMF_20')
________volr_raw = last.get('Vol_Ratio')
________rs5_raw = ((curr_p / max(float(df_ma['close'].iloc[-6]), 1.0) - 1.0) * 100.0) if len(df_ma) >= 6 else None
________lim_p = 0.07 if exchange == "HOSE" else (0.10 if exchange == "HNX" else 0.15)
________ceil_p_m = round_vn_tick(prev_p * (1.0 + lim_p), exchange)
________ceil_buf_pct = ((ceil_p_m - curr_p) / max(prev_p, 1.0)) * 100.0 if prev_p > 0 else None
________mom_missing = any(v is None or pd.isna(v) for v in (cpos_raw, cmf_raw, volr_raw, rs5_raw, ceil_buf_pct))
________if mom_missing:
____________mom_quality = 0.0
____________mom_flag = "MISSING_MOM_INPUT"
________else:
____________s_cpos = float(np.clip(float(cpos_raw) * 100.0, 0.0, 100.0))
____________s_cmf = float(np.clip(((float(cmf_raw) + 0.25) / 0.50) * 100.0, 0.0, 100.0))
____________s_rs5 = float(np.clip(((float(rs5_raw) + 5.0) / 13.0) * 100.0, 0.0, 100.0))
____________s_vol = float(np.clip(((float(volr_raw) - 60.0) / 140.0) * 100.0, 0.0, 100.0))
____________s_ceil = float(np.clip(30.0 + (float(ceil_buf_pct) / 5.0) * 70.0, 30.0, 100.0))
____________mom_quality = round(0.25 * s_cpos + 0.25 * s_cmf + 0.25 * s_rs5 + 0.15 * s_vol + 0.10 * s_ceil, 1)
____________mom_flag = "OK"
________sepa_vcp_lbl = ("✅ SEPA" + ("+VCP" if sig["is_vcp"] else "")) if sig["is_sepa_stage2"] else ("🎯 VCP" if sig["is_vcp"] else ("⚓ TẠO NỀN ĐÁY" if sig.get("is_bottom_base") else "➖ Chưa"))
________return {
____________"__sec_bucket__": "Valid_OHLCV_Symbols",
____________"Mã CP": ma, "Ngành": get_stock_sector(ma), "Sàn": exchange,
____________"Ret_2D": ret_2d, "Biến động 2P": f"{ret_2d:+.2f}%",
____________"Mom_Quality": mom_quality, "Mom_Flag": mom_flag,
____________"Win_Streak": win_streak, "Streak_Gain": streak_gain, "Streak_Range": streak_range, "Chuỗi tăng": streak_lbl,
____________"SM_Tradable": bool(sm_m.get("is_tradable", False)), "SM_Trading_Status": sm_m.get("Trading_Status", "DATA_GAP_UNVERIFIED"), "SM_Gap_Reason": sm_m.get("Gap_Reason", "NONE"), "SM_Source": sm_m.get("Source", "STATIC_PARTIAL_FALLBACK"), "SM_Verification_Level": sm_m.get("Verification_Level", "PARTIAL_VERIFICATION"),
____________"Xác minh SM": f"✅ {sm_m.get('Verification_Level', 'VERIFIED_TRADING')}" if sm_m.get("is_tradable", False) else f"⚠️ {sm_m.get('Verification_Level', 'PARTIAL_VERIFICATION')} ({sm_m.get('Gap_Reason', 'UNVERIFIED')})",
____________"Data_Status": chk_m["status"], "Data_Score": chk_m.get("data_score", 0), "Data_Timestamp": str(df_ma['time'].iloc[-1]),
____________"AI_Status_T2": ai_res.get("status2", "DISABLED"), "AI_Status_T3": ai_res.get("status3", "DISABLED"), "AI_Status_T10": ai_res.get("status10", "DISABLED"),
____________"Alpha (100đ)": sig["alpha_score"], "Score_Short": sig["score_short"], "Score_Swing": sig["score_swing"],
____________"AI_Prob_T2": ai_prob_t2, "AI_Prob_T3": ai_prob_t3, "AI_Prob_T10": ai_prob_t10, "AI_OK": ai_ok, "ROE": fund_info.get("roe"),
____________"Giá hiện tại (đ)": round(curr_p, 0), "Day_Chg": ((curr_p - prev_p)/prev_p)*100,
____________"Vùng mua (đ)": f"{sig['ma20']:,.0f}–{round_vn_tick(sig['ma20']*1.035, exchange):,.0f}",
____________"Max_Buy_Short": round_vn_tick(sig['ma20']*1.035, exchange),
____________"Cắt lỗ (đ)": round(sig["cat_lo"], 0), "Chốt lời (đ)": round(sig["chot_loi"], 0),
____________"SL_Swing": round(sig["sl_swing"], 0), "TP_Swing": round(sig["tp_swing"], 0),
____________"Tỷ lệ R:R": f"{sig['rr_ratio']} : 1", "Khối ngoại (NN)": nn_txt, "NN_Net_K": nn_k,
____________"SEPA / VCP": sepa_vcp_lbl, "Is_SEPA": sig["is_sepa_stage2"],
____________"SuperTrend": "🟢 Xanh" if sig["st_dir"] == 1 else "🔴 Đỏ",
____________"ADX (+DI/-DI)": f"{sig['adx']:.0f} ({sig['plus_di']:.0f}/{sig['minus_di']:.0f})",
____________"Z-Score": sig["z_score"], "VSA / Nến": sig["vsa_pattern"], "Radar Đội Lái": sig["radar_label"], "RS (20P)": f"{capm['rs_20d']:+.1f}%",
____________"AI Xác suất T+3": ai_lbl, "Is_BT_Good": is_bt_good, "Is_Liquid": sig["is_liquid"],
____________"GTGD TB20 (Tỷ)": sig["avg_val_20_bil"], "Vol (%)": f"{float(last['Vol_Ratio']):.0f}%", "Vol_Num": float(last['volume']),
____________"Avg_Hold": bt["avg_hold_days"], "ATR_Val": round(float(last['ATR']), 0),
____________"Điểm Số": int(sig['buy_score']), "Khuyến nghị": sig["trang_thai"], "Phân tích & Lý do chi tiết": sig["ly_do"]
________}
____except Exception as e:
________bucket_err = "Analysis_Pipeline_Error" if ohlcv_ready else "API_Error"
________return {"__sec_bucket__": bucket_err, "__sym__": ma, "__err__": f"{ma}: {type(e).__name__} - {str(e)}"}
@st.cache_data(ttl=120, show_spinner=False)
def check_journal_trade_history(ma_cp: str, ngay_vao: str, gia_vao: float, cat_lo: float, chot_loi: float, rt_close: float = 0.0, rt_high: float = 0.0, rt_low: float = 0.0):
____df_hist = get_stock_data(ma_cp, days=90)
____if df_hist.empty: return (rt_close if rt_close > 0 else gia_vao), "⏳ ĐANG NẮM GIỮ", "-"
____today_str = (datetime.utcnow() + timedelta(hours=7)).strftime('%Y-%m-%d')
____if rt_close > 0 and str(df_hist['time'].iloc[-1]) == today_str:
________df_hist.loc[df_hist.index[-1], 'close'] = rt_close
________df_hist.loc[df_hist.index[-1], 'high'] = max(float(df_hist['high'].iloc[-1]), rt_high)
________if rt_low > 0:
____________df_hist.loc[df_hist.index[-1], 'low'] = min(float(df_hist['low'].iloc[-1]), rt_low)
____df_sub = df_hist[df_hist['time'] >= ngay_vao].reset_index(drop=True)
____if df_sub.empty: return gia_vao, "⏳ ĐANG NẮM GIỮ", "-"
____for idx, r in df_sub.iterrows():
________t_str = str(r['time'])
________is_closed_day = (t_str < today_str)
________# 1. Bo qua T+0 va T+1 vi co phieu chua ve tai khoan (Luat T+2.5 Viet Nam)
________if idx < 2:
____________continue
________# 2. Tu phien T+2 (idx >= 2) tro di: Quy tac bao thu uu tien kiem tra Cat lo TRUOC Chot loi
________if float(r['open']) <= cat_lo:
____________return float(r['open']), "🛑 MỞ CỬA THỦNG CẮT LỖ", t_str
________if float(r['low']) <= cat_lo * 0.985:
____________return round(cat_lo * 0.985, 0), "🛑 THỦNG SÂU CẮT LỖ", t_str
________if is_closed_day and float(r['close']) <= cat_lo:
____________return float(r['close']), "🛑 ĐÓNG CỬA THỦNG CẮT LỖ", t_str
________if float(r['high']) >= chot_loi:
____________return chot_loi, "🎉 ĐẠT CHỐT LỜI", t_str
____curr_c = float(df_sub['close'].iloc[-1])
____max_since_entry = float(df_sub['high'].max())
____days_held = len(df_sub) - 1
____pnl_pct = ((curr_c - gia_vao) / gia_vao) * 100 - 0.45
____max_pnl_pct = ((max_since_entry - gia_vao) / gia_vao) * 100
____if days_held < 2:
________status_lbl = f"🔒 CHỜ HÀNG VỀ (T+{days_held} — CHƯA BÁN ĐƯỢC)"
____elif curr_c <= cat_lo * 1.015:
________status_lbl = f"🚨 CHUẨN BỊ BÁN CẮT LỖ (Sát đáy {cat_lo:,.0f}đ)"
____elif max_pnl_pct >= 6.0 and curr_c < max_since_entry * 0.965:
________status_lbl = f"🔔 BÁN CHỐT CHẶN LÃI (Tụt từ đỉnh +{max_pnl_pct:.1f}%)"
____elif pnl_pct >= 4.0:
________status_lbl = f"💰 BÁN CHỐT LỜI ĐẠT MỤC TIÊU (+{pnl_pct:.1f}% | Hoặc giữ nếu đặt lệnh bán hòa vốn {gia_vao:,.0f}đ)"
____elif days_held >= 3 and pnl_pct >= 2.5:
________status_lbl = f"💰 BÁN CHỐT LỜI T+{days_held} (Đã có lãi +{pnl_pct:.1f}%)"
____else:
________status_lbl = f"⏳ TIẾP TỤC GIỮ (T+{days_held} | Chưa chạm điểm bán)"
____return curr_c, status_lbl, "-"
DEFAULT_TOP_125 = ('MBS','SHS','SSI','VND','VCI','HCM','FTS','BSI','CTS','AGR','VIX','ORS','BVS','ACB','BID','CTG','EIB','HDB','LPB','MBB','MSB','NAB','OCB','SHB','SSB','STB','TCB','TPB','VCB','VIB','VPB','CEO','DIG','DXG','HDC','HDG','HUT','IDC','KBC','KDH','NLG','NVL','PDR','SZC','TCH','VHM','VIC','VPI','VRE','HPG','HSG','NKG','VGS','BSR','GAS','OIL','PLX','POW','PVD','PVS','PVC','PVT','GEG','NT2','PC1','REE','GEX','FPT','CMG','ELC','CTR','VGI','DGC','DCM','DPM','CSV','LAS','GVR','PHR','DRC','MWG','MSN','PNJ','DGW','FRT','VNM','SAB','KDC','MCH','PAN','DBC','BAF','HAG','ANV','VHC','GMD','HAH','VSC','VOS','VJC','HVN','CTD','VCG','HHV','LCG','FCN','CII','KSB','HT1','TNG','VGT','MSH','VCS','PTB')
DANH_MUC_NHOM = {
____"🌐 Toàn Thị Trường 3 Sàn (90 HOSE + 40 HNX + 20 UPCOM)": "DYNAMIC",
____"🏛️ Nhóm Sàn HNX (HNX30 & Thanh khoản cao)": ('BVS','CEO','DTD','DXP','HUT','IDC','IDJ','L14','L18','LAS','LHC','MBS','NBC','NDN','NTP','NVB','PLC','PVC','PVI','PVS','SHS','SLS','TAR','TNG','VC3','VCS','VGS','VIG','VNR'),
____"🚀 Nhóm Sàn UPCOM (Thanh khoản cao)": ('AAS','ABB','ACV','AGP','BCR','BSR','C4G','DDV','FOX','G36','MCH','MSR','OIL','QNS','QTP','SGP','VAB','VEA','VGI','VGT','VOC','VTP'),
____"📈 Nhóm Chứng khoán": ('MBS','SHS','SSI','VND','VCI','HCM','FTS','BSI','CTS','AGR','VIX','ORS','BVS'),
____"🏦 Nhóm Ngân hàng": ('ACB','BID','CTG','EIB','HDB','LPB','MBB','MSB','NAB','OCB','SHB','SSB','STB','TCB','TPB','VCB','VIB','VPB'),
____"🏗️ Nhóm BĐS & KCN": ('CEO','DIG','DXG','HDC','HDG','HUT','IDC','KBC','KDH','NLG','NVL','PDR','SZC','TCH','VHM','VIC','VPI','VRE','PHR','GVR'),
____"⚙️ Nhóm Thép - Dầu khí - Hóa chất - Công nghệ": ('HPG','HSG','NKG','BSR','GAS','OIL','PLX','POW','PVD','PVS','PVC','PVT','FPT','CMG','CTR','VGI','DGC','DCM','DPM','CSV','GMD','HAH','MWG','FRT','DGW','PNJ','VHC','ANV','DBC','HAG')
}
# Kien truc Primary Realtime Data & Automatic Failover (V10.0.8.2 — Khong tron lan snapshot giua cac nguon)
iboard_dict = get_auto_realtime_iboard()
auto_cnt = len(iboard_dict)
ssi_meta_top = st.session_state.get("ssi_meta", {})
with st.expander(f"📡 PRIMARY REALTIME & FAILOVER ENGINE [{ssi_meta_top.get('tier', 'INIT')}] — {auto_cnt} mã ({ssi_meta_top.get('freshness_code', 'N/A')})", expanded=False):
____st.caption(f"🛡️ **Snapshot Integrity:** `{ssi_meta_top.get('snapshot_integrity', 'N/A')}` | **Seq ID:** `{ssi_meta_top.get('sequence_id', 0)}` | **Row Last Updated:** `{ssi_meta_top.get('last_updated', 'N/A')}` | **File Generated At:** `{ssi_meta_top.get('generated_at', 'N/A')}` | **GitHub Commit Time:** `{ssi_meta_top.get('commit_time', 'N/A')}`")
____uploaded_ssi = st.file_uploader("Tải lên file CSV xuất từ ssi.com.vn (Thay thế toàn bộ snapshot hiện tại, không trộn chéo):", type=["csv"], accept_multiple_files=True)
____csv_dict = parse_ssi_iboard_csv(uploaded_ssi)
____if csv_dict:
________iboard_dict = csv_dict
________now_csv_ts = (datetime.now(timezone.utc) + timedelta(hours=7)).strftime("%Y-%m-%d %H:%M:%S")
________st.session_state["ssi_meta"] = {"ok": True, "tier": "MANUAL_CSV_OVERRIDE", "source": "MANUAL_SSI_CSV", "generated_at": now_csv_ts, "last_updated": now_csv_ts, "session_date": now_csv_ts[:10], "sequence_id": 0, "freshness_code": "REALTIME", "freshness": f"REALTIME (CSV Thủ công lúc {now_csv_ts})", "is_fresh": True, "count": len(csv_dict), "snapshot_integrity": "SINGLE_SOURCE_PURE (MANUAL_CSV)"}
____if iboard_dict:
________nn_buy = sorted([(k, v["nn_net"]/1000.0) for k, v in iboard_dict.items() if v["nn_net"] > 0], key=lambda x: x[1], reverse=True)[:5]
________nn_sell = sorted([(k, v["nn_net"]/1000.0) for k, v in iboard_dict.items() if v["nn_net"] < 0], key=lambda x: x[1])[:5]
________st.success(f"✅ Dữ liệu Realtime sẵn sàng cho {len(iboard_dict)} mã! | Top NN Mua: {', '.join([f'{m} (+{v:,.0f}k)' for m, v in nn_buy])} | Top NN Bán: {', '.join([f'{m} ({v:,.0f}k)' for m, v in nn_sell])}")
vn_compass = get_vnindex_regime("HOSE")
hnx_compass = get_vnindex_regime("HNX")
col_cp1, col_cp2 = st.columns(2)
with col_cp1:
____if vn_compass["status"] == "BULL": st.success(f"{vn_compass['label']} — {vn_compass['desc']}")
____elif vn_compass["status"] in ["BEAR", "CRASH"]: st.error(f"{vn_compass['label']} — {vn_compass['desc']}")
____else: st.warning(f"{vn_compass['label']} — {vn_compass['desc']}")
with col_cp2:
____if hnx_compass["status"] == "BULL": st.success(f"{hnx_compass['label']} — {hnx_compass['desc']}")
____elif hnx_compass["status"] in ["BEAR", "CRASH"]: st.error(f"{hnx_compass['label']} — {hnx_compass['desc']}")
____else: st.warning(f"{hnx_compass['label']} — {hnx_compass['desc']}")
tot_nn_vnd = 0.0
nn_valid_cnt = 0
if iboard_dict:
____for _sym_k, _v_d in iboard_dict.items():
________if len(_sym_k) == 3 and _sym_k not in ("VNINDEX", "HNXINDEX"):
____________p_ref = float(_v_d.get("close") or 0)
____________if p_ref > 0 and p_ref < 1000.0:
________________p_ref *= 1000.0
____________nn_net_sh = float(_v_d.get("nn_net") or 0)
____________if p_ref > 0 and (float(_v_d.get("nn_mua") or 0) > 0 or float(_v_d.get("nn_ban") or 0) > 0):
________________tot_nn_vnd += nn_net_sh * p_ref
________________nn_valid_cnt += 1
tot_nn_bil_now = round(tot_nn_vnd / 1e9, 1)
macro_info = get_global_macro_regime(nn_total_bil=tot_nn_bil_now, nn_source_cnt=nn_valid_cnt)
with st.expander(f"🌍 RADAR VĨ MÔ 3 TẦNG (MỸ – CHÂU Á – VIỆT NAM) — {macro_info['summary']}", expanded=(macro_info["risk_level"] in ["HIGH_RISK", "DATA_UNAVAILABLE"])):
____mc1, mc2, mc3, mc4, mc5, mc6, mc7 = st.columns(7)
____mc1.metric("USD Index (DXY)", f"{macro_info['dxy']}", f"{macro_info['dxy_chg']:+.2f}%", delta_color="inverse")
____mc2.metric("Trái phiếu US10Y", f"{macro_info['us10y']}%", f"{macro_info['us10y_chg']:+.2f}%", delta_color="inverse")
____mc3.metric("Tỷ giá USD/VND", f"{macro_info['usdvnd']:,.0f} đ", f"{macro_info['usdvnd_chg']:+.2f}%", delta_color="inverse")
____mc4.metric("Khối ngoại Toàn sàn", f"{macro_info['nn_total_bil']:+,.1f} tỷ", f"Từ {macro_info['nn_source_cnt']} mã RT", delta_color="normal")
____mc5.metric("Mỹ & Châu Á", f"S&P {macro_info['sp500_chg']:+.2f}%", f"NK {macro_info['nikkei_chg']:+.1f}% | HSI {macro_info['hsi_chg']:+.1f}%", delta_color="off")
____mc6.metric("Dầu Brent (USD)", f"{macro_info['oil']}", f"{macro_info['oil_chg']:+.2f}%", delta_color="off")
____mc7.metric("Vàng TG (USD/oz)", f"{macro_info['gold']:,.1f}", f"{macro_info['gold_chg']:+.2f}%", delta_color="off")
____st.caption(f"🕒 **Cập nhật vĩ mô:** {macro_info.get('last_updated', 'N/A')} | **Trạng thái nguồn:** `{macro_info.get('data_status', 'UNKNOWN')}`")
____if macro_info["geo_alerts"]:
________st.error("🌐 **Tin nóng Thế giới & Địa chính trị:** " + " • ".join(macro_info["geo_alerts"]))
____if macro_info["vn_alerts"]:
________st.info("🇻🇳 **Tin Tài chính & Chính sách Việt Nam:** " + " • ".join(macro_info["vn_alerts"]))
if st.session_state.get("api_health"):
____with st.expander(f"🩺 GIÁM SÁT SỨC KHỎE DỮ LIỆU & API ({len(st.session_state.api_health)} nguồn | {len(st.session_state.sys_warnings)} cảnh báo)", expanded=(len(st.session_state.sys_warnings) > 0)):
________ah_rows = [{"Nguồn API": k, "Thành công": v["ok"], "Lỗi": v["fail"], "Trạng thái cuối": v["last_status"], "Cập nhật": v["last_time"], "Chi tiết lỗi": v["last_err"]} for k, v in st.session_state.api_health.items()]
________st.dataframe(pd.DataFrame(ah_rows), use_container_width=True, hide_index=True)
ai_val_bundle = train_global_cross_sectional_ai(model_version=MODEL_VERSION, latest_date=str(vn_compass.get("last_time", "")), roundtrip_cost_pct=ROUNDTRIP_COST_PCT)
if ai_val_bundle:
____m2_v, m3_v, m10_v = ai_val_bundle["m2"], ai_val_bundle["m3"], ai_val_bundle["m10"]
____n_tk_ok = ai_val_bundle.get("n_tickers", 0)
____n_tk_tot = ai_val_bundle.get("total_universe", 65)
____with st.expander(f"🧪 VALIDATION ENGINE (WALK-FORWARD 3 CỬA SỔ) — AI T+2 Chiều: {m2_v['status']} (Brier {m2_v['brier']}) | AI T+3: {m3_v['status']} (Brier {m3_v['brier']}) | AI T+10: {m10_v['status']} (Brier {m10_v['brier']})", expanded=False):
________st.caption(f"📊 **Tập dữ liệu huấn luyện đa ngành:** Nạp thành công **{n_tk_ok}/{n_tk_tot}** cổ phiếu trụ ({ai_val_bundle.get('n_samples', 0):,} mẫu Setup kích hoạt) — Giám sát suy giảm T+2: **{m2_v.get('drift_msg', 'OK')}**.")
________if m2_v.get("drift_alert") or m3_v.get("drift_alert"):
____________st.warning(f"⚠️ **Cảnh báo suy giảm mô hình (Model Drift):** T+2: {m2_v['drift_msg']} | T+3: {m3_v['drift_msg']}")
________if m2_v.get("benchmark_report"):
____________st.markdown(f"**0. Model Benchmark Challenger — So sánh Ngoài Mẫu (OOS) Phiên Chiều T+2 (Chi phí giả định {ROUNDTRIP_COST_PCT:.2f}% | Execution Proxy mô phỏng, không phải giá khớp thực tế):**")
____________st.dataframe(pd.DataFrame(m2_v["benchmark_report"]), use_container_width=True, hide_index=True)
________vc1, vc2 = st.columns(2)
________with vc1:
____________st.markdown("**1. Kết quả Walk-Forward 3 Cửa Sổ (Phiên chiều T+2):**")
____________st.dataframe(pd.DataFrame(m2_v["wf_folds"]), use_container_width=True, hide_index=True)
____________st.markdown("**2. Độ tin cậy Hiệu chuẩn & Lợi thế sau phí T+2 Chiều:**")
____________st.dataframe(pd.DataFrame(m2_v["bucket_report"]), use_container_width=True, hide_index=True)
________with vc2:
____________st.markdown("**3. Hiệu suất AI T+2 (>= 50%) theo Trạng Thái Thị Trường:**")
____________st.dataframe(pd.DataFrame(m2_v["regime_report"]), use_container_width=True, hide_index=True)
____________st.markdown("**4. Độ tin cậy Hiệu chuẩn & Lợi thế sau phí T+3:**")
____________st.dataframe(pd.DataFrame(m3_v["bucket_report"]), use_container_width=True, hide_index=True)
________if m3_v.get("sector_report"):
____________st.markdown("**5. Phân rã Kiểm định Ngoài Mẫu (OOS) theo Từng Nhóm Ngành (Xếp từ độ chính xác cao nhất):**")
____________st.dataframe(pd.DataFrame(m3_v["sector_report"]), use_container_width=True, hide_index=True)
tab1, tab2, tab3 = st.tabs(["📊 Phân Tích Định Lượng & SEPA (Tab 1)", "🏆 Chốt Kèo Top Picks & Quét Thị Trường (Tab 2)", "📝 Nhật Ký Thực Chiến (Tab 3)"])
with tab1:
____c1, c2, c3, c4, c5 = st.columns((1.3, 1.2, 1.4, 1.1, 1.3))
____symbol = c1.text_input("Mã CP:", value="MBS").upper().strip()
____days_history = c2.selectbox("Dữ liệu lịch sử (ngày):", (350, 550, 730, 1000), index=2)
____nav_von = c3.number_input("Tổng vốn NAV (VNĐ):", min_value=1000000, value=10000000, step=1000000, format="%d")
____risk_pct = c4.number_input("Rủi ro/lệnh (%):", min_value=0.5, max_value=10.0, value=2.0, step=0.5)
____c5.write(""); c5.write("")
____if c5.button("🚀 Chạy Phân Tích", use_container_width=True, type="primary") and symbol:
________with st.spinner(f"Đang phân tích chuyên sâu mã {symbol}..."):
____________analyze_one_stock(symbol, days_history, nav_von, risk_pct, iboard_data=iboard_dict, macro_info=macro_info)
with tab2:
____st.subheader("Chấm Điểm Alpha Score Động (100đ) & Đề Xuất Top 5 Cổ Phiếu Đáng Đầu Tư Nhất Hôm Nay")
____sm_preview_map, sm_preview_meta = get_bulk_security_master() 
____op_mode_now = sm_preview_meta.get("operating_mode", "SAFE_MODE") if isinstance(sm_preview_meta, dict) else "SAFE_MODE" 
____active_tier_now = sm_preview_meta.get("active_tier", "NONE_SAFE_MODE") if isinstance(sm_preview_meta, dict) else "NONE_SAFE_MODE" 
____allowed_scopes_now = sm_preview_meta.get("allowed_scopes", []) if isinstance(sm_preview_meta, dict) else [] 
____scope_lbl_now = sm_preview_meta.get("scope_label", "NONE") if isinstance(sm_preview_meta, dict) else "NONE" 
____umc_ex_now = sm_preview_meta.get("umc_by_exchange", {}) if isinstance(sm_preview_meta, dict) else {} 
____umc_tot_now = float(sm_preview_meta.get("umc_total_pct", 0.0)) if isinstance(sm_preview_meta, dict) else 0.0 
____ssi_m = st.session_state.get("ssi_meta", {"source": "NONE", "last_updated": "N/A", "freshness_code": "DATA_UNAVAILABLE", "freshness": "DATA_UNAVAILABLE", "is_fresh": False}) 
____scan_meta_prev = st.session_state.get("scan_meta") 
____scan_df_prev = pd.DataFrame(st.session_state["scan_kq"]) if st.session_state.get("scan_kq") else pd.DataFrame() 
____sec_cov_disp = f"{scan_meta_prev['cov_pct']}% ({scan_meta_prev['ok']}/{scan_meta_prev.get('elig_total', scan_meta_prev['total'])} mã hợp lệ | Loại NT: {scan_meta_prev.get('excluded_nt', 0)} | Thiếu nến: {scan_meta_prev.get('insuff_bars', 0)} | API Err: {scan_meta_prev.get('api_err', 0)} | Pipe Err: {scan_meta_prev.get('pipe_err', 0)})" if isinstance(scan_meta_prev, dict) else "Chưa chạy quét" 
____unverified_cnt_disp = f"{int((~scan_df_prev['SM_Tradable']).sum())} mã trong lần quét cuối" if (not scan_df_prev.empty and "SM_Tradable" in scan_df_prev.columns) else (f"Cross-Verified SSI+VCI: {sm_preview_meta.get('verified_cross', 0)} mã | Thiếu trạng thái giao dịch" if sm_preview_meta.get("verified_cross", 0) > 0 else "Toàn bộ (SM_UNREACHABLE)") 
____verified_cnt_disp = f"{sm_preview_meta.get('verified_stocks', 0):,} CP VERIFIED_TRADING ({sm_preview_meta.get('status', 'EMPTY')} | UMC: {umc_tot_now:.1f}%)" 
____sm_api_disp = f"🟢 Hoạt động ({active_tier_now})" if op_mode_now == "NORMAL" else f"🔴 Chưa đạt chuẩn giao dịch ({sm_preview_meta.get('api_error', 'SM_UNREACHABLE')})" 
____status_board_rows = [ 
________{"Chỉ tiêu Giám sát": "1. Chế độ Vận hành & Phạm vi Cấp phép", "Trạng thái & Giá trị Thực tế": f"{'🟢 NORMAL' if op_mode_now == 'NORMAL' else ('🟡 DEGRADED (Cache)' if op_mode_now == 'DEGRADED' else '🟠 SAFE MODE')} | Phạm vi Top Picks: {scope_lbl_now}"}, 
________{"Chỉ tiêu Giám sát": "2. Primary Realtime & Failover Tier", "Trạng thái & Giá trị Thực tế": f"{'🟢' if ssi_m.get('is_fresh') else '🟠'} {ssi_m.get('tier', 'SAFE_DATA_MODE')} ({len(iboard_dict)} mã | Seq #{ssi_m.get('sequence_id', 0)} | {ssi_m.get('snapshot_integrity', 'N/A')})"}, 
________{"Chỉ tiêu Giám sát": "3. 3 Mốc Thời Gian SSI & Trading Calendar", "Trạng thái & Giá trị Thực tế": f"Row: {ssi_m.get('last_updated', 'N/A')} | Gen: {ssi_m.get('generated_at', 'N/A')} | Commit: {ssi_m.get('commit_time', 'N/A')} | {ssi_m.get('freshness', 'DATA_UNAVAILABLE')}"}, 
________{"Chỉ tiêu Giám sát": "4. Multi-Tier Security Master (Tầng 1 & 2)", "Trạng thái & Giá trị Thực tế": sm_api_disp}, 
________{"Chỉ tiêu Giám sát": "5. Cache Timestamps (Gốc / Xác minh / Nạp)", "Trạng thái & Giá trị Thực tế": f"Tạo: {sm_preview_meta.get('generated_at', 'N/A')} | Xác minh: {sm_preview_meta.get('last_verified_at', 'N/A')} | Nạp: {sm_preview_meta.get('cache_loaded_at') or 'LIVE'}"}, 
________{"Chỉ tiêu Giám sát": "6. Universe Master Coverage (UMC)", "Trạng thái & Giá trị Thực tế": verified_cnt_disp}, 
________{"Chỉ tiêu Giám sát": "7. Scan Execution Coverage (SEC 5 Nhóm)", "Trạng thái & Giá trị Thực tế": sec_cov_disp}, 
________{"Chỉ tiêu Giám sát": "8. Mã Chưa Xác Minh / Thiếu Trạng Thái", "Trạng thái & Giá trị Thực tế": unverified_cnt_disp}, 
________{"Chỉ tiêu Giám sát": "9. Quyền Phân tích & Quyền Top Picks", "Trạng thái & Giá trị Thực tế": f"Phân tích tham khảo: ✅ CHO PHÉP | Top Picks: {'✅ MỞ (' + scope_lbl_now + ')' if allowed_scopes_now else '⛔ KHÓA TOÀN BỘ'}"} 
____] 
____with st.expander(f"📊 MARKET COVERAGE & DATA INTEGRITY MONITOR: [{op_mode_now}] | UMC: {umc_tot_now:.1f}% | SEC: {scan_meta_prev['cov_pct'] if isinstance(scan_meta_prev, dict) else 'N/A'}% | Scope: {scope_lbl_now}", expanded=True): 
________mc_col1, mc_col2, mc_col3, mc_col4 = st.columns(4) 
________mc_col1.metric("Universe Master Coverage", f"{umc_tot_now:.1f}%", f"{sm_preview_meta.get('status', 'EMPTY')} ({sm_preview_meta.get('verified_stocks', 0):,} CP)", delta_color="off") 
________mc_col2.metric("Scan Execution Coverage", f"{scan_meta_prev['cov_pct']}%" if isinstance(scan_meta_prev, dict) else "N/A", f"Valid: {scan_meta_prev['ok']}/{scan_meta_prev.get('elig_total', scan_meta_prev['total'])} | NT: {scan_meta_prev.get('excluded_nt', 0)} | Thiếu: {scan_meta_prev.get('insuff_bars', 0)} | Lỗi: {scan_meta_prev.get('api_err', 0) + scan_meta_prev.get('pipe_err', 0)}" if isinstance(scan_meta_prev, dict) else "Chưa quét", delta_color="off") 
________mc_col3.metric("Data Freshness (SSI 15:00)", ssi_m.get("freshness_code", "DATA_UNAVAILABLE"), f"Row: {ssi_m.get('last_updated', 'N/A')}", delta_color="off") 
________mc_col4.metric("Top Picks Scope Permission", scope_lbl_now, f"Chế độ: {op_mode_now}", delta_color="off") 
________if umc_ex_now: 
____________ex_cov_rows = list() 
____________for fl_k in ("HOSE", "HNX", "UPCOM"): 
________________d_fl = umc_ex_now.get(fl_k, {"expected": 0, "listed": 0, "verified_tradable": 0, "umc_pct": 0.0}) 
________________sc_ok_fl = int((scan_df_prev["Sàn"] == fl_k).sum()) if (not scan_df_prev.empty and "Sàn" in scan_df_prev.columns) else 0 
________________ex_cov_rows.append({ 
____________________"Sàn": fl_k, 
____________________"Expected Symbols": d_fl["expected"], 
____________________"Verified Listing": d_fl["listed"], 
____________________"Verified Tradable": d_fl["verified_tradable"], 
____________________"Universe Master Coverage (UMC)": f"{d_fl['umc_pct']:.1f}%", 
____________________"Scanned Valid OHLCV": sc_ok_fl, 
____________________"Quyền Top Picks Sàn": "✅ MỞ" if fl_k in allowed_scopes_now else "⛔ KHÓA" 
________________}) 
____________st.dataframe(pd.DataFrame(ex_cov_rows), use_container_width=True, hide_index=True) 
________integrity_alerts = list() 
________if not allowed_scopes_now: 
____________integrity_alerts.append("🔴 **HIGH:** Không có sàn nào đạt chuẩn `VERIFIED_TRADING` — Khóa toàn bộ Top Picks (SAFE MODE).") 
________elif len(allowed_scopes_now) < 3: 
____________integrity_alerts.append(f"🟠 **MEDIUM:** Phạm vi xác minh mới đạt `{scope_lbl_now}` — Chỉ mở Top Picks trong phạm vi này, khóa các sàn còn lại.") 
________if isinstance(scan_meta_prev, dict) and scan_meta_prev.get("cov_pct", 100.0) < 85.0: 
____________integrity_alerts.append(f"🟡 **MEDIUM:** LOW_COVERAGE_WARNING — SEC đạt {scan_meta_prev['cov_pct']}% (Thiếu nến: {scan_meta_prev.get('insuff_bars', 0)}, API Error: {scan_meta_prev.get('api_err', 0)}, Pipeline Error: {scan_meta_prev.get('pipe_err', 0)}).") 
________if ssi_m.get("freshness_code") not in ("REALTIME", "LAST_SESSION_DATA"): 
____________integrity_alerts.append(f"🟡 **MEDIUM:** Độ mới dữ liệu bảng điện ở trạng thái `{ssi_m.get('freshness_code', 'DATA_UNAVAILABLE')}`.") 
________for al_txt in integrity_alerts: 
____________st.markdown(al_txt) 
________st.dataframe(pd.DataFrame(status_board_rows), use_container_width=True, hide_index=True)
____cf1, cf2, cf3 = st.columns((2, 1.5, 1.5))
____nhom_chon = cf1.selectbox("Chọn nhóm cổ phiếu:", list(DANH_MUC_NHOM.keys()))
____ma_rieng = cf2.text_input("Thêm mã riêng (cách dấu phẩy):", placeholder="VD: BSR, KBC, TCB").upper().strip()
____che_do_loc = cf3.multiselect(
________"Bộ lọc trạng thái (Tích chọn nhiều điều kiện):",
________[
____________"🔥 Tăng 3+ phiên liên tiếp",
____________"🟢 MUA ĐẸP & Bùng nổ Vol",
____________"⚡ SĂN NHỊP HỒI T+3 (Bắt đáy)",
____________"⚓ TẠO NỀN ĐÁY (Mua gom giá rẻ)",
____________"🕵️ ĐỘI LÁI GOM HÀNG / RŨ BỎ SPRING",
____________"🌍 KHỐI NGOẠI MUA RÒNG",
____________"⭐ Đạt chuẩn SEPA / VCP",
____________"🔴 Cảnh báo BÁN / Bẫy giá"
________],
________default=list(),
________placeholder="Mặc định: Hiện TẤT CẢ (Bấm để tích chọn...)"
____)
____cs1, cs2, cs3 = st.columns((1.4, 1.2, 1.4))
____min_liq_bil = cs1.slider("💰 Thanh khoản tối thiểu (Tỷ/P):", min_value=0.0, max_value=50.0, value=2.0, step=1.0)
____nav_tab2 = cs2.number_input("💼 Vốn NAV đi lệnh (VNĐ):", min_value=1000000, value=10000000, step=1000000, format="%d")
____only_good_bt = cs3.checkbox("🛡️ Chỉ giữ mã có Lịch sử Sóng tốt", value=False)
____if st.button("⚡ Bắt Đầu Quét & Chốt Top Cổ Phiếu Đầu Tư Ngay", type="primary"):
________nhom_val = DANH_MUC_NHOM[nhom_chon]
________if nhom_val == "DYNAMIC":
____________ds_quet, bulk_meta_run = get_dynamic_top_tickers(DEFAULT_TOP_125, iboard_data=iboard_dict, max_tickers=150)
____________op_mode_run = bulk_meta_run.get("operating_mode", "SAFE_MODE") if isinstance(bulk_meta_run, dict) else "SAFE_MODE"
____________if op_mode_run == "SAFE_MODE":
________________st.warning("🟠 **Chế độ SAFE MODE:** Không có Security Master hợp lệ — Hệ thống tiếp tục quét phân tích định lượng tham khảo từ SSI/TCBS nhưng **khóa 100% Top Picks**.")
____________elif op_mode_run == "DEGRADED":
________________st.warning(f"🟡 **Chế độ DEGRADED:** VNDirect API gián đoạn, đang sử dụng Security Master Cache lấy lúc `{bulk_meta_run.get('cache_updated_at', 'N/A')}`.")
____________elif bulk_meta_run.get("status") == "PARTIAL_UNIVERSE":
________________st.warning(f"⚠️ **Cảnh báo `PARTIAL_UNIVERSE`:** Security Master chỉ nạp được một phần thị trường (Thiếu sàn: {', '.join(bulk_meta_run.get('missing_floors', list()))}). Các mã ngoài danh mục xác minh đều bị khóa Fail-Closed.")
________else:
____________ds_quet = [m for m in nhom_val if classify_asset_type(m) == "STOCK"]
________if ma_rieng:
____________for m in ma_rieng.split(','):
________________if m.strip() and m.strip() not in ds_quet: ds_quet.insert(0, m.strip())
________t0_scan = time.time()
________pbar, stxt, kq, tong, xong = st.progress(0), st.empty(), list(), len(ds_quet), 0
________sec_counts = {"Valid_OHLCV_Symbols": 0, "Excluded_Non_Tradable": 0, "Insufficient_Bars": 0, "API_Error": 0, "Analysis_Pipeline_Error": 0}
________scan_errs = list()
________with ThreadPoolExecutor(max_workers=3) as ex:
____________futs = {ex.submit(scan_single_stock, ma, min_liq_bil, iboard_dict, (hnx_compass["status"] if ma in HNX_KNOWN else vn_compass["status"]), ROUNDTRIP_COST_PCT): ma for ma in ds_quet}
____________for f in as_completed(futs):
________________xong += 1; pbar.progress(xong/tong); stxt.text(f"⚡ Phễu Tầng 2 — Đang phân tích sâu: {xong}/{tong} mã...")
________________r = f.result()
________________if isinstance(r, dict):
____________________b_k = r.get("__sec_bucket__", "API_Error")
____________________if b_k in sec_counts:
________________________sec_counts[b_k] += 1
____________________if b_k == "Valid_OHLCV_Symbols":
________________________r_clean = {k_i: v_i for k_i, v_i in r.items() if not str(k_i).startswith("__")}
________________________kq.append(r_clean)
____________________elif "__err__" in r:
________________________scan_errs.append(r["__err__"])
________elapsed_scan = round(time.time() - t0_scan, 1)
________kq = sorted(kq, key=lambda x: str(x.get("Mã CP", "")))
________elig_total = max(tong - sec_counts["Excluded_Non_Tradable"], 1)
________cov_pct = round((sec_counts["Valid_OHLCV_Symbols"] / elig_total) * 100.0, 1)
________stxt.text(f"✅ Hoàn tất trong {elapsed_scan}s | SEC: {sec_counts['Valid_OHLCV_Symbols']}/{elig_total} mã ({cov_pct}%) | Loại NT: {sec_counts['Excluded_Non_Tradable']} | Thiếu nến: {sec_counts['Insufficient_Bars']} | API Err: {sec_counts['API_Error']} | Pipeline Err: {sec_counts['Analysis_Pipeline_Error']}")
________now_scan_ts = (datetime.now(timezone.utc) + timedelta(hours=7)).strftime('%Y-%m-%d %H:%M:%S')
________st.session_state.scan_kq = kq
________st.session_state.scan_id = f"SCAN_{now_scan_ts.replace('-', '').replace(' ', '_').replace(':', '')}"
________st.session_state.scan_scope_name = nhom_chon
________st.session_state.scan_meta = {
____________"total": tong,
____________"elig_total": elig_total,
____________"ok": sec_counts["Valid_OHLCV_Symbols"],
____________"cov_pct": cov_pct,
____________"excluded_nt": sec_counts["Excluded_Non_Tradable"],
____________"insuff_bars": sec_counts["Insufficient_Bars"],
____________"api_err": sec_counts["API_Error"],
____________"pipe_err": sec_counts["Analysis_Pipeline_Error"],
____________"skip": sec_counts["Insufficient_Bars"],
____________"err": sec_counts["API_Error"] + sec_counts["Analysis_Pipeline_Error"],
____________"sec": elapsed_scan,
____________"cost_pct": ROUNDTRIP_COST_PCT,
____________"scanned_at": now_scan_ts
________}
________if not kq:
____________sample_err = scan_errs[0] if scan_errs else "Tất cả mã đều không đạt điều kiện OHLCV tối thiểu"
____________st.error(f"⚠️ Chi tiết quét ({len(scan_errs)}/{tong} mã vấp lỗi): {sample_err}")
____sm = st.session_state.get("scan_meta")
____cost_mismatch = isinstance(sm, dict) and (abs(float(sm.get("cost_pct", ROUNDTRIP_COST_PCT)) - float(ROUNDTRIP_COST_PCT)) > 1e-6)
____if st.session_state.get("scan_kq") and cost_mismatch:
________st.warning(f"⚠️ Cấu hình chi phí đã thay đổi (Kết quả cũ quét lúc {sm.get('scanned_at')} dùng phí {sm.get('cost_pct'):.2f}%, hiện tại đang chọn {ROUNDTRIP_COST_PCT:.2f}%). Kết quả cũ đã được vô hiệu hóa — Hãy bấm ⚡ Bắt Đầu Quét & Chốt Top Cổ Phiếu Đầu Tư Ngay để tính toán lại theo chi phí mới!")
____elif st.session_state.get("scan_kq"):
________if isinstance(sm, dict):
____________st.caption(f"📡 Báo cáo Độ bao phủ Quét SEC ({st.session_state.get('scan_id', 'N/A')}): Valid OHLCV {sm['ok']}/{sm.get('elig_total', sm['total'])} mã ({sm['cov_pct']}%) trong {sm['sec']}s • Loại Non-Tradable: {sm.get('excluded_nt', 0)} • Thiếu nến: {sm.get('insuff_bars', 0)} • API Error: {sm.get('api_err', 0)} • Pipeline Error: {sm.get('pipe_err', 0)} • Chi phí khóa: {sm.get('cost_pct', ROUNDTRIP_COST_PCT):.2f}%")
________df_raw = pd.DataFrame(st.session_state.scan_kq)
________df_sec_valid = df_raw[df_raw["Ngành"] != "Khác"].copy()
________leading_sectors = list()
________if not df_sec_valid.empty:
____________sec_rows = list()
____________for sec_name, grp in df_sec_valid.groupby("Ngành"):
________________if len(grp) < 2: continue
________________avg_chg = round(float(grp["Day_Chg"].mean()), 2)
________________avg_alpha = round(float(grp["Alpha (100đ)"].mean()), 1)
________________pct_green = round((len(grp[grp["Day_Chg"] > 0.1]) / len(grp)) * 100, 0)
________________nn_sum_k = round(float(grp["NN_Net_K"].sum()), 0)
________________top_leader = grp.sort_values(by=["Alpha (100đ)", "Day_Chg"], ascending=False).iloc[0]["Mã CP"]
________________sec_score = round(avg_alpha * 0.5 + pct_green * 0.3 + avg_chg * 4.0 + (5.0 if nn_sum_k > 100 else 0.0), 1)
________________sec_rows.append({"Nhóm Ngành": sec_name, "Điểm Sóng": sec_score, "TB Phiên (%)": f"{avg_chg:+.2f}%", "Tỷ lệ Xanh": f"{pct_green:.0f}% ({len(grp[grp['Day_Chg']>0.1])}/{len(grp)})", "Alpha TB": avg_alpha, "NN Ròng (k)": f"{nn_sum_k:+,.0f}k", "Mã Dẫn Dắt": top_leader})
____________if sec_rows:
________________df_sec_rank = pd.DataFrame(sec_rows).sort_values(by="Điểm Sóng", ascending=False).reset_index(drop=True)
________________leading_sectors = df_sec_rank.head(3)["Nhóm Ngành"].tolist()
________________df_raw["Alpha (100đ)"] = df_raw.apply(lambda r: min(100, int(r["Alpha (100đ)"]) + 5) if r["Ngành"] in leading_sectors else r["Alpha (100đ)"], axis=1)
________________df_raw["Score_Short"] = df_raw.apply(lambda r: min(100, int(r["Score_Short"]) + 4) if r["Ngành"] in leading_sectors else r["Score_Short"], axis=1)
________________df_raw["Score_Swing"] = df_raw.apply(lambda r: min(100, int(r["Score_Swing"]) + 4) if r["Ngành"] in leading_sectors else r["Score_Swing"], axis=1)
________df_breadth_valid = df_raw[df_raw["Day_Chg"].notna() & (df_raw["Vol_Num"] > 0)].copy()
________adv, dec = df_breadth_valid[df_breadth_valid["Day_Chg"] > 0.1], df_breadth_valid[df_breadth_valid["Day_Chg"] < -0.1]
________n_adv, n_dec = len(adv), len(dec)
________n_unchg = max(len(df_breadth_valid) - n_adv - n_dec, 0)
________n_selected_tot = int(sm.get("elig_total", sm["total"])) if isinstance(sm, dict) else len(df_raw)
________full_mkt_expected = sum(EXPECTED_EXCHANGE_MIN.values())
________sm_stock_tot = sum(sm_preview_meta.get("stock_by_exchange", {}).values()) if isinstance(sm_preview_meta, dict) else 0
________n_full_market_denom = max(sm_stock_tot, full_mkt_expected)
________breadth_cov_selected_pct = round((len(df_breadth_valid) / max(n_selected_tot, 1)) * 100.0, 1)
________breadth_cov_full_pct = round((len(df_breadth_valid) / max(n_full_market_denom, 1)) * 100.0, 1)
________scope_disp_short = st.session_state.get("scan_scope_name", "Rổ quét đã chọn")
________trin = round((n_adv/max(n_dec,1))/(max(float(adv["Vol_Num"].sum()),1.0)/max(float(dec["Vol_Num"].sum()),1.0)), 2) if n_dec > 0 else 1.0
________b1, b2, b3, b4 = st.columns(4)
________b1.metric("Độ rộng Tăng / Giảm", f"{n_adv} Tăng / {n_dec} Giảm / {n_unchg} Đứng", f"Selected: {len(df_breadth_valid)}/{n_selected_tot} ({breadth_cov_selected_pct}%) | Full Mkt: {len(df_breadth_valid)}/{n_full_market_denom} ({breadth_cov_full_pct}%)", delta_color="off")
________b2.metric("Chỉ số TRIN (Arms)", f"{trin}", f"Phạm vi: {scope_disp_short[:28]}",
delta_color="off")
________b3.metric("Ngành Dẫn Dắt Hôm Nay", leading_sectors[0] if leading_sectors else "Phân hóa", f"Top 2: {leading_sectors[1]}" if len(leading_sectors) > 1 else "", delta_color="off")
________raw_t3_cnt = int(len(df_raw[df_raw['Khuyến nghị'].str.contains('BÙNG NỔ|MUA ĐẸP|SĂN NHỊP HỒI')]))
________b4.metric("Tín hiệu KT Tham khảo T+3", f"{raw_t3_cnt} mã (Chưa qua SM/Gate)", "Đã duyệt Gate: 0 mã [Khóa SAFE MODE]" if op_mode_now == "SAFE_MODE" else "Chờ lọc qua Master Gate", delta_color="off")
________if leading_sectors:
____________with st.expander(f"🌊 BẢNG XẾP HẠNG SỨC MẠNH SÓNG NGÀNH (SECTOR ROTATION) — Dẫn dắt: {', '.join(leading_sectors)}", expanded=True):
________________st.dataframe(df_sec_rank, use_container_width=True, hide_index=True)
________is_macro_danger = (macro_info["risk_level"] in ["HIGH_RISK", "DATA_UNAVAILABLE"])
________both_bear = (vn_compass["status"] in ["CRASH", "BEAR"]) and (hnx_compass["status"] in ["CRASH", "BEAR"])
________hose_only_bear = (vn_compass["status"] in ["CRASH", "BEAR"]) and (hnx_compass["status"] not in ["CRASH", "BEAR"])
________if is_macro_danger or both_bear or (n_dec >= max(n_adv, 1) * 2.0 and n_dec >= 30):
____________storm_reason = macro_info["summary"] if is_macro_danger else ("Bên bán áp đảo trong phiên" if n_dec >= max(n_adv, 1) * 2.0 else "Cả VN-Index & HNX-Index đều dưới MA20")
____________st.error(f"🚨 MASTER GATE KÍCH HOẠT ({n_adv} Tăng / {n_dec} Giảm — {storm_reason}): Khóa mua mới thông thường, chỉ mở tối đa 25% NAV nếu có kèo bắt đáy hồi kỹ thuật T+3 chuẩn!")
________elif hose_only_bear:
____________st.warning(f"🟠 PHÂN HÓA 2 SÀN ({n_adv} Tăng / {n_dec} Giảm): Sàn HOSE đang điều chỉnh (khóa mua mới mã HOSE), trong khi sàn HNX đang {hnx_compass['status']} — Ưu tiên chọn lọc mã khỏe sàn HNX.")
________elif vn_compass["status"] == "REBOUND" or macro_info["risk_level"] == "CAUTION":
____________st.warning(f"🟠 THẬN TRỌNG ({n_adv} Tăng / {n_dec} Giảm): Hạ quy mô đi vốn tối đa 25%–50% NAV để phòng thủ trước biến động thị trường/vĩ mô.")
________if "rejected_signals" not in st.session_state:
____________st.session_state.rejected_signals = list()
________now_log_ts = (datetime.now(timezone.utc) + timedelta(hours=7)).strftime('%Y-%m-%d %H:%M:%S')
________# CONG KIEM SOAT TRUNG TAM DUY NHAT (V10.0.7): Khoa doc lap T2/T3/T10 + RSS 4 trang thai + T2 Composite Score + Event Ledger
________sim_map_t2, sim_map_t3, sim_map_t10 = {}, {}, {}
________m_stat_t2_list, m_stat_t3_list, m_stat_t10_list, trace_t2_list, trace_t3_list, t2_comp_list = list(), list(), list(), list(), list(), list()
________scan_id_now = st.session_state.get("scan_id", f"SCAN_{now_log_ts.replace(' ', '_').replace(':', '')}")
________for _, r in df_raw.iterrows():
____________sym_c = str(r.get("Mã CP", ""))
____________cp_ex = hnx_compass if r["Sàn"] == "HNX" else vn_compass
____________is_reb_c = "SĂN NHỊP HỒI" in str(r["Khuyến nghị"])
____________is_buy_cand = any(k in str(r["Khuyến nghị"]) for k in ["BÙNG NỔ", "MUA ĐẸP", "SĂN NHỊP HỒI"]) or (float(r["Score_Swing"]) >= 65) or (int(r.get("Win_Streak", 0)) >= 3) or (float(r.get("Ret_2D", 0.0)) > 0.0)
____________n_chk = get_stock_news_sentiment(sym_c) if is_buy_cand else {"status": "NEWS_CLEAR", "news_risk_score": 0}
____________pc_c = float(r["Giá hiện tại (đ)"])
____________sl_3, tp_3 = float(r["Cắt lỗ (đ)"]), float(r["Chốt lời (đ)"])
____________rr_3 = round(max(tp_3 - pc_c, 0.0) / max(pc_c - sl_3, 10.0), 2)
____________sm_ok_c = bool(r.get("SM_Tradable", False))
____________sm_st_c = str(r.get("SM_Trading_Status", "DATA_GAP_UNVERIFIED"))
____________sm_gap_c = str(r.get("SM_Gap_Reason", "NONE"))
____________sm_scope_ok_c = (str(r.get("Sàn", "")) in allowed_scopes_now)
____________sim_3 = run_master_simulation({
________________"symbol": sym_c,
________________"sm_tradable": sm_ok_c,
________________"sm_trading_status": sm_st_c,
________________"sm_gap_reason": sm_gap_c,
________________"sm_scope_allowed": sm_scope_ok_c,
________________"data_status": r.get("Data_Status", "DATA_OK"),
________________"data_timestamp": r.get("Data_Timestamp", now_log_ts[:10]),
________________"market_status": cp_ex["status"],
________________"market_scale": cp_ex["scale"],
________________"market_high_vol": cp_ex.get("high_vol", False),
________________"macro_status": macro_info["risk_level"],
________________"macro_risk_score": macro_info.get("macro_risk_score", 0),
________________"news_status": n_chk["status"],
________________"news_risk_score": n_chk.get("news_risk_score"),
________________"ai_status_t3": r.get("AI_Status_T3", "DISABLED"),
________________"prediction": {"p3": r["AI_Prob_T3"] if r.get("AI_Status_T3") != "DISABLED" else None},
________________"risk_metrics": {"curr_p": pc_c, "atr_val": float(r["ATR_Val"]), "sl_p": sl_3, "tp_p": tp_3, "rr_ratio": rr_3},
________________"horizon": "T3",
________________"is_t3_rebound": is_reb_c,
________________"portfolio_risk": evaluate_portfolio_risk(sym_c, nav_tab2),
________________"roundtrip_cost_pct": ROUNDTRIP_COST_PCT,
________________"model_version": MODEL_VERSION
____________})
____________sl_10, tp_10 = float(r["SL_Swing"]), float(r["TP_Swing"])
____________rr_10 = round(max(tp_10 - pc_c, 0.0) / max(pc_c - sl_10, 10.0), 2)
____________sim_10 = run_master_simulation({
________________"symbol": sym_c,
________________"sm_tradable": sm_ok_c,
________________"sm_trading_status": sm_st_c,
________________"sm_gap_reason": sm_gap_c,
________________"sm_scope_allowed": sm_scope_ok_c,
________________"data_status": r.get("Data_Status", "DATA_OK"),
________________"market_status": cp_ex["status"],
________________"market_scale": cp_ex["scale"],
________________"market_high_vol": cp_ex.get("high_vol", False),
________________"macro_status": macro_info["risk_level"],
________________"macro_risk_score": macro_info.get("macro_risk_score", 0),
________________"news_status": n_chk["status"],
________________"news_risk_score": n_chk.get("news_risk_score"),
________________"ai_status_t10": r.get("AI_Status_T10", "DISABLED"),
________________"prediction": {"p10": r["AI_Prob_T10"] if r.get("AI_Status_T10") != "DISABLED" else None},
________________"risk_metrics": {"curr_p": pc_c, "atr_val": float(r["ATR_Val"]), "sl_p": sl_10, "tp_p": tp_10, "rr_ratio": rr_10},
________________"horizon": "T10",
________________"is_t3_rebound": False,
________________"portfolio_risk": evaluate_portfolio_risk(sym_c, nav_tab2),
________________"roundtrip_cost_pct": ROUNDTRIP_COST_PCT,
________________"model_version": MODEL_VERSION
____________})
____________sim_2 = run_master_simulation({
________________"symbol": sym_c,
________________"sm_tradable": sm_ok_c,
________________"sm_trading_status": sm_st_c,
________________"sm_gap_reason": sm_gap_c,
________________"sm_scope_allowed": sm_scope_ok_c,
________________"data_status": r.get("Data_Status", "DATA_OK"),
________________"data_timestamp": r.get("Data_Timestamp", now_log_ts[:10]),
________________"market_status": cp_ex["status"],
________________"market_scale": cp_ex["scale"],
________________"market_high_vol": cp_ex.get("high_vol", False),
________________"macro_status": macro_info["risk_level"],
________________"macro_risk_score": macro_info.get("macro_risk_score", 0),
________________"news_status": n_chk["status"],
________________"news_risk_score": n_chk.get("news_risk_score"),
________________"ai_status_t2": r.get("AI_Status_T2", "DISABLED"),
________________"prediction": {"p2": r["AI_Prob_T2"] if r.get("AI_Status_T2") != "DISABLED" else None},
________________"risk_metrics": {"curr_p": pc_c, "atr_val": float(r["ATR_Val"]), "sl_p": sl_3, "tp_p": tp_3, "rr_ratio": rr_3},
________________"horizon": "T2",
________________"is_t3_rebound": False,
________________"portfolio_risk": evaluate_portfolio_risk(sym_c, nav_tab2),
________________"roundtrip_cost_pct": ROUNDTRIP_COST_PCT,
________________"model_version": MODEL_VERSION
____________})
____________sim_map_t2[sym_c] = sim_2
____________sim_map_t3[sym_c] = sim_3
____________sim_map_t10[sym_c] = sim_10
____________m_stat_t2_list.append(sim_2["status"])
____________m_stat_t3_list.append(sim_3["status"])
____________m_stat_t10_list.append(sim_10["status"])
____________trace_t2_list.append(sim_2["decision_reason"])
____________trace_t3_list.append(sim_3["decision_reason"])
____________exp_r2 = float(sim_2.get("expected_ret_t2", 0.0))
____________ret_score_2 = float(np.clip(((exp_r2 + 2.0) / 8.0) * 100.0, 0.0, 100.0))
____________safety_score_2 = float(np.clip(100.0 - float(sim_2["probabilities"].get("mc_prob_loss_t2", 50.0)), 0.0, 100.0))
____________mom_q_val = float(r.get("Mom_Quality", 0.0))
____________t2_comp_score = round(0.35 * float(r.get("AI_Prob_T2", 0.0)) + 0.25 * ret_score_2 + 0.25 * mom_q_val + 0.15 * safety_score_2, 1)
____________t2_comp_list.append(t2_comp_score)
____________if float(r.get("Ret_2D", 0.0)) > 0 and r.get("Is_Liquid") == True:
________________pred_id_2 = f"{scan_id_now}_{now_log_ts}_{sym_c}_T2_{MODEL_VERSION}"
________________if not any(x.get("key") == pred_id_2 for x in st.session_state.rejected_signals):
____________________t2_detail = f"AI_Prob_T2: {r.get('AI_Prob_T2', 0):.1f}% | MC_Up: {sim_2['probabilities']['mc_prob_up_t2']:.1f}% | ExpRet: {exp_r2:+.2f}% | MomQ: {mom_q_val} ({r.get('Mom_Flag','OK')}) | Comp: {t2_comp_score}"
____________________st.session_state.rejected_signals.append({
________________________"key": pred_id_2, "Prediction_ID": pred_id_2, "Scan_ID": scan_id_now,
________________________"Prediction_Timestamp": now_log_ts, "Thời gian": now_log_ts,
________________________"Data_Timestamp": r.get("Data_Timestamp", ""),
________________________"Model_Version": MODEL_VERSION, "roundtrip_cost_pct": float(ROUNDTRIP_COST_PCT),
________________________"Mã CP": sym_c, "Khung": "T2", "Trạng thái": sim_2["status"],
________________________"Giá lúc phát tín hiệu": int(pc_c),
________________________"Mẫu hình gốc": t2_detail,
________________________"Lý do Master Engine từ chối": sim_2["decision_reason"] if sim_2["status"] in ["APPROVED", "WARNING"] else (" | ".join(sim_2["rejection_reasons"]) if sim_2.get("rejection_reasons") else sim_2["decision_reason"]),
________________________"Evaluation_Date": "PENDING_T+2", "Realized_Return": "PENDING", "Outcome": "PENDING"
____________________})
____________elif is_buy_cand and sim_3["status"] in ["REJECTED", "DATA_UNAVAILABLE"]:
________________first_why = sim_3["rejection_reasons"][0] if sim_3.get("rejection_reasons") else "UNKNOWN"
________________reason_bucket = first_why.split("(")[0].strip()
________________bucket_today_cnt = sum(1 for x in st.session_state.rejected_signals if str(x.get("Thời gian", "")).startswith(now_log_ts[:10]) and x.get("Khung") == "T3" and reason_bucket in str(x.get("Lý do Master Engine từ chối", "")))
________________rec_key = f"{scan_id_now}_{now_log_ts}_{sym_c}_T3_{MODEL_VERSION}"
________________if bucket_today_cnt < 1 and not any(x.get("key") == rec_key for x in st.session_state.rejected_signals):
____________________st.session_state.rejected_signals.append({
________________________"key": rec_key, "Prediction_ID": rec_key, "Scan_ID": scan_id_now,
________________________"Prediction_Timestamp": now_log_ts, "Thời gian": now_log_ts,
________________________"Data_Timestamp": r.get("Data_Timestamp", ""),
________________________"Model_Version": MODEL_VERSION, "roundtrip_cost_pct": float(ROUNDTRIP_COST_PCT),
________________________"Mã CP": sym_c, "Khung": "T3", "Trạng thái": sim_3["status"],
________________________"Giá lúc phát tín hiệu": int(pc_c), "Mẫu hình gốc": r["Khuyến nghị"],
________________________"Lý do Master Engine từ chối": " | ".join(sim_3["rejection_reasons"]),
________________________"Evaluation_Date": "PENDING_T+3", "Realized_Return": "PENDING", "Outcome": "PENDING"
____________________})
________df_raw["Master Gate (T+2)"] = m_stat_t2_list
________df_raw["Master Gate (T+3)"] = m_stat_t3_list
________df_raw["Master Gate (T+10)"] = m_stat_t10_list
________df_raw["Decision Trace (T+3)"] = trace_t3_list
________df_raw["T2_Composite"] = t2_comp_list
________df_raw["Điểm DL"] = df_raw["Data_Score"].apply(lambda s: f"{int(s)}/100")
________def _pick_validated_top(df_cand: pd.DataFrame, sort_cols: list, sim_dict: dict, max_per_sector: int = 2, top_n: int = 5) -> list:
____________df_s = df_cand.sort_values(by=sort_cols + ["Mã CP"], ascending=[False]*len(sort_cols) + [True])
____________picked, sec_cnt = list(), {}
____________for _, r in df_s.iterrows():
________________sec = str(r.get("Ngành", "Khác"))
________________if sec != "Khác" and sec_cnt.get(sec, 0) >= max_per_sector:
____________________continue
________________sym_c = str(r.get("Mã CP", ""))
________________sim_c = sim_dict.get(sym_c)
________________if not sim_c or sim_c["status"] not in ["APPROVED", "WARNING"]:
____________________continue
________________picked.append((r, sim_c))
________________sec_cnt[sec] = sec_cnt.get(sec, 0) + 1
________________if len(picked) >= top_n:
____________________break
____________return picked
________cur_sm_map, cur_sm_meta = get_bulk_security_master()
________active_op_mode = cur_sm_meta.get("operating_mode", "SAFE_MODE") if isinstance(cur_sm_meta, dict) else "SAFE_MODE"
________allowed_scopes_top = cur_sm_meta.get("allowed_scopes", []) if isinstance(cur_sm_meta, dict) else []
________allow_top_picks = (active_op_mode in ("NORMAL", "DEGRADED")) and (len(allowed_scopes_top) > 0)
________# HANG 1: TOP 5 LUOT SONG NGAN HAN (CHI LAY MA DA QUA CONG APPROVED / WARNING VA XAC MINH SM)
________st.markdown("### ⚡ HÀNG 1: TOP CỔ PHIẾU LƯỚT SÓNG NGẮN HẠN (T+3 ĐẾN T+5 — Đã qua Master Simulation Engine)")
________cond_short = (
____________(allow_top_picks) &
____________(df_raw["SM_Tradable"] == True) &
____________(df_raw["Sàn"].isin(allowed_scopes_top)) &
____________(df_raw["Master Gate (T+3)"].isin(["APPROVED", "WARNING"])) &
____________(df_raw["Is_Liquid"] == True) &
____________(df_raw["Score_Short"] >= 68) &
____________(
________________(df_raw["Khuyến nghị"].str.contains("BÙNG NỔ|MUA ĐẸP") & (df_raw["Giá hiện tại (đ)"] <= df_raw["Max_Buy_Short"])) |
________________(df_raw["Khuyến nghị"].str.contains("SĂN NHỊP HỒI"))
____________)
________)
________picks_short_list = _pick_validated_top(df_raw[cond_short], ["Score_Short", "AI_Prob_T3", "NN_Net_K"], sim_map_t3, max_per_sector=2, top_n=5)
________if picks_short_list:
____________scols = st.columns(len(picks_short_list))
____________for idx, (pr, sim_s) in enumerate(picks_short_list):
________________pc, psl, ptp = float(pr["Giá hiện tại (đ)"]), float(pr["Cắt lỗ (đ)"]), float(pr["Chốt lời (đ)"])
________________eff_v = nav_tab2 * sim_s["scale"]
________________sh = min((int((eff_v * 0.02)/max(pc - psl, 10.0)) // 100) * 100, (int(eff_v/pc) // 100) * 100) if eff_v > 0 else 0
________________with scols[idx]:
____________________tp_pct = ((ptp - pc) / pc) * 100
____________________sl_pct = ((psl - pc) / pc) * 100
____________________atr_v = max(float(pr["ATR_Val"]), 10.0)
____________________trail_be = round_vn_tick(pc + 1.5 * atr_v, pr["Sàn"])
____________________st.success(f"#{idx+1}. {pr['Mã CP']} ({pr['Sàn']}) | {pr['Ngành']} [{sim_s['status']}]\n\nĐiểm T+3: {pr['Score_Short']}/100đ ({pr['AI Xác suất T+3']})")
____________________st.write(f"• Giá TT: {pc:,.0f}đ | Vol: {pr['Vol (%)']} | {pr['Khối ngoại (NN)']}")
____________________st.write(f"• 🔮 Mô phỏng T+10: Kỳ vọng {sim_s['expected_return']:+.1f}% | Chạm TP trước: {sim_s['probabilities']['tp_first']}%")
____________________max_b_disp = round_vn_tick(pc * 1.02, pr["Sàn"]) if "SĂN NHỊP HỒI" in str(pr["Khuyến nghị"]) else pr["Max_Buy_Short"]
____________________st.write(f"• Giá mua tối đa: <= {max_b_disp:,.0f}đ | Cắt lỗ: <{psl:,.0f}đ ({sl_pct:.1f}%)")
____________________st.write(f"• 🎯 Chốt lời: {ptp:,.0f}đ ({tp_pct:+.1f}%) | Hòa vốn: {trail_be:,.0f}đ")
____________________st.write(f"• 💼 Đi vốn gợi ý: {sh:,} CP (~{(sh * pc)/1e6:,.1f}tr)" if sh > 0 else "• 💼 Đi vốn: 0 CP (Vượt 2% rủi ro)")
________else:
____________st.info("Hiện chưa có mã nào vượt qua đầy đủ 9 bước kiểm soát của Master Simulation Engine để lướt sóng T+3 an toàn.")
________# HANG 2: TOP 5 SONG TRUNG HAN (CHI LAY MA DA QUA CONG APPROVED / WARNING VA XAC MINH SM)
________st.markdown("### 🏛️ HÀNG 2: TOP CỔ PHIẾU SÓNG TRUNG HẠN (3 Tuần – Vài Tháng | Đã qua Master Simulation Engine)")
________cond_swing = (
____________(allow_top_picks) &
____________(df_raw["SM_Tradable"] == True) &
____________(df_raw["Sàn"].isin(allowed_scopes_top)) &
____________(df_raw["Master Gate (T+10)"].isin(["APPROVED", "WARNING"])) &
____________(df_raw["Is_Liquid"] == True) &
____________(df_raw["Score_Swing"] >= 65) &
____________(~df_raw["Khuyến nghị"].str.contains("BẪY GIÁ|CẢNH BÁO BÁN|PHÂN KỲ ÂM|QUA ĐIỂM MUA|ĐỨNG NGOÀI"))
________)
________picks_swing_list = _pick_validated_top(df_raw[cond_swing], ["Score_Swing", "AI_Prob_T10", "NN_Net_K"], sim_map_t10, max_per_sector=2, top_n=5)
________if picks_swing_list:
____________wcols = st.columns(len(picks_swing_list))
____________for idx, (pr, sim_w) in enumerate(picks_swing_list):
________________pc, psl_w, ptp_w = float(pr["Giá hiện tại (đ)"]), float(pr["SL_Swing"]), float(pr["TP_Swing"])
________________eff_v = nav_tab2 * sim_w["scale"]
________________sh_w = min((int((eff_v * 0.02)/max(pc - psl_w, 10.0)) // 100) * 100, (int(eff_v/pc) // 100) * 100) if eff_v > 0 else 0
________________roe_txt = f"ROE {pr['ROE']}%" if pd.notna(pr['ROE']) else "Cơ bản ổn"
________________with wcols[idx]:
____________________tp_pct_w = ((ptp_w - pc) / pc) * 100
____________________sl_pct_w = ((psl_w - pc) / pc) * 100
____________________st.info(f"#{idx+1}. {pr['Mã CP']} ({pr['Sàn']}) | {pr['Ngành']} [{sim_w['status']}]\n\nĐiểm Trung hạn: {pr['Score_Swing']}/100đ ({pr['SEPA / VCP']})")
____________________st.write(f"• Giá TT: {pc:,.0f}đ | {roe_txt} | RS20: {pr['RS (20P)']}")
____________________st.write(f"• 🔮 Mô phỏng T+10: Kỳ vọng {sim_w['expected_return']:+.1f}% | Chạm TP trước: {sim_w['probabilities']['tp_first']}%")
____________________st.write(f"• Vùng gom nền: {pr['Vùng mua (đ)']}đ | Cắt lỗ ĐC: <{psl_w:,.0f}đ ({sl_pct_w:.1f}%)")
____________________st.write(f"• 🎯 Mục tiêu sóng lớn: {ptp_w:,.0f}đ ({tp_pct_w:+.1f}%)")
____________________st.write(f"• 💼 Đi vốn gợi ý: {sh_w:,} CP (~{(sh_w * pc)/1e6:,.1f}tr)" if sh_w > 0 else "• 💼 Đi vốn: 0 CP (Vượt 2% rủi ro)")
________else:
____________st.info("Chưa có cổ phiếu nào vượt qua đầy đủ 9 bước kiểm soát của Master Simulation Engine để nắm giữ trung hạn.")
________# HANG 3: AI DU BAO CO PHIEU TANG TIEP TAI PHIEN CHIEU T+2 (XEP HANG THEO T2_COMPOSITE SAU KHI QUA MASTER GATE)
________st.markdown(f"### 🔥 HÀNG 3: AI DỰ BÁO CỔ PHIẾU TĂNG TIẾP (Phiên chiều T+2 | Chi phí {ROUNDTRIP_COST_PCT:.2f}% — Đã qua Master Gate)")
________missing_mom_df = df_raw[(df_raw["Is_Liquid"] == True) & (df_raw["Ret_2D"] > 0.0) & (df_raw["Mom_Flag"] != "OK")]
________cond_t2_cont = (
____________(allow_top_picks) &
____________(df_raw["SM_Tradable"] == True) &
____________(df_raw["Sàn"].isin(allowed_scopes_top)) &
____________(df_raw["Master Gate (T+2)"].isin(["APPROVED", "WARNING"])) &
____________(df_raw["Is_Liquid"] == True) &
____________(df_raw["Ret_2D"] > 0.0) &
____________(df_raw["Mom_Flag"] == "OK") &
____________(df_raw["AI_Prob_T2"] >= 50.0)
________)
________picks_t2_list = _pick_validated_top(df_raw[cond_t2_cont], ["T2_Composite", "AI_Prob_T2", "Ret_2D"], sim_map_t2, max_per_sector=2, top_n=5)
________blocked_t2_df = df_raw[(df_raw["Is_Liquid"] == True) & (df_raw["Ret_2D"] > 0.0) & (~df_raw["Master Gate (T+2)"].isin(["APPROVED", "WARNING"]))]
________if len(missing_mom_df) > 0:
____________st.caption(f"⚠️ **Kiểm soát dữ liệu động lượng:** Đã loại **{len(missing_mom_df)} mã** tăng 2 phiên khỏi xếp hạng Hàng 3 do thiếu đầu vào động lượng (`MISSING_MOM_INPUT`): {', '.join(missing_mom_df['Mã CP'].tolist())}")
________if picks_t2_list:
____________stcols = st.columns(len(picks_t2_list))
____________for idx, (sr, sim_s2) in enumerate(picks_t2_list):
________________sym_s2 = str(sr["Mã CP"])
________________pc_s2, psl_s2, ptp_s2 = float(sr["Giá hiện tại (đ)"]), float(sr["Cắt lỗ (đ)"]), float(sr["Chốt lời (đ)"])
________________gate_st2 = sim_s2["status"]
________________eff_v2 = nav_tab2 * sim_s2["scale"]
________________sh_s2 = min((int((eff_v2 * 0.02)/max(pc_s2 - psl_s2, 10.0)) // 100) * 100, (int(eff_v2/pc_s2) // 100) * 100) if eff_v2 > 0 else 0
________________with stcols[idx]:
____________________st.success(f"#{idx+1}. {sym_s2} ({sr['Sàn']}) | Gate: [{gate_st2}] | Comp: {sr['T2_Composite']}/100\n\nGiá TT: {pc_s2:,.0f}đ | Biến động 2P: {sr['Biến động 2P']} | MomQ: {sr['Mom_Quality']}/100")
____________________st.write(f"• 🤖 AI Prob T+2: {sr['AI_Prob_T2']:.1f}% | MC Up/Loss: {sim_s2['probabilities']['mc_prob_up_t2']:.1f}% / {sim_s2['probabilities']['mc_prob_loss_t2']:.1f}%")
____________________st.write(f"• 💰 Expected Return T+2: {sim_s2['expected_ret_t2']:+.2f}% | Risk Range: {sim_s2['risk_range_t2']}")
____________________st.write(f"• 🛡️ Data Score: {sr['Điểm DL']} | Cắt lỗ: <{psl_s2:,.0f}đ | Chốt lời: {ptp_s2:,.0f}đ")
____________________st.caption(f"📋 Decision Reason: {sim_s2['decision_reason']}")
____________________if sh_s2 > 0:
________________________st.write(f"• ✅ Đi vốn T+2: MUA {sh_s2:,} CP (~{(sh_s2 * pc_s2)/1e6:,.1f}tr)")
____________________else:
________________________st.write("• 💼 Đi vốn: 0 CP (Vượt 2% rủi ro)")
________else:
____________st.info("Hiện chưa có cổ phiếu tăng 2 phiên nào vượt qua được bộ lọc rủi ro T+2 của Master Simulation Gate.")
________if not blocked_t2_df.empty:
____________blk_syms = [f"{r['Mã CP']} (2P: {r['Biến động 2P']} | AI T+2: {r['AI_Prob_T2']:.0f}% | MomQ: {r['Mom_Quality']:.0f})" for _, r in blocked_t2_df.sort_values(by=["T2_Composite", "AI_Prob_T2"], ascending=False).head(8).iterrows()]
____________st.caption(f"🚫 Danh sách theo dõi ứng viên tăng 2 phiên (Không thuộc Top Picks — Đã bị Master Gate T+2 chặn): {', '.join(blk_syms)}")
________st.markdown("### 📋 Bảng Tra Cứu Toàn Thị Trường (Bao gồm cả mã APPROVED, WARNING & REJECTED)")
________df_res = df_raw.sort_values(by=["Alpha (100đ)", "Điểm Số", "GTGD TB20 (Tỷ)"], ascending=[False, False, False])
________if min_liq_bil > 0: df_res = df_res[df_res["Is_Liquid"] == True]
________if only_good_bt: df_res = df_res[df_res["Is_BT_Good"] == True]
________if che_do_loc:
____________for dk in che_do_loc:
________________if "Tăng 3+" in dk: df_res = df_res[df_res["Win_Streak"] >= 3]
________________elif "MUA ĐẸP" in dk: df_res = df_res[df_res["Khuyến nghị"].str.contains("BÙNG NỔ|MUA ĐẸP")]
________________elif "SĂN NHỊP HỒI" in dk: df_res = df_res[df_res["Khuyến nghị"].str.contains("SĂN NHỊP HỒI")]
________________elif "TẠO NỀN ĐÁY" in dk: df_res = df_res[df_res["SEPA / VCP"].str.contains("TẠO NỀN ĐÁY")]
________________elif "ĐỘI LÁI" in dk: df_res = df_res[df_res["Radar Đội Lái"].str.contains("GOM HÀNG|SPRING|ĐẨY GIÁ|THU GOM")]
________________elif "KHỐI NGOẠI" in dk: df_res = df_res[df_res["NN_Net_K"] > 0]
________________elif "SEPA" in dk: df_res = df_res[df_res["SEPA / VCP"].str.contains("SEPA|VCP")]
________________elif "BÁN" in dk: df_res = df_res[df_res["Khuyến nghị"].str.contains("CẢNH BÁO BÁN|BẪY GIÁ|PHÂN KỲ ÂM")]
________df_res = df_res.drop(columns=["Điểm Số", "Is_BT_Good", "Is_Liquid", "Day_Chg", "Vol_Num", "NN_Net_K", "Avg_Hold", "ATR_Val", "Score_Short", "Score_Swing", "AI_Prob_T2", "AI_Prob_T3", "AI_Prob_T10", "AI_OK", "ROE", "Max_Buy_Short", "SL_Swing", "TP_Swing", "Is_SEPA", "Data_Status", "Data_Score", "Data_Timestamp", "AI_Status_T2", "AI_Status_T3", "AI_Status_T10", "Win_Streak", "Streak_Gain", "Streak_Range", "Ret_2D", "Biến động 2P", "Master Gate (T+2)", "Mom_Quality", "Mom_Flag", "T2_Composite", "SM_Tradable", "SM_Trading_Status", "SM_Gap_Reason", "SM_Source", "SM_Verification_Level"], errors="ignore")
________df_res["Scan_ID"] = scan_id_now
________df_res = df_res.rename(columns={"Khuyến nghị": "Mẫu hình Kỹ thuật (Chưa qua Gate)"})
________st.dataframe(df_res, use_container_width=True, hide_index=True)
________csv_scan = df_res.to_csv(index=False).encode('utf-8-sig')
________st.download_button("📥 Tải Bảng Xếp Hạng Cổ Phiếu về máy (CSV)", data=csv_scan, file_name=f"top_co_phieu_alpha_{scan_id_now}.csv", mime="text/csv")
with tab3:
____st.subheader("📝 Paper Trading & Event Ledger Thực Chiến (Vòng Đời OPEN/CLOSED + Kiểm Soát Sức Mua + GitHub Sync)")
____j_stat_now = st.session_state.get("journal_status", "OK")
____j_msg_now = st.session_state.get("journal_msg", "")
____l_stat_now = st.session_state.get("ledger_status", "SYNCED")
____l_msg_now = st.session_state.get("ledger_msg", "")
____if j_stat_now == "ERROR":
________st.error(f"🚨 {j_msg_now}")
____elif j_stat_now in ["EMPTY", "MISSING_TOKEN"] and j_msg_now:
________st.info(f"ℹ️ {j_msg_now}")
____st.caption(f"🔗 **Trạng thái đồng bộ Event Ledger GitHub:** `{l_stat_now}` — {l_msg_now}")
____nav_c1, nav_c2 = st.columns(2)
____nav_paper_init = nav_c1.number_input("💼 Vốn gốc ban đầu (VNĐ):", min_value=1000000, value=100000000, step=1000000, format="%d", key="nav_paper_init")
____cash_adj_vnd = nav_c2.number_input("💵 Điều chỉnh Tiền mặt / Nạp-Rút / Cổ tức (VNĐ):", value=0, step=500000, format="%d", key="cash_adj_vnd", help="Nhập số dương (+) nếu nạp thêm vốn hoặc nhận cổ tức tiền mặt; nhập số âm (-) nếu rút tiền hoặc trừ phí ngoài.")
____# Tinh truoc Tien mat kha dung (Cash Available) de kiem soat suc mua khi khop lenh moi
____pre_cash_used, pre_realized = 0.0, 0.0
____for it_pre in st.session_state.nhat_ky_lenh:
________mc_p = str(it_pre.get("Mã CP", "")).upper().strip()
________gv_p = float(it_pre.get("Giá vào (đ)", 0) or 0)
________sh_p = int(it_pre.get("Khối lượng", 1000) or 1000)
________if not mc_p or gv_p <= 0:
____________continue
________b_cost_p = gv_p * sh_p * 1.0015
________gdt_p = float(it_pre.get("Giá đóng tay (đ)", 0) or 0)
________if gdt_p > 0:
____________pre_realized += (gdt_p * sh_p * 0.9970) - b_cost_p
________elif str(it_pre.get("Vòng đời", "OPEN")) == "CLOSED":
____________pre_realized += (gv_p * sh_p * 0.9970) - b_cost_p
________else:
____________pre_cash_used += b_cost_p
____curr_cash_avail = max(float(nav_paper_init) + float(cash_adj_vnd) + pre_realized - pre_cash_used, 0.0)
____with st.form("form_them_ma"):
________fc1, fc2, fc3, fc4, fc5, fc6 = st.columns((1.1, 1.1, 1.2, 1.2, 1.2, 1.8))
________ma_luu = fc1.text_input("Mã CP:", placeholder="VD: POW, HAG").upper().strip()
________kl_mua = fc2.number_input("Số lượng (lô 100):", min_value=100, value=1000, step=100)
________g_vao_t = fc3.number_input("Giá vào (0=Tự lấy):", min_value=0, value=0, step=50)
________c_lo_t = fc4.number_input("Cắt lỗ (0=Tự tính):", min_value=0, value=0, step=50)
________c_loi_t = fc5.number_input("Chốt lời (0=Tự tính):", min_value=0, value=0, step=50)
________ghi_chu = fc6.text_input("Ghi chú:", value="Điểm mua chuẩn R:R >= 1.5")
________sub_luu = fc6.form_submit_button("➕ Khớp lệnh Paper Trade", type="primary")
____if sub_luu and ma_luu: 
________raw_info_ma = scan_single_stock(ma_luu, min_liq_bil=0.0, iboard_data=iboard_dict, market_regime=vn_compass["status"]) 
________info_ma = raw_info_ma if (isinstance(raw_info_ma, dict) and raw_info_ma.get("__sec_bucket__") == "Valid_OHLCV_Symbols") else None 
________now_str = (datetime.now(timezone.utc) + timedelta(hours=7)).strftime('%Y-%m-%d')
________now_ts_ev = (datetime.now(timezone.utc) + timedelta(hours=7)).strftime('%Y-%m-%d %H:%M')
________if info_ma or g_vao_t > 0:
____________ex_ma = info_ma["Sàn"] if info_ma else "HOSE"
____________raw_gv = float(g_vao_t) if g_vao_t > 0 else float(info_ma["Giá hiện tại (đ)"])
____________# Ap dung truot gia mua 0.15% dong nhat cho ca lenh tu dong lan nhap tay
____________gv = round_vn_tick(raw_gv * 1.0015, ex_ma)
____________max_liq_shares = int(((float(info_ma["GTGD TB20 (Tỷ)"]) * 1e9 * 0.05) / max(gv, 1.0)) // 100) * 100 if info_ma else kl_mua
____________max_cash_shares = int((curr_cash_avail / max(gv * 1.0015, 1.0)) // 100) * 100
____________if max_cash_shares < 100:
________________st.error(f"⛔ TỪ CHỐI KHỚP LỆNH (REJECTED): Tiền mặt khả dụng ({curr_cash_avail:,.0f} đ) không đủ mua tối thiểu 100 CP {ma_luu} giá {gv:,.0f} đ!")
____________else:
________________final_shares = max(100, min(int(kl_mua // 100) * 100, max(max_liq_shares, 100), max_cash_shares))
________________cl = float(c_lo_t) if c_lo_t > 0 else (float(info_ma["Cắt lỗ (đ)"]) if info_ma else round_vn_tick(gv * 0.93, ex_ma))
________________cloi = float(c_loi_t) if c_loi_t > 0 else (float(info_ma["Chốt lời (đ)"]) if info_ma else round_vn_tick(gv * 1.10, ex_ma))
________________st.session_state.nhat_ky_lenh.append({"Ngày vào": now_str, "Mã CP": ma_luu, "Vòng đời": "OPEN", "Khối lượng": final_shares, "Giá vào (đ)": round(gv, 0), "Cắt lỗ (đ)": round(cl, 0), "Chốt lời (đ)": round(cloi, 0), "Giá đóng tay (đ)": 0.0, "Ngày đóng": "", "Ghi chú": ghi_chu})
________________save_journal_to_github(st.session_state.nhat_ky_lenh)
________________st.session_state.event_ledger.append({"key": f"FILL_{now_ts_ev}_{ma_luu}", "Thời gian": now_ts_ev, "Loại sự kiện": "ORDER_FILLED", "Mã CP": ma_luu, "Khung": "T3", "Giá": round(gv, 0), "Chi tiết": f"Khớp {final_shares:,} CP | SL {cl:,.0f} | TP {cloi:,.0f} | {ghi_chu}"})
________________save_event_ledger_to_github(st.session_state.event_ledger)
________________st.success(f"✅ FILLED -> OPEN: Đã khớp {final_shares:,} CP {ma_luu} giá {gv:,.0f}đ (trượt giá 0.15%, sức mua còn {curr_cash_avail - final_shares*gv*1.0015:,.0f} đ)!")
________________st.rerun()
____if st.session_state.nhat_ky_lenh:
________df_edit = pd.DataFrame(st.session_state.nhat_ky_lenh)
________if "Khối lượng" not in df_edit.columns:
____________df_edit["Khối lượng"] = 100
________df_edit["Khối lượng"] = pd.to_numeric(df_edit["Khối lượng"], errors="coerce").fillna(100).astype(int)
________pref_cols = [c for c in ["Ngày vào", "Mã CP", "Khối lượng", "Giá vào (đ)", "Cắt lỗ (đ)", "Chốt lời (đ)", "Giá đóng tay (đ)", "Ngày đóng", "Vòng đời", "Ghi chú"] if c in df_edit.columns]
________other_cols = [c for c in df_edit.columns if c not in pref_cols]
________df_edit = df_edit[pref_cols + other_cols]
________edited_df = st.data_editor(
____________df_edit,
____________num_rows="dynamic",
____________use_container_width=True,
____________column_config={
________________"Khối lượng": st.column_config.NumberColumn("Khối lượng (CP)", min_value=100, step=100, format="%d"),
________________"Giá vào (đ)": st.column_config.NumberColumn("Giá vào (đ)", min_value=0, step=50, format="%d"),
________________"Cắt lỗ (đ)": st.column_config.NumberColumn("Cắt lỗ (đ)", min_value=0, step=50, format="%d"),
________________"Chốt lời (đ)": st.column_config.NumberColumn("Chốt lời (đ)", min_value=0, step=50, format="%d"),
________________"Giá đóng tay (đ)": st.column_config.NumberColumn("Giá đóng tay (đ)", min_value=0, step=50, format="%d")
____________},
____________key="editor_nk"
________)
________btn_c1, btn_c2, btn_c3 = st.columns((1.5, 2.2, 1.3))
________if btn_c1.button("💾 Lưu & Cập nhật Sổ cái", use_container_width=True):
____________new_records = edited_df.to_dict('records')
____________st.session_state.nhat_ky_lenh = new_records
____________if save_journal_to_github(new_records):
________________st.toast("✅ Đã lưu vĩnh viễn Sổ cái Paper Trading lên GitHub!")
____________st.rerun()
________del_options = [f"Dòng {i+1}: {r.get('Mã CP','')} ({int(r.get('Khối lượng',1000)):,} CP | Giá {float(r.get('Giá vào (đ)',0)):,.0f}đ)" for i, r in enumerate(st.session_state.nhat_ky_lenh)]
________sel_del = btn_c2.selectbox("Chọn dòng cần xóa:", del_options, label_visibility="collapsed")
________if btn_c3.button("🗑️ Xóa dòng đã chọn", use_container_width=True):
____________del_idx = del_options.index(sel_del)
____________st.session_state.nhat_ky_lenh.pop(del_idx)
____________if save_journal_to_github(st.session_state.nhat_ky_lenh):
________________st.toast("🗑️ Đã xóa dòng và cập nhật GitHub!")
____________st.rerun()
________bang_cd = []
________cash_used_open = 0.0
________market_val_open = 0.0
________realized_pnl_vnd = 0.0
________closed_wins, closed_total = 0, 0
________for it in edited_df.to_dict('records'):
____________mc = str(it.get("Mã CP", "")).upper().strip()
____________gv = float(it.get("Giá vào (đ)", 0) or 0)
____________sh_it = int(it.get("Khối lượng", 1000) or 1000)
____________if not mc or gv <= 0: continue
____________gdt = float(it.get("Giá đóng tay (đ)", 0) or 0)
____________buy_cost_vnd = gv * sh_it * 1.0015
____________if gdt > 0:
________________gk, kq_nk, nd = gdt, ("✅ ĐÃ CHỐT LÃI" if ((gdt-gv)/gv*100-0.45)>0 else "🔻 ĐÃ CẮT LỖ"), str(it.get("Ngày đóng", ""))
________________sell_net_vnd = gk * sh_it * (1.0 - 0.0030)
________________pnl_vnd = sell_net_vnd - buy_cost_vnd
________________realized_pnl_vnd += pnl_vnd
________________closed_total += 1
________________if pnl_vnd > 0: closed_wins += 1
____________else:
________________rt_item = iboard_dict.get(mc, {}) if iboard_dict else {}
________________gk, kq_nk, nd = check_journal_trade_history(mc, str(it.get("Ngày vào", "")), gv, float(it.get("Cắt lỗ (đ)", 0) or 0), float(it.get("Chốt lời (đ)", 0) or 0), float(rt_item.get("close", 0) or 0), float(rt_item.get("high", 0) or 0), float(rt_item.get("low", 0) or 0))
________________sell_est_vnd = gk * sh_it * (1.0 - 0.0030)
________________pnl_vnd = sell_est_vnd - buy_cost_vnd
________________if "🎉 ĐẠT CHỐT LỜI" in kq_nk or "🛑" in kq_nk:
____________________realized_pnl_vnd += pnl_vnd
____________________closed_total += 1
____________________if pnl_vnd > 0: closed_wins += 1
________________else:
____________________cash_used_open += buy_cost_vnd
____________________market_val_open += sell_est_vnd
____________pnl_net_pct = (pnl_vnd / max(buy_cost_vnd, 1.0)) * 100.0
____________bang_cd.append({"Ngày vào": it.get("Ngày vào", ""), "Mã CP": mc, "KL (CP)": f"{sh_it:,}", "Giá vào": round(gv, 0), "Giá TT/Khớp": round(gk, 0), "Ngày đóng": nd, "Lãi/Lỗ ròng (đ)": f"{pnl_vnd:+,.0f} đ", "Lãi/Lỗ (%)": f"{pnl_net_pct:+.2f}%", "Trạng thái": kq_nk, "Ghi chú": it.get("Ghi chú", "")})
________effective_base_nav = float(nav_paper_init) + float(cash_adj_vnd)
________total_nav_now = effective_base_nav + realized_pnl_vnd + (market_val_open - cash_used_open)
________cash_avail = effective_base_nav + realized_pnl_vnd - cash_used_open
________nav_chg_pct = ((total_nav_now - effective_base_nav) / max(effective_base_nav, 1.0)) * 100.0
________wr_paper = (closed_wins / closed_total * 100.0) if closed_total > 0 else 0.0
________pm1, pm2, pm3, pm4 = st.columns(4)
________pm1.metric("Tổng Tài Sản Ròng (NAV)", f"{total_nav_now:,.0f} đ", f"{nav_chg_pct:+.2f}% so với vốn gốc")
________pm2.metric("Tiền Mặt Khả Dụng", f"{cash_avail:,.0f} đ", f"Đang giải ngân: {(cash_used_open/max(total_nav_now,1))*100:.1f}%", delta_color="off")
________pm3.metric("Lãi/Lỗ Đã Chốt (Realized)", f"{realized_pnl_vnd:+,.0f} đ", f"Win Rate: {wr_paper:.1f}% ({closed_wins}/{closed_total} lệnh)", delta_color="off")
________pm4.metric("Lãi/Lỗ Tạm Tính (Open)", f"{(market_val_open - cash_used_open):+,.0f} đ", f"Giá trị CP: {market_val_open:,.0f} đ", delta_color="off")
________if bang_cd:
____________st.dataframe(pd.DataFrame(bang_cd), use_container_width=True, hide_index=True)
____else:
________st.info("Sổ cái Paper Trading hiện đang trống (hoặc chưa kết nối được GitHub). Hãy nhập lệnh ở form trên để bắt đầu theo dõi mô phỏng thực chiến.")
____# Gop nhat ky tin hieu trong phien vao Event Ledger & tu dong cham diem ket qua thuc te (Outcome Evaluator V10.0.7-Final)
____ledger_dirty = False
____if st.session_state.get("rejected_signals"):
________existing_keys = {str(x.get("key", "")) for x in st.session_state.event_ledger}
________for rj in st.session_state.rejected_signals:
____________rk = str(rj.get("key", ""))
____________if rk and rk not in existing_keys:
________________raw_c_rj = rj.get("roundtrip_cost_pct")
________________try:
____________________valid_c_rj = float(raw_c_rj) if (raw_c_rj is not None and pd.notna(raw_c_rj) and str(raw_c_rj).strip() != "") else None
____________________if valid_c_rj is not None and not (0.0 < valid_c_rj <= 5.0):
________________________valid_c_rj = None
________________except Exception:
____________________valid_c_rj = None
________________init_outcome = rj.get("Outcome", "PENDING") if valid_c_rj is not None else "LEGACY_INCOMPLETE"
________________st.session_state.event_ledger.append({
____________________"key": rk,
____________________"Prediction_ID": rj.get("Prediction_ID", rk),
____________________"Scan_ID": rj.get("Scan_ID", ""),
____________________"Prediction_Timestamp": rj.get("Prediction_Timestamp", rj.get("Thời gian", "")),
____________________"Data_Timestamp": rj.get("Data_Timestamp", ""),
____________________"Model_Version": rj.get("Model_Version", MODEL_VERSION),
____________________"roundtrip_cost_pct": valid_c_rj,
____________________"Loại sự kiện": f"SIGNAL_{rj.get('Trạng thái', 'REJECTED')}",
____________________"Mã CP": rj.get("Mã CP", ""),
____________________"Khung": rj.get("Khung", "T3"),
____________________"Giá": rj.get("Giá lúc phát tín hiệu", 0),
____________________"Evaluation_Date": rj.get("Evaluation_Date", ""),
____________________"Realized_Return": rj.get("Realized_Return", "PENDING") if valid_c_rj is not None else "N/A",
____________________"Outcome": init_outcome,
____________________"Chi tiết": f"[{rj.get('Mẫu hình gốc', '')}] {rj.get('Lý do Master Engine từ chối', '')}"
________________})
________________existing_keys.add(rk)
________________ledger_dirty = True
____if st.session_state.get("event_ledger"):
________st.session_state.event_ledger, eval_cnt = evaluate_pending_ledger_outcomes(st.session_state.event_ledger)
________if eval_cnt > 0:
____________ledger_dirty = True
________if ledger_dirty:
____________save_event_ledger_to_github(st.session_state.event_ledger)
________with st.expander(f"📒 EVENT LEDGER & OUTCOME EVALUATOR ({len(st.session_state.event_ledger)} sự kiện — Trạng thái: {st.session_state.get('ledger_status', 'SYNCED')})", expanded=False):
____________ev_c1, ev_c2 = st.columns(2)
____________if ev_c1.button("🧪 Đối chiếu & Chấm điểm Kết quả Thực tế (T+2/T+3/T+10)", key="btn_eval_ledger", use_container_width=True):
________________st.session_state.event_ledger, n_up = evaluate_pending_ledger_outcomes(st.session_state.event_ledger)
________________if save_event_ledger_to_github(st.session_state.event_ledger):
____________________st.toast(f"✅ Đã đối chiếu giá thực tế và cập nhật {n_up} bản ghi lên GitHub!")
____________________st.rerun()
____________if ev_c2.button("🔄 Đồng bộ Event Ledger lên GitHub ngay", key="btn_sync_ledger", use_container_width=True):
________________if save_event_ledger_to_github(st.session_state.event_ledger):
____________________st.toast("✅ Đã đồng bộ Event Ledger lên GitHub!")
____________________st.rerun()
____________df_ev_disp = pd.DataFrame(st.session_state.event_ledger).drop(columns=["key"], errors="ignore")
____________st.dataframe(df_ev_disp, use_container_width=True, hide_index=True)
"""
exec('\n'.join((' ' * (len(l) - len(l.lstrip(chr(95))))) + l.lstrip(chr(95)) for l in raw_code.strip().splitlines()))
