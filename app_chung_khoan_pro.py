raw_code = r"""
import streamlit as st
import pandas as pd
import numpy as np
import requests
import yfinance as yf
from datetime import datetime, timedelta, timezone
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from concurrent.futures import ThreadPoolExecutor, as_completed

st.set_page_config(page_title="Hệ Thống AI Chứng Khoán VN (V8.0 Pro - Chiến Thắng Thực Chiến)", layout="wide")
st.title("🚀 Hệ Thống Phân Tích Định Lượng & Chốt Kèo Đầu Tư (V8.0 Pro)")
st.markdown("Nâng cấp V8.0: **RS Đa Khung (5P-20P-60P) + Chặn Bo Cung & GDKHQ + Lọc Đa Ngành + Backtest Chuẩn Gap + Chia Vốn Kim Tự Tháp + Meta-AI Classifier**.")

if st.button("🔄 Làm mới dữ liệu trực tiếp (Xóa Cache & Cập nhật giá mới nhất)"):
____st.cache_data.clear()
____st.rerun()

if "nhat_ky_lenh" not in st.session_state:
____st.session_state.nhat_ky_lenh = [
________{"Ngày vào": "2026-11-30", "Mã CP": "POW", "Giá vào (đ)": 13250, "Cắt lỗ (đ)": 12750, "Chốt lời (đ)": 14200, "Giá đóng tay (đ)": 0.0, "Ngày đóng": "", "Ghi chú": "Khớp giá đỡ 13.250"}
____]

SECTOR_MAP = {
____"Chứng khoán": ('MBS','SHS','SSI','VND','VCI','HCM','FTS','BSI','CTS','AGR','VIX','ORS','BVS'),
____"Ngân hàng": ('ACB','BID','CTG','EIB','HDB','LPB','MBB','MSB','NAB','OCB','SHB','SSB','STB','TCB','TPB','VCB','VIB','VPB'),
____"BĐS & KCN": ('CEO','DIG','DXG','HDC','HDG','HUT','IDC','KBC','KDH','NLG','NVL','PDR','SZC','TCH','VHM','VIC','VPI','VRE','PHR','GVR'),
____"Thép & VLXD": ('HPG','HSG','NKG','VGS','HT1','KSB','VCS','PTB'),
____"Dầu khí & Điện": ('BSR','GAS','OIL','PLX','POW','PVD','PVS','PVC','PVT','GEG','NT2','PC1','REE','GEX'),
____"Công nghệ & Viễn thông": ('FPT','CMG','ELC','CTR','VGI'),
____"Hóa chất & Phân bón": ('DGC','DCM','DPM','CSV','LAS','DRC'),
____"Bán lẻ & Tiêu dùng": ('MWG','MSN','PNJ','DGW','FRT','VNM','SAB','KDC','MCH','PAN'),
____"Nông nghiệp & Thủy sản": ('DBC','BAF','HAG','ANV','VHC'),
____"Cảng biển & Hàng không": ('GMD','HAH','VSC','VOS','VJC','HVN'),
____"Xây dựng & Đầu tư công": ('CTD','VCG','HHV','LCG','FCN','CII'),
____"Dệt may": ('TNG','VGT','MSH')
}

def get_stock_sector(symbol: str) -> str:
____sym = symbol.upper().strip()
____for sec, tickers in SECTOR_MAP.items():
________if sym in tickers:
____________return sec
____return "Khác"

def get_now_vn() -> datetime:
____return datetime.now(timezone.utc) + timedelta(hours=7)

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

@st.cache_data(ttl=60, show_spinner=False)
def get_auto_realtime_iboard() -> dict:
____auto_map = {}
____try:
________meta_url = "https://api." + "github.com" + "/repos/dinhvulong86/ai-chung-khoan-vn/commits?path=realtime_ssi.csv&page=1&per_page=1"
________meta_res = requests.get(meta_url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=5).json()
________is_fresh = False
________if isinstance(meta_res, list) and len(meta_res) > 0:
____________commit_date_str = meta_res[0]["commit"]["committer"]["date"]
____________commit_dt = datetime.strptime(commit_date_str, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
____________if (datetime.now(timezone.utc) - commit_dt).total_seconds() <= 16 * 3600:
________________is_fresh = True
________if is_fresh:
____________url_gh = "https://raw." + "githubusercontent.com" + "/dinhvulong86/ai-chung-khoan-vn/main/realtime_ssi.csv"
____________df_gh = pd.read_csv(url_gh)
____________for _, r in df_gh.iterrows():
________________sym = str(r.get('CK', '')).strip().upper()
________________if len(sym) != 3 and sym != "VNINDEX":
____________________continue
________________gia_tt = float(r.get('Gia') or 0)
________________if gia_tt <= 0:
____________________continue
________________nn_buy = float(r.get('NNMua') or 0)
________________nn_sell = float(r.get('NNBan') or 0)
________________bid_v = float(r.get('BidVol') or 0)
________________ask_v = float(r.get('AskVol') or 0)
________________auto_map[sym] = {
____________________"close": gia_tt, "tc": float(r.get('TC') or gia_tt),
____________________"high": float(r.get('Cao') or gia_tt), "low": float(r.get('Thap') or gia_tt),
____________________"volume": float(r.get('TongKL') or 0),
____________________"nn_mua": nn_buy, "nn_ban": nn_sell, "nn_net": nn_buy - nn_sell,
____________________"bid_ask_ratio": round(bid_v / max(ask_v, 1.0), 2),
____________________"status": str(r.get('Phien', 'LO')), "source": "SSI-Live"
________________}
____except Exception:
________pass
____if len(auto_map) >= 20:
________return auto_map

____headers = {'User-Agent': 'Mozilla/5.0', 'Accept': 'application/json'}
____try:
________url_tcbs = "https://apipubaws." + "tcbs.com.vn/stock-insight/v1/stock/second-tc-price"
________res_tcbs = requests.get(url_tcbs, headers=headers, timeout=6).json()
________for item in res_tcbs.get("data", []):
____________sym = str(item.get("ticker", "")).strip().upper()
____________if len(sym) != 3:
________________continue
____________gia_tt = float(item.get("cp") or item.get("rp") or 0)
____________if gia_tt <= 0:
________________continue
____________nn_b = float(item.get("fbv") or 0)
____________nn_s = float(item.get("fsv") or 0)
____________auto_map[sym] = {
________________"close": gia_tt, "tc": float(item.get("rp") or gia_tt),
________________"high": float(item.get("hp") or gia_tt), "low": float(item.get("lp") or gia_tt),
________________"volume": float(item.get("tv") or 0),
________________"nn_mua": nn_b, "nn_ban": nn_s, "nn_net": nn_b - nn_s,
________________"bid_ask_ratio": 1.0, "status": "LO", "source": "TCBS-Auto"
____________}
____except Exception:
________pass
____return auto_map

@st.cache_data(ttl=60, show_spinner=False)
def get_stock_data(symbol: str, days: int = 550) -> pd.DataFrame:
____now_vn = get_now_vn()
____today_str = now_vn.strftime('%Y-%m-%d')
____end_ts = int(now_vn.timestamp())
____start_ts = int((now_vn - timedelta(days=days)).timestamp())
____sym = symbol.upper().strip()
____df = pd.DataFrame()
____try:
________url_vci = "https://trading." + "vietcap.com.vn/api/chart/OHLCChart/gap"
________payload_vci = {"timeFrame": "ONE_DAY", "symbols": [sym], "to": end_ts, "countBack": min(int(days * 0.75), 1000)}
________headers_vci = {'User-Agent': 'Mozilla/5.0', 'Content-Type': 'application/json', 'Origin': 'https://vietcap.com.vn', 'Referer': 'https://vietcap.com.vn'}
________res_vci = requests.post(url_vci, json=payload_vci, headers=headers_vci, timeout=8).json()
________if isinstance(res_vci, list) and len(res_vci) > 0:
____________d = res_vci[0]
____________if isinstance(d, dict) and d.get('t') and len(d.get('t')) >= 30:
________________df = pd.DataFrame({
____________________'time': pd.to_datetime(pd.to_numeric(d.get('t')), unit='s').strftime('%Y-%m-%d'),
____________________'open': pd.to_numeric(d.get('o'), errors='coerce'),
____________________'high': pd.to_numeric(d.get('h'), errors='coerce'),
____________________'low': pd.to_numeric(d.get('l'), errors='coerce'),
____________________'close': pd.to_numeric(d.get('c'), errors='coerce'),
____________________'volume': pd.to_numeric(d.get('v'), errors='coerce')
________________})
________________if sym != "VNINDEX":
____________________for col in ['open', 'high', 'low', 'close']:
________________________if df[col].iloc[-1] < 1000:
____________________________df[col] = df[col] * 1000
________________df = df.dropna().sort_values('time').reset_index(drop=True)
____except Exception:
________pass
____if df.empty:
________try:
____________ep_dnse = "/chart-api/v2/ohlcs/index" if sym == "VNINDEX" else "/chart-api/v2/ohlcs/stock"
____________url_dnse = "https://services." + "entrade.com.vn" + ep_dnse
____________params_dnse = {"symbol": sym, "resolution": "1D", "from": start_ts, "to": end_ts}
____________res_dnse = requests.get(url_dnse, params=params_dnse, headers={'User-Agent': 'Mozilla/5.0'}, timeout=8).json()
____________if isinstance(res_dnse, dict) and res_dnse.get('t') and len(res_dnse.get('t')) >= 30:
________________df = pd.DataFrame({
____________________'time': pd.to_datetime(pd.to_numeric(res_dnse.get('t')), unit='s').strftime('%Y-%m-%d'),
____________________'open': pd.to_numeric(res_dnse.get('o'), errors='coerce'),
____________________'high': pd.to_numeric(res_dnse.get('h'), errors='coerce'),
____________________'low': pd.to_numeric(res_dnse.get('l'), errors='coerce'),
____________________'close': pd.to_numeric(res_dnse.get('c'), errors='coerce'),
____________________'volume': pd.to_numeric(res_dnse.get('v'), errors='coerce')
________________})
________________if sym != "VNINDEX":
____________________for col in ['open', 'high', 'low', 'close']:
________________________if df[col].iloc[-1] < 1000:
____________________________df[col] = df[col] * 1000
________________df = df.dropna().sort_values('time').reset_index(drop=True)
________except Exception:
____________pass
____if df.empty and sym != "VNINDEX":
________try:
____________url_sim = "https://api." + f"simplize.vn/api/historical/quote/prices/{sym}?page=0&size={min(int(days * 0.75), 1000)}"
____________res_sim = requests.get(url_sim, headers={'User-Agent': 'Mozilla/5.0'}, timeout=8).json()
____________items = res_sim.get('data', [])
____________if isinstance(items, list) and len(items) >= 30:
________________raw_df = pd.DataFrame(items)
________________df = pd.DataFrame({
____________________'time': pd.to_datetime(raw_df.get('date'), unit='s').dt.strftime('%Y-%m-%d'),
____________________'open': pd.to_numeric(raw_df.get('priceOpen'), errors='coerce'),
____________________'high': pd.to_numeric(raw_df.get('priceHigh'), errors='coerce'),
____________________'low': pd.to_numeric(raw_df.get('priceLow'), errors='coerce'),
____________________'close': pd.to_numeric(raw_df.get('priceClose'), errors='coerce'),
____________________'volume': pd.to_numeric(raw_df.get('totalVolume'), errors='coerce')
________________})
________________for col in ['open', 'high', 'low', 'close']:
____________________if df[col].iloc[-1] < 1000:
________________________df[col] = df[col] * 1000
________________df = df.dropna().sort_values('time').reset_index(drop=True)
________except Exception:
____________pass
____if df.empty:
________try:
____________start_date = (now_vn - timedelta(days=days)).strftime('%Y-%m-%d')
____________ticker_vn = "^VNINDEX" if sym == "VNINDEX" else (sym if sym.endswith(".VN") else f"{sym}.VN")
____________df_yf = yf.download(ticker_vn, start=start_date, end=today_str, progress=False, auto_adjust=True)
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
________except Exception:
____________pass
____return df
def merge_realtime_iboard(df: pd.DataFrame, symbol: str, iboard_data: dict) -> tuple:
____rt_info = None
____is_ex_dividend = False
____if iboard_data and symbol in iboard_data and not df.empty:
________rt_info = iboard_data[symbol].copy()
________today_str = get_now_vn().strftime('%Y-%m-%d')
________prev_close = float(df['close'].iloc[-2]) if df['time'].iloc[-1] == today_str and len(df) >= 2 else float(df['close'].iloc[-1])
________tc_rt = float(rt_info.get('tc', 0))
________if prev_close > 0 and tc_rt > 0 and abs(tc_rt - prev_close) / prev_close > 0.025:
____________is_ex_dividend = True
____________adj_ratio = tc_rt / prev_close
____________mask_hist = df['time'] < today_str
____________for col in ['open', 'high', 'low', 'close']:
________________df.loc[mask_hist, col] = df.loc[mask_hist, col] * adj_ratio
________if rt_info["volume"] > 0:
____________if df['time'].iloc[-1] == today_str:
________________df.loc[df.index[-1], 'close'] = rt_info['close']
________________df.loc[df.index[-1], 'high'] = max(float(df['high'].iloc[-1]), rt_info['high'])
________________df.loc[df.index[-1], 'low'] = min(float(df['low'].iloc[-1]), rt_info['low'])
________________df.loc[df.index[-1], 'volume'] = max(float(df['volume'].iloc[-1]), rt_info['volume'])
____________else:
________________new_row = pd.DataFrame([{'time': today_str, 'open': rt_info['tc'], 'high': rt_info['high'], 'low': rt_info['low'], 'close': rt_info['close'], 'volume': rt_info['volume']}])
________________df = pd.concat([df, new_row], ignore_index=True)
________rt_info["is_ex_dividend"] = is_ex_dividend
____return df, rt_info
@st.cache_data(ttl=3600, show_spinner=False)
def get_fundamental_ratios(symbol: str) -> dict:
____sym = symbol.upper().strip()
____info = {"roe": None, "pe": None, "pb": None, "de": None, "cr": None, "exchange": "HOSE"}
____try:
________url_tcbs = "https://apipubaws." + f"tcbs.com.vn/tcanalysis/v1/ticker/{sym}/overview"
________res = requests.get(url_tcbs, headers={'User-Agent': 'Mozilla/5.0'}, timeout=5).json()
________if isinstance(res, dict):
____________ex_raw = str(res.get("exchange", "HOSE")).upper()
____________if "HNX" in ex_raw:
________________info["exchange"] = "HNX"
____________elif "UPCOM" in ex_raw:
________________info["exchange"] = "UPCOM"
____________if res.get("roe") is not None:
________________info["roe"] = round(float(res["roe"]) * 100, 1)
____________if res.get("pe") is not None:
________________info["pe"] = round(float(res["pe"]), 1)
____________if res.get("pb") is not None:
________________info["pb"] = round(float(res["pb"]), 2)
____________if res.get("debtOnEquity") is not None:
________________info["de"] = round(float(res["debtOnEquity"]), 2)
____________if res.get("currentRatio") is not None:
________________info["cr"] = round(float(res["currentRatio"]), 2)
____except Exception:
________pass
____return info
@st.cache_data(ttl=300, show_spinner=False)
def get_foreign_flow_api(symbol: str) -> float:
____sym = symbol.upper().strip()
____try:
________url_f = "https://apipubaws." + f"tcbs.com.vn/stock-insight/v1/intraday/{sym}/his/paging?page=0&size=1"
________res = requests.get(url_f, headers={'User-Agent': 'Mozilla/5.0'}, timeout=4).json()
________items = res.get('data', [])
________if items and isinstance(items, list):
____________fb = float(items[0].get('fBuyVol', 0) or 0)
____________fs = float(items[0].get('fSellVol', 0) or 0)
____________if fb > 0 or fs > 0:
________________return fb - fs
____except Exception:
________pass
____return 0.0
def calculate_capm_and_rs_metrics(df_stock: pd.DataFrame, df_mkt: pd.DataFrame) -> dict:
____default_res = {"beta": 1.0, "rs_5d": 0.0, "rs_20d": 0.0, "rs_60d": 0.0, "rs_sync": False}
____try:
________if df_mkt.empty or len(df_mkt) < 65:
____________return default_res
________merged = pd.merge(df_stock[['time', 'close']], df_mkt[['time', 'close']], on='time', suffixes=('_s', '_m'))
________if len(merged) < 65:
____________return default_res
________ret_s = merged['close_s'].pct_change().dropna()
________ret_m = merged['close_m'].pct_change().dropna()
________cov = np.cov(ret_s, ret_m).item(1)
________var_m = np.var(ret_m)
________beta = round(float(cov / var_m), 2) if var_m > 0 else 1.0
________def calc_rs(period: int) -> float:
____________if len(merged) <= period:
________________return 0.0
____________s_ret = (merged['close_s'].iloc[-1] / merged['close_s'].iloc[-(period + 1)] - 1) * 100
____________m_ret = (merged['close_m'].iloc[-1] / merged['close_m'].iloc[-(period + 1)] - 1) * 100
____________return round(float(s_ret - m_ret), 1)
________rs_5 = calc_rs(5)
________rs_20 = calc_rs(20)
________rs_60 = calc_rs(60)
________rs_sync = (rs_5 > 0) and (rs_20 > 0) and (rs_60 > 0)
________return {"beta": beta, "rs_5d": rs_5, "rs_20d": rs_20, "rs_60d": rs_60, "rs_sync": rs_sync}
____except Exception:
________return default_res
@st.cache_data(ttl=600, show_spinner=False)
def get_dynamic_top_tickers(fallback_list):
____try:
________url = "https://apipubaws." + "tcbs.com.vn/stock-insight/v1/stock/second-tc-price"
________res = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=6).json()
________items = res.get('data', [])
________tickers = [x['ticker'] for x in items if x.get('ticker') and len(x['ticker']) == 3]
________if len(tickers) >= 30:
____________return tickers
____except Exception:
________pass
____return list(fallback_list)
@st.cache_data(ttl=300, show_spinner=False)
def get_vnindex_regime_and_data() -> tuple:
____df_vn = get_stock_data("VNINDEX", days=450)
____df_vn, _ = merge_realtime_iboard(df_vn, "VNINDEX", get_auto_realtime_iboard())
____if df_vn.empty or len(df_vn) < 55:
________return {"status": "NEUTRAL", "label": "🟡 VN-Index: Chưa đủ dữ liệu", "desc": "Đi vốn thận trọng theo từng mã.", "scale": 1.0, "mkt_ret": 0.0}, df_vn
____df_vn = add_technical_indicators(df_vn).dropna()
____last = df_vn.iloc[-1]
____vn_close = float(last['close'])
____vn_ma20 = float(last['MA20'])
____vn_st = int(last['ST_Dir'])
____vn_adx = float(last['ADX'])
____mkt_ret_150 = ((df_vn['close'].iloc[-1] / df_vn['close'].iloc[-min(150, len(df_vn))]) - 1) * 100
____vn_prev_close = float(df_vn['close'].iloc[-2])
____vn_chg_pct = ((vn_close - vn_prev_close) / vn_prev_close) * 100
____if vn_chg_pct <= -1.5:
________reg = {"status": "CRASH", "label": f"🚨 BÃO THỊ TRƯỜNG: VN-INDEX GIẢM SÂU {vn_chg_pct:.2f}% ({vn_close:,.2f} điểm)", "desc": "Rủi ro hệ thống cực cao — Tự động khóa toàn bộ điểm mua mới, ưu tiên quản trị danh mục & giữ tiền mặt!", "scale": 0.0, "mkt_ret": round(float(mkt_ret_150), 2)}
____elif vn_st == 1 and vn_close > vn_ma20 and vn_adx >= 20:
________reg = {"status": "BULL", "label": f"🟢 LA BÀN VN-INDEX: UPTREND THUẬN LỢI ({vn_close:,.2f} điểm | Trên MA20 & ST Xanh)", "desc": "Thị trường chung ủng hộ xu hướng tăng — Ưu tiên cổ phiếu Momentum/Breakout, cho phép đi 100% vốn.", "scale": 1.0, "mkt_ret": round(float(mkt_ret_150), 2)}
____elif vn_st == -1 and vn_close < vn_ma20:
________if vn_chg_pct >= 0.5:
____________reg = {"status": "REBOUND", "label": f"🟠 LA BÀN VN-INDEX: NHỊP HỒI KỸ THUẬT ({vn_close:,.2f} điểm | +{vn_chg_pct:.2f}% dưới MA20)", "desc": "Thị trường hồi phục ngắn hạn trong xu hướng giảm — Chỉ thăm dò tỷ trọng nhỏ 25% vốn ở các mã khỏe vượt trội (RS > 0), ưu tiên đánh nhanh T+2,5.", "scale": 0.25, "mkt_ret": round(float(mkt_ret_150), 2)}
________else:
____________reg = {"status": "BEAR", "label": f"🔴 LA BÀN VN-INDEX: RỦI RO CAO ({vn_close:,.2f} điểm | Thủng MA20 & ST Đỏ)", "desc": "Thị trường chung điều chỉnh — Hạn chế mở mua mới, ưu tiên bảo toàn vốn.", "scale": 0.0, "mkt_ret": round(float(mkt_ret_150), 2)}
____else:
________reg = {"status": "SIDEWAY", "label": f"🟡 LA BÀN VN-INDEX: ĐI NGANG / PHÂN HÓA ({vn_close:,.2f} điểm | ADX {vn_adx:.0f})", "desc": "Dòng tiền phân hóa — Giảm 50% quy mô vốn, ưu tiên điểm mua Pullback sát hỗ trợ & Khối ngoại gom ròng.", "scale": 0.5, "mkt_ret": round(float(mkt_ret_150), 2)}
____return reg, df_vn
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
____df['Vol_Std20'] = df['volume'].rolling(window=20).std()
____df['Vol_CV'] = df['Vol_Std20'] / df['Vol_MA20'].replace(0, np.nan)
____df['Vol_Ratio'] = (df['volume'] / df['Vol_MA20'].replace(0, np.nan)) * 100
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
____df['VCP_Tight'] = (rng_5 < rng_10 * 0.75) & (rng_10 < rng_20 * 0.85) & (rng_5 < 0.08) & (vol_5_avg < df['Vol_MA20'] * 0.9)
____df['Spread'] = df['high'] - df['low']
____df['Spread_MA20'] = df['Spread'].rolling(window=20).mean()
____df['Spread_CV'] = df['Spread'].rolling(window=20).std() / df['Spread_MA20'].replace(0, np.nan)
____df['Close_Pos'] = ((df['close'] - df['low']) / hl_diff).fillna(0.5)
____df['Is_Bo_Cung'] = (df['Vol_CV'] < 0.22) & (df['Spread_CV'] < 0.25) & (df['Vol_MA20'] > 50000)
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
____final_ub, final_lb, supertrend = np.zeros(n), np.zeros(n), np.zeros(n)
____st_dir = np.ones(n, dtype=int)
____for i in range(n):
________if i == 0:
____________final_ub[i], final_lb[i], supertrend[i] = basic_ub[i], basic_lb[i], basic_lb[i]
____________continue
________final_ub[i] = basic_ub[i] if (basic_ub[i] < final_ub[i-1] or close_vals[i-1] > final_ub[i-1]) else final_ub[i-1]
________final_lb[i] = basic_lb[i] if (basic_lb[i] > final_lb[i-1] or close_vals[i-1] < final_lb[i-1]) else final_lb[i-1]
________if st_dir[i-1] == 1:
____________if close_vals[i] < final_lb[i]:
________________st_dir[i], supertrend[i] = -1, final_ub[i]
____________else:
________________st_dir[i], supertrend[i] = 1, final_lb[i]
________else:
____________if close_vals[i] > final_ub[i]:
________________st_dir[i], supertrend[i] = 1, final_lb[i]
____________else:
________________st_dir[i], supertrend[i] = -1, final_ub[i]
____df['SuperTrend'] = supertrend
____df['ST_Dir'] = st_dir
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
____first_half, second_half = sub.iloc[:half], sub.iloc[half:]
____p1_high, rsi1_high = float(first_half['high'].max()), float(first_half['RSI'].max())
____p2_high, rsi2_high = float(second_half['high'].max()), float(second_half['RSI'].max())
____curr_p = float(sub['close'].iloc[-1])
____p1_low, rsi1_low = float(first_half['low'].min()), float(first_half['RSI'].min())
____p2_low, rsi2_low = float(second_half['low'].min()), float(second_half['RSI'].min())
____bearish_div = (p2_high > p1_high * 1.01) and (curr_p >= p2_high * 0.985) and (rsi2_high < rsi1_high - 5.0) and (rsi1_high > 62.0)
____bullish_div = (p2_low < p1_low * 0.99) and (curr_p <= p2_low * 1.015) and (rsi2_low > rsi1_low + 5.0) and (rsi1_low < 38.0)
____return bearish_div, bullish_div
def detect_vsa_and_candles(df_clean: pd.DataFrame) -> str:
____last, prev = df_clean.iloc[-1], df_clean.iloc[-2]
____o, h, l, c = float(last['open']), float(last['high']), float(last['low']), float(last['close'])
____po, pc = float(prev['open']), float(prev['close'])
____vol_r = float(last['Vol_Ratio'])
____spread, spread_ma = float(last['Spread']), float(last['Spread_MA20'])
____close_pos = float(last['Close_Pos'])
____body = abs(c - o)
____lower_wick, upper_wick = min(o, c) - l, h - max(o, c)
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
def evaluate_stock_signals(df_clean: pd.DataFrame, ai_prob_up: float = 0.5, ai_is_reliable: bool = False, fund_info: dict = None, min_liq_bil: float = 10.0, rt_info: dict = None, capm_metrics: dict = None, market_regime: str = "BULL"):
____if fund_info is None:
________fund_info = {"roe": None, "pe": None, "pb": None, "de": None, "cr": None, "exchange": "HOSE"}
____if capm_metrics is None:
________capm_metrics = {"beta": 1.0, "rs_5d": 0.0, "rs_20d": 0.0, "rs_60d": 0.0, "rs_sync": False}
____beta_val = capm_metrics["beta"]
____rs_sync = capm_metrics["rs_sync"]
____exchange = fund_info.get("exchange", "HOSE")
____last, prev = df_clean.iloc[-1], df_clean.iloc[-2]
____curr_p, prev_p = float(last['close']), float(prev['close'])
____vol_ratio = float(last['Vol_Ratio'])
____vol_ma20 = max(float(last['Vol_MA20']), 1.0)
____avg_val_20_bil = float(last['Avg_Val_20_Bil'])
____atr_val = float(last['ATR'])
____rsi_val, mfi_val = float(last['RSI']), float(last['MFI'])
____cmf_val = float(last['CMF_20']) if pd.notna(last['CMF_20']) else 0.0
____is_vcp = bool(last['VCP_Tight']) or bool(prev['VCP_Tight'])
____is_bo_cung = bool(last['Is_Bo_Cung'])
____is_ex_div = bool(rt_info.get("is_ex_dividend", False)) if rt_info else False
____ma20_val, ma50_val, ma150_val, ma200_val = float(last['MA20']), float(last['MA50']), float(last['MA150']), float(last['MA200'])
____ma200_20d_ago = float(df_clean['MA200'].iloc[-min(20, len(df_clean))])
____low_250, high_250, high_60 = float(last['Low_250']), float(last['High_250']), float(last['High_60'])
____z_score = float(last['Z_Score']) if pd.notna(last['Z_Score']) else 0.0
____kijun_val, bb_upper = float(last['Kijun']), float(last['BB_Upper'])
____high_20, low_20 = float(last['High_20']), float(last['Low_20'])
____cloud_top = max(float(last['Senkou_A']), float(last['Senkou_B']))
____cloud_bot = min(float(last['Senkou_A']), float(last['Senkou_B']))
____range_20 = float(last['Range_20_Pct'])
____adx_val, plus_di, minus_di = float(last['ADX']), float(last['Plus_DI']), float(last['Minus_DI'])
____st_val, st_dir = float(last['SuperTrend']), int(last['ST_Dir'])
____ad_bull = float(last['AD_Line']) > float(last['AD_MA20'])
____money_flow_confirmed = (cmf_val > 0.05) and ad_bull
____bearish_div, _ = detect_rsi_divergence(df_clean, lookback=30)
____vsa_pattern = detect_vsa_and_candles(df_clean)
____is_sepa_stage2 = (curr_p > ma150_val) and (curr_p > ma200_val) and (ma50_val > ma150_val) and (ma150_val > ma200_val) and (ma200_val >= ma200_20d_ago * 0.995) and (curr_p >= low_250 * 1.20) and (curr_p >= high_250 * 0.75)
____dist_ma20_pct = ((curr_p - ma20_val) / ma20_val) * 100
____is_good_entry = (-1.5 <= dist_ma20_pct <= 6.0) and (z_score <= 2.2)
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
____supports = [ma20_val, kijun_val] + ([st_val] if st_dir == 1 else [])
____valid_supports = [s for s in supports if s < curr_p]
____support_level = max(valid_supports) if valid_supports else (curr_p - 1.5 * atr_val)
____raw_sl = max(support_level - 0.5 * atr_val, curr_p - 2.5 * atr_val)
____if raw_sl >= curr_p * 0.985:
________raw_sl = curr_p - 1.5 * atr_val
____raw_tp = max(bb_upper, high_20, curr_p + 3.0 * atr_val)
____stop_loss = round_vn_tick(raw_sl, exchange)
____take_profit = round_vn_tick(raw_tp, exchange)
____rr_ratio = round(max(take_profit - curr_p, 0.0) / max(curr_p - stop_loss, 10.0), 2)
____is_st_green = (st_dir == 1)
____is_adx_strong = (adx_val >= 22.0) and (plus_di > minus_di)
____is_vsa_bearish = ("Upthrust" in vsa_pattern) or ("Nhấn chìm Giảm" in vsa_pattern)
____mandatory_buy_gate = is_st_green and is_adx_strong and (not bearish_div) and (not is_vsa_bearish) and is_liquid and (not is_near_ceiling) and (not is_bo_cung)
____is_uptrend = (curr_p > ma20_val) and (curr_p > cloud_top) and is_st_green and (ma20_val >= ma50_val * 0.98)
____is_sideway = ((range_20 < 9.5) and (abs(dist_ma20_pct) < 2.5)) or (adx_val < 18.0 and abs(dist_ma20_pct) < 3.0)
____is_bull_trap = ((curr_p > prev_p * 1.02) and (vol_ratio < 75.0) and (rsi_val > 65)) or is_vsa_bearish
____is_vol_breakout = (curr_p > prev_p * 1.015) and (vol_ratio >= 150.0) and is_uptrend and mandatory_buy_gate and (not is_bull_trap)
____nn_net = float(rt_info["nn_net"]) if rt_info else 0.0
____nn_pct_vol = (nn_net / vol_ma20) * 100.0
____bid_ask = float(rt_info["bid_ask_ratio"]) if rt_info else 1.0
____has_rt = (rt_info is not None) and (rt_info.get("volume", 0) > 0 or abs(nn_net) > 0)
____nn_note = f" + NN mua {nn_net/1000:,.0f}k ({nn_pct_vol:+.1f}% Vol)" if nn_pct_vol >= 3.0 else (f" | ⚠️ NN bán {nn_net/1000:,.0f}k ({nn_pct_vol:+.1f}% Vol)" if nn_pct_vol <= -5.0 else "")
____buy_score = (1 if (is_uptrend and last['MACD'] > last['Signal_Line']) else 0) + (1 if mandatory_buy_gate else 0) + (1 if (vol_ratio >= 105.0 and curr_p >= prev_p and mfi_val >= 45 and money_flow_confirmed) else 0) + (1 if is_good_entry else 0) + (1 if rr_ratio >= 1.5 else 0) + (1 if (is_sepa_stage2 or rs_sync) else 0)
____sell_score = (1 if last['MACD'] < last['Signal_Line'] else 0) + (1 if curr_p < ma20_val else 0) + (1 if (curr_p < cloud_bot or st_dir == -1) else 0) + (1 if (bearish_div or is_vsa_bearish) else 0) + (2 if (z_score > 2.5 or (rsi_val > 76 and mfi_val > 80 and not is_uptrend)) else (1 if (rsi_val > 80 or mfi_val > 85) else 0))
____raw_alpha = 0.0
____if is_st_green: raw_alpha += 14.0
____if is_adx_strong: raw_alpha += 10.0
____if is_sepa_stage2: raw_alpha += (15.0 if market_regime == "BULL" else 11.0)
____if rs_sync: raw_alpha += 8.0
____if is_vcp: raw_alpha += 8.0
____if money_flow_confirmed: raw_alpha += 9.0
____if rr_ratio >= 1.5: raw_alpha += 9.0
____if ai_is_reliable and ai_prob_up >= 0.60: raw_alpha += 8.0
____if market_regime == "SIDEWAY":
________if is_pullback_entry: raw_alpha += 13.0
________elif is_good_entry: raw_alpha += 7.0
________if "No Supply" in vsa_pattern or "Hammer" in vsa_pattern: raw_alpha += 6.0
____else:
________if is_vol_breakout: raw_alpha += 13.0
________elif is_good_entry: raw_alpha += 9.0
____if has_rt and (abs(nn_net) > 0 or bid_ask != 1.0):
________if nn_pct_vol >= 8.0: raw_alpha += 11.0
________elif nn_pct_vol >= 2.0: raw_alpha += 6.0
________elif nn_pct_vol <= -8.0: raw_alpha -= 12.0
________if bid_ask >= 1.25: raw_alpha += 5.0
____else:
________if cmf_val >= 0.12: raw_alpha += 7.0
________elif cmf_val >= 0.05: raw_alpha += 4.0
________if is_vcp or ("SOS" in vsa_pattern) or ("No Supply" in vsa_pattern): raw_alpha += 5.0
____fa_warn = ""
____if is_ex_div:
________fa_warn += " | ℹ️ Hôm nay GDKHQ (Đã tự điều chỉnh giá)"
____if is_bo_cung:
________raw_alpha -= 25.0
________fa_warn += " | ⚠️ Cổ phiếu Bo cung (Lái quay tay)"
____if fund_info.get("roe") is not None and fund_info["roe"] < 0:
________raw_alpha -= 15.0
________fa_warn += f" | ⚠️ Lỗ (ROE {fund_info['roe']}%)"
____if fund_info.get("de") is not None and fund_info["de"] > 2.5:
________raw_alpha -= 10.0
________fa_warn += f" | ⚠️ Nợ cao (D/E {fund_info['de']})"
____if beta_val > 1.8:
________raw_alpha -= 10.0
________fa_warn += f" | ⚠️ Biến động gắt (Beta {beta_val})"
____if has_overhead_res:
________raw_alpha -= 12.0
________fa_warn += " | ⚠️ Sát kháng cự cứng"
____if bearish_div or is_bull_trap or is_near_ceiling or (not is_liquid):
________raw_alpha -= 35.0
____alpha_score = int(np.clip(round(raw_alpha), 0, 100))
____ai_note = f" | Meta-AI ({ai_prob_up*100:.0f}% tăng)" if ai_is_reliable else ""
____vcp_note = " + Nén VCP" if is_vcp else ""
____rs_note = " + RS 3 khung" if rs_sync else ""
____if is_bo_cung:
________trang_thai = "🚫 CẢNH BÁO BO CUNG (TRÁNH XA)"
________ly_do = f"Thanh khoản & biên độ nến đều bất thường (Vol CV {last['Vol_CV']:.2f}){fa_warn}"
____elif is_bull_trap:
________trang_thai = "🚨 CẢNH BÁO BẪY GIÁ / UPTHRUST"
________ly_do = f"Tín hiệu phân phối/bẫy giá ({vsa_pattern}, Vol {vol_ratio:.0f}%, RSI {rsi_val:.0f}){nn_note}{fa_warn}"
____elif is_vol_breakout and is_good_entry and rr_ratio >= 1.5 and sell_score <= 1:
________trang_thai = "🔥 BÙNG NỔ VOL + ĐIỂM MUA CHUẨN"
________ly_do = f"ST Xanh + ADX {adx_val:.0f}{vcp_note}{rs_note}, Vol {vol_ratio:.0f}% ({avg_val_20_bil:.1f} tỷ/P), R:R {rr_ratio}:1{nn_note}{ai_note}{fa_warn}"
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
____elif mandatory_buy_gate and buy_score >= 4 and rr_ratio >= 1.5 and sell_score <= 1:
________trang_thai = "🟢 TÍN HIỆU MUA ĐẸP (R:R TỐT)"
________ly_do = f"ST Xanh + ADX {adx_val:.0f}{vcp_note}{rs_note}, CMF {cmf_val:+.2f}, R:R {rr_ratio}:1{nn_note}{ai_note}{fa_warn}"
____elif buy_score >= 3 and sell_score <= 2:
________trang_thai = "🟡 NẮM GIỮ / THEO DÕI"
________ly_do = f"Giữ xu hướng{vcp_note}{rs_note}, ADX {adx_val:.0f}, R:R {rr_ratio}:1{nn_note}{ai_note}{fa_warn}"
____else:
________trang_thai = "⚪ ĐỨNG NGOÀI QUAN SÁT"
________ly_do = f"Chưa đạt chuẩn xu hướng (ST {'Xanh' if is_st_green else 'Đỏ'}, ADX {adx_val:.0f}){nn_note}{fa_warn}"
____return {
________"trang_thai": trang_thai, "ly_do": ly_do, "buy_score": buy_score, "sell_score": sell_score,
________"alpha_score": alpha_score, "cat_lo": stop_loss, "chot_loi": take_profit, "rr_ratio": rr_ratio,
________"dist_ma20_pct": dist_ma20_pct, "ma20": round_vn_tick(ma20_val, exchange), "z_score": round(z_score, 2),
________"is_sepa_stage2": is_sepa_stage2, "is_vcp": is_vcp, "vsa_pattern": vsa_pattern,
________"avg_val_20_bil": round(avg_val_20_bil, 1), "is_liquid": is_liquid, "adx": adx_val,
________"plus_di": plus_di, "minus_di": minus_di, "st_val": st_val, "st_dir": st_dir, "exchange": exchange
____}
def run_strategy_backtest(df_clean: pd.DataFrame, df_vn: pd.DataFrame, mkt_ret_150: float = 0.0, beta_val: float = 1.0):
____df_bt = df_clean.tail(150).copy().reset_index(drop=True)
____vn_bull_map = {}
____if not df_vn.empty and 'MA20' in df_vn.columns:
________for _, vr in df_vn.iterrows():
____________vn_bull_map[vr['time']] = (float(vr['close']) >= float(vr['MA20'])) or (int(vr.get('ST_Dir', 1)) == 1)
____in_pos = False
____entry_p, sl_p, tp_p, atr_entry, days_held = 0.0, 0.0, 0.0, 0.0, 0
____trades, hold_days_list, equity_curve, daily_strat_rets = [], [], [1.0], []
____TOTAL_COST = 0.005
____for i in range(1, len(df_bt)):
________row, prev = df_bt.iloc[i], df_bt.iloc[i-1]
________curr_eq = equity_curve[-1]
________mkt_ok = vn_bull_map.get(prev['time'], True)
________if not in_pos:
____________dist_ma20 = ((float(prev['close']) - float(prev['MA20'])) / float(prev['MA20'])) * 100
____________cloud_top_prev = max(float(prev['Senkou_A']), float(prev['Senkou_B']))
____________cond_trend = mkt_ok and (prev['MACD'] > prev['Signal_Line']) and (prev['ST_Dir'] == 1) and (prev['ADX'] >= 22.0) and (prev['Plus_DI'] > prev['Minus_DI']) and (float(prev['close']) > float(prev['MA50'])) and (float(prev['close']) > cloud_top_prev) and (not bool(prev.get('Is_Bo_Cung', False)))
____________if cond_trend and (-1.0 <= dist_ma20 <= 6.0) and (prev['Vol_Ratio'] >= 100):
________________in_pos, days_held = True, 0
________________entry_p = float(row['open'])
________________atr_entry = float(prev['ATR'])
________________sl_p = entry_p - 2.0 * atr_entry
________________tp_p = entry_p + 3.0 * atr_entry
____________equity_curve.append(curr_eq)
____________daily_strat_rets.append(0.0)
________else:
____________days_held += 1
____________daily_ret = (float(row['close']) - float(prev['close'])) / float(prev['close'])
____________equity_curve.append(curr_eq * (1 + daily_ret))
____________daily_strat_rets.append(daily_ret)
____________if float(row['high']) >= entry_p + 2.2 * atr_entry:
________________sl_p = max(sl_p, float(row['high']) - 1.5 * atr_entry)
____________elif float(row['high']) >= entry_p + 1.5 * atr_entry:
________________sl_p = max(sl_p, entry_p * 1.003)
____________if days_held >= 2:
________________if float(row['low']) <= sl_p:
____________________fill_sl = min(float(row['open']), sl_p)
____________________trades.append(((fill_sl - entry_p) / entry_p) - TOTAL_COST)
____________________hold_days_list.append(days_held)
____________________in_pos = False
________________elif float(row['high']) >= tp_p:
____________________fill_tp = max(float(row['open']), tp_p)
____________________trades.append(((fill_tp - entry_p) / entry_p) - TOTAL_COST)
____________________hold_days_list.append(days_held)
____________________in_pos = False
________________elif (row['ST_Dir'] == -1) or ((row['MACD'] < row['Signal_Line']) and (row['close'] < row['MA20'])):
____________________trades.append(((float(row['close']) - entry_p) / entry_p) - TOTAL_COST)
____________________hold_days_list.append(days_held)
____________________in_pos = False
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
____rf_period = 5.0 * (150.0 / 252.0)
____jensen_alpha = round(net_profit - (rf_period + beta_val * (mkt_ret_150 - rf_period)), 2)
____if trades:
________wins = [t for t in trades if t > 0]
________losses = [abs(t) for t in trades if t <= 0]
________win_rate = (len(wins) / len(trades)) * 100
________profit_factor = (sum(wins) / sum(losses)) if sum(losses) > 0 else (9.99 if sum(wins) > 0 else 0.0)
________avg_hold_days = round(float(np.mean(hold_days_list)), 1)
____else:
________win_rate, profit_factor, avg_hold_days = 0.0, 0.0, 0.0
____return {"total_trades": len(trades), "win_rate": win_rate, "net_profit": net_profit, "profit_factor": profit_factor, "max_dd": max_dd, "avg_hold_days": avg_hold_days, "sharpe": sharpe_ratio, "sortino": sortino_ratio, "recovery": recovery_factor, "alpha": jensen_alpha}
def predict_ai_win_probability(df_clean: pd.DataFrame, epochs: int = 100) -> tuple:
____try:
________features = ('Ret_1D', 'Dist_MA20_Pct', 'Vol_Ratio', 'RSI', 'MFI', 'ADX', 'Z_Score', 'CMF_20')
________sub = df_clean.dropna(subset=list(features)).tail(300).copy()
________if len(sub) < 100:
____________return 0.5, False, 0.0, "➖ Thiếu DL"
________future_max_3d = pd.concat([sub['high'].shift(-1), sub['high'].shift(-2), sub['high'].shift(-3)], axis=1).max(axis=1)
________target_win = ((future_max_3d / sub['close'] - 1.0) >= 0.02).astype(int)
________raw_X = sub.loc[:, features].values
________raw_y = target_win.values
________valid_len = len(raw_X) - 3
________X_v, y_v = raw_X[:valid_len], raw_y[:valid_len]
________if len(np.unique(y_v)) < 2:
____________return 0.5, False, 0.0, "➖ 1 chiều"
________split_idx = int(valid_len * 0.8)
________scaler = StandardScaler().fit(X_v[:split_idx])
________X_scaled = scaler.transform(X_v)
________look_back = 10
________X_seq, y_seq = [], []
________for i in range(look_back, valid_len):
____________X_seq.append(X_scaled[i-look_back:i].flatten())
____________y_seq.append(y_v[i])
________X_seq, y_seq = np.array(X_seq), np.array(y_seq)
________tr = split_idx - look_back
________if tr < 25 or len(X_seq) <= tr or len(np.unique(y_seq[:tr])) < 2:
____________return 0.5, False, 0.0, "➖ Thiếu mẫu"
________mlp = MLPClassifier(hidden_layer_sizes=(48, 24), max_iter=epochs, alpha=0.1, random_state=42).fit(X_seq[:tr], y_seq[:tr])
________logreg = LogisticRegression(C=0.5, max_iter=200).fit(X_seq[:tr], y_seq[:tr])
________probs_test = 0.5 * mlp.predict_proba(X_seq[tr:])[:, 1] + 0.5 * logreg.predict_proba(X_seq[tr:])[:, 1]
________acc = accuracy_score(y_seq[tr:], (probs_test >= 0.5).astype(int)) * 100.0
________scaler_full = StandardScaler().fit(raw_X)
________X_full_scaled = scaler_full.transform(raw_X)
________X_seq_f, y_seq_f = [], []
________for i in range(look_back, valid_len):
____________X_seq_f.append(X_full_scaled[i-look_back:i].flatten())
____________y_seq_f.append(y_v[i])
________mlp.fit(np.array(X_seq_f), np.array(y_seq_f))
________logreg.fit(np.array(X_seq_f), np.array(y_seq_f))
________last_win = X_full_scaled[-look_back:].flatten().reshape(1, -1)
________prob_now = float(0.5 * mlp.predict_proba(last_win)[0, 1] + 0.5 * logreg.predict_proba(last_win)[0, 1])
________is_reliable = (acc >= 55.0)
________if not is_reliable:
____________return prob_now, False, acc, f"➖ Acc {acc:.0f}% (<55%)"
________lbl = f"🎯 {prob_now100:.0f}% (Acc {acc:.0f}%)" if prob_now >= 0.60 else f"⚪ {prob_now100:.0f}% (Acc {acc:.0f}%)"
________return prob_now, True, acc, lbl
____except Exception:
________return 0.5, False, 0.0, "➖ N/A"
def analyze_one_stock(symbol: str, days_history: int, epochs: int, nav_von: float, risk_pct: float, iboard_data: dict, vn_regime: dict, df_vn: pd.DataFrame):
____df = get_stock_data(symbol, days=days_history)
____if df.empty or len(df) < 120:
________st.error(f"Không đủ dữ liệu lịch sử cho mã {symbol} (tải được {len(df)} phiên).")
________return
____df, rt_info = merge_realtime_iboard(df, symbol, iboard_data)
____df = add_technical_indicators(df)
____df_clean = df.dropna().copy()
____if len(df_clean) < 45:
________st.error(f"Dữ liệu sau khi tính chỉ báo quá ít cho mã {symbol}.")
________return
____fund_info = get_fundamental_ratios(symbol)
____capm = calculate_capm_and_rs_metrics(df_clean, df_vn)
____beta_val = capm["beta"]
____exchange = fund_info["exchange"]
____sector_name = get_stock_sector(symbol)
____prob_up, ai_ok, ai_acc, ai_lbl = predict_ai_win_probability(df_clean, epochs=epochs)
____sig = evaluate_stock_signals(df_clean, ai_prob_up=prob_up, ai_is_reliable=ai_ok, fund_info=fund_info, rt_info=rt_info, capm_metrics=capm, market_regime=vn_regime["status"])
____bt = run_strategy_backtest(df_clean, df_vn, mkt_ret_150=vn_regime["mkt_ret"], beta_val=beta_val)
____current_price = float(df_clean['close'].iloc[-1])
____gia_cat_lo, gia_chot_loi = sig["cat_lo"], sig["chot_loi"]
____effective_nav = nav_von * (vn_regime["scale"] if vn_regime["scale"] > 0 else 1.0)
____total_shares = min((int((effective_nav * (risk_pct / 100.0)) / max(current_price - gia_cat_lo, 10.0)) // 100) * 100, (int(effective_nav / current_price) // 100) * 100)
____probe_shares = (int(total_shares * 0.5) // 100) * 100
____pyramid_shares = max(total_shares - probe_shares, 0)
____st.divider()
____m1, m2, m3, m4, m5, m6 = st.columns(6)
____m1.metric(f"Giá hiện tại ({exchange} | {sector_name})", f"{current_price:,.0f} đ", f"Vol: {float(df_clean['Vol_Ratio'].iloc[-1]):.0f}% | TB: {sig['avg_val_20_bil']} tỷ")
____sepa_lbl = "✅ SEPA S2" + (" + VCP" if sig["is_vcp"] else "") if sig["is_sepa_stage2"] else ("🎯 Nén VCP" if sig["is_vcp"] else "⚠️ Chưa đạt SEPA")
____m2.metric("Alpha Score & SEPA/VCP", f"{sig['alpha_score']} / 100 đ", sepa_lbl, delta_color="off")
____m3.metric(f"ST ({'🟢 XANH' if sig['st_dir']==1 else '🔴 ĐỎ'}) & ADX", f"ADX: {sig['adx']:.1f}", f"+DI: {sig['plus_di']:.1f} | -DI: {sig['minus_di']:.1f}", delta_color="off")
____nn_src_lbl = f"NN ({rt_info.get('source','RT')}): {rt_info['nn_net']/1000:+,.0f}k" if rt_info else "Chưa có DL RT"
____m4.metric("Tỷ lệ R:R & Khối ngoại", f"{sig['rr_ratio']} : 1", nn_src_lbl, delta_color="off")
____m5.metric("RS Đa Khung (5P / 20P / 60P)", f"{capm['rs_5d']:+.1f}% | {capm['rs_20d']:+.1f}% | {capm['rs_60d']:+.1f}%", f"Beta: {beta_val} | ROE: {fund_info['roe']}%", delta_color="off")
____m6.metric("Meta-AI Xác Suất Tăng ≥2% (T+3)", f"{prob_up*100:.0f}%", f"Độ chuẩn hướng: {ai_acc:.0f}%" if ai_ok else "Nhiễu (<55% Acc)")
____st.subheader(f"🤖 Kết Luận Đồng Nhất: {sig['trang_thai']}")
____st.caption(f"Chi tiết phân tích: {sig['ly_do']}")
____st.markdown("#### 🎯 Kế hoạch giao dịch, Đi vốn Kim Tự Tháp (50% Thăm dò + 50% Nhồi lệnh):")
____p1, p2, p3, p4 = st.columns(4)
____p1.info(f"Vùng mua hợp lý:\n\n**{sig['ma20']:,.0f} đ – {round_vn_tick(sig['ma20']1.05, exchange):,.0f} đ*")
____p2.success(f"Mục tiêu Chốt lời:\n\n**{gia_chot_loi:,.0f} đ ({((gia_chot_loi-current_price)/current_price)*100:+.1f}%)")
____p3.error(f"Mốc Cắt lỗ chuẩn:\n\nThủng {gia_cat_lo:,.0f} đ ({((gia_cat_lo-current_price)/current_price)*100:+.1f}%)**")
____p4.warning(f"Tổng tối đa: {total_shares:,} CP\n\n• Lệnh 1 (50%): {probe_shares:,} CP\n• Lệnh 2 (Nhồi khi T+2.5 lãi): {pyramid_shares:,} CP")
____st.markdown("#### 📊 AI Kiểm Chứng & Backtest Thực Chiến 150P (Đã tính Gap Down, Trượt giá 0.2%, Phí 0.3% & Lọc VN-Index):")
____b1, b2, b3, b4, b5, b6 = st.columns(6)
____b1.metric("Số lệnh / Win Rate", f"{bt['total_trades']} lệnh", f"Thắng: {bt['win_rate']:.1f}%", delta_color="off")
____b2.metric("Lợi nhuận ròng 150P", f"{bt['net_profit']:+.2f}%", f"Alpha: {bt['alpha']:+.2f}%")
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
____fig.add_trace(go.Bar(x=df_plot['time'], y=df_plot['volume'], name='Volume'), row=2, col=1)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['MACD'], line=dict(color='blue'), name='MACD'), row=3, col=1, secondary_y=False)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['Signal_Line'], line=dict(color='orange'), name='Signal'), row=3, col=1, secondary_y=False)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['RSI'], line=dict(color='purple'), name='RSI'), row=3, col=1, secondary_y=True)
____fig.update_xaxes(type='category', tickangle=-45, nticks=30)
____fig.update_layout(xaxis_rangeslider_visible=False, height=600, hovermode='x unified')
____st.plotly_chart(fig, use_container_width=True)
def scan_single_stock(ma: str, min_liq_bil: float, iboard_data: dict, market_regime: str, df_vn: pd.DataFrame):
____try:
________df_ma = get_stock_data(ma, days=400)
________if len(df_ma) < 120:
____________return None
________df_ma, rt_info = merge_realtime_iboard(df_ma, ma, iboard_data)
________df_ma = add_technical_indicators(df_ma).dropna()
________if len(df_ma) < 45:
____________return None
________fund_info = get_fundamental_ratios(ma)
________capm = calculate_capm_and_rs_metrics(df_ma, df_vn)
________last, prev = df_ma.iloc[-1], df_ma.iloc[-2]
________curr_p, prev_p = float(last['close']), float(prev['close'])
________bt = run_strategy_backtest(df_ma, df_vn, beta_val=capm["beta"])
________prob_up, ai_ok, _, ai_lbl = predict_ai_win_probability(df_ma, epochs=80)
________is_bt_good = (bt['net_profit'] >= -1.0) and (bt['win_rate'] >= 35.0 and bt['total_trades'] > 0)
________nn_net_val = float(rt_info["nn_net"]) if rt_info else get_foreign_flow_api(ma)
________nn_k = nn_net_val / 1000.0
________src_tag = rt_info.get("source", "RT") if rt_info else "API"
________nn_txt = f"🟢 +{nn_k:,.0f}k ({src_tag})" if nn_k >= 30 else (f"🔴 {nn_k:,.0f}k ({src_tag})" if nn_k <= -30 else f"⚪ {nn_k:+.0f}k ({src_tag})")
________rt_merged = rt_info if rt_info else {"nn_net": nn_net_val, "bid_ask_ratio": 1.0, "volume": 0.0}
________sig = evaluate_stock_signals(df_ma, ai_prob_up=prob_up, ai_is_reliable=ai_ok, fund_info=fund_info, min_liq_bil=min_liq_bil, rt_info=rt_merged, capm_metrics=capm, market_regime=market_regime)
________sepa_vcp_lbl = ("✅ SEPA" + ("+VCP" if sig["is_vcp"] else "")) if sig["is_sepa_stage2"] else ("🎯 VCP" if sig["is_vcp"] else "➖ Chưa")
________rs_lbl = f"{'🔥' if capm['rs_sync'] else ''}{capm['rs_5d']:+.0f}/{capm['rs_20d']:+.0f}/{capm['rs_60d']:+.0f}%"
________return {
____________"Mã CP": ma, "Ngành": get_stock_sector(ma), "Sàn": fund_info["exchange"], "Alpha (100đ)": sig["alpha_score"],
____________"Giá hiện tại (đ)": round(curr_p, 0), "Day_Chg": ((curr_p - prev_p)/prev_p)*100,
____________"Vùng mua (đ)": f"{sig['ma20']:,.0f}–{round_vn_tick(sig['ma20']*1.05, fund_info['exchange']):,.0f}",
____________"Cắt lỗ (đ)": round(sig["cat_lo"], 0), "Chốt lời (đ)": round(sig["chot_loi"], 0),
____________"Tỷ lệ R:R": f"{sig['rr_ratio']} : 1", "Khối ngoại (NN)": nn_txt, "NN_Net_K": nn_k,
____________"SEPA / VCP": sepa_vcp_lbl, "RS (5/20/60P)": rs_lbl,
____________"SuperTrend": "🟢 Xanh" if sig["st_dir"] == 1 else "🔴 Đỏ",
____________"ADX (+DI/-DI)": f"{sig['adx']:.0f} ({sig['plus_di']:.0f}/{sig['minus_di']:.0f})",
____________"VSA / Nến": sig["vsa_pattern"], "AI Tăng ≥2% (T+3)": ai_lbl,
____________"Is_BT_Good": is_bt_good, "Is_Liquid": sig["is_liquid"],
____________"GTGD TB20 (Tỷ)": sig["avg_val_20_bil"], "Vol (%)": f"{float(last['Vol_Ratio']):.0f}%", "Vol_Num": float(last['volume']),
____________"Avg_Hold": bt["avg_hold_days"], "ATR_Val": round(float(last['ATR']), 0),
____________"Điểm Số": int(sig['buy_score']), "Khuyến nghị": sig["trang_thai"], "Phân tích & Lý do chi tiết": sig["ly_do"]
________}
____except Exception:
________return None
def select_diversified_top5(df_candidates: pd.DataFrame, max_per_sector: int = 2) -> pd.DataFrame:
____selected_rows = []
____sector_counts = {}
____for _, row in df_candidates.iterrows():
________sec = row.get("Ngành", "Khác")
________if sector_counts.get(sec, 0) < max_per_sector:
____________selected_rows.append(row)
____________sector_counts[sec] = sector_counts.get(sec, 0) + 1
________if len(selected_rows) >= 5:
____________break
____return pd.DataFrame(selected_rows)
def check_journal_trade_history(ma_cp: str, ngay_vao: str, gia_vao: float, cat_lo: float, chot_loi: float, iboard_data: dict):
____df_hist = get_stock_data(ma_cp, days=90)
____if df_hist.empty:
________rt_p = float(iboard_data[ma_cp]["close"]) if (iboard_data and ma_cp in iboard_data) else gia_vao
________return rt_p, "⏳ ĐANG NẮM GIỮ", "-"
____df_hist, _ = merge_realtime_iboard(df_hist, ma_cp, iboard_data)
____for _, r in df_hist[df_hist['time'] >= ngay_vao].iterrows():
________if float(r['high']) >= chot_loi and float(r['low']) <= cat_lo:
____________return float(r['close']), "⚠️ CHẠM CẢ 2", r['time']
________elif float(r['high']) >= chot_loi:
____________return max(float(r['open']), chot_loi), "🎉 ĐẠT CHỐT LỜI", r['time']
________elif float(r['low']) <= cat_lo:
____________return min(float(r['open']), cat_lo), "🛑 CHẠM CẮT LỖ", r['time']
____return float(df_hist['close'].iloc[-1]), "⏳ ĐANG NẮM GIỮ (Live)", "-"
DEFAULT_TOP_125 = ('MBS','SHS','SSI','VND','VCI','HCM','FTS','BSI','CTS','AGR','VIX','ORS','BVS','ACB','BID','CTG','EIB','HDB','LPB','MBB','MSB','NAB','OCB','SHB','SSB','STB','TCB','TPB','VCB','VIB','VPB','CEO','DIG','DXG','HDC','HDG','HUT','IDC','KBC','KDH','NLG','NVL','PDR','SZC','TCH','VHM','VIC','VPI','VRE','HPG','HSG','NKG','VGS','BSR','GAS','OIL','PLX','POW','PVD','PVS','PVC','PVT','GEG','NT2','PC1','REE','GEX','FPT','CMG','ELC','CTR','VGI','DGC','DCM','DPM','CSV','LAS','GVR','PHR','DRC','MWG','MSN','PNJ','DGW','FRT','VNM','SAB','KDC','MCH','PAN','DBC','BAF','HAG','ANV','VHC','GMD','HAH','VSC','VOS','VJC','HVN','CTD','VCG','HHV','LCG','FCN','CII','KSB','HT1','TNG','VGT','MSH','VCS','PTB')
DANH_MUC_NHOM = {
____"🌐 Top Cổ phiếu Sôi động nhất Thị trường (Động)": "DYNAMIC",
____"🏛️ Nhóm Chứng khoán": ('MBS','SHS','SSI','VND','VCI','HCM','FTS','BSI','CTS','AGR','VIX','ORS','BVS'),
____"🏦 Nhóm Ngân hàng": ('ACB','BID','CTG','EIB','HDB','LPB','MBB','MSB','NAB','OCB','SHB','SSB','STB','TCB','TPB','VCB','VIB','VPB'),
____"🏗️ Nhóm BĐS & KCN": ('CEO','DIG','DXG','HDC','HDG','HUT','IDC','KBC','KDH','NLG','NVL','PDR','SZC','TCH','VHM','VIC','VPI','VRE','PHR','GVR'),
____"⚙️ Nhóm Thép - Dầu khí - Hóa chất - Công nghệ": ('HPG','HSG','NKG','BSR','GAS','OIL','PLX','POW','PVD','PVS','PVC','PVT','FPT','CMG','CTR','VGI','DGC','DCM','DPM','CSV','GMD','HAH','MWG','FRT','DGW','PNJ','VHC','ANV','DBC','HAG')
}
iboard_dict = get_auto_realtime_iboard()
auto_cnt = len(iboard_dict)
with st.expander("📡 ĐỒNG BỘ BẢNG ĐIỆN REALTIME & KHỐI NGOẠI SSI iBOARD (Tự động API + Hỗ trợ CSV thủ công)", expanded=False):
____if auto_cnt > 0:
________st.info(f"🌐 Đã tự động đồng bộ trực tiếp {auto_cnt} mã từ SSI iBoard API! Bạn có thể tải thêm file CSV bên dưới nếu muốn ghi đè thủ công.")
____uploaded_ssi = st.file_uploader("Tải lên 1 hoặc nhiều file CSV xuất từ ssi.com.vn (Tùy chọn):", type=["csv"], accept_multiple_files=True)
____csv_dict = parse_ssi_iboard_csv(uploaded_ssi)
____if csv_dict:
________iboard_dict.update(csv_dict)
____if iboard_dict:
________nn_buy = sorted([(k, v["nn_net"]/1000.0) for k, v in iboard_dict.items() if v["nn_net"] > 0], key=lambda x: x[1], reverse=True)[:5]
________nn_sell = sorted([(k, v["nn_net"]/1000.0) for k, v in iboard_dict.items() if v["nn_net"] < 0], key=lambda x: x[1])[:5]
________st.success(f"✅ Dữ liệu Realtime sẵn sàng cho {len(iboard_dict)} mã! | Top NN Mua: {', '.join([f'{m} (+{v:,.0f}k)' for m, v in nn_buy])} | Top NN Bán: {', '.join([f'{m} ({v:,.0f}k)' for m, v in nn_sell])}")
vn_compass, df_vn_global = get_vnindex_regime_and_data()
if vn_compass["status"] == "BULL":
____st.success(f"{vn_compass['label']} — {vn_compass['desc']}")
elif vn_compass["status"] in ["BEAR", "CRASH"]:
____st.error(f"{vn_compass['label']} — {vn_compass['desc']}")
else:
____st.warning(f"{vn_compass['label']} — {vn_compass['desc']}")
tab1, tab2, tab3 = st.tabs(["📊 Phân Tích Định Lượng & SEPA (Tab 1)", "🏆 Chốt Kèo Top Picks & Quét Thị Trường (Tab 2)", "📝 Nhật Ký Thực Chiến Realtime (Tab 3)"])
with tab1:
____c1, c2, c3, c4, c5, c6 = st.columns((1.2, 1.1, 1.1, 1.3, 1.0, 1.3))
____symbol = c1.text_input("Mã CP:", value="MBS").upper().strip()
____days_history = c2.selectbox("Dữ liệu học (ngày):", (350, 550, 730, 1000), index=2)
____epochs = c3.selectbox("Vòng học AI:", (80, 150, 250), index=1)
____nav_von = c4.number_input("Tổng vốn NAV (VNĐ):", min_value=1000000, value=10000000, step=1000000, format="%d")
____risk_pct = c5.number_input("Rủi ro/lệnh (%):", min_value=0.5, max_value=10.0, value=2.0, step=0.5)
____c6.write("")
____c6.write("")
____if c6.button("🚀 Chạy Phân Tích", use_container_width=True, type="primary") and symbol:
________with st.spinner(f"Đang phân tích chuyên sâu mã {symbol}..."):
____________analyze_one_stock(symbol, days_history, epochs, nav_von, risk_pct, iboard_dict, vn_compass, df_vn_global)
with tab2:
____st.subheader("Chấm Điểm Alpha Score Động (100đ) & Đề Xuất Top 5 Cổ Phiếu Đa Dạng Ngành")
____cf1, cf2, cf3 = st.columns((2, 1.5, 1.5))
____nhom_chon = cf1.selectbox("Chọn nhóm cổ phiếu:", list(DANH_MUC_NHOM.keys()))
____ma_rieng = cf2.text_input("Thêm mã riêng (cách dấu phẩy):", placeholder="VD: BSR, KBC, TCB").upper().strip()
____che_do_loc = cf3.selectbox("Bộ lọc trạng thái:", ("📋 TẤT CẢ (Xếp hạng Alpha Score)", "🟢 Chỉ hiện MUA ĐẸP & Bùng nổ Vol", "🌍 Chỉ hiện KHỐI NGOẠI MUA RÒNG", "⭐ Chỉ hiện đạt chuẩn SEPA / VCP", "🔴 Chỉ hiện Cảnh báo BÁN / Bẫy giá"))
____cs1, cs2, cs3 = st.columns((1.4, 1.2, 1.4))
____min_liq_bil = cs1.slider("💰 Thanh khoản tối thiểu (Tỷ/P):", min_value=0.0, max_value=100.0, value=10.0, step=5.0)
____nav_tab2 = cs2.number_input("💼 Vốn NAV đi lệnh (VNĐ):", min_value=1000000, value=10000000, step=1000000, format="%d")
____only_good_bt = cs3.checkbox("🛡️ Chỉ giữ mã có Lịch sử Sóng tốt", value=False)
____if st.button("⚡ Bắt Đầu Quét & Chốt Top Cổ Phiếu Đầu Tư Ngay", type="primary"):
________nhom_val = DANH_MUC_NHOM[nhom_chon]
________ds_quet = get_dynamic_top_tickers(DEFAULT_TOP_125) if nhom_val == "DYNAMIC" else list(nhom_val)
________if ma_rieng:
____________for m in ma_rieng.split(','):
________________if m.strip() and m.strip() not in ds_quet:
____________________ds_quet.insert(0, m.strip())
________pbar, stxt, kq, tong, xong = st.progress(0), st.empty(), [], len(ds_quet), 0
________with ThreadPoolExecutor(max_workers=8) as ex:
____________futs = {ex.submit(scan_single_stock, ma, min_liq_bil, iboard_dict, vn_compass["status"], df_vn_global): ma for ma in ds_quet}
____________for f in as_completed(futs):
________________xong += 1
________________pbar.progress(xong/tong)
________________stxt.text(f"⚡ Đang chấm điểm Alpha Score V8.0: {xong}/{tong} mã...")
________________r = f.result()
________________if r is not None:
____________________kq.append(r)
________stxt.text(f"✅ Hoàn tất phân tích {tong} mã!")
________st.session_state.scan_kq = kq
____if st.session_state.get("scan_kq"):
________df_raw = pd.DataFrame(st.session_state.scan_kq)
________adv, dec = df_raw[df_raw["Day_Chg"] > 0.1], df_raw[df_raw["Day_Chg"] < -0.1]
________n_adv, n_dec = len(adv), len(dec)
________trin = round((n_adv/max(n_dec,1))/(max(float(adv["Vol_Num"].sum()),1.0)/max(float(dec["Vol_Num"].sum()),1.0)), 2) if n_dec > 0 else 1.0
________b1, b2, b3, b4 = st.columns(4)
________b1.metric("Độ rộng Tăng / Giảm", f"{n_adv} Tăng / {n_dec} Giảm", f"A/D: {round(n_adv/max(n_dec,1),2)}x", delta_color="off")
________b2.metric("Chỉ số TRIN (Arms)", f"{trin}", "Cầu vào mạnh (<1)" if trin < 1 else "Áp lực bán (>1)", delta_color="off")
________b3.metric("Đạt chuẩn SEPA / VCP", f"{len(df_raw[df_raw['SEPA / VCP'].str.contains('SEPA|VCP')])} / {len(df_raw)} mã", delta_color="off")
________b4.metric("Tín hiệu Mua chuẩn", f"{len(df_raw[df_raw['Khuyến nghị'].str.contains('BÙNG NỔ|MUA ĐẸP')])} mã", delta_color="off")
________is_market_storm = (vn_compass["status"] in ["CRASH", "BEAR"]) or (n_dec >= max(n_adv, 1) * 2.0 and n_dec >= 30)
________show_top5 = True
________if is_market_storm:
____________storm_reason = "Bên bán áp đảo trong phiên" if n_dec >= max(n_adv, 1) * 2.0 else "VN-Index vẫn nằm dưới xu hướng MA20"
____________st.error(f"🚨 CẢNH BÁO THỊ TRƯỜNG RỦI RO ({n_adv} Tăng / {n_dec} Giảm — {storm_reason}): Khuyến nghị giữ tỷ trọng tiền mặt cao & hạn chế giải ngân mới.")
____________show_top5 = st.checkbox("👁️ Vẫn hiển thị Top 5 Cổ phiếu khỏe nhất để tham khảo / theo dõi", value=False)
________elif vn_compass["status"] == "REBOUND":
____________st.warning(f"🟠 NHỊP HỒI KỸ THUẬT ({n_adv} Tăng / {n_dec} Giảm): Tự động hạ quy mô đi vốn gợi ý xuống 25% NAV để thăm dò an toàn.")
________if show_top5:
____________st.markdown("### 🏆 TOP 5 CỔ PHIẾU ĐÁNG ĐẦU TƯ NHẤT (Lọc Đa Ngành tối đa 2 mã/ngành + Đi vốn Kim tự tháp)")
____________df_valid = df_raw[(df_raw["Is_Liquid"] == True) & (~df_raw["Khuyến nghị"].str.contains("BO CUNG|BẪY GIÁ|CẢNH BÁO BÁN|PHÂN KỲ ÂM|SÁT GIÁ TRẦN|QUA ĐIỂM MUA|ĐỨNG NGOÀI"))].sort_values(by=["Alpha (100đ)", "Điểm Số", "NN_Net_K"], ascending=[False, False, False])
____________df_picks = select_diversified_top5(df_valid, max_per_sector=2)
____________if not df_picks.empty:
________________pcols = st.columns(len(df_picks))
_______________for idx, (, pr) in enumerate(df_picks.iterrows()):
____________________pc, psl, ptp = float(pr["Giá hiện tại (đ)"]), float(pr["Cắt lỗ (đ)"]), float(pr["Chốt lời (đ)"])
____________________eff_v = nav_tab2 * (vn_compass["scale"] if vn_compass["scale"] > 0 else 0.5)
____________________sh_total = min((int((eff_v * 0.02)/max(pc - psl, 10.0)) // 100) * 100, (int(eff_v/pc) // 100) * 100)
____________________sh_probe = (int(sh_total * 0.5) // 100) * 100
____________________with pcols[idx]:
________________________tp_pct = ((ptp - pc) / pc) * 100
________________________sl_pct = ((psl - pc) / pc) * 100
________________________atr_v = max(float(pr["ATR_Val"]), 10.0)
________________________trail_be = round_vn_tick(pc + 1.5 * atr_v, pr["Sàn"])
________________________trail_lock = round_vn_tick(pc + 2.2 * atr_v, pr["Sàn"])
________________________st.success(f"#{idx+1}. {pr['Mã CP']} ({pr['Ngành']}) — Alpha: {pr['Alpha (100đ)']}/100đ")
________________________st.write(f"• Giá TT: {pc:,.0f}đ | {pr['Khối ngoại (NN)']}")
________________________st.write(f"• Vùng mua: {pr['Vùng mua (đ)']}đ")
________________________st.write(f"• 🎯 Chốt lời: {ptp:,.0f}đ ({tp_pct:+.1f}%)")
________________________st.write(f"• 🛡️ Trailing: Hòa vốn {trail_be:,.0f}đ | Khóa lãi {trail_lock:,.0f}đ")
________________________st.write(f"• 🛑 Cắt lỗ: Thủng {psl:,.0f}đ ({sl_pct:.1f}%)")
________________________if sh_total > 0:
____________________________st.write(f"• 💼 Đi vốn: Tổng {sh_total:,} CP (Thăm dò 50%: {sh_probe:,} CP)")
________________________else:
____________________________st.write("• 💼 Đi vốn: 0 CP (Vượt ngưỡng rủi ro 2% NAV)")
____________else:
________________st.info("Thị trường hiện chưa có mã hội tụ đủ điểm Alpha an toàn để mở mua mới.")
________df_res = df_raw.sort_values(by=["Alpha (100đ)", "Điểm Số", "GTGD TB20 (Tỷ)"], ascending=[False, False, False])
________if min_liq_bil > 0:
____________df_res = df_res[df_res["Is_Liquid"] == True]
________if only_good_bt:
____________df_res = df_res[df_res["Is_BT_Good"] == True]
________if "MUA ĐẸP" in che_do_loc:
____________df_res = df_res[df_res["Khuyến nghị"].str.contains("BÙNG NỔ|MUA ĐẸP")]
________elif "KHỐI NGOẠI" in che_do_loc:
____________df_res = df_res[df_res["NN_Net_K"] > 0]
________elif "SEPA" in che_do_loc:
____________df_res = df_res[df_res["SEPA / VCP"].str.contains("SEPA|VCP")]
________elif "BÁN" in che_do_loc:
____________df_res = df_res[df_res["Khuyến nghị"].str.contains("CẢNH BÁO BÁN|BẪY GIÁ|PHÂN KỲ ÂM|BO CUNG")]
________df_res = df_res.drop(columns=["Điểm Số", "Is_BT_Good", "Is_Liquid", "Day_Chg", "Vol_Num", "NN_Net_K", "Avg_Hold", "ATR_Val"])
________st.dataframe(df_res, use_container_width=True, hide_index=True)
________csv_scan = df_res.to_csv(index=False).encode('utf-8-sig')
________st.download_button("📥 Tải Bảng Xếp Hạng Cổ Phiếu về máy (CSV)", data=csv_scan, file_name="top_co_phieu_alpha_v8.csv", mime="text/csv")
with tab3:
____st.subheader("📝 Nhật Ký Thực Chiến Realtime (Tự động cập nhật P&L từ Bảng điện)")
____with st.form("form_them_ma"):
________fc1, fc2, fc3, fc4, fc5 = st.columns((1.2, 1.3, 1.3, 1.3, 2))
________ma_luu = fc1.text_input("Mã CP:", placeholder="VD: POW, HAG").upper().strip()
________g_vao_t = fc2.number_input("Giá vào (0=Tự lấy):", min_value=0, value=0, step=50)
________c_lo_t = fc3.number_input("Cắt lỗ (0=Tự tính):", min_value=0, value=0, step=50)
________c_loi_t = fc4.number_input("Chốt lời (0=Tự tính):", min_value=0, value=0, step=50)
________ghi_chu = fc5.text_input("Ghi chú:", value="Điểm mua chuẩn R:R >= 1.5")
________sub_luu = fc5.form_submit_button("➕ Thêm lệnh", type="primary")
____if sub_luu and ma_luu:
________info_ma = scan_single_stock(ma_luu, 0.0, iboard_dict, vn_compass["status"], df_vn_global)
________now_str = get_now_vn().strftime('%Y-%m-%d')
________if info_ma or g_vao_t > 0:
____________ex_ma = info_ma["Sàn"] if info_ma else "HOSE"
____________gv = float(g_vao_t) if g_vao_t > 0 else float(info_ma["Giá hiện tại (đ)"])
____________cl = float(c_lo_t) if c_lo_t > 0 else (float(info_ma["Cắt lỗ (đ)"]) if info_ma else round_vn_tick(gv * 0.93, ex_ma))
____________cloi = float(c_loi_t) if c_loi_t > 0 else (float(info_ma["Chốt lời (đ)"]) if info_ma else round_vn_tick(gv * 1.10, ex_ma))
____________st.session_state.nhat_ky_lenh.append({"Ngày vào": now_str, "Mã CP": ma_luu, "Giá vào (đ)": round(gv, 0), "Cắt lỗ (đ)": round(cl, 0), "Chốt lời (đ)": round(cloi, 0), "Giá đóng tay (đ)": 0.0, "Ngày đóng": "", "Ghi chú": ghi_chu})
____________st.success(f"Đã lưu lệnh {ma_luu}!")
____if st.session_state.nhat_ky_lenh:
________df_edit = pd.DataFrame(st.session_state.nhat_ky_lenh)
________edited_df = st.data_editor(df_edit, num_rows="dynamic", use_container_width=True, key="editor_nk")
________st.session_state.nhat_ky_lenh = edited_df.to_dict('records')
________bang_cd = []
________for it in st.session_state.nhat_ky_lenh:
____________mc = str(it.get("Mã CP", "")).upper().strip()
____________gv = float(it.get("Giá vào (đ)", 0) or 0)
____________if not mc or gv <= 0:
________________continue
____________gdt = float(it.get("Giá đóng tay (đ)", 0) or 0)
____________if gdt > 0:
________________gk, kq_nk, nd = gdt, ("✅ CHỐT LÃI" if ((gdt-gv)/gv*100-0.3)>0 else "🔻 CẮT LỖ"), str(it.get("Ngày đóng", ""))
____________else:
________________gk, kq_nk, nd = check_journal_trade_history(mc, str(it.get("Ngày vào", "")), gv, float(it.get("Cắt lỗ (đ)", 0) or 0), float(it.get("Chốt lời (đ)", 0) or 0), iboard_dict)
____________bang_cd.append({"Ngày vào": it.get("Ngày vào", ""), "Mã CP": mc, "Giá vào": round(gv, 0), "Giá TT/Khớp": round(gk, 0), "Ngày đóng": nd, "Lãi/Lỗ ròng (%)": f"{((gk-gv)/gv)*100-0.3:+.2f}%", "Trạng thái": kq_nk, "Ghi chú": it.get("Ghi chú", "")})
________if bang_cd:
____________st.dataframe(pd.DataFrame(bang_cd), use_container_width=True, hide_index=True)
"""
exec('\n'.join((' ' * (len(l) - len(l.lstrip(chr(95))))) + l.lstrip(chr(95)) for l in raw_code.strip().splitlines()))
