raw_code = r"""
import streamlit as st
import pandas as pd
import numpy as np
import requests
import yfinance as yf
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_percentage_error
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from concurrent.futures import ThreadPoolExecutor, as_completed

st.set_page_config(page_title="Hệ Thống AI Chứng Khoán VN (V4.0 Pro - Chuẩn KRX)", layout="wide")
st.title("🚀 Hệ Thống Phân Tích Xu Hướng (ADX + SuperTrend + Stochastic + Phân Kỳ) & R:R (V4.0 Pro)")
st.markdown("Nguyên tắc kỷ luật: **Chỉ kích hoạt MUA khi SuperTrend Xanh & ADX ≥ 22**, không dính **Phân kỳ âm**, ưu tiên **Dòng tiền xác nhận (OBV/MFI)**, **Điểm mua sát nền** và **R:R ≥ 1.5**.")

if st.button("🔄 Làm mới dữ liệu trực tiếp (Xóa Cache & Cập nhật giá mới nhất)"):
____st.cache_data.clear()
____st.rerun()

if "nhat_ky_lenh" not in st.session_state:
____st.session_state.nhat_ky_lenh = [
________{"Ngày vào": "2026-11-30", "Mã CP": "POW", "Giá vào (đ)": 13250, "Cắt lỗ (đ)": 12750, "Chốt lời (đ)": 14200, "Giá đóng tay (đ)": 0.0, "Ngày đóng": "", "Ghi chú": "Khớp giá đỡ 13.250"}
____]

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

@st.cache_data(ttl=60, show_spinner=False)
def get_stock_data(symbol: str, days: int = 500) -> pd.DataFrame:
____now_vn = datetime.utcnow() + timedelta(hours=7)
____today_str = now_vn.strftime('%Y-%m-%d')
____end_ts = int(now_vn.timestamp())
____start_ts = int((now_vn - timedelta(days=days)).timestamp())
____sym = symbol.upper().strip()
____df = pd.DataFrame()

____try:
________url_vci = "https://trading." + "vietcap.com.vn/api/chart/OHLCChart/gap"
________payload_vci = {
____________"timeFrame": "ONE_DAY",
____________"symbols": [sym],
____________"to": end_ts,
____________"countBack": min(int(days * 0.75), 1000)
________}
________headers_vci = {
____________'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)',
____________'Content-Type': 'application/json',
____________'Origin': 'https://vietcap.com.vn',
____________'Referer': 'https://vietcap.com.vn/'
________}
________res_vci = requests.post(url_vci, json=payload_vci, headers=headers_vci, timeout=8).json()
________if isinstance(res_vci, list) and len(res_vci) > 0:
____________d = res_vci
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

@st.cache_data(ttl=3600, show_spinner=False)
def get_fundamental_ratios(symbol: str) -> dict:
____sym = symbol.upper().strip()
____info = {"roe": None, "pe": None, "pb": None, "de": None, "exchange": "HOSE"}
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
____except Exception:
________pass
____return info

@st.cache_data(ttl=3600, show_spinner=False)
def calculate_stock_beta(df_stock: pd.DataFrame) -> float:
____try:
________df_mkt = get_stock_data("VNINDEX", days=400)
________if df_mkt.empty or len(df_mkt) < 60:
____________return 1.0
________merged = pd.merge(df_stock[['time', 'close']], df_mkt[['time', 'close']], on='time', suffixes=('_s', '_m'))
________if len(merged) < 60:
____________return 1.0
________ret_s = merged['close_s'].pct_change().dropna()
________ret_m = merged['close_m'].pct_change().dropna()
________cov = np.cov(ret_s, ret_m).item(1)
________var_m = np.var(ret_m)
________return round(float(cov / var_m), 2) if var_m > 0 else 1.0
____except Exception:
________return 1.0

@st.cache_data(ttl=300, show_spinner=False)
def get_vnindex_regime() -> dict:
____try:
________df_vn = get_stock_data("VNINDEX", days=350)
________if df_vn.empty or len(df_vn) < 55:
____________return {"status": "NEUTRAL", "label": "🟡 VN-Index: Chưa đủ dữ liệu", "desc": "Đi vốn thận trọng theo từng mã.", "scale": 1.0}
________df_vn = add_technical_indicators(df_vn).dropna()
________last = df_vn.iloc[-1]
________vn_close = float(last['close'])
________vn_ma20 = float(last['MA20'])
________vn_st = int(last['ST_Dir'])
________vn_adx = float(last['ADX'])
________if vn_st == 1 and vn_close > vn_ma20 and vn_adx >= 20:
____________return {
________________"status": "BULL",
________________"label": f"🟢 LA BÀN VN-INDEX: UPTREND THUẬN LỢI ({vn_close:,.2f} điểm | Trên MA20 & ST Xanh)",
________________"desc": "Thị trường chung ủng hộ xu hướng tăng — Cho phép đi 100% quy mô vốn tiêu chuẩn.",
________________"scale": 1.0
____________}
________elif vn_st == -1 and vn_close < vn_ma20:
____________return {
________________"status": "BEAR",
________________"label": f"🔴 LA BÀN VN-INDEX: RỦI RO CAO ({vn_close:,.2f} điểm | Thủng MA20 & ST Đỏ)",
________________"desc": "Thị trường chung điều chỉnh/biến cố ngoại cảnh — Hạn chế mở mua mới, ưu tiên bảo toàn vốn.",
________________"scale": 0.0
____________}
________else:
____________return {
________________"status": "SIDEWAY",
________________"label": f"🟡 LA BÀN VN-INDEX: ĐI NGANG / PHÂN HÓA KÉO TRỤ ({vn_close:,.2f} điểm | ADX {vn_adx:.0f})",
________________"desc": "Dòng tiền phân hóa — Khuyến nghị giảm 50% quy mô đi vốn, chỉ chọn mã bùng nổ Vol >= 150%.",
________________"scale": 0.5
____________}
____except Exception:
________return {"status": "NEUTRAL", "label": "🟡 VN-Index: Đang cập nhật", "desc": "Đi vốn theo kỷ luật quản trị rủi ro.", "scale": 1.0}
@st.cache_data(ttl=600, show_spinner=False)
def get_dynamic_top_tickers(fallback_list):
____try:
________url = "https://apipubaws." + "tcbs.com.vn/stock-insight/v1/stock/second-tc-price"
________headers = {'User-Agent': 'Mozilla/5.0'}
________res = requests.get(url, headers=headers, timeout=6).json()
________items = res.get('data', [])
________tickers = [x['ticker'] for x in items if x.get('ticker') and len(x['ticker']) == 3]
________if len(tickers) >= 30:
____________return tickers
____except Exception:
________pass
____return list(fallback_list)
def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
____df = df.copy()
____df['MA20'] = df['close'].rolling(window=20).mean()
____df['MA50'] = df['close'].rolling(window=50).mean()
____df['STD20'] = df['close'].rolling(window=20).std()
____df['BB_Upper'] = df['MA20'] + (2 * df['STD20'])
____df['BB_Lower'] = df['MA20'] - (2 * df['STD20'])
____df['Vol_MA20'] = df['volume'].rolling(window=20).mean()
____df['Vol_Ratio'] = (df['volume'] / df['Vol_MA20'].replace(0, np.nan)) * 100
____obv_dir = np.sign(df['close'].diff()).fillna(0)
____df['OBV'] = (obv_dir * df['volume']).cumsum()
____df['OBV_MA20'] = df['OBV'].rolling(window=20).mean()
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
____df['Range_20_Pct'] = ((df['High_20'] - df['Low_20']) / df['Low_20'].replace(0, np.nan)) * 100
____delta = df['close'].diff()
____gain = delta.where(delta > 0, 0.0)
____loss = -delta.where(delta < 0, 0.0)
____avg_gain = gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
____avg_loss = loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
____rsi_vals = np.where(
________(avg_gain == 0) & (avg_loss == 0), 50.0,
________np.where(avg_loss == 0, 100.0, 100.0 - (100.0 / (1.0 + (avg_gain / avg_loss.replace(0, np.nan)))))
____)
____df['RSI'] = pd.Series(rsi_vals, index=df.index)
____tp = (df['high'] + df['low'] + df['close']) / 3
____raw_mf = tp * df['volume']
____pos_mf = pd.Series(np.where(tp > tp.shift(1), raw_mf, 0.0), index=df.index)
____neg_mf = pd.Series(np.where(tp < tp.shift(1), raw_mf, 0.0), index=df.index)
____pos_sum = pos_mf.rolling(window=14).sum()
____neg_sum = neg_mf.rolling(window=14).sum()
____mfi_vals = np.where(
________(pos_sum == 0) & (neg_sum == 0), 50.0,
________np.where(neg_sum == 0, 100.0,
________np.where(pos_sum == 0, 0.0, 100.0 - (100.0 / (1.0 + (pos_sum / neg_sum.replace(0, np.nan))))))
____)
____df['MFI'] = pd.Series(mfi_vals, index=df.index)
____exp1 = df['close'].ewm(span=12, adjust=False).mean()
____exp2 = df['close'].ewm(span=26, adjust=False).mean()
____df['MACD'] = exp1 - exp2
____df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
____return df
