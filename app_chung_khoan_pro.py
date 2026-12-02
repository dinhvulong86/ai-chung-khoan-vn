raw_code = r"""
import streamlit as st
import pandas as pd
import numpy as np
import requests
import yfinance as yf
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from concurrent.futures import ThreadPoolExecutor, as_completed

st.set_page_config(page_title="Hệ Thống AI Chứng Khoán VN (V5.0 Pro - 18 Tài Liệu & KRX)", layout="wide")
st.title("🚀 Hệ Thống Phân Tích Định Lượng Đa Nhân Tố (SEPA + VSA + ADX/ST + Meta-AI) & KRX (V5.0 Pro)")
st.markdown("Tích hợp chuẩn 18 tài liệu: **Lọc xu hướng Stage 2 (Minervini) + Khóa SuperTrend Xanh & ADX ≥ 22 + Dòng tiền VSA/A/D/PVT/OBV + Z-Score + Meta-Learning AI + Đo lường Sharpe/Sortino/Alpha**.")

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
def get_stock_data(symbol: str, days: int = 550) -> pd.DataFrame:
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
____________'Referer': 'https://vietcap.com.vn'
________}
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

@st.cache_data(ttl=3600, show_spinner=False)
def calculate_capm_metrics(df_stock: pd.DataFrame) -> dict:
____try:
________df_mkt = get_stock_data("VNINDEX", days=400)
________if df_mkt.empty or len(df_mkt) < 60:
____________return {"beta": 1.0, "rs_20d": 0.0}
________merged = pd.merge(df_stock[['time', 'close']], df_mkt[['time', 'close']], on='time', suffixes=('_s', '_m'))
________if len(merged) < 60:
____________return {"beta": 1.0, "rs_20d": 0.0}
________ret_s = merged['close_s'].pct_change().dropna()
________ret_m = merged['close_m'].pct_change().dropna()
________cov = np.cov(ret_s, ret_m).item(1)
________var_m = np.var(ret_m)
________beta = round(float(cov / var_m), 2) if var_m > 0 else 1.0
________# Sức mạnh tương đối RS 20 phiên so với VN-Index (Minervini)
________s_20 = (merged['close_s'].iloc[-1] / merged['close_s'].iloc[-21] - 1) * 100 if len(merged) >= 21 else 0.0
________m_20 = (merged['close_m'].iloc[-1] / merged['close_m'].iloc[-21] - 1) * 100 if len(merged) >= 21 else 0.0
________return {"beta": beta, "rs_20d": round(float(s_20 - m_20), 1)}
____except Exception:
________return {"beta": 1.0, "rs_20d": 0.0}
@st.cache_data(ttl=300, show_spinner=False)
def get_vnindex_regime() -> dict:
____try:
________df_vn = get_stock_data("VNINDEX", days=350)
________if df_vn.empty or len(df_vn) < 55:
____________return {"status": "NEUTRAL", "label": "🟡 VN-Index: Chưa đủ dữ liệu", "desc": "Đi vốn thận trọng theo từng mã.", "scale": 1.0, "mkt_ret": 0.0}
________df_vn = add_technical_indicators(df_vn).dropna()
________last = df_vn.iloc[-1]
________vn_close = float(last['close'])
________vn_ma20 = float(last['MA20'])
________vn_st = int(last['ST_Dir'])
________vn_adx = float(last['ADX'])
________mkt_ret_150 = ((df_vn['close'].iloc[-1] / df_vn['close'].iloc[-min(150, len(df_vn))]) - 1) * 100
________if vn_st == 1 and vn_close > vn_ma20 and vn_adx >= 20:
____________return {
________________"status": "BULL",
________________"label": f"🟢 LA BÀN VN-INDEX: UPTREND THUẬN LỢI ({vn_close:,.2f} điểm | Trên MA20 & ST Xanh)",
________________"desc": "Thị trường chung ủng hộ xu hướng tăng — Cho phép đi 100% quy mô vốn tiêu chuẩn.",
________________"scale": 1.0,
________________"mkt_ret": round(float(mkt_ret_150), 2)
____________}
________elif vn_st == -1 and vn_close < vn_ma20:
____________return {
________________"status": "BEAR",
________________"label": f"🔴 LA BÀN VN-INDEX: RỦI RO CAO ({vn_close:,.2f} điểm | Thủng MA20 & ST Đỏ)",
________________"desc": "Thị trường chung điều chỉnh/biến cố ngoại cảnh — Hạn chế mở mua mới, ưu tiên bảo toàn vốn.",
________________"scale": 0.0,
________________"mkt_ret": round(float(mkt_ret_150), 2)
____________}
________else:
____________return {
________________"status": "SIDEWAY",
________________"label": f"🟡 LA BÀN VN-INDEX: ĐI NGANG / PHÂN HÓA KÉO TRỤ ({vn_close:,.2f} điểm | ADX {vn_adx:.0f})",
________________"desc": "Dòng tiền phân hóa — Khuyến nghị giảm 50% quy mô đi vốn, chỉ chọn mã bùng nổ Vol >= 150%.",
________________"scale": 0.5,
________________"mkt_ret": round(float(mkt_ret_150), 2)
____________}
____except Exception:
________return {"status": "NEUTRAL", "label": "🟡 VN-Index: Đang cập nhật", "desc": "Đi vốn theo kỷ luật quản trị rủi ro.", "scale": 1.0, "mkt_ret": 0.0}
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
____df['MA150'] = df['close'].rolling(window=150, min_periods=100).mean()
____df['MA200'] = df['close'].rolling(window=200, min_periods=120).mean()
____df['STD20'] = df['close'].rolling(window=20).std()
____df['BB_Upper'] = df['MA20'] + (2 * df['STD20'])
____df['BB_Lower'] = df['MA20'] - (2 * df['STD20'])
____# Z-Score 20 phiên (Nghiên cứu Định lượng: đo mức độ lệch chuẩn cực đoan)
____df['Z_Score'] = (df['close'] - df['MA20']) / df['STD20'].replace(0, np.nan)
____df['Vol_MA20'] = df['volume'].rolling(window=20).mean()
____df['Vol_Ratio'] = (df['volume'] / df['Vol_MA20'].replace(0, np.nan)) * 100
____df['Val_Bil'] = (df['close'] * df['volume']) / 1e9
____df['Avg_Val_20_Bil'] = df['Val_Bil'].rolling(window=20).mean()
____df['Ret_1D'] = df['close'].pct_change().fillna(0.0) * 100
____df['Dist_MA20_Pct'] = ((df['close'] - df['MA20']) / df['MA20'].replace(0, np.nan)) * 100
____# 1. OBV (On-Balance Volume)
____obv_dir = np.sign(df['close'].diff()).fillna(0)
____df['OBV'] = (obv_dir * df['volume']).cumsum()
____df['OBV_MA20'] = df['OBV'].rolling(window=20).mean()
____# 2. PVT (Price and Volume Trend - Tài liệu VPS & Axis Direct)
____df['PVT'] = (df['close'].pct_change().fillna(0) * df['volume']).cumsum()
____df['PVT_MA20'] = df['PVT'].rolling(window=20).mean()
____# 3. Accumulation/Distribution Line (A/D - Tài liệu Axis Direct)
____hl_diff = (df['high'] - df['low']).replace(0, np.nan)
____mf_mult = (((df['close'] - df['low']) - (df['high'] - df['close'])) / hl_diff).fillna(0.0)
____df['AD_Line'] = (mf_mult * df['volume']).cumsum()
____df['AD_MA20'] = df['AD_Line'].rolling(window=20).mean()
____# 4. VSA Spread & Vị trí đóng cửa trong thanh giá (Tài liệu VSA Wyckoff)
____df['Spread'] = df['high'] - df['low']
____df['Spread_MA20'] = df['Spread'].rolling(window=20).mean()
____df['Close_Pos'] = ((df['close'] - df['low']) / hl_diff).fillna(0.5)
____# 5. ATR & ADX/DI (14)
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
____# 6. SuperTrend (10, 3)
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
____# 7. Stochastic (14, 3, 3)
____low_14 = df['low'].rolling(window=14).min()
____high_14 = df['high'].rolling(window=14).max()
____denom_stoch = (high_14 - low_14).replace(0, np.nan)
____fast_k = (100 * ((df['close'] - low_14) / denom_stoch)).fillna(50.0)
____df['Stoch_K'] = fast_k.rolling(window=3, min_periods=1).mean()
____df['Stoch_D'] = df['Stoch_K'].rolling(window=3, min_periods=1).mean()
____# 8. Ichimoku Cloud
____df['Tenkan'] = (df['high'].rolling(9).max() + df['low'].rolling(9).min()) / 2
____df['Kijun'] = (df['high'].rolling(26).max() + df['low'].rolling(26).min()) / 2
____df['Span_A_Raw'] = (df['Tenkan'] + df['Kijun']) / 2
____df['Span_B_Raw'] = (df['high'].rolling(52).max() + df['low'].rolling(52).min()) / 2
____df['Senkou_A'] = df['Span_A_Raw'].shift(26)
____df['Senkou_B'] = df['Span_B_Raw'].shift(26)
____df['High_20'] = df['high'].rolling(window=20).max()
____df['Low_20'] = df['low'].rolling(window=20).min()
____df['High_250'] = df['high'].rolling(window=250, min_periods=60).max()
____df['Low_250'] = df['low'].rolling(window=250, min_periods=60).min()
____df['Range_20_Pct'] = ((df['High_20'] - df['Low_20']) / df['Low_20'].replace(0, np.nan)) * 100
____# 9. RSI (14) & MFI (14)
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
____# 10. MACD (12, 26, 9)
____exp1 = df['close'].ewm(span=12, adjust=False).mean()
____exp2 = df['close'].ewm(span=26, adjust=False).mean()
____df['MACD'] = exp1 - exp2
____df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
____return df
def detect_rsi_divergence(df_clean: pd.DataFrame, lookback: int = 15):
____if len(df_clean) < lookback + 5:
________return False, False
____sub = df_clean.tail(lookback)
____curr_p = float(sub['close'].iloc[-1])
____curr_rsi = float(sub['RSI'].iloc[-1])
____past = sub.iloc[:-3]
____max_past_p = float(past['close'].max())
____max_past_rsi = float(past['RSI'].max())
____min_past_p = float(past['close'].min())
____min_past_rsi = float(past['RSI'].min())
____bearish_div = (curr_p >= max_past_p * 0.995) and (curr_rsi < max_past_rsi - 5.0) and (max_past_rsi > 62.0)
____bullish_div = (curr_p <= min_past_p * 1.005) and (curr_rsi > min_past_rsi + 5.0) and (min_past_rsi < 38.0)
____return bearish_div, bullish_div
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
____# Tín hiệu VSA Wyckoff & Nến đảo chiều (Tài liệu VSA + VPS + VDSC)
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
def evaluate_stock_signals(df_clean: pd.DataFrame, ai_pct_change: float = 0.0, ai_is_reliable: bool = False, fund_info: dict = None, min_liq_bil: float = 10.0):
____if fund_info is None:
________fund_info = {"roe": None, "pe": None, "pb": None, "de": None, "cr": None, "exchange": "HOSE"}
____exchange = fund_info.get("exchange", "HOSE")
____last = df_clean.iloc[-1]
____prev = df_clean.iloc[-2]
____curr_p = float(last['close'])
____prev_p = float(prev['close'])
____vol_ratio = float(last['Vol_Ratio'])
____avg_val_20_bil = float(last['Avg_Val_20_Bil'])
____atr_val = float(last['ATR'])
____rsi_val = float(last['RSI'])
____mfi_val = float(last['MFI'])
____z_score = float(last['Z_Score'])
____ma20_val = float(last['MA20'])
____ma50_val = float(last['MA50'])
____ma150_val = float(last['MA150'])
____ma200_val = float(last['MA200'])
____kijun_val = float(last['Kijun'])
____bb_upper = float(last['BB_Upper'])
____high_20 = float(last['High_20'])
____low_20 = float(last['Low_20'])
____high_250 = float(last['High_250'])
____low_250 = float(last['Low_250'])
____cloud_top = max(float(last['Senkou_A']), float(last['Senkou_B']))
____cloud_bot = min(float(last['Senkou_A']), float(last['Senkou_B']))
____range_20 = float(last['Range_20_Pct'])
____adx_val = float(last['ADX'])
____plus_di = float(last['Plus_DI'])
____minus_di = float(last['Minus_DI'])
____st_val = float(last['SuperTrend'])
____st_dir = int(last['ST_Dir'])
____stoch_k = float(last['Stoch_K'])
____stoch_d = float(last['Stoch_D'])
____prev_k = float(prev['Stoch_K'])
____prev_d = float(prev['Stoch_D'])

____# Xác nhận dòng tiền đa chỉ báo (OBV + PVT + A/D - Tài liệu VPS & Axis Direct)
____obv_bull = float(last['OBV']) > float(last['OBV_MA20'])
____pvt_bull = float(last['PVT']) > float(last['PVT_MA20'])
____ad_bull = float(last['AD_Line']) > float(last['AD_MA20'])
____money_flow_score = int(obv_bull) + int(pvt_bull) + int(ad_bull)

____# Kiểm tra hình mẫu xu hướng SEPA Stage 2 (Mark Minervini)
____ma200_prev20 = float(df_clean['MA200'].iloc[-min(20, len(df_clean))])
____is_sepa_stage2 = (
________(curr_p > ma50_val) and (curr_p > ma150_val) and (curr_p > ma200_val) and
________(ma50_val > ma150_val) and (ma150_val >= ma200_val * 0.99) and
________(ma200_val >= ma200_prev20) and (curr_p >= low_250 * 1.25) and (curr_p >= high_250 * 0.75)
____)

____vsa_pattern = detect_vsa_and_candles(df_clean)
____bearish_div, bullish_div = detect_rsi_divergence(df_clean)
____dist_ma20_pct = ((curr_p - ma20_val) / ma20_val) * 100
____is_good_entry = (-1.0 <= dist_ma20_pct <= 6.0) and (z_score <= 2.2)
____is_overextended = (dist_ma20_pct > 6.5) or (z_score > 2.4)

____# Kiểm tra thanh khoản tối thiểu & khoảng cách giá trần chuẩn KRX
____is_liquid = (avg_val_20_bil >= min_liq_bil)
____limit_pct = 0.07 if exchange == "HOSE" else (0.10 if exchange == "HNX" else 0.15)
____ceil_price = round_vn_tick(prev_p * (1 + limit_pct), exchange)
____dist_to_ceil_pct = ((ceil_price - curr_p) / prev_p) * 100
____is_near_ceiling = (dist_to_ceil_pct <= 1.2)

____supports = [ma20_val, kijun_val]
____if st_dir == 1:
________supports.append(st_val)
____valid_supports = [s for s in supports if s < curr_p]
____support_level = max(valid_supports) if valid_supports else (curr_p - 1.5 * atr_val)

____raw_sl = max(support_level - 0.5 * atr_val, curr_p - 2.5 * atr_val)
____if raw_sl >= curr_p * 0.985:
________raw_sl = curr_p - 1.5 * atr_val
____raw_tp = max(bb_upper, high_20, curr_p + 3.0 * atr_val)

____stop_loss = round_vn_tick(raw_sl, exchange)
____take_profit = round_vn_tick(raw_tp, exchange)

____risk_per_share = max(curr_p - stop_loss, 10.0)
____reward_per_share = max(take_profit - curr_p, 0.0)
____rr_ratio = round(reward_per_share / risk_per_share, 2)

____is_st_green = (st_dir == 1)
____is_adx_strong = (adx_val >= 22.0) and (plus_di > minus_di)
____has_vsa_danger = ("Upthrust" in vsa_pattern) or ("Nhấn chìm Giảm" in vsa_pattern)
____mandatory_buy_gate = is_st_green and is_adx_strong and (not bearish_div) and is_liquid and (not is_near_ceiling) and (not has_vsa_danger)

____is_uptrend = (curr_p > ma20_val) and (curr_p > cloud_top) and is_st_green and (ma20_val >= ma50_val * 0.98)
____is_sideway = ((range_20 < 9.5) and (abs(dist_ma20_pct) < 2.5)) or (adx_val < 18.0 and abs(dist_ma20_pct) < 3.0)
____is_bull_trap = (curr_p > prev_p * 1.02) and (vol_ratio < 75.0) and (rsi_val > 65)
____is_vol_breakout = (curr_p > prev_p * 1.015) and (vol_ratio >= 150.0) and is_uptrend and mandatory_buy_gate and (not is_bull_trap)

____is_stoch_timing = (stoch_k > stoch_d) and (prev_k <= prev_d or stoch_k < 35.0) and (stoch_k < 55.0)
____stoch_note = f" + Timing Stoch ({stoch_k:.0f})" if (is_stoch_timing and is_uptrend) else ""
____sepa_note = " + 🏆 SEPA Stage 2" if is_sepa_stage2 else ""
____vsa_note = f" + {vsa_pattern}" if vsa_pattern != "Trung tính" else ""
____mf_note = f" + Dòng tiền {money_flow_score}/3 (OBV/PVT/AD)" if money_flow_score >= 2 else ""
____div_note = " | ⚠️ PHÂN KỲ ÂM RSI" if bearish_div else (" | ✨ Phân kỳ dương RSI" if bullish_div else "")
____liq_warn = f" | ⚠️ Thanh khoản thấp ({avg_val_20_bil:.1f} tỷ/P)" if not is_liquid else ""

____# Cảnh báo cơ bản (Giáo trình UEH + Minervini)
____fa_warn = ""
____roe_v = fund_info.get("roe")
____pe_v = fund_info.get("pe")
____de_v = fund_info.get("de")
____cr_v = fund_info.get("cr")
____if roe_v is not None and roe_v < 0:
________fa_warn += f" | ⚠️ Lỗ (ROE {roe_v}%)"
____if de_v is not None and de_v > 2.5:
________fa_warn += f" | ⚠️ Nợ cao (D/E {de_v})"
____if cr_v is not None and cr_v < 1.0:
________fa_warn += f" | ⚠️ Thanh toán NH yếu (CR {cr_v})"
____if pe_v is not None and 0 < pe_v < 5.0 and curr_p < ma200_val:
________fa_warn += f" | ⚠️ Bẫy P/E rẻ ({pe_v}) dưới MA200"

____buy_score = (
________(1 if (is_uptrend and last['MACD'] > last['Signal_Line']) else 0) +
________(1 if mandatory_buy_gate else 0) +
________(1 if (vol_ratio >= 105.0 and curr_p >= prev_p and mfi_val >= 45 and money_flow_score >= 2) else 0) +
________(1 if is_good_entry else 0) +
________(1 if (rr_ratio >= 1.5 or is_sepa_stage2) else 0)
____)

____sell_score = (
________(1 if last['MACD'] < last['Signal_Line'] else 0) +
________(1 if curr_p < ma20_val else 0) +
________(1 if (curr_p < cloud_bot or st_dir == -1) else 0) +
________(1 if (bearish_div or has_vsa_danger) else 0) +
________(2 if (z_score > 2.5 and rsi_val > 75) else (1 if (rsi_val > 80 or mfi_val > 85) else 0))
____)

____ai_note = ""
____if ai_is_reliable:
________if ai_pct_change > 0.5 and buy_score >= 4:
____________ai_note = f" | Meta-AI ủng hộ ({ai_pct_change:+.1f}%)"
________elif ai_pct_change < -0.5:
____________sell_score += 1
____________ai_note = f" | Meta-AI cảnh báo chỉnh ({ai_pct_change:+.1f}%)"

____krx_order_tip = " [KRX: Lệnh MTL / Tránh ATO nếu sát trần]" if exchange == "HOSE" else " [KRX: Lệnh MTL/MAK]"

____if is_bull_trap:
________trang_thai = "🚨 CẢNH BÁO BẪY GIÁ (BULL TRAP)"
________ly_do = f"Giá tăng nhưng Vol yếu ({vol_ratio:.0f}% TB20), RSI cao ({rsi_val:.0f}) -> Tuyệt đối không mua đuổi{liq_warn}{fa_warn}"
____elif is_vol_breakout and is_good_entry and rr_ratio >= 1.5 and sell_score <= 1:
________trang_thai = "🔥 BÙNG NỔ VOL + ĐIỂM MUA CHUẨN"
________ly_do = f"ST Xanh + ADX {adx_val:.0f}, Vol {vol_ratio:.0f}% ({avg_val_20_bil:.1f} tỷ/P), Z-Score {z_score:+.1f}, R:R {rr_ratio}:1{sepa_note}{mf_note}{vsa_note}{stoch_note}{krx_order_tip}{ai_note}{fa_warn}"
____elif (bearish_div or has_vsa_danger) and is_uptrend:
________trang_thai = "⚠️ PHÂN KỲ / NẾN XẤU (CHẶN MUA)"
________ly_do = f"Xuất hiện {vsa_pattern if has_vsa_danger else 'Phân kỳ âm RSI'} tại vùng cao (Z-Score {z_score:+.1f}) -> Rủi ro đảo chiều, ưu tiên chốt lời{fa_warn}"
____elif is_near_ceiling and is_uptrend:
________trang_thai = "⏳ SÁT GIÁ TRẦN (CHẶN ĐU ĐỈNH)"
________ly_do = f"Giá sát trần ({curr_p:,.0f}đ / Trần {ceil_price:,.0f}đ) -> Không đua lệnh ATO/Trần theo quy tắc KRX, chờ test lại{fa_warn}"
____elif is_overextended and is_uptrend:
________trang_thai = "⏳ QUA ĐIỂM MUA (CHỜ CHỈNH)"
________ly_do = f"Uptrend khỏe (ADX {adx_val:.0f}) nhưng giá kéo căng xa MA20 (+{dist_ma20_pct:.1f}%, Z-Score {z_score:+.1f}) -> Chờ kéo ngược{sepa_note}{fa_warn}"
____elif is_sideway:
________trang_thai = "⏸️ SIDEWAY (ĐI NGANG)"
________ly_do = f"Xu hướng yếu (ADX {adx_val:.0f}), biên độ 20P {range_20:.1f}% ({low_20:,.0f}–{high_20:,.0f}đ){mf_note}{vsa_note}{div_note}{liq_warn}{fa_warn}"
____elif sell_score >= 3:
________trang_thai = "🔴 CẢNH BÁO BÁN / CHỐT LỜI"
________ly_do = f"Gãy hỗ trợ MA20/SuperTrend Đỏ hoặc kéo căng quá mức (RSI {rsi_val:.0f} | Z {z_score:+.1f}){vsa_note}{div_note}{ai_note}{fa_warn}"
____elif mandatory_buy_gate and buy_score >= 4 and rr_ratio >= 1.5 and sell_score <= 1:
________trang_thai = "🟢 TÍN HIỆU MUA ĐẸP (R:R TỐT)"
________ly_do = f"ST Xanh + ADX {adx_val:.0f}, thanh khoản {avg_val_20_bil:.1f} tỷ/P, sát nền (+{dist_ma20_pct:.1f}%, Z {z_score:+.1f}), R:R {rr_ratio}:1{sepa_note}{mf_note}{vsa_note}{stoch_note}{ai_note}{fa_warn}"
____elif buy_score >= 3 and sell_score <= 2:
________thieu_dk = "Thanh khoản thấp" if not is_liquid else ("Sát trần" if is_near_ceiling else ("Phân kỳ/VSA xấu" if (bearish_div or has_vsa_danger) else ("ADX < 22 hoặc -DI > +DI" if not is_adx_strong else ("SuperTrend Đỏ" if not is_st_green else "chưa đạt R:R/Dòng tiền"))))
________trang_thai = "🟡 NẮM GIỮ / THEO DÕI"
________ly_do = f"Giữ xu hướng nhưng chưa đủ điều kiện mở mua ({thieu_dk}), ADX {adx_val:.0f}, Z {z_score:+.1f}, R:R {rr_ratio}:1{sepa_note}{mf_note}{ai_note}{fa_warn}"
____else:
________trang_thai = "⚪ ĐỨNG NGOÀI QUAN SÁT"
________ly_do = f"Không đạt điều kiện khóa (ST {'Xanh' if is_st_green else 'Đỏ'}, ADX {adx_val:.0f}), giá dưới MA20/Mây{div_note}{liq_warn}{fa_warn}"

____return {
________"trang_thai": trang_thai,
________"ly_do": ly_do,
________"buy_score": buy_score,
________"sell_score": sell_score,
________"cat_lo": stop_loss,
________"chot_loi": take_profit,
________"rr_ratio": rr_ratio,
________"dist_ma20_pct": dist_ma20_pct,
________"z_score": round(z_score, 2),
________"avg_val_20_bil": round(avg_val_20_bil, 1),
________"is_liquid": is_liquid,
________"is_sepa": is_sepa_stage2,
________"vsa_pattern": vsa_pattern,
________"mf_score": money_flow_score,
________"cloud_top": cloud_top,
________"cloud_bot": cloud_bot,
________"adx": adx_val,
________"plus_di": plus_di,
________"minus_di": minus_di,
________"st_val": st_val,
________"st_dir": st_dir,
________"stoch_k": stoch_k,
________"stoch_d": stoch_d,
________"obv_bull": obv_bull,
________"bearish_div": bearish_div,
________"exchange": exchange
____}
def run_strategy_backtest(df_clean: pd.DataFrame, beta_val: float = 1.0, mkt_ret_150: float = 0.0):
____df_bt = df_clean.tail(150).copy().reset_index(drop=True)
____in_pos = False
____entry_p = 0.0
____sl_p = 0.0
____tp_p = 0.0
____days_held = 0
____trades = []
____hold_days_list = []
____equity_curve = [1.0]
____daily_strat_rets = []
____for i in range(1, len(df_bt)):
________row = df_bt.iloc[i]
________prev = df_bt.iloc[i-1]
________curr_eq = equity_curve[-1]
________if not in_pos:
____________dist_ma20 = ((float(prev['close']) - float(prev['MA20'])) / float(prev['MA20'])) * 100
____________cloud_top_prev = max(float(prev['Senkou_A']), float(prev['Senkou_B']))
____________cond_trend = (prev['MACD'] > prev['Signal_Line']) and (prev['ST_Dir'] == 1) and (prev['ADX'] >= 22.0) and (prev['Plus_DI'] > prev['Minus_DI']) and (float(prev['close']) > float(prev['MA50'])) and (float(prev['close']) > cloud_top_prev)
____________if cond_trend and (0 <= dist_ma20 <= 6.0) and (prev['Vol_Ratio'] >= 100):
________________in_pos = True
________________days_held = 0
________________entry_p = float(row['open'])
________________sl_p = entry_p - 2.0 * float(prev['ATR'])
________________tp_p = entry_p + 3.0 * float(prev['ATR'])
____________equity_curve.append(curr_eq)
____________daily_strat_rets.append(0.0)
________else:
____________days_held += 1
____________daily_ret = (float(row['close']) - float(prev['close'])) / float(prev['close'])
____________equity_curve.append(curr_eq * (1 + daily_ret))
____________daily_strat_rets.append(daily_ret)
____________if days_held >= 2:
________________if float(row['low']) <= sl_p:
____________________trades.append(((sl_p - entry_p) / entry_p) - 0.003)
____________________hold_days_list.append(days_held)
____________________in_pos = False
________________elif float(row['high']) >= tp_p:
____________________trades.append(((tp_p - entry_p) / entry_p) - 0.003)
____________________hold_days_list.append(days_held)
____________________in_pos = False
________________elif (row['ST_Dir'] == -1) or ((row['MACD'] < row['Signal_Line']) and (row['close'] < row['MA20'])):
____________________trades.append(((float(row['close']) - entry_p) / entry_p) - 0.003)
____________________hold_days_list.append(days_held)
____________________in_pos = False
____eq_series = pd.Series(equity_curve)
____rolling_max = eq_series.cummax()
____max_dd = float(((eq_series - rolling_max) / rolling_max).min()) * 100
____net_profit = (equity_curve[-1] - 1.0) * 100
____# Chỉ số Định lượng chuẩn (NYU Stern & Giáo trình UEH: Sharpe, Sortino, Jensen Alpha)
____rf_period = 0.05 * (150.0 / 252.0) * 100  # Lãi suất phi rủi ro 5%/năm quy đổi 150 phiên
____rets_arr = np.array(daily_strat_rets)
____std_daily = np.std(rets_arr)
____downside_rets = rets_arr[rets_arr < 0]
____downside_std = np.std(downside_rets) if len(downside_rets) > 0 else 0.0
____sharpe_ratio = round(float(((np.mean(rets_arr) - (0.05 / 252.0)) / std_daily) * np.sqrt(252)), 2) if std_daily > 0 else 0.0
____sortino_ratio = round(float(((np.mean(rets_arr) - (0.05 / 252.0)) / downside_std) * np.sqrt(252)), 2) if downside_std > 0 else 0.0
____jensen_alpha = round(net_profit - (rf_period + beta_val * (mkt_ret_150 - rf_period)), 2)
____if trades:
________wins = [t for t in trades if t > 0]
________losses = [abs(t) for t in trades if t <= 0]
________win_rate = (len(wins) / len(trades)) * 100
________profit_factor = (sum(wins) / sum(losses)) if sum(losses) > 0 else (9.99 if sum(wins) > 0 else 0.0)
________avg_hold_days = round(float(np.mean(hold_days_list)), 1)
____else:
________win_rate = 0.0
________profit_factor = 0.0
________avg_hold_days = 0.0
____return {
________"total_trades": len(trades),
________"win_rate": win_rate,
________"net_profit": net_profit,
________"profit_factor": profit_factor,
________"max_dd": max_dd,
________"avg_hold_days": avg_hold_days,
________"sharpe": sharpe_ratio,
________"sortino": sortino_ratio,
________"alpha": jensen_alpha
____}
def analyze_one_stock(symbol: str, days_history: int, epochs: int, nav_von: float, risk_pct: float):
____df = get_stock_data(symbol, days=days_history)
____if df.empty or len(df) < 90:
________st.error(f"Không đủ dữ liệu lịch sử cho mã {symbol} (tải được {len(df)} phiên). Vui lòng kiểm tra lại mã cổ phiếu hoặc mạng!")
________return
____df = add_technical_indicators(df)
____df_clean = df.dropna().copy()
____if len(df_clean) < 45:
________st.error(f"Dữ liệu sau khi tính chỉ báo quá ít cho mã {symbol} (còn {len(df_clean)} phiên).")
________return
____fund_info = get_fundamental_ratios(symbol)
____capm_info = calculate_capm_metrics(df_clean)
____beta_val = capm_info["beta"]
____rs_20d = capm_info["rs_20d"]
____vn_regime = get_vnindex_regime()
____exchange = fund_info["exchange"]
____max_limit = 7.0 if exchange == "HOSE" else (10.0 if exchange == "HNX" else 15.0)
____# Meta-Learning Ensemble AI (Kết hợp MLP Phi tuyến + Ridge Regularization - NYU Stern)
____features = ('Ret_1D', 'Dist_MA20_Pct', 'Z_Score', 'Vol_Ratio', 'RSI', 'MFI', 'ADX')
____raw_values = df_clean.loc[:, features].values
____split_idx = int(len(raw_values) * 0.8)
____scaler_eval = StandardScaler()
____scaler_eval.fit(raw_values[:split_idx])
____scaled_eval = scaler_eval.transform(raw_values)
____look_back = min(20, max(10, len(df_clean) // 5))
____X_all, y_all = [], []
____for i in range(look_back, len(scaled_eval)):
________X_all.append(scaled_eval[i-look_back:i].flatten())
________y_all.append(raw_values[i, 0])
____X_all, y_all = np.array(X_all), np.array(y_all)
____train_samples = split_idx - look_back
____X_train, y_train = X_all[:train_samples], y_all[:train_samples]
____X_test, y_test = X_all[train_samples:], y_all[train_samples:]
____mlp_eval = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=epochs, alpha=0.05, random_state=42)
____ridge_eval = Ridge(alpha=10.0)
____mlp_eval.fit(X_train, y_train)
____ridge_eval.fit(X_train, y_train)
____mae_pct = 99.0
____if len(X_test) > 0:
________ens_test_preds = np.clip(0.5 * mlp_eval.predict(X_test) + 0.5 * ridge_eval.predict(X_test), -max_limit, max_limit)
________mae_pct = mean_absolute_error(y_test, ens_test_preds)
____scaler_full = StandardScaler()
____scaled_full = scaler_full.fit_transform(raw_values)
____X_multi, y_multi = [], []
____for i in range(look_back, len(scaled_full) - 2):
________X_multi.append(scaled_full[i-look_back:i].flatten())
________y_multi.append([raw_values[i, 0], raw_values[i+1, 0], raw_values[i+2, 0]])
____X_multi, y_multi = np.array(X_multi), np.array(y_multi)
____mlp_multi = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=epochs, alpha=0.05, random_state=42)
____ridge_multi = Ridge(alpha=10.0)
____mlp_multi.fit(X_multi, y_multi)
____ridge_multi.fit(X_multi, y_multi)
____last_window = scaled_full[-look_back:].flatten().reshape(1, -1)
____pred_rets_3d = np.clip(0.5 * mlp_multi.predict(last_window).flatten() + 0.5 * ridge_multi.predict(last_window).flatten(), -max_limit, max_limit)
____current_price = float(df_clean['close'].iloc[-1])
____p_t1 = round_vn_tick(current_price * (1 + pred_rets_3d[0] / 100.0), exchange)
____p_t2 = round_vn_tick(p_t1 * (1 + pred_rets_3d[1] / 100.0), exchange)
____p_t3 = round_vn_tick(p_t2 * (1 + pred_rets_3d[2] / 100.0), exchange)
____predicted_price = p_t1
____pct_change = ((predicted_price - current_price) / current_price) * 100
____ai_is_reliable = (mae_pct < 2.2)
____vol_ratio = float(df_clean['Vol_Ratio'].iloc[-1])
____avg_val_20_bil = float(df_clean['Avg_Val_20_Bil'].iloc[-1])
____latest_ma20 = round_vn_tick(float(df_clean['MA20'].iloc[-1]), exchange)
____sig = evaluate_stock_signals(df_clean, ai_pct_change=pct_change, ai_is_reliable=ai_is_reliable, fund_info=fund_info)
____bt = run_strategy_backtest(df_clean, beta_val=beta_val, mkt_ret_150=vn_regime["mkt_ret"])
____gia_cat_lo = sig["cat_lo"]
____gia_chot_loi = sig["chot_loi"]
____pct_cat_lo = ((gia_cat_lo - current_price) / current_price) * 100
____pct_chot_loi = ((gia_chot_loi - current_price) / current_price) * 100
____effective_nav = nav_von * (vn_regime["scale"] if vn_regime["scale"] > 0 else 1.0)
____max_risk_vnd = effective_nav * (risk_pct / 100.0)
____risk_1_cp = max(current_price - gia_cat_lo, 10.0)
____raw_shares = int(max_risk_vnd / risk_1_cp)
____lot_shares = (raw_shares // 100) * 100
____max_affordable_lots = (int(effective_nav / current_price) // 100) * 100
____recommended_shares = min(lot_shares, max_affordable_lots)
____capital_needed = recommended_shares * current_price
____st.divider()
____m1, m2, m3, m4, m5, m6 = st.columns(6)
____m1.metric(f"Giá hiện tại ({exchange})", f"{current_price:,.0f} đ", f"Vol: {vol_ratio:.0f}% | TB: {avg_val_20_bil:.1f} tỷ")
____st_status_txt = "🟢 XANH (Tăng)" if sig["st_dir"] == 1 else "🔴 ĐỎ (Giảm)"
____sepa_tag = "🏆 SEPA Stage 2" if sig["is_sepa"] else "Chưa đạt Stage 2"
____m2.metric("SuperTrend & SEPA", st_status_txt, f"{sepa_tag} | ST: {round_vn_tick(sig['st_val'], exchange):,.0f}", delta_color="off")
____m3.metric("ADX & Z-Score (20P)", f"ADX: {sig['adx']:.1f} | Z: {sig['z_score']:+.2f}", f"+DI: {sig['plus_di']:.0f} / -DI: {sig['minus_di']:.0f}", delta_color="off")
____m4.metric("Tỷ lệ R:R & Điểm", f"{sig['rr_ratio']} : 1", f"Mua: {sig['buy_score']}/5 | Tiền: {sig['mf_score']}/3", delta_color="off")
____roe_str = f"{fund_info['roe']}%" if fund_info['roe'] is not None else "N/A"
____m5.metric("CAPM Beta & RS (20P)", f"β: {beta_val} | RS: {rs_20d:+.1f}%", f"ROE: {roe_str} | P/E: {fund_info['pe'] or 'N/A'}", delta_color="off")
____ai_badge = "Tin cậy" if ai_is_reliable else "Phụ trợ"
____m6.metric("Meta-AI (MLP+Ridge)", f"{predicted_price:,.0f} đ", f"{pct_change:+.2f}% (MAE {mae_pct:.2f}% - {ai_badge})")
____st.subheader(f"🤖 Kết Luận Đồng Nhất: {sig['trang_thai']}")
____if "BẪY GIÁ" in sig["trang_thai"] or "CẢNH BÁO BÁN" in sig["trang_thai"] or "PHÂN KỲ" in sig["trang_thai"]:
________st.error(f"Phân tích chi tiết: {sig['ly_do']}")
____elif "BÙNG NỔ" in sig["trang_thai"] or "MUA ĐẸP" in sig["trang_thai"]:
________st.success(f"Phân tích chi tiết: {sig['ly_do']}")
____elif "SIDEWAY" in sig["trang_thai"] or "QUA ĐIỂM MUA" in sig["trang_thai"] or "SÁT GIÁ TRẦN" in sig["trang_thai"]:
________st.warning(f"Phân tích chi tiết: {sig['ly_do']}")
____else:
________st.info(f"Phân tích chi tiết: {sig['ly_do']}")
____st.markdown(f"#### 🔮 Dự phóng chuỗi giá Meta-AI 3 phiên tới (T+1 đến T+3 — Thời điểm hàng về tài khoản | Sai số biên độ MAE: {mae_pct:.2f}%):")
____f1, f2, f3 = st.columns(3)
____pct_t1 = ((p_t1 - current_price) / current_price) * 100
____pct_t2 = ((p_t2 - current_price) / current_price) * 100
____pct_t3 = ((p_t3 - current_price) / current_price) * 100
____f1.metric("Phiên T+1 (Ngày mai)", f"{p_t1:,.0f} đ", f"{pct_t1:+.2f}%")
____f2.metric("Phiên T+2 (Chiều hàng về)", f"{p_t2:,.0f} đ", f"{pct_t2:+.2f}%")
____f3.metric("Phiên T+3 (Sáng giao dịch tự do)", f"{p_t3:,.0f} đ", f"{pct_t3:+.2f}%")
____st.markdown("#### 🎯 Kế hoạch giao dịch, Bước giá chuẩn KRX & Phân bổ vốn (Position Sizing):")
____p1, p2, p3, p4 = st.columns(4)
____p1.info(f"Vùng mua hợp lý (Sát MA20):\n\n**{latest_ma20:,.0f} đ – {round_vn_tick(latest_ma20 * 1.05, exchange):,.0f} đ**")
____p2.success(f"Mục tiêu Chốt lời (Bước giá {exchange}):\n\n**{gia_chot_loi:,.0f} đ ({pct_chot_loi:+.1f}%)")
____p3.error(f"Mốc Cắt lỗ chuẩn (Bước giá {exchange}):\n\nThủng {gia_cat_lo:,.0f} đ ({pct_cat_lo:+.1f}%)")
____scale_note = " (Giảm 50% theo VN-Index)" if vn_regime["scale"] == 0.5 else (" (Cảnh báo VN-Index Đỏ)" if vn_regime["scale"] == 0.0 else "")
____p4.warning(f"Khối lượng đi vốn tối đa (Rủi ro {risk_pct}%){scale_note}:\n\n{recommended_shares:,} CP** (~{capital_needed/1e6:,.1f} triệu đ)")
____st.markdown("#### 📊 Kiểm thử định lượng chiến lược trên 150 phiên gần nhất (Chuẩn NYU Stern & UEH: Sharpe, Sortino, Jensen Alpha):")
____b1, b2, b3, b4, b5, b6 = st.columns(6)
____b1.metric("Số lệnh / Win Rate", f"{bt['total_trades']} lệnh", f"Thắng: {bt['win_rate']:.1f}% ({bt['avg_hold_days']}P)")
____b2.metric("Lợi nhuận ròng", f"{bt['net_profit']:+.2f}%", f"VNIndex: {vn_regime['mkt_ret']:+.1f}%")
____b3.metric("Jensen Alpha (α)", f"{bt['alpha']:+.2f}%", "Vượt trội thị trường" if bt['alpha'] > 0 else "Kém hơn thị trường", delta_color="off")
____b4.metric("Sharpe / Sortino", f"{bt['sharpe']} / {bt['sortino']}", "Tốt (>1.0)" if bt['sharpe'] > 1.0 else "Trung bình", delta_color="off")
____b5.metric("Profit Factor", f"{bt['profit_factor']:.2f}", "Tốt (>1.5)" if bt['profit_factor'] > 1.5 else "Trung bình", delta_color="off")
____b6.metric("Sụt giảm tối đa (Max DD)", f"{bt['max_dd']:.2f}%", delta_color="inverse")
____ngay_moi_nhat = df_clean['time'].iloc[-1]
____st.subheader(f"Biểu đồ kỹ thuật 3 tầng {symbol} — Giá (MA20/MA50/MA200 + SuperTrend + Ichimoku), Volume & RSI + MACD (Đến: {ngay_moi_nhat})")
____df_plot = df_clean.tail(100).copy().reset_index(drop=True)
____future_dates = [f"+{k}P" for k in range(1, 27)]
____future_span_a = df['Span_A_Raw'].tail(26).tolist()
____future_span_b = df['Span_B_Raw'].tail(26).tolist()
____x_cloud = df_plot['time'].tolist() + future_dates
____y_span_a = df_plot['Senkou_A'].tolist() + future_span_a
____y_span_b = df_plot['Senkou_B'].tolist() + future_span_b
____st_bull = np.where(df_plot['ST_Dir'] == 1, df_plot['SuperTrend'], np.nan)
____st_bear = np.where(df_plot['ST_Dir'] == -1, df_plot['SuperTrend'], np.nan)
____vol_colors = ['#00C853' if c >= o else '#FF1744' for c, o in zip(df_plot['close'], df_plot['open'])]
____macd_hist = df_plot['MACD'] - df_plot['Signal_Line']
____hist_colors = ['rgba(0, 200, 83, 0.45)' if h >= 0 else 'rgba(255, 23, 68, 0.45)' for h in macd_hist]
____fig = make_subplots(
________rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04,
________row_heights=[0.48, 0.20, 0.32],
________specs=[[{"secondary_y": False}], [{"secondary_y": False}], [{"secondary_y": True}]],
________subplot_titles=("Giá nến, MA20/50/200, SuperTrend & Mây Ichimoku", "Khối lượng giao dịch (Volume) & TB 20 phiên", "Động lượng RSI (14) & Xu hướng MACD (12, 26, 9)")
____)
____fig.add_trace(go.Candlestick(x=df_plot['time'], open=df_plot['open'], high=df_plot['high'], low=df_plot['low'], close=df_plot['close'], name='Giá nến'), row=1, col=1)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['MA20'], line=dict(color='orange', width=1.4), name='MA20'), row=1, col=1)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['MA50'], line=dict(color='#2962FF', width=1.3), name='MA50'), row=1, col=1)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['MA200'], line=dict(color='#9C27B0', width=1.6, dash='dash'), name='MA200 (SEPA)'), row=1, col=1)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=st_bull, line=dict(color='#00C853', width=2.2), name='SuperTrend (Tăng)'), row=1, col=1)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=st_bear, line=dict(color='#FF1744', width=2.2), name='SuperTrend (Giảm)'), row=1, col=1)
____fig.add_trace(go.Scatter(x=x_cloud, y=y_span_a, line=dict(color='rgba(0, 200, 100, 0.45)', width=1), name='Senkou A'), row=1, col=1)
____fig.add_trace(go.Scatter(x=x_cloud, y=y_span_b, line=dict(color='rgba(255, 80, 80, 0.45)', width=1), fill='tonexty', fillcolor='rgba(144, 238, 144, 0.18)', name='Mây Ichimoku'), row=1, col=1)
____fig.add_hline(y=gia_chot_loi, line_dash="dot", line_color="green", annotation_text="Chốt lời", row=1, col=1)
____fig.add_hline(y=gia_cat_lo, line_dash="dot", line_color="red", annotation_text="Cắt lỗ", row=1, col=1)
____fig.add_trace(go.Bar(x=df_plot['time'], y=df_plot['volume'], marker_color=vol_colors, name='Volume'), row=2, col=1)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['Vol_MA20'], line=dict(color='blue', width=1.2), name='Vol TB20'), row=2, col=1)
____fig.add_trace(go.Bar(x=df_plot['time'], y=macd_hist, marker_color=hist_colors, name='MACD Hist'), row=3, col=1, secondary_y=False)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['MACD'], line=dict(color='#2962FF', width=1.5), name='MACD'), row=3, col=1, secondary_y=False)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['Signal_Line'], line=dict(color='#FF6D00', width=1.3), name='Signal'), row=3, col=1, secondary_y=False)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['RSI'], line=dict(color='#7B1FA2', width=1.8), name='RSI (14)'), row=3, col=1, secondary_y=True)
____fig.add_hline(y=70, line_dash="dash", line_color="rgba(255,0,0,0.4)", row=3, col=1, secondary_y=True)
____fig.add_hline(y=30, line_dash="dash", line_color="rgba(0,180,0,0.4)", row=3, col=1, secondary_y=True)
____fig.update_yaxes(title_text="MACD", row=3, col=1, secondary_y=False)
____fig.update_yaxes(title_text="RSI", range=list((10, 90)), row=3, col=1, secondary_y=True)
____fig.update_xaxes(type='category', tickangle=-45, nticks=35)
____fig.update_layout(xaxis_rangeslider_visible=False, height=680, hovermode='x unified', margin=dict(t=40, b=20))
____st.plotly_chart(fig, use_container_width=True)
def quick_ai_next_session(df_clean: pd.DataFrame, exchange: str = "HOSE") -> tuple:
____try:
________features = ('Ret_1D', 'Dist_MA20_Pct', 'Z_Score', 'Vol_Ratio', 'RSI', 'MFI', 'ADX')
________raw_values = df_clean.loc[:, features].tail(220).values
________if len(raw_values) < 80:
____________return 0.0, False, "➖ Chưa đủ dữ liệu"
________max_limit = 7.0 if exchange == "HOSE" else (10.0 if exchange == "HNX" else 15.0)
________split_idx = int(len(raw_values) * 0.8)
________scaler_eval = StandardScaler()
________scaler_eval.fit(raw_values[:split_idx])
________scaled_eval = scaler_eval.transform(raw_values)
________look_back = 20
________X_all, y_all = [], []
________for i in range(look_back, len(scaled_eval)):
____________X_all.append(scaled_eval[i-look_back:i].flatten())
____________y_all.append(raw_values[i, 0])
________X_all, y_all = np.array(X_all), np.array(y_all)
________train_samples = split_idx - look_back
________if train_samples < 20 or len(X_all) <= train_samples:
____________return 0.0, False, "➖ Chưa đủ mẫu"
________mlp_eval = MLPRegressor(hidden_layer_sizes=(48, 24), max_iter=80, alpha=0.05, random_state=42)
________ridge_eval = Ridge(alpha=10.0)
________mlp_eval.fit(X_all[:train_samples], y_all[:train_samples])
________ridge_eval.fit(X_all[:train_samples], y_all[:train_samples])
________test_preds = np.clip(0.5 * mlp_eval.predict(X_all[train_samples:]) + 0.5 * ridge_eval.predict(X_all[train_samples:]), -max_limit, max_limit)
________mae_pct = mean_absolute_error(y_all[train_samples:], test_preds)
________if mae_pct >= 2.2:
____________return 0.0, False, f"➖ AI nhiễu (MAE {mae_pct:.1f}%)"
________scaler_full = StandardScaler()
________scaled_full = scaler_full.fit_transform(raw_values)
________X_full = np.array([scaled_full[i-look_back:i].flatten() for i in range(look_back, len(scaled_full))])
________y_full = np.array([raw_values[i, 0] for i in range(look_back, len(scaled_full))])
________mlp_full = MLPRegressor(hidden_layer_sizes=(48, 24), max_iter=80, alpha=0.05, random_state=42)
________ridge_full = Ridge(alpha=10.0)
________mlp_full.fit(X_full, y_full)
________ridge_full.fit(X_full, y_full)
def evaluate_stock_signals(df_clean: pd.DataFrame, ai_pct_change: float = 0.0, ai_is_reliable: bool = False, fund_info: dict = None, min_liq_bil: float = 10.0):
____if fund_info is None:
________fund_info = {"roe": None, "pe": None, "pb": None, "de": None, "cr": None, "exchange": "HOSE"}
____exchange = fund_info.get("exchange", "HOSE")
____last = df_clean.iloc[-1]
____prev = df_clean.iloc[-2]
____curr_p = float(last['close'])
____prev_p = float(prev['close'])
____vol_ratio = float(last['Vol_Ratio'])
____avg_val_20_bil = float(last['Avg_Val_20_Bil'])
____atr_val = float(last['ATR'])
____rsi_val = float(last['RSI'])
____mfi_val = float(last['MFI'])
____ma20_val = float(last['MA20'])
____ma50_val = float(last['MA50'])
____ma150_val = float(last['MA150'])
____ma200_val = float(last['MA200'])
____ma200_20d_ago = float(df_clean['MA200'].iloc[-min(20, len(df_clean))])
____low_250 = float(last['Low_250'])
____high_250 = float(last['High_250'])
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
____stoch_k = float(last['Stoch_K'])
____stoch_d = float(last['Stoch_D'])
____prev_k = float(prev['Stoch_K'])
____prev_d = float(prev['Stoch_D'])
____obv_bull = float(last['OBV']) > float(last['OBV_MA20'])
____pvt_bull = float(last['PVT']) > float(last['PVT_MA20'])
____ad_bull = float(last['AD_Line']) > float(last['AD_MA20'])
____money_flow_confirmed = obv_bull and (pvt_bull or ad_bull)
____bearish_div, bullish_div = detect_rsi_divergence(df_clean)
____vsa_pattern = detect_vsa_and_candles(df_clean)

____is_sepa_stage2 = (
________(curr_p > ma150_val) and (curr_p > ma200_val) and
________(ma50_val > ma150_val) and (ma150_val > ma200_val) and
________(ma200_val >= ma200_20d_ago * 0.995) and
________(curr_p >= low_250 * 1.20) and (curr_p >= high_250 * 0.75)
____)

____dist_ma20_pct = ((curr_p - ma20_val) / ma20_val) * 100
____is_good_entry = (-1.5 <= dist_ma20_pct <= 6.0) and (z_score <= 2.2)
____is_overextended = (dist_ma20_pct > 6.5) or (z_score > 2.4)

____is_liquid = (avg_val_20_bil >= min_liq_bil)
____limit_pct = 0.07 if exchange == "HOSE" else (0.10 if exchange == "HNX" else 0.15)
____ceil_price = round_vn_tick(prev_p * (1 + limit_pct), exchange)
____dist_to_ceil_pct = ((ceil_price - curr_p) / prev_p) * 100
____is_near_ceiling = (dist_to_ceil_pct <= 1.2)

____supports = [ma20_val, kijun_val]
____if st_dir == 1:
________supports.append(st_val)
____valid_supports = [s for s in supports if s < curr_p]
____support_level = max(valid_supports) if valid_supports else (curr_p - 1.5 * atr_val)

____raw_sl = max(support_level - 0.5 * atr_val, curr_p - 2.5 * atr_val)
____if raw_sl >= curr_p * 0.985:
________raw_sl = curr_p - 1.5 * atr_val
____raw_tp = max(bb_upper, high_20, curr_p + 3.0 * atr_val)

____stop_loss = round_vn_tick(raw_sl, exchange)
____take_profit = round_vn_tick(raw_tp, exchange)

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

____is_stoch_timing = (stoch_k > stoch_d) and (prev_k <= prev_d or stoch_k < 35.0) and (stoch_k < 55.0)
____stoch_note = f" + Stoch đẹp ({stoch_k:.0f})" if (is_stoch_timing and is_uptrend) else ""
____flow_note = " + Dòng tiền A/D & PVT vào" if money_flow_confirmed else ""
____sepa_note = " + Chuẩn SEPA S2" if is_sepa_stage2 else ""
____vsa_note = f" [{vsa_pattern}]" if vsa_pattern != "Trung tính" else ""
____div_note = " | ⚠️ PHÂN KỲ ÂM RSI" if bearish_div else (" | ✨ Phân kỳ dương RSI" if bullish_div else "")
____liq_warn = f" | ⚠️ Thanh khoản thấp ({avg_val_20_bil:.1f} tỷ/P)" if not is_liquid else ""

____fa_warn = ""
____roe_v, pe_v, de_v, cr_v = fund_info.get("roe"), fund_info.get("pe"), fund_info.get("de"), fund_info.get("cr")
____if roe_v is not None and roe_v < 0:
________fa_warn += f" | ⚠️ Lỗ (ROE {roe_v}%)"
____if de_v is not None and de_v > 2.5:
________fa_warn += f" | ⚠️ Nợ cao (D/E {de_v})"
____if cr_v is not None and cr_v < 1.0:
________fa_warn += f" | ⚠️ Thanh toán NH yếu (CR {cr_v})"
____if pe_v is not None and 0 < pe_v < 5.0 and curr_p < ma200_val:
________fa_warn += f" | ⚠️ Bẫy P/E rẻ ({pe_v}) dưới MA200"

____buy_score = (
________(1 if (is_uptrend and last['MACD'] > last['Signal_Line']) else 0) +
________(1 if mandatory_buy_gate else 0) +
________(1 if (vol_ratio >= 105.0 and curr_p >= prev_p and mfi_val >= 45 and money_flow_confirmed) else 0) +
________(1 if is_good_entry else 0) +
________(1 if rr_ratio >= 1.5 else 0) +
________(1 if is_sepa_stage2 else 0)
____)

____sell_score = (
________(1 if last['MACD'] < last['Signal_Line'] else 0) +
________(1 if curr_p < ma20_val else 0) +
________(1 if (curr_p < cloud_bot or st_dir == -1) else 0) +
________(1 if (bearish_div or is_vsa_bearish) else 0) +
________(2 if (z_score > 2.5 or (rsi_val > 76 and mfi_val > 80 and not is_uptrend)) else (1 if (rsi_val > 80 or mfi_val > 85) else 0))
____)

____ai_note = ""
____if ai_is_reliable:
________if ai_pct_change > 0.6 and buy_score >= 4:
____________ai_note = f" | Meta-AI ủng hộ ({ai_pct_change:+.1f}%)"
________elif ai_pct_change < -0.6:
____________sell_score += 1
____________ai_note = f" | Meta-AI cảnh báo chỉnh ({ai_pct_change:+.1f}%)"

____krx_order_tip = " [KRX: Lệnh MTL]" if exchange == "HOSE" else " [KRX: Lệnh MTL/MAK]"

____if is_bull_trap:
________trang_thai = "🚨 CẢNH BÁO BẪY GIÁ / UPTHRUST"
________ly_do = f"Tín hiệu phân phối/bẫy giá ({vsa_pattern}, Vol {vol_ratio:.0f}%, RSI {rsi_val:.0f}) -> Không mua đuổi{liq_warn}{fa_warn}"
____elif is_vol_breakout and is_good_entry and rr_ratio >= 1.5 and sell_score <= 1:
________trang_thai = "🔥 BÙNG NỔ VOL + ĐIỂM MUA CHUẨN"
________ly_do = f"ST Xanh + ADX {adx_val:.0f}, Vol {vol_ratio:.0f}% ({avg_val_20_bil:.1f} tỷ/P), Z={z_score:+.1f}, R:R {rr_ratio}:1{sepa_note}{flow_note}{stoch_note}{vsa_note}{krx_order_tip}{ai_note}{fa_warn}"
____elif bearish_div and is_uptrend:
________trang_thai = "⚠️ PHÂN KỲ ÂM (CHẶN MUA MỚI)"
________ly_do = f"Giá tạo đỉnh mới nhưng RSI suy yếu -> Rủi ro đảo chiều, ưu tiên chốt lời từng phần{fa_warn}"
____elif is_near_ceiling and is_uptrend:
________trang_thai = "⏳ SÁT GIÁ TRẦN (CHẶN ĐU ĐỈNH)"
________ly_do = f"Giá sát trần ({curr_p:,.0f}đ / Trần {ceil_price:,.0f}đ) -> Không đua lệnh giá trần{fa_warn}"
____elif is_overextended and is_uptrend:
________trang_thai = "⏳ QUA ĐIỂM MUA (CHỜ CHỈNH)"
________ly_do = f"Uptrend khỏe (ADX {adx_val:.0f}) nhưng giá kéo căng xa MA20 (+{dist_ma20_pct:.1f}%, Z={z_score:+.1f}) -> Chờ kéo ngược{fa_warn}"
____elif is_sideway:
________trang_thai = "⏸️ SIDEWAY (ĐI NGANG)"
________ly_do = f"Xu hướng yếu (ADX {adx_val:.0f}), biên độ 20P {range_20:.1f}% ({low_20:,.0f}–{high_20:,.0f}đ){flow_note}{vsa_note}{div_note}{liq_warn}{fa_warn}"
____elif sell_score >= 3:
________trang_thai = "🔴 CẢNH BÁO BÁN / CHỐT LỜI"
________ly_do = f"Gãy hỗ trợ MA20/ST Đỏ hoặc quá căng (Z={z_score:+.1f}, RSI {rsi_val:.0f}){vsa_note}{div_note}{ai_note}{fa_warn}"
____elif mandatory_buy_gate and buy_score >= 4 and rr_ratio >= 1.5 and sell_score <= 1:
________trang_thai = "🟢 TÍN HIỆU MUA ĐẸP (R:R TỐT)"
________ly_do = f"ST Xanh + ADX {adx_val:.0f}, thanh khoản {avg_val_20_bil:.1f} tỷ/P, Z={z_score:+.1f}, R:R {rr_ratio}:1{sepa_note}{flow_note}{stoch_note}{vsa_note}{ai_note}{fa_warn}"
____elif buy_score >= 3 and sell_score <= 2:
________thieu_dk = "Thanh khoản thấp" if not is_liquid else ("Sát trần" if is_near_ceiling else ("Phân kỳ/Upthrust" if (bearish_div or is_vsa_bearish) else ("ADX < 22 hoặc -DI > +DI" if not is_adx_strong else ("SuperTrend Đỏ" if not is_st_green else "chưa đạt R:R/Nền"))))
________trang_thai = "🟡 NẮM GIỮ / THEO DÕI"
________ly_do = f"Giữ xu hướng nhưng chưa đủ điều kiện mở mua mới ({thieu_dk}), ADX {adx_val:.0f}, R:R {rr_ratio}:1{sepa_note}{flow_note}{vsa_note}{ai_note}{fa_warn}"
____else:
________trang_thai = "⚪ ĐỨNG NGOÀI QUAN SÁT"
________ly_do = f"Chưa đạt chuẩn xu hướng (ST {'Xanh' if is_st_green else 'Đỏ'}, ADX {adx_val:.0f}, Z={z_score:+.1f}){div_note}{liq_warn}{fa_warn}"

____return {
________"trang_thai": trang_thai,
________"ly_do": ly_do,
________"buy_score": buy_score,
________"sell_score": sell_score,
________"cat_lo": stop_loss,
________"chot_loi": take_profit,
________"rr_ratio": rr_ratio,
________"dist_ma20_pct": dist_ma20_pct,
________"z_score": round(z_score, 2),
________"is_sepa_stage2": is_sepa_stage2,
________"vsa_pattern": vsa_pattern,
________"avg_val_20_bil": round(avg_val_20_bil, 1),
________"is_liquid": is_liquid,
________"cloud_top": cloud_top,
________"cloud_bot": cloud_bot,
________"adx": adx_val,
________"plus_di": plus_di,
________"minus_di": minus_di,
________"st_val": st_val,
________"st_dir": st_dir,
________"stoch_k": stoch_k,
________"stoch_d": stoch_d,
________"obv_bull": obv_bull,
________"pvt_bull": pvt_bull,
________"ad_bull": ad_bull,
________"bearish_div": bearish_div,
________"exchange": exchange
____}
def run_strategy_backtest(df_clean: pd.DataFrame, mkt_ret_150: float = 0.0, beta_val: float = 1.0):
____df_bt = df_clean.tail(150).copy().reset_index(drop=True)
____in_pos = False
____entry_p = 0.0
____sl_p = 0.0
____tp_p = 0.0
____days_held = 0
____trades = []
____hold_days_list = []
____equity_curve = [1.0]
____daily_strat_rets = []
____for i in range(1, len(df_bt)):
________row = df_bt.iloc[i]
________prev = df_bt.iloc[i-1]
________curr_eq = equity_curve[-1]
________if not in_pos:
____________dist_ma20 = ((float(prev['close']) - float(prev['MA20'])) / float(prev['MA20'])) * 100
____________cloud_top_prev = max(float(prev['Senkou_A']), float(prev['Senkou_B']))
____________cond_trend = (prev['MACD'] > prev['Signal_Line']) and (prev['ST_Dir'] == 1) and (prev['ADX'] >= 22.0) and (prev['Plus_DI'] > prev['Minus_DI']) and (float(prev['close']) > float(prev['MA50'])) and (float(prev['close']) > cloud_top_prev)
____________if cond_trend and (-1.0 <= dist_ma20 <= 6.0) and (prev['Vol_Ratio'] >= 100):
________________in_pos = True
________________days_held = 0
________________entry_p = float(row['open'])
________________sl_p = entry_p - 2.0 * float(prev['ATR'])
________________tp_p = entry_p + 3.0 * float(prev['ATR'])
____________equity_curve.append(curr_eq)
____________daily_strat_rets.append(0.0)
________else:
____________days_held += 1
____________daily_ret = (float(row['close']) - float(prev['close'])) / float(prev['close'])
____________equity_curve.append(curr_eq * (1 + daily_ret))
____________daily_strat_rets.append(daily_ret)
____________if days_held >= 2:
________________if float(row['low']) <= sl_p:
____________________trades.append(((sl_p - entry_p) / entry_p) - 0.003)
____________________hold_days_list.append(days_held)
____________________in_pos = False
________________elif float(row['high']) >= tp_p:
____________________trades.append(((tp_p - entry_p) / entry_p) - 0.003)
____________________hold_days_list.append(days_held)
____________________in_pos = False
________________elif (row['ST_Dir'] == -1) or ((row['MACD'] < row['Signal_Line']) and (row['close'] < row['MA20'])):
____________________trades.append(((float(row['close']) - entry_p) / entry_p) - 0.003)
____________________hold_days_list.append(days_held)
____________________in_pos = False
____eq_series = pd.Series(equity_curve)
____rolling_max = eq_series.cummax()
____max_dd = float(((eq_series - rolling_max) / rolling_max).min()) * 100
____net_profit = (equity_curve[-1] - 1.0) * 100
____rets_arr = np.array(daily_strat_rets)
____rf_daily = 0.05 / 252.0
____excess_rets = rets_arr - rf_daily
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
____return {
________"total_trades": len(trades), "win_rate": win_rate, "net_profit": net_profit,
________"profit_factor": profit_factor, "max_dd": max_dd, "avg_hold_days": avg_hold_days,
________"sharpe": sharpe_ratio, "sortino": sortino_ratio, "recovery": recovery_factor, "alpha": jensen_alpha
____}
def analyze_one_stock(symbol: str, days_history: int, epochs: int, nav_von: float, risk_pct: float):
____df = get_stock_data(symbol, days=days_history)
____if df.empty or len(df) < 120:
________st.error(f"Không đủ dữ liệu lịch sử cho mã {symbol} (tải được {len(df)} phiên). Vui lòng kiểm tra lại mã cổ phiếu hoặc mạng!")
________return
____df = add_technical_indicators(df)
____df_clean = df.dropna().copy()
____if len(df_clean) < 45:
________st.error(f"Dữ liệu sau khi tính chỉ báo quá ít cho mã {symbol} (còn {len(df_clean)} phiên).")
________return
____fund_info = get_fundamental_ratios(symbol)
____capm = calculate_capm_metrics(df_clean)
____beta_val = capm["beta"]
____vn_regime = get_vnindex_regime()
____exchange = fund_info["exchange"]
____max_limit = 7.0 if exchange == "HOSE" else (10.0 if exchange == "HNX" else 15.0)
____features = ('Ret_1D', 'Dist_MA20_Pct', 'Vol_Ratio', 'RSI', 'MFI', 'ADX', 'Z_Score')
____raw_values = df_clean.loc[:, features].values
____split_idx = int(len(raw_values) * 0.8)
____scaler_eval = StandardScaler()
____scaler_eval.fit(raw_values[:split_idx])
____scaled_eval = scaler_eval.transform(raw_values)
____look_back = min(20, max(10, len(df_clean) // 5))
____X_all, y_all = [], []
____for i in range(look_back, len(scaled_eval)):
________X_all.append(scaled_eval[i-look_back:i].flatten())
________y_all.append(raw_values[i, 0])
____X_all, y_all = np.array(X_all), np.array(y_all)
____train_samples = split_idx - look_back
____X_train, y_train = X_all[:train_samples], y_all[:train_samples]
____X_test, y_test = X_all[train_samples:], y_all[train_samples:]
____mlp_eval = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=epochs, alpha=0.05, random_state=42)
____ridge_eval = Ridge(alpha=10.0)
____mlp_eval.fit(X_train, y_train)
____ridge_eval.fit(X_train, y_train)
____mae_pct = 99.0
____if len(X_test) > 0:
________test_preds = np.clip(0.5 * mlp_eval.predict(X_test) + 0.5 * ridge_eval.predict(X_test), -max_limit, max_limit)
________mae_pct = mean_absolute_error(y_test, test_preds)
____scaler_full = StandardScaler()
____scaled_full = scaler_full.fit_transform(raw_values)
____X_multi, y_multi = [], []
____for i in range(look_back, len(scaled_full) - 2):
________X_multi.append(scaled_full[i-look_back:i].flatten())
________y_multi.append([raw_values[i, 0], raw_values[i+1, 0], raw_values[i+2, 0]])
____X_multi, y_multi = np.array(X_multi), np.array(y_multi)
____mlp_multi = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=epochs, alpha=0.05, random_state=42)
____ridge_multi = Ridge(alpha=10.0)
____mlp_multi.fit(X_multi, y_multi)
____ridge_multi.fit(X_multi, y_multi)
____last_window = scaled_full[-look_back:].flatten().reshape(1, -1)
____pred_rets_3d = np.clip(0.5 * mlp_multi.predict(last_window).flatten() + 0.5 * ridge_multi.predict(last_window).flatten(), -max_limit, max_limit)
____current_price = float(df_clean['close'].iloc[-1])
____p_t1 = round_vn_tick(current_price * (1 + pred_rets_3d[0] / 100.0), exchange)
____p_t2 = round_vn_tick(p_t1 * (1 + pred_rets_3d[1] / 100.0), exchange)
____p_t3 = round_vn_tick(p_t2 * (1 + pred_rets_3d[2] / 100.0), exchange)
____predicted_price = p_t1
____pct_change = ((predicted_price - current_price) / current_price) * 100
____ai_is_reliable = (mae_pct < 2.2)
____vol_ratio = float(df_clean['Vol_Ratio'].iloc[-1])
____avg_val_20_bil = float(df_clean['Avg_Val_20_Bil'].iloc[-1])
____latest_ma20 = round_vn_tick(float(df_clean['MA20'].iloc[-1]), exchange)
____sig = evaluate_stock_signals(df_clean, ai_pct_change=pct_change, ai_is_reliable=ai_is_reliable, fund_info=fund_info)
____bt = run_strategy_backtest(df_clean, mkt_ret_150=vn_regime["mkt_ret"], beta_val=beta_val)
____gia_cat_lo = sig["cat_lo"]
____gia_chot_loi = sig["chot_loi"]
____pct_cat_lo = ((gia_cat_lo - current_price) / current_price) * 100
____pct_chot_loi = ((gia_chot_loi - current_price) / current_price) * 100
____effective_nav = nav_von * (vn_regime["scale"] if vn_regime["scale"] > 0 else 1.0)
____max_risk_vnd = effective_nav * (risk_pct / 100.0)
____risk_1_cp = max(current_price - gia_cat_lo, 10.0)
____raw_shares = int(max_risk_vnd / risk_1_cp)
____lot_shares = (raw_shares // 100) * 100
____max_affordable_lots = (int(effective_nav / current_price) // 100) * 100
____recommended_shares = min(lot_shares, max_affordable_lots)
____capital_needed = recommended_shares * current_price
____st.divider()
____m1, m2, m3, m4, m5, m6 = st.columns(6)
____m1.metric(f"Giá hiện tại ({exchange})", f"{current_price:,.0f} đ", f"Vol: {vol_ratio:.0f}% | TB: {avg_val_20_bil:.1f} tỷ")
____sepa_badge = "✅ Đạt chuẩn" if sig["is_sepa_stage2"] else "⚠️ Chưa đạt"
____m2.metric("SEPA Stage 2 & Z-Score", sepa_badge, f"Z-Score: {sig['z_score']:+.2f} | RS20: {capm['rs_20d']:+.1f}%", delta_color="off")
____st_status_txt = "🟢 XANH" if sig["st_dir"] == 1 else "🔴 ĐỎ"
____m3.metric(f"ST ({st_status_txt}) & ADX", f"ADX: {sig['adx']:.1f}", f"+DI: {sig['plus_di']:.1f} | -DI: {sig['minus_di']:.1f}", delta_color="off")
____m4.metric("Tỷ lệ R:R & Điểm", f"{sig['rr_ratio']} : 1", f"Điểm: {sig['buy_score']}/6 | {sig['vsa_pattern']}", delta_color="off")
____roe_str = f"{fund_info['roe']}%" if fund_info['roe'] is not None else "N/A"
____pe_str = f"{fund_info['pe']}" if fund_info['pe'] is not None else "N/A"
____m5.metric("Cơ bản & Beta (CAPM)", f"ROE: {roe_str} | P/E: {pe_str}", f"Beta (β): {beta_val} | CR: {fund_info['cr'] if fund_info['cr'] else 'N/A'}", delta_color="off")
____ai_badge = "Tin cậy" if ai_is_reliable else "Phụ trợ"
____m6.metric("Meta-AI (T+1)", f"{predicted_price:,.0f} đ", f"{pct_change:+.2f}% (MAE {mae_pct:.2f}% - {ai_badge})")
____st.subheader(f"🤖 Kết Luận Đồng Nhất: {sig['trang_thai']}")
____if "BẪY GIÁ" in sig["trang_thai"] or "CẢNH BÁO BÁN" in sig["trang_thai"] or "PHÂN KỲ ÂM" in sig["trang_thai"]:
________st.error(f"Phân tích chi tiết: {sig['ly_do']}")
____elif "BÙNG NỔ" in sig["trang_thai"] or "MUA ĐẸP" in sig["trang_thai"]:
________st.success(f"Phân tích chi tiết: {sig['ly_do']}")
____elif "SIDEWAY" in sig["trang_thai"] or "QUA ĐIỂM MUA" in sig["trang_thai"] or "SÁT GIÁ TRẦN" in sig["trang_thai"]:
________st.warning(f"Phân tích chi tiết: {sig['ly_do']}")
____else:
________st.info(f"Phân tích chi tiết: {sig['ly_do']}")
____st.markdown(f"#### 🔮 Dự phóng chuỗi giá Meta-AI 3 phiên tới (T+1 đến T+3 — Thời điểm hàng về tài khoản | Sai số MAE: {mae_pct:.2f}%):")
____f1, f2, f3 = st.columns(3)
____pct_t1 = ((p_t1 - current_price) / current_price) * 100
____pct_t2 = ((p_t2 - current_price) / current_price) * 100
____pct_t3 = ((p_t3 - current_price) / current_price) * 100
____f1.metric("Phiên T+1 (Ngày mai)", f"{p_t1:,.0f} đ", f"{pct_t1:+.2f}%")
____f2.metric("Phiên T+2 (Chiều hàng về)", f"{p_t2:,.0f} đ", f"{pct_t2:+.2f}%")
____f3.metric("Phiên T+3 (Sáng giao dịch tự do)", f"{p_t3:,.0f} đ", f"{pct_t3:+.2f}%")
____st.markdown("#### 🎯 Kế hoạch giao dịch, Bước giá chuẩn KRX & Phân bổ vốn (Position Sizing):")
____p1, p2, p3, p4 = st.columns(4)
____p1.info(f"Vùng mua hợp lý (Sát MA20):\n\n**{latest_ma20:,.0f} đ – {round_vn_tick(latest_ma20 * 1.05, exchange):,.0f} đ**")
____p2.success(f"Mục tiêu Chốt lời (Bước giá {exchange}):\n\n**{gia_chot_loi:,.0f} đ ({pct_chot_loi:+.1f}%)")
____p3.error(f"Mốc Cắt lỗ chuẩn (Bước giá {exchange}):\n\nThủng {gia_cat_lo:,.0f} đ ({pct_cat_lo:+.1f}%)")
____scale_note = " (Giảm 50% theo VN-Index)" if vn_regime["scale"] == 0.5 else (" (Cảnh báo VN-Index Đỏ)" if vn_regime["scale"] == 0.0 else "")
____p4.warning(f"Khối lượng đi vốn tối đa (Rủi ro {risk_pct}%){scale_note}:\n\n{recommended_shares:,} CP** (~{capital_needed/1e6:,.1f} triệu đ)")
____st.markdown("#### 📊 Kiểm thử định lượng 150 phiên (Sharpe, Sortino, Jensen Alpha, Recovery Factor & Luật T+2,5):")
____b1, b2, b3, b4, b5, b6 = st.columns(6)
____b1.metric("Số lệnh / Win Rate", f"{bt['total_trades']} lệnh", f"Thắng: {bt['win_rate']:.1f}% (TB {bt['avg_hold_days']}P)", delta_color="off")
____b2.metric("Lợi nhuận ròng", f"{bt['net_profit']:+.2f}%", f"Alpha (α): {bt['alpha']:+.2f}% vs VNI")
____b3.metric("Sharpe / Sortino", f"{bt['sharpe']} / {bt['sortino']}", "Tốt nếu > 1.0", delta_color="off")
____b4.metric("Profit Factor", f"{bt['profit_factor']:.2f}", "Tốt (>1.5)" if bt['profit_factor'] > 1.5 else "Trung bình", delta_color="off")
____b5.metric("Recovery Factor", f"{bt['recovery']:.2f}", "Lãi / Max DD", delta_color="off")
____b6.metric("Sụt giảm tối đa (Max DD)", f"{bt['max_dd']:.2f}%", delta_color="inverse")
____ngay_moi_nhat = df_clean['time'].iloc[-1]
____st.subheader(f"Biểu đồ kỹ thuật 3 tầng {symbol} — Giá (MA20/150/200, ST, Mây), Volume & RSI + MACD (Đến: {ngay_moi_nhat})")
____df_plot = df_clean.tail(100).copy().reset_index(drop=True)
____future_dates = [f"+{k}P" for k in range(1, 27)]
____future_span_a = df['Span_A_Raw'].tail(26).tolist()
____future_span_b = df['Span_B_Raw'].tail(26).tolist()
____x_cloud = df_plot['time'].tolist() + future_dates
____y_span_a = df_plot['Senkou_A'].tolist() + future_span_a
____y_span_b = df_plot['Senkou_B'].tolist() + future_span_b
____st_bull = np.where(df_plot['ST_Dir'] == 1, df_plot['SuperTrend'], np.nan)
____st_bear = np.where(df_plot['ST_Dir'] == -1, df_plot['SuperTrend'], np.nan)
____vol_colors = ['#00C853' if c >= o else '#FF1744' for c, o in zip(df_plot['close'], df_plot['open'])]
____macd_hist = df_plot['MACD'] - df_plot['Signal_Line']
____hist_colors = ['rgba(0, 200, 83, 0.45)' if h >= 0 else 'rgba(255, 23, 68, 0.45)' for h in macd_hist]
____fig = make_subplots(
________rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04,
________row_heights=[0.48, 0.20, 0.32],
________specs=[[{"secondary_y": False}], [{"secondary_y": False}], [{"secondary_y": True}]],
________subplot_titles=("Giá nến, MA20/150/200, SuperTrend & Mây Ichimoku", "Khối lượng giao dịch (Volume) & TB 20 phiên", "Động lượng RSI (14) & Xu hướng MACD (12, 26, 9)")
____)
____fig.add_trace(go.Candlestick(x=df_plot['time'], open=df_plot['open'], high=df_plot['high'], low=df_plot['low'], close=df_plot['close'], name='Giá nến'), row=1, col=1)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['MA20'], line=dict(color='orange', width=1.5), name='MA20'), row=1, col=1)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['MA150'], line=dict(color='#00BCD4', width=1.2, dash='dash'), name='MA150 (SEPA)'), row=1, col=1)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['MA200'], line=dict(color='#9C27B0', width=1.5), name='MA200 (SEPA)'), row=1, col=1)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=st_bull, line=dict(color='#00C853', width=2.2), name='SuperTrend (Tăng)'), row=1, col=1)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=st_bear, line=dict(color='#FF1744', width=2.2), name='SuperTrend (Giảm)'), row=1, col=1)
____fig.add_trace(go.Scatter(x=x_cloud, y=y_span_a, line=dict(color='rgba(0, 200, 100, 0.45)', width=1), name='Senkou A'), row=1, col=1)
____fig.add_trace(go.Scatter(x=x_cloud, y=y_span_b, line=dict(color='rgba(255, 80, 80, 0.45)', width=1), fill='tonexty', fillcolor='rgba(144, 238, 144, 0.18)', name='Mây Ichimoku'), row=1, col=1)
____fig.add_hline(y=gia_chot_loi, line_dash="dot", line_color="green", annotation_text="Chốt lời", row=1, col=1)
____fig.add_hline(y=gia_cat_lo, line_dash="dot", line_color="red", annotation_text="Cắt lỗ", row=1, col=1)
____fig.add_trace(go.Bar(x=df_plot['time'], y=df_plot['volume'], marker_color=vol_colors, name='Volume'), row=2, col=1)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['Vol_MA20'], line=dict(color='blue', width=1.2), name='Vol TB20'), row=2, col=1)
____fig.add_trace(go.Bar(x=df_plot['time'], y=macd_hist, marker_color=hist_colors, name='MACD Hist'), row=3, col=1, secondary_y=False)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['MACD'], line=dict(color='#2962FF', width=1.5), name='MACD'), row=3, col=1, secondary_y=False)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['Signal_Line'], line=dict(color='#FF6D00', width=1.3), name='Signal'), row=3, col=1, secondary_y=False)
____fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['RSI'], line=dict(color='#7B1FA2', width=1.8), name='RSI (14)'), row=3, col=1, secondary_y=True)
____fig.add_hline(y=70, line_dash="dash", line_color="rgba(255,0,0,0.4)", row=3, col=1, secondary_y=True)
____fig.add_hline(y=30, line_dash="dash", line_color="rgba(0,180,0,0.4)", row=3, col=1, secondary_y=True)
____fig.update_yaxes(title_text="MACD", row=3, col=1, secondary_y=False)
____fig.update_yaxes(title_text="RSI", range=list((10, 90)), row=3, col=1, secondary_y=True)
____fig.update_xaxes(type='category', tickangle=-45, nticks=35)
____fig.update_layout(xaxis_rangeslider_visible=False, height=650, hovermode='x unified', margin=dict(t=40, b=20))
____st.plotly_chart(fig, use_container_width=True)
def quick_ai_next_session(df_clean: pd.DataFrame, exchange: str = "HOSE") -> tuple:
____try:
________features = ('Ret_1D', 'Dist_MA20_Pct', 'Vol_Ratio', 'RSI', 'MFI', 'ADX', 'Z_Score')
________raw_values = df_clean.loc[:, features].tail(220).values
________if len(raw_values) < 80:
____________return 0.0, False, "➖ Chưa đủ dữ liệu"
________max_limit = 7.0 if exchange == "HOSE" else (10.0 if exchange == "HNX" else 15.0)
________split_idx = int(len(raw_values) * 0.8)
________scaler_eval = StandardScaler()
________scaler_eval.fit(raw_values[:split_idx])
________scaled_eval = scaler_eval.transform(raw_values)
________look_back = 20
________X_all, y_all = [], []
________for i in range(look_back, len(scaled_eval)):
____________X_all.append(scaled_eval[i-look_back:i].flatten())
____________y_all.append(raw_values[i, 0])
________X_all, y_all = np.array(X_all), np.array(y_all)
________train_samples = split_idx - look_back
________if train_samples < 20 or len(X_all) <= train_samples:
____________return 0.0, False, "➖ Chưa đủ mẫu"
________mlp_eval = MLPRegressor(hidden_layer_sizes=(48, 24), max_iter=80, alpha=0.05, random_state=42)
________ridge_eval = Ridge(alpha=10.0)
________mlp_eval.fit(X_all[:train_samples], y_all[:train_samples])
________ridge_eval.fit(X_all[:train_samples], y_all[:train_samples])
________test_preds = np.clip(0.5 * mlp_eval.predict(X_all[train_samples:]) + 0.5 * ridge_eval.predict(X_all[train_samples:]), -max_limit, max_limit)
________mae_pct = mean_absolute_error(y_all[train_samples:], test_preds)
________if mae_pct >= 2.2:
____________return 0.0, False, f"➖ AI nhiễu (MAE {mae_pct:.1f}%)"
________scaler_full = StandardScaler()
________scaled_full = scaler_full.fit_transform(raw_values)
________X_full = np.array([scaled_full[i-look_back:i].flatten() for i in range(look_back, len(scaled_full))])
________y_full = np.array([raw_values[i, 0] for i in range(look_back, len(scaled_full))])
________mlp_full = MLPRegressor(hidden_layer_sizes=(48, 24), max_iter=80, alpha=0.05, random_state=42)
________ridge_full = Ridge(alpha=10.0)
________mlp_full.fit(X_full, y_full)
________ridge_full.fit(X_full, y_full)
________last_window = scaled_full[-look_back:].flatten().reshape(1, -1)
________pred_ret = float(np.clip(0.5 * mlp_full.predict(last_window).item() + 0.5 * ridge_full.predict(last_window).item(), -max_limit, max_limit))
________if pred_ret >= 0.5:
____________return pred_ret, True, f"📈 Tăng ({pred_ret:+.1f}%)"
________elif pred_ret <= -0.5:
____________return pred_ret, True, f"📉 Giảm ({pred_ret:+.1f}%)"
________else:
____________return pred_ret, True, f"➖ Đi ngang ({pred_ret:+.1f}%)"
____except Exception:
________return 0.0, False, "➖ N/A"

def scan_single_stock(ma: str, min_liq_bil: float = 10.0):
____try:
________df_ma = get_stock_data(ma, days=400)
________if len(df_ma) < 120:
____________return None
________df_ma = add_technical_indicators(df_ma).dropna()
________if len(df_ma) < 45:
____________return None
________fund_info = get_fundamental_ratios(ma)
________capm = calculate_capm_metrics(df_ma)
________last = df_ma.iloc[-1]
________curr_p = float(last['close'])
________prev_p = float(df_ma['close'].iloc[-2])
________day_chg_pct = ((curr_p - prev_p) / prev_p) * 100
________bt = run_strategy_backtest(df_ma)
________ai_pct, ai_ok, ai_next_label = quick_ai_next_session(df_ma, exchange=fund_info["exchange"])
________is_backtest_good = (bt['net_profit'] >= -2.0) and (bt['win_rate'] >= 33.0 and bt['total_trades'] > 0)
________bt_badge = f"⭐ Chuẩn (Sharpe {bt['sharpe']:.1f} | PF {bt['profit_factor']:.1f} | {bt['net_profit']:+.1f}%)" if is_backtest_good else (f"➖ Chưa có sóng (0 lệnh)" if bt['total_trades'] == 0 else f"⚠️ Nhiễu (PF {bt['profit_factor']:.1f} | {bt['net_profit']:+.1f}%)")
________sig = evaluate_stock_signals(df_ma, ai_pct_change=ai_pct, ai_is_reliable=ai_ok, fund_info=fund_info, min_liq_bil=min_liq_bil)
________st_txt = "🟢 Xanh" if sig["st_dir"] == 1 else "🔴 Đỏ"
________sepa_txt = "✅ Đạt" if sig["is_sepa_stage2"] else "➖ Chưa"
________roe_txt = f"{fund_info['roe']}%" if fund_info['roe'] is not None else "-"
________pe_txt = f"{fund_info['pe']}" if fund_info['pe'] is not None else "-"
________return {
____________"Mã CP": ma,
____________"Sàn": fund_info["exchange"],
____________"Giá hiện tại (đ)": round(curr_p, 0),
____________"Day_Chg": day_chg_pct,
____________"Cắt lỗ (đ)": round(sig["cat_lo"], 0),
____________"Chốt lời (đ)": round(sig["chot_loi"], 0),
____________"Tỷ lệ R:R": f"{sig['rr_ratio']} : 1",
____________"SEPA S2": sepa_txt,
____________"SuperTrend": st_txt,
____________"ADX (+DI/-DI)": f"{sig['adx']:.0f} ({sig['plus_di']:.0f}/{sig['minus_di']:.0f})",
____________"Z-Score": sig["z_score"],
____________"VSA / Nến": sig["vsa_pattern"],
____________"RS (20P)": f"{capm['rs_20d']:+.1f}%",
____________"ROE / P/E": f"{roe_txt} / {pe_txt}",
____________"AI Phiên tới": ai_next_label,
____________"Backtest (150P)": bt_badge,
____________"Is_BT_Good": is_backtest_good,
____________"Is_Liquid": sig["is_liquid"],
____________"GTGD TB20 (Tỷ)": sig["avg_val_20_bil"],
____________"Cách MA20": f"{sig['dist_ma20_pct']:+.1f}%",
____________"Vol (%)": f"{float(last['Vol_Ratio']):.0f}%",
____________"Vol_Num": float(last['volume']),
____________"Điểm Số": int(sig['buy_score']),
____________"Điểm Mua": f"{sig['buy_score']}/6",
____________"Khuyến nghị": sig["trang_thai"],
____________"Phân tích & Lý do chi tiết": sig["ly_do"]
________}
____except Exception:
________return None

def check_journal_trade_history(ma_cp: str, ngay_vao: str, gia_vao: float, cat_lo: float, chot_loi: float):
____df_hist = get_stock_data(ma_cp, days=90)
____if df_hist.empty:
________return gia_vao, "⏳ ĐANG NẮM GIỮ", "-"
____df_after = df_hist[df_hist['time'] >= ngay_vao].copy()
____gia_tt = float(df_hist['close'].iloc[-1])
____for _, r in df_after.iterrows():
________h_val = float(r['high'])
________l_val = float(r['low'])
________ngay_p = r['time']
________hit_tp = h_val >= chot_loi
________hit_sl = l_val <= cat_lo
________if hit_tp and hit_sl:
____________return float(r['close']), "⚠️ KHÔNG XÁC ĐỊNH (Chạm cả 2 trong phiên)", ngay_p
________elif hit_tp:
____________return chot_loi, "🎉 ĐẠT CHỐT LỜI", ngay_p
________elif hit_sl:
____________return cat_lo, "🛑 CHẠM CẮT LỖ", ngay_p
____return gia_tt, "⏳ ĐANG NẮM GIỮ", "-"

DEFAULT_TOP_125 = (
____'MBS', 'SHS', 'SSI', 'VND', 'VCI', 'HCM', 'FTS', 'BSI', 'CTS', 'AGR', 'VIX', 'ORS', 'BVS', 'EVS', 'TVS',
____'ACB', 'BID', 'CTG', 'EIB', 'HDB', 'LPB', 'MBB', 'MSB', 'NAB', 'OCB', 'SHB', 'SSB', 'STB', 'TCB', 'TPB', 'VCB', 'VIB', 'VPB', 'BAB', 'NVB',
____'CEO', 'DIG', 'DXG', 'DXS', 'HDC', 'HDG', 'HUT', 'IDC', 'IJC', 'KBC', 'KDH', 'L14', 'NLG', 'NVL', 'PDR', 'SCR', 'SZC', 'TCH', 'VHM', 'VIC', 'VPI', 'VRE',
____'HPG', 'HSG', 'NKG', 'VGS', 'TVN', 'SMC', 'TLH',
____'BSR', 'GAS', 'OIL', 'PLX', 'POW', 'PVD', 'PVS', 'PVC', 'PVT', 'GEG', 'NT2', 'PC1', 'REE', 'BCG', 'GEX',
____'FPT', 'CMG', 'ELC', 'ITD', 'CTR', 'VGI', 'FOX',
____'DGC', 'DCM', 'DPM', 'CSV', 'LAS', 'BFC', 'GVR', 'DPR', 'PHR', 'DRC',
____'MWG', 'MSN', 'PNJ', 'DGW', 'FRT', 'PET', 'VNM', 'SAB', 'KDC', 'MCH', 'PAN', 'TAR', 'LTG', 'DBC', 'BAF', 'HAG', 'ANV', 'VHC', 'IDI', 'CMX',
____'GMD', 'HAH', 'VSC', 'VOS', 'VJC', 'HVN', 'ACV', 'CTD', 'VCG', 'HHV', 'LCG', 'FCN', 'CII', 'KSB', 'HT1', 'BCC', 'TNG', 'VGT', 'MSH', 'GIL', 'VCS', 'PTB', 'RAL'
)

DANH_MUC_NHOM = {
____"🌐 Tự động tải Top 150 Cổ phiếu Sôi động nhất Thị trường (Động)": "DYNAMIC",
____"🏛️ Nhóm Cổ phiếu Chứng khoán": ('MBS', 'SHS', 'SSI', 'VND', 'VCI', 'HCM', 'FTS', 'BSI', 'CTS', 'AGR', 'VIX', 'ORS', 'BVS', 'EVS', 'TVS', 'APS', 'ART', 'IVS', 'PSI', 'VDS'),
____"🏦 Nhóm Cổ phiếu Ngân hàng": ('ACB', 'BID', 'CTG', 'EIB', 'HDB', 'LPB', 'MBB', 'MSB', 'NAB', 'OCB', 'SHB', 'SSB', 'STB', 'TCB', 'TPB', 'VCB', 'VIB', 'VPB', 'BAB', 'NVB', 'ABB', 'BVB', 'KLB', 'PGB', 'VAB', 'VBB'),
____"🏗️ Nhóm Bất động sản & Khu công nghiệp": ('CEO', 'DIG', 'DXG', 'DXS', 'HDC', 'HDG', 'HUT', 'IDC', 'IJC', 'KBC', 'KDH', 'L14', 'NLG', 'NVL', 'PDR', 'SCR', 'SZC', 'TCH', 'VHM', 'VIC', 'VPI', 'VRE', 'NTL', 'NBB', 'CRE', 'HPX', 'LDG', 'TIP', 'PHR', 'GVR'),
____"🔥 Nhóm Sàn HNX Tiêu biểu": ('MBS', 'SHS', 'CEO', 'PVS', 'IDC', 'HUT', 'TNG', 'VCS', 'BVS', 'LAS', 'PVC', 'DTD', 'TIG', 'L14', 'NTP', 'PLC', 'TVD', 'NBC', 'DDG', 'NDN', 'MST', 'AMV', 'TAR', 'VC3', 'NRC'),
____"⚙️ Nhóm Thép - Dầu khí - Hóa chất - Công nghệ": ('HPG', 'HSG', 'NKG', 'VGS', 'BSR', 'GAS', 'OIL', 'PLX', 'POW', 'PVD', 'PVS', 'PVC', 'PVT', 'FPT', 'CMG', 'ELC', 'CTR', 'VGI', 'DGC', 'DCM', 'DPM', 'CSV', 'GMD', 'HAH', 'MWG', 'FRT', 'DGW', 'PNJ', 'VHC', 'ANV', 'DBC', 'HAG')
}

vn_compass = get_vnindex_regime()
if vn_compass["status"] == "BULL":
____st.success(f"{vn_compass['label']} — {vn_compass['desc']}")
elif vn_compass["status"] == "BEAR":
____st.error(f"{vn_compass['label']} — {vn_compass['desc']}")
else:
____st.warning(f"{vn_compass['label']} — {vn_compass['desc']}")

tab1, tab2, tab3 = st.tabs(["📊 Phân Tích Định Lượng & SEPA (Tab 1)", "🔍 Quét Đa Nhân Tố & Độ Rộng Thị Trường (Tab 2)", "📝 Nhật Ký Thực Chiến (Tab 3)"])

with tab1:
____col1, col2, col3, col4, col5, col6 = st.columns((1.2, 1.1, 1.1, 1.3, 1.0, 1.3))
____symbol = col1.text_input("Mã CP (HOSE/HNX/UPCOM):", value="MBS").upper().strip()
____days_history = col2.selectbox("Dữ liệu học (ngày):", (350, 550, 730, 1000), index=2)
____epochs = col3.selectbox("Vòng học AI:", (80, 150, 250), index=1)
____nav_von = col4.number_input("Tổng vốn NAV (VNĐ):", min_value=1000000, value=10000000, step=1000000, format="%d")
____risk_pct = col5.number_input("Rủi ro/lệnh (%):", min_value=0.5, max_value=10.0, value=2.0, step=0.5)
____col6.write("")
____col6.write("")
____run_btn = col6.button("🚀 Chạy Phân Tích", use_container_width=True, type="primary")
____if run_btn and symbol:
________with st.spinner(f"Đang chạy phân tích đa nhân tố (SEPA + VSA + A/D + Meta-AI + Backtest) cho mã {symbol}..."):
____________analyze_one_stock(symbol, days_history, epochs, nav_von, risk_pct)

with tab2:
____st.subheader("Quét Xu Hướng SEPA Stage 2 + SuperTrend + ADX, Meta-AI & Độ Rộng Thị Trường (A/D & TRIN)")
____c_filter1, c_filter2, c_filter3 = st.columns((2, 1.5, 1.5))
____nhom_chon = c_filter1.selectbox("Chọn nhóm cổ phiếu / chế độ quét:", list(DANH_MUC_NHOM.keys()))
____ma_rieng = c_filter2.text_input("Thêm mã riêng (cách nhau dấu phẩy):", placeholder="VD: BSR, KBC, VGC").upper().strip()
____che_do_loc = c_filter3.selectbox("Bộ lọc hiển thị trạng thái:", (
________"📋 Hiển thị TẤT CẢ (Mua + Bán + Chờ chỉnh + Đứng ngoài)",
________"🟢 Chỉ hiện Tín hiệu MUA ĐẸP & Bùng nổ Vol (ST Xanh + ADX ≥ 22)",
________"⭐ Chỉ hiện Cổ phiếu đạt chuẩn SEPA Giai đoạn 2 (Minervini)",
________"🔴 Chỉ hiện Cảnh báo BÁN / Chốt lời / Phân kỳ âm / Bẫy giá",
________"⏳ Chỉ hiện Qua điểm mua (Chờ chỉnh) & Sideway"
____))
____c_sub1, c_sub2 = st.columns((1.5, 1.5))
____min_liq_bil = c_sub1.slider("💰 Thanh khoản tối thiểu (GTGD TB 20 phiên - Tỷ VNĐ):", min_value=0.0, max_value=100.0, value=10.0, step=5.0)
____only_good_bt = c_sub2.checkbox("🛡️ Chỉ giữ mã có Lịch sử Sóng tốt (Tỷ lệ thắng ≥ 33% & Không lỗ sâu — Loại bỏ mã nhiễu sóng)", value=False)
____scan_btn = st.button("⚡ Bắt Đầu Quét Siêu Tốc Ngay", type="primary")
____if scan_btn:
________nhom_val = DANH_MUC_NHOM[nhom_chon]
________ds_quet = get_dynamic_top_tickers(DEFAULT_TOP_125) if nhom_val == "DYNAMIC" else list(nhom_val)
________if ma_rieng:
____________for m in ma_rieng.split(','):
________________m_clean = m.strip()
________________if m_clean and m_clean not in ds_quet:
____________________ds_quet.insert(0, m_clean)
________progress_bar = st.progress(0)
________status_text = st.empty()
________ket_qua_loc = []
________tong_so = len(ds_quet)
________da_xong = 0
________with ThreadPoolExecutor(max_workers=12) as executor:
____________future_to_ma = {executor.submit(scan_single_stock, ma, min_liq_bil): ma for ma in ds_quet}
____________for future in as_completed(future_to_ma):
________________da_xong += 1
________________progress_bar.progress(da_xong / tong_so)
________________status_text.text(f"⚡ Đang quét song song (Vietcap API) & chạy Meta-AI: {da_xong}/{tong_so} mã cổ phiếu...")
________________res = future.result()
________________if res is not None:
____________________ket_qua_loc.append(res)
________status_text.text(f"✅ Hoàn tất quét {tong_so} mã cổ phiếu!")
________if ket_qua_loc:
____________df_raw_scan = pd.DataFrame(ket_qua_loc)
____________# Tính Độ rộng thị trường (Advance/Decline & Arms Index TRIN - Steven Achelis)
____________adv_df = df_raw_scan[df_raw_scan["Day_Chg"] > 0.1]
____________dec_df = df_raw_scan[df_raw_scan["Day_Chg"] < -0.1]
____________n_adv, n_dec = len(adv_df), len(dec_df)
____________ad_ratio = round(n_adv / max(n_dec, 1), 2)
____________vol_adv = float(adv_df["Vol_Num"].sum()) if n_adv > 0 else 1.0
____________vol_dec = float(dec_df["Vol_Num"].sum()) if n_dec > 0 else 1.0
____________trin_val = round((n_adv / max(n_dec, 1)) / (vol_adv / max(vol_dec, 1)), 2) if n_dec > 0 else 1.0
____________sepa_count = len(df_raw_scan[df_raw_scan["SEPA S2"] == "✅ Đạt"])
____________br1, br2, br3, br4 = st.columns(4)
____________br1.metric("Độ rộng Tăng / Giảm (A/D)", f"{n_adv} Tăng / {n_dec} Giảm", f"Tỷ lệ A/D: {ad_ratio}x", delta_color="off")
____________trin_desc = "Dòng tiền vào mạnh (<1.0)" if trin_val < 1.0 else "Áp lực xả lớn (>1.0)"
____________br2.metric("Chỉ số TRIN (Arms Index)", f"{trin_val}", trin_desc, delta_color="off")
____________br3.metric("Số mã đạt SEPA Stage 2", f"{sepa_count} / {len(df_raw_scan)} mã", "Cấu trúc tăng trưởng chuẩn", delta_color="off")
____________br4.metric("Tín hiệu Mua đạt chuẩn", f"{len(df_raw_scan[df_raw_scan['Khuyến nghị'].str.contains('BÙNG NỔ|MUA ĐẸP')])} mã", "Khóa ST Xanh + ADX ≥ 22", delta_color="off")
____________df_res = df_raw_scan.sort_values(by=["Điểm Số", "Is_BT_Good", "GTGD TB20 (Tỷ)"], ascending=[False, False, False])
____________if min_liq_bil > 0:
________________df_res = df_res[df_res["Is_Liquid"] == True]
____________if only_good_bt:
________________df_res = df_res[df_res["Is_BT_Good"] == True]
____________if "Chỉ hiện Tín hiệu MUA" in che_do_loc:
________________df_res = df_res[df_res["Khuyến nghị"].str.contains("BÙNG NỔ|MUA ĐẸP")]
____________elif "Chỉ hiện Cổ phiếu đạt chuẩn SEPA" in che_do_loc:
________________df_res = df_res[df_res["SEPA S2"] == "✅ Đạt"]
____________elif "Chỉ hiện Cảnh báo BÁN" in che_do_loc:
________________df_res = df_res[df_res["Khuyến nghị"].str.contains("CẢNH BÁO BÁN|BẪY GIÁ|PHÂN KỲ ÂM")]
____________elif "Chỉ hiện Qua điểm mua" in che_do_loc:
________________df_res = df_res[df_res["Khuyến nghị"].str.contains("QUA ĐIỂM MUA|SIDEWAY|ĐỨNG NGOÀI|NẮM GIỮ|SÁT GIÁ TRẦN")]
____________df_res = df_res.drop(columns=["Điểm Số", "Is_BT_Good", "Is_Liquid", "Day_Chg", "Vol_Num"])
____________st.write(f"Hiển thị {len(df_res)} cổ phiếu đạt chuẩn thanh khoản (≥ {min_liq_bil:.0f} tỷ/phiên) theo bộ lọc đã chọn:")
____________st.dataframe(df_res, use_container_width=True, hide_index=True)
________else:
____________st.warning("Không thể tải dữ liệu lúc này. Vui lòng thử lại sau ít phút.")
with tab3:
____st.subheader("📝 Nhật Ký Thực Chiến (Cho phép Nhập & Chỉnh Sửa Trực Tiếp)")
____st.write("Bạn có thể nhập thông số khớp lệnh thực tế bên dưới, hoặc bấm đúp chuột trực tiếp vào từng ô trên bảng để chỉnh sửa Giá vào, Cắt lỗ, Chốt lời, Ngày đóng và Ghi chú.")
____with st.form("form_them_ma"):
________fc1, fc2, fc3, fc4, fc5 = st.columns((1.2, 1.3, 1.3, 1.3, 2))
________ma_luu = fc1.text_input("Mã CP ():", placeholder="VD: POW, HAG").upper().strip()
________gia_vao_tay = fc2.number_input("Giá vào (đ) (0=Tự lấy):", min_value=0, value=0, step=50)
________cat_lo_tay = fc3.number_input("Cắt lỗ (đ) (0=Tự tính):", min_value=0, value=0, step=50)
________chot_loi_tay = fc4.number_input("Chốt lời (đ) (0=Tự tính):", min_value=0, value=0, step=50)
________ghi_chu = fc5.text_input("Ghi chú:", value="Điểm mua chuẩn R:R >= 1.5")
________submit_luu = fc5.form_submit_button("➕ Thêm lệnh vào Nhật ký", type="primary")
____if submit_luu and ma_luu:
________info_ma = scan_single_stock(ma_luu, min_liq_bil=0.0)
________now_str = (datetime.utcnow() + timedelta(hours=7)).strftime('%Y-%m-%d')
________if info_ma or gia_vao_tay > 0:
____________ex_ma = info_ma["Sàn"] if info_ma else "HOSE"
____________g_vao = float(gia_vao_tay) if gia_vao_tay > 0 else float(info_ma["Giá hiện tại (đ)"])
____________c_lo = float(cat_lo_tay) if cat_lo_tay > 0 else (float(info_ma["Cắt lỗ (đ)"]) if info_ma else round_vn_tick(g_vao * 0.93, ex_ma))
____________c_loi = float(chot_loi_tay) if chot_loi_tay > 0 else (float(info_ma["Chốt lời (đ)"]) if info_ma else round_vn_tick(g_vao * 1.10, ex_ma))
____________st.session_state.nhat_ky_lenh.append({
________________"Ngày vào": now_str,
________________"Mã CP": ma_luu,
________________"Giá vào (đ)": round(g_vao, 0),
________________"Cắt lỗ (đ)": round(c_lo, 0),
________________"Chốt lời (đ)": round(c_loi, 0),
________________"Giá đóng tay (đ)": 0.0,
________________"Ngày đóng": "",
________________"Ghi chú": ghi_chu
____________})
____________st.success(f"Đã lưu lệnh {ma_luu} (Giá vào: {g_vao:,.0f} đ) vào nhật ký!")
________else:
____________st.error(f"Không lấy được dữ liệu của mã {ma_luu}. Bạn hãy tự nhập Giá vào (đ) ở ô bên cạnh nhé!")
____if st.session_state.nhat_ky_lenh:
________st.markdown("#### ✏️ Bảng điều chỉnh thông số lệnh (Bấm đúp vào ô bất kỳ để sửa, chọn dòng và nhấn Delete để xóa):")
________df_edit_input = pd.DataFrame(st.session_state.nhat_ky_lenh)
________for col_req in ["Ngày vào", "Mã CP", "Giá vào (đ)", "Cắt lỗ (đ)", "Chốt lời (đ)", "Giá đóng tay (đ)", "Ngày đóng", "Ghi chú"]:
____________if col_req not in df_edit_input.columns:
________________df_edit_input[col_req] = 0.0 if "(đ)" in col_req else ""
________edited_df = st.data_editor(
____________df_edit_input,
____________num_rows="dynamic",
____________use_container_width=True,
____________key="editor_nhat_ky",
____________column_config={
________________"Giá vào (đ)": st.column_config.NumberColumn(format="%d"),
________________"Cắt lỗ (đ)": st.column_config.NumberColumn(format="%d"),
________________"Chốt lời (đ)": st.column_config.NumberColumn(format="%d"),
________________"Giá đóng tay (đ)": st.column_config.NumberColumn(help="Nhập giá bán thực tế nếu bạn đã chủ động chốt lời/cắt lỗ tay (để 0 nếu hệ thống tự theo dõi)", format="%d")
____________}
________)
________st.session_state.nhat_ky_lenh = edited_df.to_dict('records')
________st.markdown("#### 📊 Kết quả chấm điểm & Lãi/Lỗ thực tế (Đã trừ 0,3% thuế phí):")
________bang_cham_diem = []
________so_lenh_thang = 0
________tong_lenh_xac_dinh = 0
________for item in st.session_state.nhat_ky_lenh:
____________ma_cp = str(item.get("Mã CP", "")).upper().strip()
____________if not ma_cp:
________________continue
____________ngay_vao = str(item.get("Ngày vào", "")).strip()
____________gia_vao = float(item.get("Giá vào (đ)", 0) or 0)
____________cat_lo = float(item.get("Cắt lỗ (đ)", 0) or 0)
____________chot_loi = float(item.get("Chốt lời (đ)", 0) or 0)
____________gia_dong_tay = float(item.get("Giá đóng tay (đ)", 0) or 0)
____________ngay_dong_tay = str(item.get("Ngày đóng", "")).strip()
____________if gia_vao <= 0:
________________continue
____________if gia_dong_tay > 0:
________________gia_khop = gia_dong_tay
________________ngay_dong = ngay_dong_tay if ngay_dong_tay else (datetime.utcnow() + timedelta(hours=7)).strftime('%Y-%m-%d')
________________ket_qua = "✅ ĐÃ CHỐT TAY (LÃI)" if ((gia_khop - gia_vao) / gia_vao * 100 - 0.3) > 0 else "🔻 ĐÃ CẮT TAY (LỖ)"
____________else:
________________gia_khop, ket_qua, ngay_dong = check_journal_trade_history(ma_cp, ngay_vao, gia_vao, cat_lo, chot_loi)
________________if ngay_dong_tay:
____________________ngay_dong = ngay_dong_tay
____________lai_lo_rong = ((gia_khop - gia_vao) / gia_vao) * 100 - 0.3
____________if "ĐẠT CHỐT LỜI" in ket_qua or "CHỐT TAY" in ket_qua:
________________so_lenh_thang += 1
________________tong_lenh_xac_dinh += 1
____________elif "CHẠM CẮT LỖ" in ket_qua or "CẮT TAY" in ket_qua:
________________tong_lenh_xac_dinh += 1
____________bang_cham_diem.append({
________________"Ngày vào": ngay_vao,
________________"Mã CP": ma_cp,
________________"Giá vào (đ)": round(gia_vao, 0),
________________"Giá TT / Khớp (đ)": round(gia_khop, 0),
________________"Cắt lỗ (đ)": round(cat_lo, 0),
________________"Chốt lời (đ)": round(chot_loi, 0),
________________"Ngày đóng": ngay_dong,
________________"Lãi/Lỗ ròng (%)": f"{lai_lo_rong:+.2f}%",
________________"Trạng thái": ket_qua,
________________"Ghi chú": item.get("Ghi chú", "")
____________})
________if bang_cham_diem:
____________df_nk = pd.DataFrame(bang_cham_diem)
____________st.dataframe(df_nk, use_container_width=True, hide_index=True)
____________if tong_lenh_xac_dinh > 0:
________________win_pct_nk = (so_lenh_thang / tong_lenh_xac_dinh) * 100
________________st.metric("Tỷ lệ thắng thực chiến (các lệnh đã đóng)", f"{so_lenh_thang}/{tong_lenh_xac_dinh} ({win_pct_nk:.0f}%)")
____________c_btn1, c_btn2 = st.columns(2)
____________csv_data = df_nk.to_csv(index=False).encode('utf-8-sig')
____________c_btn1.download_button("📥 Tải Nhật Ký về máy (CSV)", data=csv_data, file_name="nhat_ky_thuc_chien.csv", mime="text/csv")
____________if c_btn2.button("🗑️ Xóa toàn bộ nhật ký làm lại"):
________________st.session_state.nhat_ky_lenh = []
________________st.rerun()
"""
exec('\n'.join((' ' * (len(l) - len(l.lstrip(chr(95))))) + l.lstrip(chr(95)) for l in raw_code.strip().splitlines()))
