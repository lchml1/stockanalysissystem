# ============================================================
# 香港／美國股票選股、預測與新聞情緒分析系統
# 版本：2.0（加入情緒分析模塊）
# 適用平台：Google Colab / Python 3.8+
# 作者：量化分析助手
# ============================================================
# 免責聲明：本系統僅供研究及學習用途，不構成任何投資建議。
# 股票投資存在重大風險，過去表現不代表未來回報。
# ============================================================

# ============================================================
# 安裝依賴庫（Google Colab 自動安裝，無需手動操作）
# ============================================================
import subprocess, sys

def _install(pkg):
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", pkg, "-q"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

_REQUIRED = [
    "yfinance",
    "pandas",
    "numpy",
    "scikit-learn",
    "ta",
    "matplotlib",
    "plotly",
    "vectorbt",
    "vaderSentiment",
    "textblob",
    "feedparser",
    "requests",
    "newsapi-python",
]

print("📦 正在安裝依賴庫，首次執行約需 1-2 分鐘...")
for _pkg in _REQUIRED:
    try:
        _install(_pkg)
        print(f"  ✅ {_pkg}")
    except Exception as _e:
        print(f"  ⚠️  {_pkg} 安裝失敗（{_e}），嘗試繼續...")
print("✅ 依賴庫安裝完畢！\n")

import warnings
warnings.filterwarnings('ignore')

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import ta
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report, roc_auc_score
)
from sklearn.preprocessing import StandardScaler
import vectorbt as vbt

# 情緒分析庫
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
import feedparser
import requests
import re
from datetime import datetime, timedelta
import time
import json
import os

print("✅ 所有庫載入完畢")

# ============================================================
#  CONFIG 區域 — 所有參數集中在此，方便修改
# ============================================================
CONFIG = {
    # --- 股票列表 ---
    # 港股格式：XXXX.HK，美股格式：TICKER
    "TICKERS": [
        "0700.HK",   # 騰訊控股

        "MSFT",      # 微軟
    ],

    # --- 數據設定 ---
    "HISTORY_YEARS": 3,          # 抓取幾年數據
    "TRAIN_YEARS": 2,            # 訓練集年數
    "PREDICT_DAYS": 20,          # 預測未來多少天

    # --- 技術指標參數 ---
    "RSI_PERIOD": 14,
    "MACD_FAST": 12,
    "MACD_SLOW": 26,
    "MACD_SIGNAL": 9,
    "BB_PERIOD": 20,
    "BB_STD": 2,
    "MA_SHORT": 20,
    "MA_MID": 50,
    "MA_LONG": 200,
    "VOL_MA": 20,
    "ATR_PERIOD": 14,

    # --- 選股篩選條件 ---
    "RSI_MIN": 30,
    "RSI_MAX": 70,
    "MIN_ROE": 15.0,             # ROE 最低要求（%）
    "MAX_PE": 40,                # P/E 最高容忍值
    "VOL_MULTIPLIER": 1.0,       # 成交量需高於均量的倍數

    # --- 回測設定 ---
    "INITIAL_CAPITAL": 100_000,  # 初始資金（港元）
    "POSITION_SIZE": 0.10,       # 每次買入比例（10%）
    "STOP_LOSS": -0.08,          # 止蝕（-8%）
    "TAKE_PROFIT": 0.20,         # 止盈（+20%）
    "MAX_POSITIONS": 10,         # 最多同時持有股票數

    # --- 機器學習設定 ---
    "N_ESTIMATORS": 200,
    "MAX_DEPTH": 10,
    "RANDOM_STATE": 42,

    # --- 新聞情緒分析設定 ---
    # NewsAPI Key（可在 https://newsapi.org 免費申請）
    # 若無 API Key，系統將自動改用 RSS Feed
    "NEWS_API_KEY": "",          # 填入你的 NewsAPI Key
    "NEWS_LOOKBACK_DAYS": 7,     # 抓取過去幾天新聞
    "MAX_NEWS_PER_TICKER": 20,   # 每隻股票最多抓取新聞數
    "SENTIMENT_WEIGHT": 0.15,    # 情緒分數在總評分中的權重

    # 情緒警告閾值（低於此值觸發警告）
    "SENTIMENT_ALERT_THRESHOLD": -0.3,

    # --- 輸出設定 ---
    "OUTPUT_DIR": "./stock_reports",  # 報告輸出目錄
    "SAVE_CHARTS": True,
    "CHART_FORMAT": "png",
}

# 建立輸出目錄
os.makedirs(CONFIG["OUTPUT_DIR"], exist_ok=True)
print(f"✅ 輸出目錄：{CONFIG['OUTPUT_DIR']}")


# ============================================================
#  模塊 0：輔助工具函數
# ============================================================

def safe_divide(a, b, default=np.nan):
    """安全除法，避免除以零"""
    try:
        return a / b if b != 0 else default
    except Exception:
        return default


def format_pct(val):
    """格式化百分比"""
    if pd.isna(val):
        return "N/A"
    return f"{val:.2f}%"


def get_stock_name(ticker: str) -> str:
    """嘗試抓取股票名稱"""
    try:
        info = yf.Ticker(ticker).info
        return info.get("shortName", ticker)
    except Exception:
        return ticker


# ============================================================
#  模塊 1：數據抓取
# ============================================================

def fetch_price_data(ticker: str, years: int = 3) -> pd.DataFrame:
    """
    抓取股票歷史價格數據（日線）。

    參數：
        ticker: 股票代碼（港股加 .HK，如 0700.HK）
        years: 抓取年數

    返回：
        清洗好的 OHLCV DataFrame，若失敗返回空 DataFrame
    """
    try:
        end_date   = datetime.today()
        start_date = end_date - timedelta(days=years * 365)

        df = yf.download(
            ticker,
            start=start_date.strftime("%Y-%m-%d"),
            end=end_date.strftime("%Y-%m-%d"),
            progress=False,
            auto_adjust=True,
        )

        if df.empty:
            print(f"  ⚠️  {ticker}：無法取得數據，跳過")
            return pd.DataFrame()

        # 統一列名（兼容不同 yfinance 版本）
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
        df.columns = [c.capitalize() for c in df.columns]
        col_map = {
            "Open": "Open", "High": "High", "Low": "Low",
            "Close": "Close", "Volume": "Volume",
        }
        df = df[[c for c in col_map if c in df.columns]].rename(columns=col_map)
        df.index = pd.to_datetime(df.index)
        df.dropna(inplace=True)

        print(f"  ✅ {ticker}：成功取得 {len(df)} 筆日線數據")
        return df

    except Exception as e:
        print(f"  ❌ {ticker} 數據抓取失敗：{e}")
        return pd.DataFrame()


def fetch_fundamentals(ticker: str) -> dict:
    """
    抓取基本面數據。

    返回：
        包含 PE、PB、ROE、DebtRatio 的字典
    """
    result = {
        "PE": np.nan, "PB": np.nan,
        "ROE": np.nan, "DebtRatio": np.nan,
        "MarketCap": np.nan, "DivYield": np.nan,
        "Sector": "未知",
    }
    try:
        info = yf.Ticker(ticker).info

        result["PE"]        = info.get("trailingPE",           np.nan)
        result["PB"]        = info.get("priceToBook",          np.nan)
        result["ROE"]       = info.get("returnOnEquity",       np.nan)
        result["DebtRatio"] = info.get("debtToEquity",         np.nan)
        result["MarketCap"] = info.get("marketCap",            np.nan)
        result["DivYield"]  = info.get("dividendYield",        np.nan)
        result["Sector"]    = info.get("sector",               "未知")

        # ROE 通常以小數形式返回，轉換為百分比
        if not pd.isna(result["ROE"]):
            result["ROE"] = result["ROE"] * 100

        print(f"  ✅ {ticker}：PE={result['PE']:.1f}  ROE={result['ROE']:.1f}%")

    except Exception as e:
        print(f"  ⚠️  {ticker} 基本面抓取失敗：{e}")

    return result


def load_all_data(tickers: list) -> dict:
    """
    批次抓取所有股票的價格及基本面數據。

    返回：
        {ticker: {"price": DataFrame, "fundamentals": dict}}
    """
    print("\n" + "="*60)
    print("模塊 1：數據抓取中...")
    print("="*60)

    data_store = {}
    for ticker in tickers:
        print(f"\n📡 正在抓取：{ticker}")
        price_df   = fetch_price_data(ticker, CONFIG["HISTORY_YEARS"])
        fund_data  = fetch_fundamentals(ticker)
        if not price_df.empty:
            data_store[ticker] = {"price": price_df, "fundamentals": fund_data}
        time.sleep(0.5)  # 避免請求過快被封鎖

    print(f"\n✅ 模塊 1 完成：成功載入 {len(data_store)}/{len(tickers)} 隻股票")
    return data_store


# ============================================================
#  模塊 2：技術指標計算
# ============================================================

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    計算所有技術指標，加入 DataFrame。

    指標包含：RSI、MACD、布林帶、MA20/50/200、Vol MA、ATR
    """
    df = df.copy()
    close = df["Close"]
    high  = df["High"]
    low   = df["Low"]
    vol   = df["Volume"]

    # --- RSI ---
    df["RSI"] = ta.momentum.RSIIndicator(
        close, window=CONFIG["RSI_PERIOD"]
    ).rsi()

    # --- MACD ---
    macd_obj = ta.trend.MACD(
        close,
        window_fast=CONFIG["MACD_FAST"],
        window_slow=CONFIG["MACD_SLOW"],
        window_sign=CONFIG["MACD_SIGNAL"],
    )
    df["MACD"]        = macd_obj.macd()
    df["MACD_Signal"] = macd_obj.macd_signal()
    df["MACD_Hist"]   = macd_obj.macd_diff()

    # MACD 黃金交叉信號（當日 MACD > Signal 且前日 MACD < Signal）
    df["MACD_GC"] = (
        (df["MACD"] > df["MACD_Signal"]) &
        (df["MACD"].shift(1) <= df["MACD_Signal"].shift(1))
    ).astype(int)

    # --- 布林帶 ---
    bb = ta.volatility.BollingerBands(
        close,
        window=CONFIG["BB_PERIOD"],
        window_dev=CONFIG["BB_STD"],
    )
    df["BB_Upper"] = bb.bollinger_hband()
    df["BB_Mid"]   = bb.bollinger_mavg()
    df["BB_Lower"] = bb.bollinger_lband()
    df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / df["BB_Mid"]
    df["BB_Pct"]   = bb.bollinger_pband()   # 0=下軌, 1=上軌

    # --- 移動平均線 ---
    df["MA20"]  = close.rolling(CONFIG["MA_SHORT"]).mean()
    df["MA50"]  = close.rolling(CONFIG["MA_MID"]).mean()
    df["MA200"] = close.rolling(CONFIG["MA_LONG"]).mean()

    # --- 成交量移動平均 ---
    df["Vol_MA20"] = vol.rolling(CONFIG["VOL_MA"]).mean()
    df["Vol_Ratio"] = vol / df["Vol_MA20"]  # 成交量比值

    # --- ATR（真實波動幅度）---
    df["ATR"] = ta.volatility.AverageTrueRange(
        high, low, close, window=CONFIG["ATR_PERIOD"]
    ).average_true_range()
    df["ATR_Pct"] = df["ATR"] / close * 100   # ATR 佔收盤價百分比

    # --- 動能指標 ---
    df["ROC_10"] = ta.momentum.ROCIndicator(close, window=10).roc()
    df["ROC_20"] = ta.momentum.ROCIndicator(close, window=20).roc()

    # --- 隨機震盪指標（Stochastic）---
    stoch = ta.momentum.StochasticOscillator(high, low, close)
    df["Stoch_K"] = stoch.stoch()
    df["Stoch_D"] = stoch.stoch_signal()

    # 移除初始 NaN 行
    df.dropna(inplace=True)

    return df


def add_indicators_to_store(data_store: dict) -> dict:
    """為所有股票計算技術指標"""
    print("\n" + "="*60)
    print("模塊 2：技術指標計算中...")
    print("="*60)

    for ticker, content in data_store.items():
        try:
            data_store[ticker]["price"] = compute_indicators(content["price"])
            print(f"  ✅ {ticker}：指標計算完成（剩餘 {len(data_store[ticker]['price'])} 筆）")
        except Exception as e:
            print(f"  ❌ {ticker} 指標計算失敗：{e}")

    return data_store


# ============================================================
#  模塊 3：選股篩選器
# ============================================================

def screen_stock(ticker: str, df: pd.DataFrame, fund: dict) -> dict:
    """
    根據技術指標與基本面篩選股票，計算綜合評分。

    評分系統（滿分 100）：
        技術面 50 分 + 基本面 35 分 + 其他 15 分
    情緒分數另外加入（模塊7）

    返回：
        包含通過狀態與評分細節的字典
    """
    if df.empty or len(df) < 10:
        return {"passed": False, "score": 0, "reason": "數據不足"}

    last = df.iloc[-1]
    result = {
        "ticker"      : ticker,
        "passed"      : False,
        "score"       : 0.0,
        "score_detail": {},
        "filters"     : {},
        "warnings"    : [],
    }
    score      = 0.0
    filters    = {}
    score_det  = {}

    # ---- 技術面篩選（50分）----
    # RSI 範圍（10分）
    rsi = last.get("RSI", np.nan)
    filters["RSI_OK"] = (
        not pd.isna(rsi) and
        CONFIG["RSI_MIN"] <= rsi <= CONFIG["RSI_MAX"]
    )
    if filters["RSI_OK"]:
        # RSI 越靠近 50 分數越高
        rsi_score = 10 - abs(rsi - 50) / 10
        score     += max(0, rsi_score)
        score_det["RSI"] = round(max(0, rsi_score), 1)
    else:
        score_det["RSI"] = 0
        if not pd.isna(rsi):
            result["warnings"].append(
                f"RSI={rsi:.1f} 超出合理範圍 ({CONFIG['RSI_MIN']}-{CONFIG['RSI_MAX']})"
            )

    # 價格在 MA50 之上（10分）
    price  = last.get("Close", np.nan)
    ma50   = last.get("MA50",  np.nan)
    filters["Above_MA50"] = (
        not pd.isna(price) and not pd.isna(ma50) and price > ma50
    )
    if filters["Above_MA50"]:
        pct_above = (price - ma50) / ma50 * 100
        ma_score  = min(10, 5 + pct_above)   # 越高於 MA50 分數越高，上限 10
        score    += ma_score
        score_det["MA50"] = round(ma_score, 1)
    else:
        score_det["MA50"] = 0
        result["warnings"].append("價格低於 MA50，中期趨勢偏弱")

    # MACD 黃金交叉（15分）
    filters["MACD_GC"] = bool(last.get("MACD_GC", 0) == 1)
    if filters["MACD_GC"]:
        score           += 15
        score_det["MACD"] = 15
    else:
        # MACD > Signal 但未交叉也給部分分
        macd_diff = last.get("MACD", 0) - last.get("MACD_Signal", 0)
        partial   = 5 if macd_diff > 0 else 0
        score    += partial
        score_det["MACD"] = partial

    # 成交量高於均量（15分）
    vol_ratio = last.get("Vol_Ratio", np.nan)
    filters["Vol_OK"] = (
        not pd.isna(vol_ratio) and
        vol_ratio >= CONFIG["VOL_MULTIPLIER"]
    )
    if filters["Vol_OK"]:
        vol_score = min(15, 10 + (vol_ratio - 1) * 5)
        score    += vol_score
        score_det["Volume"] = round(vol_score, 1)
    else:
        score_det["Volume"] = 0
        result["warnings"].append(
            f"成交量（{vol_ratio:.2f}x）低於 {CONFIG['VOL_MULTIPLIER']}x 均量"
        )

    # ---- 基本面篩選（35分）----
    # P/E 評分（15分）
    pe = fund.get("PE", np.nan)
    if not pd.isna(pe) and pe > 0:
        if pe < 15:
            pe_score = 15
        elif pe < 25:
            pe_score = 10
        elif pe < CONFIG["MAX_PE"]:
            pe_score = 5
        else:
            pe_score = 0
            result["warnings"].append(f"P/E={pe:.1f} 偏高，存在估值風險")
        filters["PE_OK"] = pe < CONFIG["MAX_PE"]
    else:
        pe_score = 3  # 無數據給少量分
        filters["PE_OK"] = None

    score           += pe_score
    score_det["PE"]  = pe_score

    # ROE 評分（20分）
    roe = fund.get("ROE", np.nan)
    if not pd.isna(roe):
        if roe >= 25:
            roe_score = 20
        elif roe >= CONFIG["MIN_ROE"]:
            roe_score = 15
        elif roe >= 10:
            roe_score = 8
        else:
            roe_score = 0
            result["warnings"].append(
                f"ROE={roe:.1f}% 低於要求 ({CONFIG['MIN_ROE']}%)"
            )
        filters["ROE_OK"] = roe >= CONFIG["MIN_ROE"]
    else:
        roe_score = 5
        filters["ROE_OK"] = None

    score            += roe_score
    score_det["ROE"]  = roe_score

    # ---- 其他指標（15分）----
    # 布林帶位置（0=下軌最佳，1=上軌最差）（8分）
    bb_pct = last.get("BB_Pct", np.nan)
    if not pd.isna(bb_pct):
        bb_score  = max(0, 8 - bb_pct * 8)
        score    += bb_score
        score_det["BollingerBand"] = round(bb_score, 1)
    else:
        score_det["BollingerBand"] = 0

    # 趨勢排列（MA20 > MA50 > MA200）（7分）
    ma20  = last.get("MA20",  np.nan)
    ma200 = last.get("MA200", np.nan)
    if not any(pd.isna(x) for x in [ma20, ma50, ma200]):
        if ma20 > ma50 > ma200:
            score           += 7
            score_det["MA_Align"] = 7
        elif ma20 > ma50:
            score           += 4
            score_det["MA_Align"] = 4
        else:
            score_det["MA_Align"] = 0
    else:
        score_det["MA_Align"] = 0

    result["score"]        = round(min(score, 100), 1)
    result["score_detail"] = score_det
    result["filters"]      = filters

    # 通過門檻：技術面至少需要 RSI + MA50 + 成交量其中兩項通過
    tech_pass = sum([
        filters.get("RSI_OK", False),
        filters.get("Above_MA50", False),
        filters.get("Vol_OK", False),
    ])
    result["passed"] = (tech_pass >= 2) and (result["score"] >= 35)

    return result


def run_screener(data_store: dict) -> pd.DataFrame:
    """執行全部股票篩選，返回排序好的 DataFrame"""
    print("\n" + "="*60)
    print("模塊 3：選股篩選器執行中...")
    print("="*60)

    results = []
    for ticker, content in data_store.items():
        screen = screen_stock(
            ticker,
            content["price"],
            content["fundamentals"],
        )
        # 附加最新指標與基本面數值
        last = content["price"].iloc[-1] if not content["price"].empty else pd.Series()
        fund = content["fundamentals"]

        screen["Close"]    = last.get("Close",    np.nan)
        screen["RSI"]      = last.get("RSI",      np.nan)
        screen["Vol_Ratio"]= last.get("Vol_Ratio",np.nan)
        screen["ATR_Pct"]  = last.get("ATR_Pct",  np.nan)
        screen["PE"]       = fund.get("PE",        np.nan)
        screen["ROE"]      = fund.get("ROE",       np.nan)
        screen["Sector"]   = fund.get("Sector",    "未知")
        screen["name"]     = get_stock_name(ticker)

        results.append(screen)
        status = "✅ 通過" if screen["passed"] else "❌ 未通過"
        print(f"  {status}  {ticker:<10} 評分：{screen['score']:.1f}/100")

    df_result = pd.DataFrame(results).sort_values("score", ascending=False)
    passed    = df_result[df_result["passed"]]
    print(f"\n✅ 模塊 3 完成：{len(passed)}/{len(results)} 隻股票通過篩選")
    return df_result


# ============================================================
#  模塊 4：機器學習預測（Random Forest）
# ============================================================

def build_feature_matrix(df: pd.DataFrame, fund: dict) -> pd.DataFrame:
    """建立特徵矩陣（技術指標 + 基本面）"""
    features = df[[
        "RSI", "MACD", "MACD_Signal", "MACD_Hist",
        "BB_Pct", "BB_Width",
        "MA20", "MA50",
        "Vol_Ratio", "ATR_Pct",
        "ROC_10", "ROC_20",
        "Stoch_K", "Stoch_D",
    ]].copy()

    # 加入基本面（常數）
    features["PE"]        = fund.get("PE",        np.nan)
    features["PB"]        = fund.get("PB",        np.nan)
    features["ROE"]       = fund.get("ROE",       np.nan)
    features["DebtRatio"] = fund.get("DebtRatio", np.nan)

    # 加入趨勢特徵
    features["Price_vs_MA50"]  = (df["Close"] - df["MA50"])  / df["MA50"]
    features["Price_vs_MA200"] = (df["Close"] - df["MA200"]) / df["MA200"]

    features.fillna(method="ffill", inplace=True)
    features.fillna(0, inplace=True)
    return features


def build_labels(df: pd.DataFrame, predict_days: int = 20) -> pd.Series:
    """
    建立標籤：未來 predict_days 天回報為正 → 1（上漲），否則 → 0
    """
    future_return = df["Close"].shift(-predict_days) / df["Close"] - 1
    return (future_return > 0).astype(int)


def train_predict(ticker: str, df: pd.DataFrame, fund: dict) -> dict:
    """
    訓練 Random Forest 模型並預測當前上漲概率。

    返回：
        包含準確率、AUC、混淆矩陣、特徵重要性、上漲概率的字典
    """
    result = {
        "ticker": ticker, "prob_up": np.nan,
        "accuracy": np.nan, "auc": np.nan,
        "confusion_matrix": None,
        "feature_importance": None,
        "error": None,
    }
    try:
        X = build_feature_matrix(df, fund)
        y = build_labels(df, CONFIG["PREDICT_DAYS"])

        # 對齊並去除 NaN
        valid = X.index.intersection(y.index)
        X = X.loc[valid]
        y = y.loc[valid]
        X = X[:-CONFIG["PREDICT_DAYS"]]   # 去除最後無標籤部分
        y = y[:-CONFIG["PREDICT_DAYS"]]
        X.dropna(inplace=True)
        y = y.loc[X.index]

        if len(X) < 100:
            result["error"] = "有效樣本不足（<100筆）"
            return result

        # 訓練集 / 測試集分割（按時間順序，不隨機）
        split = int(len(X) * (CONFIG["TRAIN_YEARS"] / CONFIG["HISTORY_YEARS"]))
        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]

        scaler  = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test  = scaler.transform(X_test)

        rf = RandomForestClassifier(
            n_estimators=CONFIG["N_ESTIMATORS"],
            max_depth=CONFIG["MAX_DEPTH"],
            random_state=CONFIG["RANDOM_STATE"],
            n_jobs=-1,
        )
        rf.fit(X_train, y_train)

        y_pred = rf.predict(X_test)
        y_prob = rf.predict_proba(X_test)[:, 1]

        result["accuracy"]         = accuracy_score(y_test, y_pred)
        result["auc"]              = roc_auc_score(y_test, y_prob)
        result["confusion_matrix"] = confusion_matrix(y_test, y_pred)

        # 特徵重要性
        feat_imp = pd.Series(
            rf.feature_importances_,
            index=build_feature_matrix(df, fund).columns,
        ).sort_values(ascending=False)
        result["feature_importance"] = feat_imp

        # 預測最新一筆數據
        X_latest = build_feature_matrix(df, fund).iloc[[-1]]
        X_latest_scaled = scaler.transform(X_latest)
        result["prob_up"] = rf.predict_proba(X_latest_scaled)[0, 1] * 100

        print(
            f"  ✅ {ticker}：準確率={result['accuracy']:.1%}  "
            f"AUC={result['auc']:.3f}  "
            f"上漲概率={result['prob_up']:.1f}%"
        )

    except Exception as e:
        result["error"] = str(e)
        print(f"  ❌ {ticker} 模型訓練失敗：{e}")

    return result


def run_ml_predictions(data_store: dict) -> dict:
    """執行所有股票的機器學習預測"""
    print("\n" + "="*60)
    print("模塊 4：機器學習預測執行中...")
    print("="*60)

    ml_results = {}
    for ticker, content in data_store.items():
        print(f"\n🤖 訓練模型：{ticker}")
        ml_results[ticker] = train_predict(
            ticker,
            content["price"],
            content["fundamentals"],
        )

    return ml_results


# ============================================================
#  模塊 5：回測系統（基於 vectorbt）
# ============================================================

def run_backtest(ticker: str, df: pd.DataFrame) -> dict:
    """
    對單一股票執行基於技術信號的回測。

    策略：
        買入信號：MACD 黃金交叉 + RSI < 65 + 價格 > MA50
        賣出信號：RSI > 75 或觸發止蝕/止盈
    """
    result = {
        "ticker": ticker,
        "total_return": np.nan,
        "max_drawdown": np.nan,
        "win_rate": np.nan,
        "sharpe": np.nan,
        "n_trades": 0,
        "error": None,
    }
    try:
        price = df["Close"]

        # 買入條件
        entries = (
            (df["MACD_GC"] == 1) &
            (df["RSI"] < 65) &
            (df["Close"] > df["MA50"])
        )

        # 賣出條件（RSI 超買）
        exits = df["RSI"] > 75

        # 初始資金分配（按最大倉位比例計算）
        size = CONFIG["POSITION_SIZE"]

        pf = vbt.Portfolio.from_signals(
            price,
            entries=entries,
            exits=exits,
            sl_stop=abs(CONFIG["STOP_LOSS"]),
            tp_stop=CONFIG["TAKE_PROFIT"],
            init_cash=CONFIG["INITIAL_CAPITAL"],
            size=size,
            size_type="percent",
            fees=0.001,     # 0.1% 手續費
            freq="D",
        )

        stats = pf.stats()
        result["total_return"] = stats.get("Total Return [%]",   np.nan)
        result["max_drawdown"] = stats.get("Max Drawdown [%]",   np.nan)
        result["win_rate"]     = stats.get("Win Rate [%]",        np.nan)
        result["sharpe"]       = stats.get("Sharpe Ratio",        np.nan)
        result["n_trades"]     = int(stats.get("Total Trades",    0))
        result["portfolio"]    = pf

        print(
            f"  ✅ {ticker}：回報={result['total_return']:.1f}%  "
            f"最大回撤={result['max_drawdown']:.1f}%  "
            f"勝率={result['win_rate']:.1f}%  "
            f"交易次數={result['n_trades']}"
        )

    except Exception as e:
        result["error"] = str(e)
        print(f"  ❌ {ticker} 回測失敗：{e}")

    return result


def run_all_backtests(data_store: dict) -> dict:
    """執行所有股票回測"""
    print("\n" + "="*60)
    print("模塊 5：回測系統執行中...")
    print("="*60)

    bt_results = {}
    for ticker, content in data_store.items():
        print(f"\n📊 回測：{ticker}")
        bt_results[ticker] = run_backtest(ticker, content["price"])

    return bt_results


# ============================================================
#  模塊 7（新增）：新聞情緒分析
# ============================================================

# 主要金融 RSS Feed 列表（無需 API Key）
FINANCIAL_RSS_FEEDS = [
    "https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US",
    "https://feeds.bloomberg.com/markets/news.rss",
    "https://www.reutersagency.com/feed/?best-sectors=finance&post_type=best",
    "https://feeds.a.dj.com/rss/RSSMarketsMain.xml",
]

# 港股相關 RSS
HK_RSS_FEEDS = [
    "https://www.scmp.com/rss/12/feed",                       # 南華早報（商業）
    "https://www.hkex.com.hk/-/media/HKEX-Market/News/Regulatory-Announcements/RSSfeed.rss",
]

# 股票關鍵詞字典（擴展搜索範圍）
TICKER_KEYWORDS = {
    "0700.HK": ["Tencent", "騰訊", "微信", "WeChat", "TCEHY"],
    "0005.HK": ["HSBC", "匯豐", "滙豐"],
    "9988.HK": ["Alibaba", "阿里巴巴", "BABA", "淘寶", "天貓"],
    "AAPL"   : ["Apple", "iPhone", "Tim Cook"],
    "MSFT"   : ["Microsoft", "Windows", "Azure", "Satya Nadella"],
    "GOOGL"  : ["Google", "Alphabet", "YouTube", "Android"],
}


class NewsSentimentAnalyzer:
    """新聞情緒分析器（整合 VADER + TextBlob + RSS + NewsAPI）"""

    def __init__(self, api_key: str = ""):
        self.vader    = SentimentIntensityAnalyzer()
        self.api_key  = api_key
        self.cache    = {}   # 快取已分析新聞

    def _clean_text(self, text: str) -> str:
        """清洗文字：去除 HTML 標籤、特殊字符"""
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"[^\w\s.,!?$%'-]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _analyze_sentiment(self, text: str) -> dict:
        """
        對文字同時使用 VADER 和 TextBlob 分析情緒。
        返回合成分數（-1 極度負面，+1 極度正面）
        """
        text = self._clean_text(text)
        if not text:
            return {"compound": 0, "vader": 0, "textblob": 0, "label": "中性"}

        # VADER 分析（對金融文字效果較佳）
        vader_scores = self.vader.polarity_scores(text)
        vader_comp   = vader_scores["compound"]

        # TextBlob 分析（提供第二意見）
        try:
            tb_score = TextBlob(text).sentiment.polarity
        except Exception:
            tb_score = 0

        # 加權合成（VADER 70% + TextBlob 30%）
        compound = vader_comp * 0.7 + tb_score * 0.3

        # 分類標籤
        if compound >= 0.15:
            label = "正面"
        elif compound <= -0.15:
            label = "負面"
        else:
            label = "中性"

        return {
            "compound" : round(compound, 4),
            "vader"    : round(vader_comp, 4),
            "textblob" : round(tb_score, 4),
            "label"    : label,
        }

    def fetch_rss_news(self, ticker: str) -> list:
        """從 RSS Feed 抓取新聞"""
        news_items = []
        keywords   = TICKER_KEYWORDS.get(ticker, [ticker.replace(".HK", "")])
        cutoff     = datetime.now() - timedelta(days=CONFIG["NEWS_LOOKBACK_DAYS"])

        # Yahoo Finance RSS（最可靠）
        yf_url = (
            f"https://feeds.finance.yahoo.com/rss/2.0/headline"
            f"?s={ticker}&region=US&lang=en-US"
        )
        feeds_to_try = [yf_url] + (HK_RSS_FEEDS if ".HK" in ticker else [])

        for feed_url in feeds_to_try:
            try:
                feed = feedparser.parse(feed_url)
                for entry in feed.entries[:CONFIG["MAX_NEWS_PER_TICKER"]]:
                    title   = entry.get("title",   "")
                    summary = entry.get("summary", "")
                    pub_str = entry.get("published", "")

                    # 嘗試解析時間（跳過太舊的新聞）
                    try:
                        pub_dt = datetime(*entry.published_parsed[:6])
                        if pub_dt < cutoff:
                            continue
                    except Exception:
                        pass   # 無法解析時間就保留

                    # 關鍵詞過濾（確保新聞與股票相關）
                    text = (title + " " + summary).lower()
                    if any(kw.lower() in text for kw in keywords) or ".hk" not in ticker:
                        news_items.append({
                            "title"    : title,
                            "summary"  : summary,
                            "source"   : feed.feed.get("title", feed_url),
                            "published": pub_str,
                        })
            except Exception as e:
                print(f"    ⚠️  RSS 抓取失敗 {feed_url[:50]}：{e}")

        return news_items[:CONFIG["MAX_NEWS_PER_TICKER"]]

    def fetch_newsapi_news(self, ticker: str) -> list:
        """從 NewsAPI 抓取新聞（需要 API Key）"""
        if not self.api_key:
            return []

        news_items = []
        keywords   = TICKER_KEYWORDS.get(ticker, [ticker.replace(".HK", "")])
        query      = " OR ".join(f'"{kw}"' for kw in keywords[:3])
        from_date  = (datetime.now() - timedelta(
            days=CONFIG["NEWS_LOOKBACK_DAYS"]
        )).strftime("%Y-%m-%d")

        try:
            url = "https://newsapi.org/v2/everything"
            params = {
                "q"          : query,
                "from"       : from_date,
                "sortBy"     : "publishedAt",
                "language"   : "en",
                "pageSize"   : CONFIG["MAX_NEWS_PER_TICKER"],
                "apiKey"     : self.api_key,
            }
            resp = requests.get(url, params=params, timeout=10)
            if resp.status_code == 200:
                articles = resp.json().get("articles", [])
                for art in articles:
                    news_items.append({
                        "title"    : art.get("title",       ""),
                        "summary"  : art.get("description", ""),
                        "source"   : art.get("source", {}).get("name", ""),
                        "published": art.get("publishedAt",  ""),
                    })
        except Exception as e:
            print(f"    ⚠️  NewsAPI 失敗：{e}")

        return news_items

    def analyze_ticker(self, ticker: str) -> dict:
        """
        分析單一股票的新聞情緒。

        返回：
            包含情緒分數、新聞數量、警告的字典
        """
        result = {
            "ticker"         : ticker,
            "avg_sentiment"  : 0.0,
            "sentiment_label": "中性",
            "n_news"         : 0,
            "positive_count" : 0,
            "negative_count" : 0,
            "neutral_count"  : 0,
            "top_headlines"  : [],
            "sentiment_alert": False,
            "alert_message"  : "",
            "scored_news"    : [],
        }

        # 抓取新聞（優先 NewsAPI，備用 RSS）
        news_items = []
        if self.api_key:
            news_items = self.fetch_newsapi_news(ticker)
        if not news_items:
            news_items = self.fetch_rss_news(ticker)

        if not news_items:
            print(f"    ⚠️  {ticker}：無法取得新聞")
            return result

        # 分析每條新聞
        all_scores  = []
        scored_news = []

        for item in news_items:
            text      = f"{item.get('title','')}. {item.get('summary','')}"
            sentiment = self._analyze_sentiment(text)
            compound  = sentiment["compound"]
            all_scores.append(compound)

            raw_title = item.get("title", "")
            scored_news.append({
                "title"    : (raw_title[:80] + "...") if len(raw_title) > 80 else raw_title,
                "source"   : item.get("source",    ""),
                "published": item.get("published",  ""),
                "compound" : compound,
                "label"    : sentiment["label"],
            })

            if compound >= 0.15:
                result["positive_count"] += 1
            elif compound <= -0.15:
                result["negative_count"] += 1
            else:
                result["neutral_count"]  += 1

        # 計算加權平均（近期新聞權重更高）
        if all_scores:
            weights = np.linspace(1.5, 1.0, len(all_scores))  # 較新的新聞權重較高
            avg_sentiment = np.average(all_scores, weights=weights)
        else:
            avg_sentiment = 0.0

        result["avg_sentiment"]   = round(avg_sentiment, 4)
        result["n_news"]          = len(news_items)
        result["scored_news"]     = sorted(scored_news, key=lambda x: x["compound"])
        result["top_headlines"]   = [
            n["title"] for n in
            sorted(scored_news, key=lambda x: abs(x["compound"]), reverse=True)[:5]
        ]

        # 情緒分類
        if avg_sentiment >= 0.15:
            result["sentiment_label"] = "正面 😊"
        elif avg_sentiment <= -0.15:
            result["sentiment_label"] = "負面 😟"
        else:
            result["sentiment_label"] = "中性 😐"

        # 極度負面警告
        if avg_sentiment <= CONFIG["SENTIMENT_ALERT_THRESHOLD"]:
            result["sentiment_alert"]   = True
            result["alert_message"]     = (
                f"⚠️  【情緒警告】{ticker} 新聞情緒極度負面 "
                f"（分數：{avg_sentiment:.3f}），"
                f"建議暫緩入市或縮減倉位！"
            )
            print(f"    🚨 {result['alert_message']}")
        else:
            print(
                f"    ✅ {ticker}：情緒={avg_sentiment:.3f} "
                f"({result['sentiment_label']})  "
                f"新聞數={len(news_items)}"
            )

        return result


def run_sentiment_analysis(tickers: list) -> dict:
    """執行所有股票的情緒分析"""
    print("\n" + "="*60)
    print("模塊 7：新聞情緒分析執行中...")
    print("="*60)

    analyzer        = NewsSentimentAnalyzer(api_key=CONFIG["NEWS_API_KEY"])
    sentiment_store = {}

    for ticker in tickers:
        print(f"\n📰 分析新聞：{ticker}")
        sentiment_store[ticker] = analyzer.analyze_ticker(ticker)
        time.sleep(0.5)

    print(f"\n✅ 模塊 7 完成：情緒分析完成")
    return sentiment_store


def merge_sentiment_scores(
    screen_df: pd.DataFrame,
    sentiment_store: dict,
) -> pd.DataFrame:
    """
    將情緒分數合併進選股評分，調整總分。
    情緒分數轉換為 0-15 附加分。
    """
    screen_df = screen_df.copy()
    weight    = CONFIG["SENTIMENT_WEIGHT"]

    sentiment_scores = []
    for _, row in screen_df.iterrows():
        ticker  = row["ticker"]
        sent    = sentiment_store.get(ticker, {})
        avg_s   = sent.get("avg_sentiment", 0)
        n_news  = sent.get("n_news", 0)
        alert   = sent.get("sentiment_alert", False)

        # 情緒附加分（-10 至 +15）
        # 情緒極度正面 → +15，極度負面 → -10
        sent_bonus = np.clip(avg_s * 30, -10, 15)

        # 無新聞則不加分不扣分
        if n_news == 0:
            sent_bonus = 0

        sentiment_scores.append({
            "ticker"       : ticker,
            "sentiment"    : avg_s,
            "sent_bonus"   : round(sent_bonus, 1),
            "sent_label"   : sent.get("sentiment_label", "中性"),
            "n_news"       : n_news,
            "sent_alert"   : alert,
        })

    sent_df = pd.DataFrame(sentiment_scores)
    result  = screen_df.merge(sent_df, on="ticker", how="left")

    # 加入情緒附加分，重新計算最終得分（上限 100）
    result["sent_bonus"] = result["sent_bonus"].fillna(0)
    result["final_score"] = (
        result["score"] * (1 - weight) +
        result["sent_bonus"] * weight * (100 / 15)  # 標準化到 100 分制
    ).clip(upper=100).round(1)

    return result.sort_values("final_score", ascending=False)


# ============================================================
#  模塊 6：報告輸出（圖表 + 文字報告）
# ============================================================

def plot_stock_chart(
    ticker: str,
    df: pd.DataFrame,
    ml_result: dict,
    bt_result: dict,
    sentiment: dict,
    output_dir: str,
) -> str:
    """
    生成單一股票的綜合技術圖表（6 子圖）。
    包含：K 線、RSI、MACD、成交量、情緒分數視覺化
    """
    try:
        # 只取最近 252 個交易日（約 1 年）
        df_plot = df.tail(252).copy()
        dates   = df_plot.index

        fig = plt.figure(figsize=(16, 14), facecolor="#0d1117")
        fig.suptitle(
            f"{ticker}  綜合分析報告\n"
            f"上漲概率：{ml_result.get('prob_up', 'N/A'):.1f}%  │  "
            f"情緒：{sentiment.get('sentiment_label','N/A')}  │  "
            f"情緒分數：{sentiment.get('avg_sentiment', 0):.3f}",
            fontsize=14, color="white", fontweight="bold", y=0.98,
        )

        gs = gridspec.GridSpec(
            5, 1, height_ratios=[3, 1, 1, 1, 0.6],
            hspace=0.08, top=0.93, bottom=0.05,
        )

        # 通用樣式
        ax_style = dict(facecolor="#161b22", tick_params=dict(colors="gray"))

        # ---- 子圖 1：K 線 + 均線 + 布林帶 ----
        ax1 = fig.add_subplot(gs[0])
        ax1.set_facecolor("#161b22")

        # 布林帶
        ax1.fill_between(
            dates, df_plot["BB_Upper"], df_plot["BB_Lower"],
            alpha=0.1, color="cyan", label="布林帶"
        )
        ax1.plot(dates, df_plot["BB_Upper"], "--", color="cyan",  linewidth=0.7, alpha=0.6)
        ax1.plot(dates, df_plot["BB_Lower"], "--", color="cyan",  linewidth=0.7, alpha=0.6)

        # 均線
        ax1.plot(dates, df_plot["MA20"],  color="#f0c040", linewidth=1.2, label="MA20")
        ax1.plot(dates, df_plot["MA50"],  color="#4fc3f7", linewidth=1.2, label="MA50")
        ax1.plot(dates, df_plot["MA200"], color="#ef5350", linewidth=1.2, label="MA200")

        # 收盤價
        ax1.plot(dates, df_plot["Close"], color="white", linewidth=1.5, label="收盤價", zorder=5)

        ax1.legend(loc="upper left", fontsize=8, facecolor="#1c2128", labelcolor="white")
        ax1.set_ylabel("價格", color="gray", fontsize=9)
        ax1.tick_params(colors="gray", labelsize=8)
        ax1.spines[:].set_color("#30363d")
        ax1.set_xlim(dates[0], dates[-1])
        ax1.grid(True, alpha=0.2, color="#30363d")
        ax1.tick_params(labelbottom=False)

        # ---- 子圖 2：RSI ----
        ax2 = fig.add_subplot(gs[1], sharex=ax1)
        ax2.set_facecolor("#161b22")
        ax2.plot(dates, df_plot["RSI"], color="#ab47bc", linewidth=1.2)
        ax2.axhline(70, color="#ef5350", linewidth=0.8, linestyle="--", alpha=0.7)
        ax2.axhline(30, color="#66bb6a", linewidth=0.8, linestyle="--", alpha=0.7)
        ax2.axhline(50, color="gray",    linewidth=0.6, linestyle=":",  alpha=0.5)
        ax2.fill_between(dates, df_plot["RSI"], 50,
                         where=df_plot["RSI"] >= 50, alpha=0.2, color="#ab47bc")
        ax2.set_ylim(0, 100)
        ax2.set_ylabel("RSI", color="gray", fontsize=9)
        ax2.tick_params(colors="gray", labelsize=8)
        ax2.spines[:].set_color("#30363d")
        ax2.grid(True, alpha=0.2, color="#30363d")
        ax2.tick_params(labelbottom=False)

        # ---- 子圖 3：MACD ----
        ax3 = fig.add_subplot(gs[2], sharex=ax1)
        ax3.set_facecolor("#161b22")
        hist   = df_plot["MACD_Hist"]
        colors = ["#66bb6a" if v >= 0 else "#ef5350" for v in hist]
        ax3.bar(dates, hist, color=colors, alpha=0.7, width=1.0)
        ax3.plot(dates, df_plot["MACD"],        color="#f0c040", linewidth=1.0, label="MACD")
        ax3.plot(dates, df_plot["MACD_Signal"], color="#ef5350", linewidth=1.0, label="Signal")
        ax3.axhline(0, color="gray", linewidth=0.5)
        ax3.legend(loc="upper left", fontsize=7, facecolor="#1c2128", labelcolor="white")
        ax3.set_ylabel("MACD", color="gray", fontsize=9)
        ax3.tick_params(colors="gray", labelsize=8)
        ax3.spines[:].set_color("#30363d")
        ax3.grid(True, alpha=0.2, color="#30363d")
        ax3.tick_params(labelbottom=False)

        # ---- 子圖 4：成交量 ----
        ax4 = fig.add_subplot(gs[3], sharex=ax1)
        ax4.set_facecolor("#161b22")
        vol_colors = [
            "#66bb6a" if df_plot["Close"].iloc[i] >= df_plot["Close"].iloc[i-1]
            else "#ef5350"
            for i in range(len(df_plot))
        ]
        ax4.bar(dates, df_plot["Volume"], color=vol_colors, alpha=0.6, width=1.0)
        ax4.plot(dates, df_plot["Vol_MA20"], color="yellow", linewidth=1.0,
                 label="Vol MA20", alpha=0.8)
        ax4.legend(loc="upper left", fontsize=7, facecolor="#1c2128", labelcolor="white")
        ax4.set_ylabel("成交量", color="gray", fontsize=9)
        ax4.tick_params(colors="gray", labelsize=8)
        ax4.spines[:].set_color("#30363d")
        ax4.grid(True, alpha=0.2, color="#30363d")
        ax4.tick_params(labelbottom=False)

        # ---- 子圖 5：情緒分數時間條（用 bar 模擬）----
        ax5 = fig.add_subplot(gs[4], sharex=ax1)
        ax5.set_facecolor("#161b22")
        avg_s = sentiment.get("avg_sentiment", 0)
        sentiment_color = (
            "#66bb6a" if avg_s > 0.15 else
            "#ef5350" if avg_s < -0.15 else
            "#f0c040"
        )
        # 畫一條水平線代表整體情緒
        ax5.axhline(avg_s, color=sentiment_color, linewidth=2)
        ax5.axhline(0, color="gray", linewidth=0.5)
        ax5.fill_between(
            [dates[0], dates[-1]], [0, 0], [avg_s, avg_s],
            alpha=0.3, color=sentiment_color
        )
        ax5.set_ylim(-1, 1)
        ax5.set_ylabel(
            f"情緒\n{avg_s:+.3f}", color="gray", fontsize=8
        )
        ax5.tick_params(colors="gray", labelsize=7)
        ax5.spines[:].set_color("#30363d")
        ax5.xaxis.set_tick_params(rotation=30)

        # 若情緒警告，加上紅色背景
        if sentiment.get("sentiment_alert", False):
            ax5.set_facecolor("#2d0000")
            ax5.set_ylabel(
                f"⚠️情緒\n{avg_s:+.3f}", color="#ef5350", fontsize=8
            )

        # 儲存圖表
        filepath = os.path.join(
            output_dir, f"{ticker.replace('.', '_')}_chart.{CONFIG['CHART_FORMAT']}"
        )
        plt.savefig(filepath, dpi=120, bbox_inches="tight", facecolor="#0d1117")
        plt.close(fig)
        return filepath

    except Exception as e:
        print(f"  ❌ {ticker} 圖表生成失敗：{e}")
        return ""


def print_sentiment_detail(ticker: str, sentiment: dict):
    """在報告中顯示情緒詳細內容"""
    print(f"\n  📰 新聞情緒分析 [{ticker}]")
    print(f"     平均情緒分數：{sentiment.get('avg_sentiment',0):+.4f}  "
          f"({sentiment.get('sentiment_label','N/A')})")
    print(f"     新聞數量：{sentiment.get('n_news',0)} 篇  │  "
          f"正面：{sentiment.get('positive_count',0)}  "
          f"負面：{sentiment.get('negative_count',0)}  "
          f"中性：{sentiment.get('neutral_count',0)}")

    if sentiment.get("sentiment_alert"):
        print(f"\n     🚨 {sentiment.get('alert_message','')}")

    headlines = sentiment.get("top_headlines", [])
    if headlines:
        print("     主要頭條：")
        for i, h in enumerate(headlines[:3], 1):
            print(f"       {i}. {h[:70]}")


def generate_report(
    screen_df: pd.DataFrame,
    ml_results: dict,
    bt_results: dict,
    sentiment_store: dict,
    data_store: dict,
    output_dir: str,
) -> str:
    """
    生成完整文字報告 + 圖表。
    返回報告文件路徑。
    """
    print("\n" + "="*60)
    print("模塊 6：報告輸出中...")
    print("="*60)

    report_lines = []
    now_str      = datetime.now().strftime("%Y-%m-%d %H:%M")

    header = f"""
╔══════════════════════════════════════════════════════════╗
║           股票選股與情緒分析報告                            ║
║           生成時間：{now_str}                    ║
╚══════════════════════════════════════════════════════════╝

⚠️  風險警告：
   本報告基於量化模型，僅供參考，不構成任何投資建議。
   股票投資存在重大風險，包括本金全部損失的可能。
   過去回測表現不代表未來回報。請根據個人風險承受能力作出決定。
"""
    report_lines.append(header)
    print(header)

    # ---- 篩選結果摘要 ----
    passed = screen_df[screen_df["passed"]]
    section_title = f"\n{'='*60}\n  篩選結果摘要（通過：{len(passed)}/{len(screen_df)} 隻）\n{'='*60}"
    report_lines.append(section_title)
    print(section_title)

    # 表頭
    col_fmt = (
        f"  {'代碼':<10} {'名稱':<20} {'技術分':<8} "
        f"{'情緒':<8} {'最終分':<8} {'上漲概率':<10} "
        f"{'RSI':<7} {'PE':<7} {'ROE':<7} {'回測回報':<10}"
    )
    separator = "  " + "-"*95
    report_lines += [col_fmt, separator]
    print(col_fmt)
    print(separator)

    for _, row in screen_df.iterrows():
        ticker  = row["ticker"]
        ml_r    = ml_results.get(ticker, {})
        bt_r    = bt_results.get(ticker, {})
        sent    = sentiment_store.get(ticker, {})

        prob_up  = ml_r.get("prob_up",      np.nan)
        ret      = bt_r.get("total_return",  np.nan)
        alert    = "🚨" if sent.get("sentiment_alert", False) else ""

        line = (
            f"  {ticker:<10} "
            f"{str(row.get('name',''))[:18]:<20} "
            f"{row.get('score',0):<8.1f} "
            f"{sent.get('avg_sentiment',0):<+8.3f} "
            f"{row.get('final_score',0):<8.1f} "
            f"{prob_up:<10.1f}% "
            f"{row.get('RSI',np.nan):<7.1f} "
            f"{row.get('PE',np.nan):<7.1f} "
            f"{row.get('ROE',np.nan):<7.1f}% "
            f"{ret:<10.1f}% "
            f"{alert}"
        )
        report_lines.append(line)
        print(line)

    # ---- 各股詳細報告 ----
    report_lines.append(f"\n\n{'='*60}\n  各股詳細分析\n{'='*60}")

    for _, row in screen_df.iterrows():
        ticker  = row["ticker"]
        ml_r    = ml_results.get(ticker, {})
        bt_r    = bt_results.get(ticker, {})
        sent    = sentiment_store.get(ticker, {})
        fund    = data_store.get(ticker, {}).get("fundamentals", {})

        detail = f"""
{'─'*60}
  【{ticker}】{row.get('name','')}  |  板塊：{fund.get('Sector','未知')}
{'─'*60}
  📊 技術分析評分：{row.get('score',0):.1f}/100  →  最終評分：{row.get('final_score',0):.1f}/100
     RSI={row.get('RSI',np.nan):.1f}  │  Vol Ratio={row.get('Vol_Ratio',np.nan):.2f}x  │  ATR={row.get('ATR_Pct',np.nan):.2f}%

  💰 基本面數據：
     P/E={fund.get('PE',np.nan):.1f}  │  P/B={fund.get('PB',np.nan):.2f}  │  ROE={fund.get('ROE',np.nan):.1f}%
     負債比={fund.get('DebtRatio',np.nan):.1f}  │  股息率={fund.get('DivYield',np.nan)*100:.2f}%

  🤖 機器學習預測：
     上漲概率={ml_r.get('prob_up',np.nan):.1f}%  │  模型準確率={ml_r.get('accuracy',np.nan):.1%}  │  AUC={ml_r.get('auc',np.nan):.3f}

  📈 回測結果：
     總回報={bt_r.get('total_return',np.nan):.1f}%  │  最大回撤={bt_r.get('max_drawdown',np.nan):.1f}%
     勝率={bt_r.get('win_rate',np.nan):.1f}%  │  夏普比率={bt_r.get('sharpe',np.nan):.2f}  │  交易次數={bt_r.get('n_trades',0)}
"""
        report_lines.append(detail)
        print(detail)

        # 情緒詳情
        print_sentiment_detail(ticker, sent)
        sent_detail = (
            f"\n  📰 新聞情緒：{sent.get('avg_sentiment',0):+.4f}  "
            f"({sent.get('sentiment_label','N/A')})  "
            f"共 {sent.get('n_news',0)} 篇"
        )
        if sent.get("sentiment_alert"):
            sent_detail += f"\n     🚨 {sent.get('alert_message','')}"
        report_lines.append(sent_detail)

        # 警告列表
        warnings = row.get("warnings", [])
        if warnings:
            warn_lines = "\n  ⚠️  警告：\n" + "\n".join(f"     - {w}" for w in warnings)
            report_lines.append(warn_lines)
            print(warn_lines)

        # 生成圖表
        if CONFIG["SAVE_CHARTS"] and ticker in data_store:
            chart_path = plot_stock_chart(
                ticker,
                data_store[ticker]["price"],
                ml_r,
                bt_r,
                sent,
                output_dir,
            )
            if chart_path:
                print(f"  📷 圖表已儲存：{chart_path}")
                report_lines.append(f"  📷 圖表：{chart_path}")

    # ---- 情緒分析總覽 ----
    sentiment_summary = f"\n{'='*60}\n  情緒分析總覽\n{'='*60}"
    report_lines.append(sentiment_summary)
    print(sentiment_summary)

    for ticker, sent in sentiment_store.items():
        avg_s  = sent.get("avg_sentiment", 0)
        label  = sent.get("sentiment_label", "中性")
        n_news = sent.get("n_news", 0)
        alert  = "🚨 [極度負面警告]" if sent.get("sentiment_alert") else ""

        line = (
            f"  {ticker:<10}  情緒分數：{avg_s:+.4f}  "
            f"({label})  新聞數：{n_news}  {alert}"
        )
        print(line)
        report_lines.append(line)

    # ---- 儲存報告文字 ----
    report_path = os.path.join(output_dir, "stock_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print(f"\n✅ 報告已儲存：{report_path}")
    return report_path


# ============================================================
#  主執行流程
# ============================================================

def main():
    """主函數：依序執行所有模塊"""
    print("\n" + "🚀"*30)
    print("  香港／美國股票選股、預測與情緒分析系統 v2.0")
    print("🚀"*30 + "\n")

    start_time = time.time()

    # 模塊 1：數據抓取
    data_store = load_all_data(CONFIG["TICKERS"])
    if not data_store:
        print("❌ 無法取得任何股票數據，程序終止。")
        return

    # 模塊 2：技術指標計算
    data_store = add_indicators_to_store(data_store)

    # 模塊 3：選股篩選
    screen_df = run_screener(data_store)

    # 模塊 4：機器學習預測
    ml_results = run_ml_predictions(data_store)

    # 模塊 5：回測
    bt_results = run_all_backtests(data_store)

    # 模塊 7：新聞情緒分析
    sentiment_store = run_sentiment_analysis(CONFIG["TICKERS"])

    # 合併情緒分數至選股結果
    screen_df = merge_sentiment_scores(screen_df, sentiment_store)

    # 模塊 6：報告輸出
    report_path = generate_report(
        screen_df, ml_results, bt_results,
        sentiment_store, data_store,
        CONFIG["OUTPUT_DIR"],
    )

    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"✅ 全部分析完成！耗時：{elapsed:.1f} 秒")
    print(f"📄 報告位置：{report_path}")
    print(f"📁 圖表目錄：{CONFIG['OUTPUT_DIR']}")
    print("="*60)

    return {
        "screen_df"      : screen_df,
        "ml_results"     : ml_results,
        "bt_results"     : bt_results,
        "sentiment_store": sentiment_store,
        "data_store"     : data_store,
    }


# ============================================================
#  程序入口
# ============================================================
if __name__ == "__main__":
    results = main()


# ============================================================
#  ── 如何使用 ──
# ============================================================
"""
【快速開始】

1. 安裝依賴庫（Google Colab 首次運行）：
   取消第 17-19 行的 !pip install 指令

2. 修改 CONFIG 區域的股票列表：
   CONFIG["TICKERS"] = ["0700.HK", "AAPL", ...]
   港股格式：四位數字 + .HK（如 0700.HK）
   美股格式：直接輸入代碼（如 AAPL）

3. （可選）加入 NewsAPI Key 以取得更多新聞：
   前往 https://newsapi.org 免費申請
   填入 CONFIG["NEWS_API_KEY"] = "你的Key"
   若留空，系統會自動改用免費 RSS Feed

4. 執行主函數：
   results = main()

5. 查看報告：
   - 文字報告：./stock_reports/stock_report.txt
   - 圖表：./stock_reports/TICKER_chart.png

【情緒分析說明】
   分數範圍：-1（極度負面）至 +1（極度正面）
   觸發警告門檻：CONFIG["SENTIMENT_ALERT_THRESHOLD"] = -0.3
   情緒分數在總評分中的權重：CONFIG["SENTIMENT_WEIGHT"] = 0.15

【反面論點（必讀）】
   ❌ 量化模型無法預測黑天鵝事件
   ❌ 新聞情緒分析對中文內容準確率較低
   ❌ 回測結果存在過度擬合風險
   ❌ yfinance 數據可能存在誤差，請用正式數據源核實
   ❌ 機器學習模型在市場制度突變時會失效
   ❌ 情緒分析僅反映英文媒體報道，港股中文輿論未能完全覆蓋

【依賴庫版本建議】
   yfinance >= 0.2.28
   pandas >= 1.5.0
   ta >= 0.10.2
   scikit-learn >= 1.2.0
   vectorbt >= 0.25.0
   vaderSentiment >= 3.3.2
   textblob >= 0.17.0
   feedparser >= 6.0.0
"""
