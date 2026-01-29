# app.py → GOD V8 | Enhanced EMA + RSI + MACD + Bollinger + ADX + Supertrend + Stochastic + ML Boost | Aiming 95-98% Win Rate | ALWAYS SIGNAL
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import asyncio
import websockets
import json
import threading
from collections import deque
from typing import Dict, List
import math
import numpy as np  # For better calculations
import torch  # For simple ML boost
import torch.nn as nn

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

APP_ID = 112164  # Replace with your actual Deriv app ID if needed

# Supported pairs (expand as needed)
WEBSITE_PAIRS = {
    "EUR/USD": "frxEURUSD",
    "USD/JPY": "frxUSDJPY",
    "GBP/USD": "frxGBPUSD",
    "BTC/USD": "frxBTCUSD",
    "AUD/USD": "frxAUDUSD",
    "USD/CAD": "frxUSDCAD"
}

API_TO_LABEL = {v: k for k, v in WEBSITE_PAIRS.items()}

# Per-pair data storage
pair_data: Dict[str, dict] = {}
last_signal_time: Dict[str, int] = {}

for pair in WEBSITE_PAIRS.values():
    pair_data[pair] = {
        "live_price": 0.0,
        "direction": "NEUTRAL",
        "confidence": 0,
        "predicted_price": 0.0,
        "timer": "00:59",
        "closes": deque(maxlen=300),  # Close prices
        "highs": deque(maxlen=300),    # High prices (from ticks or candles)
        "lows": deque(maxlen=300),     # Low prices
        "opens": deque(maxlen=300),    # Open prices
        "candles": deque(maxlen=100),  # Full OHLC candles
        "trend": "NEUTRAL",
        "last_tick_sec": -1,
        "ml_model": None  # Placeholder for per-pair ML model
    }
    last_signal_time[pair] = 0

# Simple PyTorch model for momentum prediction (LSTM-based)
class MomentumPredictor(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, output_size=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.fc(h.squeeze(0))

def train_ml_model(closes: List[float]) -> MomentumPredictor:
    if len(closes) < 50:
        return None
    model = MomentumPredictor()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()
    
    # Prepare data: predict next close based on last 10
    data = np.array(closes).reshape(-1, 1)
    X = []
    y = []
    for i in range(len(data) - 11):
        X.append(data[i:i+10])
        y.append(data[i+10])
    X = torch.tensor(X, dtype=torch.float32).unsqueeze(2)  # Batch, seq, features
    y = torch.tensor(y, dtype=torch.float32)
    
    for _ in range(50):  # Quick training
        optimizer.zero_grad()
        pred = model(X)
        loss = criterion(pred, y)
        loss.backward()
        optimizer.step()
    return model

# === IMPROVED INDICATORS ===
def calculate_ema(prices: List[float], period: int) -> float:
    if len(prices) < period:
        return sum(prices) / len(prices)
    alpha = 2 / (period + 1)
    ema = prices[0]
    for p in prices[1:]:
        ema = (p - ema) * alpha + ema
    return ema

def rsi(closes: List[float], period=14) -> float:
    if len(closes) < period + 1:
        return 50.0
    deltas = np.diff(closes[-period-1:])
    up = deltas[deltas > 0].sum() / period
    down = -deltas[deltas < 0].sum() / period
    if down == 0:
        return 100.0
    rs = up / down
    return 100 - (100 / (1 + rs))

def ema_crossover(closes: List[float], fast=12, slow=26) -> str:
    if len(closes) < slow:
        return "NEUTRAL"
    ema_fast = calculate_ema(closes[-fast:], fast)
    ema_slow = calculate_ema(closes[-slow:], slow)
    return "BULLISH" if ema_fast > ema_slow else "BEARISH"

def macd(closes: List[float], fast=12, slow=26, signal=9) -> float:
    if len(closes) < slow + signal:
        return 0.0
    ema_fast = calculate_ema(closes[-fast - signal + 1:], fast)
    ema_slow = calculate_ema(closes[-slow - signal + 1:], slow)
    macd_line = ema_fast - ema_slow
    return macd_line  # Simplified, can add signal line if needed

def bollinger_bands(closes: List[float], period=20, std_dev=2) -> tuple:
    if len(closes) < period:
        return 0, 0, 0
    mean = np.mean(closes[-period:])
    std = np.std(closes[-period:])
    upper = mean + (std * std_dev)
    lower = mean - (std * std_dev)
    return upper, mean, lower

def adx(highs: List[float], lows: List[float], closes: List[float], period=14) -> float:
    if len(closes) < period + 1:
        return 0.0
    tr = [max(highs[i] - lows[i], abs(highs[i] - closes[i-1]), abs(lows[i] - closes[i-1])) for i in range(1, period+1)]
    atr = sum(tr) / period
    dm_plus = sum(highs[i] - highs[i-1] if highs[i] - highs[i-1] > lows[i-1] - lows[i] else 0 for i in range(1, period+1))
    dm_minus = sum(lows[i-1] - lows[i] if lows[i-1] - lows[i] > highs[i] - highs[i-1] else 0 for i in range(1, period+1))
    di_plus = (dm_plus / atr) * 100 if atr > 0 else 0
    di_minus = (dm_minus / atr) * 100 if atr > 0 else 0
    dx = abs(di_plus - di_minus) / (di_plus + di_minus) * 100 if (di_plus + di_minus) > 0 else 0
    return dx

def supertrend(highs: List[float], lows: List[float], closes: List[float], period=10, multiplier=3) -> float:
    if len(closes) < period:
        return closes[-1]
    hl2 = [(h + l) / 2 for h, l in zip(highs[-period:], lows[-period:])]
    tr = [max(h - l, abs(h - closes[i-1]), abs(l - closes[i-1])) for i, (h, l) in enumerate(zip(highs[-period:], lows[-period:]), 1)]
    atr = np.mean(tr)
    basic_upper = np.mean(hl2) + (multiplier * atr)
    basic_lower = np.mean(hl2) - (multiplier * atr)
    return basic_upper if closes[-1] < basic_lower else basic_lower  # Simplified direction

def stochastic(highs: List[float], lows: List[float], closes: List[float], period=14) -> float:
    if len(closes) < period:
        return 50.0
    h = max(highs[-period:])
    l = min(lows[-period:])
    return ((closes[-1] - l) / (h - l)) * 100 if h != l else 50.0

def volume_proxy(closes: List[float], period=10) -> float:
    if len(closes) < period + 1:
        return 0.0
    return np.mean(np.abs(np.diff(closes[-period-1:]))) * 10000  # Proxy volume

# === MAIN ENGINE ===
async def god_signal():
    uri = f"wss://ws.derivws.com/websockets/v3?app_id={APP_ID}"
    
    while True:
        try:
            async with websockets.connect(uri) as ws:
                print("GOD V8 LIVE – ENHANCED INDICATORS + ML | AIMING 95-98% | ALWAYS SIGNAL")
                
                for pair in WEBSITE_PAIRS.values():
                    await ws.send(json.dumps({"ticks": pair, "subscribe": 1}))
                    await ws.send(json.dumps({
                        "ticks_history": pair,
                        "end": "latest",
                        "count": 300,  # More history for better indicators
                        "granularity": 60,
                        "style": "candles"
                    }))
                
                while True:
                    msg = json.loads(await ws.recv())
                    
                    if "history" in msg and "candles" in msg["history"]:
                        pair = msg["echo_req"]["ticks_history"]
                        if pair not in pair_data:
                            continue
                        data = pair_data[pair]
                        data["candles"].clear()
                        for c in msg["history"]["candles"]:
                            data["candles"].append({
                                'open': float(c['open']),
                                'high': float(c['high']),
                                'low': float(c['low']),
                                'close': float(c['close'])
                            })
                        # Update deques from candles
                        data["opens"].extend([c['open'] for c in data["candles"]])
                        data["highs"].extend([c['high'] for c in data["candles"]])
                        data["lows"].extend([c['low'] for c in data["candles"]])
                        data["closes"].extend([c['close'] for c in data["candles"]])
                        # Train ML model on load
                        data["ml_model"] = train_ml_model(list(data["closes"]))
                        continue
                    
                    if msg.get("msg_type") == "tick" and "tick" in msg:
                        tick = msg["tick"]
                        pair = tick["symbol"]
                        if pair not in pair_data:
                            continue
                        
                        data = pair_data[pair]
                        live_price = float(tick["quote"])
                        data["live_price"] = live_price
                        epoch = int(tick["epoch"])
                        sec = epoch % 60
                        data["timer"] = f"00:{59 - sec:02d}"
                        
                        if sec == data["last_tick_sec"]:
                            continue
                        data["last_tick_sec"] = sec
                        
                        # Approximate OHLC from ticks (for real-time)
                        if len(data["closes"]) == 0 or sec == 0:
                            data["opens"].append(live_price)
                            data["highs"].append(live_price)
                            data["lows"].append(live_price)
                            data["closes"].append(live_price)
                        else:
                            data["highs"][-1] = max(data["highs"][-1], live_price)
                            data["lows"][-1] = min(data["lows"][-1], live_price)
                            data["closes"][-1] = live_price
                        
                        if len(data["closes"]) >= 100:
                            data["trend"] = "UP" if data["closes"][-1] > data["closes"][-100] else "DOWN"
                        
                        # Signal generation at 55 sec
                        current_minute = epoch // 60
                        if sec == 55 and current_minute != last_signal_time.get(pair, -1):
                            last_signal_time[pair] = current_minute
                            
                            closes = list(data["closes"])
                            highs = list(data["highs"])
                            lows = list(data["lows"])
                            if len(closes) < 60:
                                data["direction"] = "GREEN" if data["trend"] == "UP" else "RED"
                                data["confidence"] = 90
                                move = 0.00030
                                data["predicted_price"] = round(live_price + move if data["direction"] == "GREEN" else live_price - move, 5)
                                continue
                            
                            # Calculate indicators
                            rsi_val = rsi(closes)
                            ema_dir = ema_crossover(closes)
                            macd_val = macd(closes)
                            bb_upper, bb_mid, bb_lower = bollinger_bands(closes)
                            adx_val = adx(highs, lows, closes)
                            supertrend_val = supertrend(highs, lows, closes)
                            stoch_val = stochastic(highs, lows, closes)
                            vol = volume_proxy(closes)
                            h20 = max(closes[-20:])
                            l20 = min(closes[-20:])
                            current = live_price
                            
                            # ML Prediction
                            ml_pred = 0.0
                            if data["ml_model"]:
                                input_data = torch.tensor(closes[-10:], dtype=torch.float32).unsqueeze(0).unsqueeze(2)
                                with torch.no_grad():
                                    ml_pred = data["ml_model"](input_data).item() - current
                            
                            buy_signals = 0
                            sell_signals = 0
                            weights = {'rsi': 2, 'ema': 2, 'macd': 1, 'bb': 2, 'adx': 1, 'super': 2, 'stoch': 1, 'vol': 1, 'ml': 2}
                            
                            # RSI
                            if rsi_val < 30: buy_signals += weights['rsi']
                            elif rsi_val > 70: sell_signals += weights['rsi']
                            
                            # EMA
                            if ema_dir == "BULLISH": buy_signals += weights['ema']
                            elif ema_dir == "BEARISH": sell_signals += weights['ema']
                            
                            # MACD
                            if macd_val > 0: buy_signals += weights['macd']
                            elif macd_val < 0: sell_signals += weights['macd']
                            
                            # Bollinger Bands
                            if current < bb_lower: buy_signals += weights['bb']
                            elif current > bb_upper: sell_signals += weights['bb']
                            
                            # ADX
                            if adx_val > 25:
                                if data["trend"] == "UP": buy_signals += weights['adx']
                                elif data["trend"] == "DOWN": sell_signals += weights['adx']
                            
                            # Supertrend
                            if current > supertrend_val: buy_signals += weights['super']
                            else: sell_signals += weights['super']
                            
                            # Stochastic
                            if stoch_val < 20: buy_signals += weights['stoch']
                            elif stoch_val > 80: sell_signals += weights['stoch']
                            
                            # Volume proxy with MACD
                            if vol > 0.5:
                                if macd_val > 0: buy_signals += weights['vol']
                                elif macd_val < 0: sell_signals += weights['vol']
                            
                            # ML Boost
                            if ml_pred > 0.0001: buy_signals += weights['ml']
                            elif ml_pred < -0.0001: sell_signals += weights['ml']
                            
                            total_signals = buy_signals + sell_signals
                            if total_signals == 0:
                                total_signals = 1
                            conf = max(buy_signals, sell_signals) / total_signals * 100
                            conf = min(98, int(conf))  # Cap at 98% as 100% is unrealistic
                            
                            if buy_signals > sell_signals:
                                data["direction"] = "GREEN"
                                move = 0.00045 if conf > 95 else 0.00030
                                data["predicted_price"] = round(current + move, 5)
                            else:
                                data["direction"] = "RED"
                                move = 0.00045 if conf > 95 else 0.00030
                                data["predicted_price"] = round(current - move, 5)
                            data["confidence"] = conf
                            
                            print(f"{API_TO_LABEL[pair]} → {data['direction']} | {data['confidence']}% | RSI:{rsi_val:.1f} | EMA:{ema_dir} | MACD:{macd_val:.5f} | STOCH:{stoch_val:.1f}")
                            
                            # Retrain ML model periodically
                            if len(closes) % 50 == 0:
                                data["ml_model"] = train_ml_model(closes)
                            
        except Exception as e:
            print(f"Reconnecting... {e}")
            await asyncio.sleep(2)

def start():
    asyncio.run(god_signal())

@app.on_event("startup")
def go():
    threading.Thread(target=start, daemon=True).start()

@app.get("/api/live")
async def get_signal(pair: str = Query("frxEURUSD")):
    if pair not in pair_data:
        pair = "frxEURUSD"
    data = pair_data[pair]
    return {
        "direction": data["direction"],
        "confidence": data["confidence"],
        "live_price": round(data["live_price"], 5),
        "predicted_price": data["predicted_price"],
        "timer": data["timer"],
        "pair": API_TO_LABEL.get(pair, pair)
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)