import os
import joblib
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime

# Import official Alpaca Trading SDK modules
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

# =========================================================================
# 1. GLOBAL CONFIGURATION & CREDENTIALS
# =========================================================================
# Replace these strings with the API keys generated from your Alpaca Paper Dashboard
ALPACA_API_KEY = "YOUR_PAPER_API_KEY_HERE"
ALPACA_SECRET_KEY = "YOUR_PAPER_SECRET_KEY_HERE"

TICKER = "AAPL"
CONFIDENCE_THRESHOLD = 0.45
MODEL_PATH = "stock_model.pkl"

# Initialize the Alpaca trading client explicitly pointing to the Paper Environment
trading_client = TradingClient(ALPACA_API_KEY, ALPACA_SECRET_KEY, paper=True)

# =========================================================================
# 2. LIVE INDICATOR PIPELINE
# =========================================================================
def extract_live_features(ticker):
    """
    Downloads raw market ticks and builds indicators matching training features.
    Fetches a 3-month lookback window to calculate rolling windows reliably.
    """
    print(f"📥 Pulling live market snapshot for {ticker} via yfinance...")
    raw_data = yf.download(ticker, period="3mo", interval="1d")
    
    if raw_data.empty:
        raise ValueError(f"CRITICAL: Failed to download recent market data for {ticker}.")
        
    df = raw_data.copy()
    
    # --- CALCULATING INDICATOR MATRICES (MUST MATCH TRAINING SCHEMA) ---
    df['Return'] = df['Close'].pct_change()
    df['SMA_10'] = df['Close'].rolling(window=10).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    
    # Calculate RSI-14
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / (loss + 1e-9)
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # Drop rows without complete indicators and isolate the absolute latest row
    clean_df = df[['Return', 'SMA_10', 'SMA_50', 'RSI']].dropna()
    
    if clean_df.empty:
        raise ValueError("CRITICAL: Indicators failed to compile due to insufficient lookback data.")
        
    live_features_row = clean_df.iloc[[-1]]
    
    print(f"📅 Features extracted for index date: {live_features_row.index[0].strftime('%Y-%m-%d')}")
    return live_features_row

# =========================================================================
# 3. POSITION SYSTEM & DEMO TRANSACTION MANAGER
# =========================================================================
def manage_demo_portfolio(signal_class):
    """
    Queries account parameters and transmits asset rebalancing requests to Alpaca.
    Target: 2 = BUY/LONG, 0 = SELL/LIQUIDATE, 1 = HOLD/NEUTRAL
    """
    # Grab active account asset details
    account = trading_client.get_account()
    cash = float(account.cash)
    portfolio_value = float(account.portfolio_value)
    
    print(f"💰 Account Balance Profile -> Cash: ${cash:.2f} | Total Value: ${portfolio_value:.2f}")
    
    # Fetch active open inventory for our target asset
    try:
        position = trading_client.get_open_position_by_symbol(TICKER)
        current_qty = float(position.qty)
        print(f"📦 Inventory Matrix -> Currently holding {current_qty} shares of {TICKER}.")
    except Exception:
        current_qty = 0.0
        print(f" Neutral footprint: No open inventory positions found for {TICKER}.")

    # --- EXECUTE LONG OPERATION (SIGNAL = 2) ---
    if signal_class == 2:
        if current_qty == 0:
            # Sizing logic: Allocate 10% of remaining account cash to this trade
            latest_price = yf.Ticker(TICKER).history(period="1d")['Close'].iloc[-1]
            shares_to_buy = int((cash * 0.10) / latest_price)
            
            if shares_to_buy > 0:
                print(f"🚀 ML Signal: BUY. Routing market order for {shares_to_buy} shares.")
                buy_order = MarketOrderRequest(
                    symbol=TICKER,
                    qty=shares_to_buy,
                    side=OrderSide.BUY,
                    time_in_force=TimeInForce.DAY
                )
                trading_client.submit_order(order_data=buy_order)
            else:
                print("⚠️ Insufficient available cash reserves to execute minimum fraction allocation.")
        else:
            print(" Staying long: Model suggests bullish momentum, position already established.")

    # --- EXECUTE SELL/LIQUIDATE OPERATION (SIGNAL = 0) ---
    elif signal_class == 0:
        if current_qty > 0:
            print(f"🛑 ML Signal: SELL. Transmitting liquidation notice for all {current_qty} shares.")
            sell_order = MarketOrderRequest(
                symbol=TICKER,
                qty=current_qty,
                side=OrderSide.SELL,
                time_in_force=TimeInForce.DAY
            )
            trading_client.submit_order(order_data=sell_order)
        else:
            print(" Model suggests bearish trend, but account holding is already flat.")

    # --- NEUTRAL EXECUTION STATE (SIGNAL = 1) ---
    else:
        print(" Neutral stance sustained: No transaction modifications requested.")

# =========================================================================
# 4. RUN ORCHESTRATION LAYER
# =========================================================================
if __name__ == "__main__":
    print(f"\n================ [STARTING LIVE DEMO ENGINE FOR {TICKER}] ================")
    
    # 1. Load the compiled ML serial parameters
    try:
        model = joblib.load(MODEL_PATH)
        print(f"🧠 Model core successfully restored from file path '{MODEL_PATH}'")
    except FileNotFoundError:
        print(f"❌ Initialization Fault: '{MODEL_PATH}' missing from root. Run your pipeline training script first.")
        exit()
        
    # 2. Extract operational technical indicators
    try:
        X_live = extract_live_features(TICKER)
    except Exception as error_msg:
        print(f"❌ Engineering Execution Error: {error_msg}")
        exit()
        
    # 3. Calculate inference distributions
    probabilities = model.predict_proba(X_live)[0]
    prob_sell, prob_hold, prob_buy = probabilities[0], probabilities[1], probabilities[2]
    print(f"📊 Class Probabilities -> Sell [0]: {prob_sell:.1%}, Hold [1]: {prob_hold:.1%}, Buy [2]: {prob_buy:.1%}")
    
    # 4. Impose custom confidence filter barrier
    if prob_buy > CONFIDENCE_THRESHOLD and prob_buy > prob_sell:
        active_action = 2
    elif prob_sell > CONFIDENCE_THRESHOLD and prob_sell > prob_buy:
        active_action = 0
    else:
        active_action = 1
        
    # 5. Direct Alpaca endpoint allocation
    manage_demo_portfolio(active_action)
    print("================== [CYCLE EXECUTION CONCLUDED] ==================\n")