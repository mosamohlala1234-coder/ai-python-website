import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(page_title="AI Trading Signal App", layout="wide")
st.title("📈 AI Trading Signal App")

days = st.slider("Days to simulate", 50, 500, 200)
seed = st.number_input("Random Seed", 0, 1000, 42)

if st.button("Run Backtest"):
    np.random.seed(seed)
    dates = pd.date_range(start="2023-01-01", periods=days, freq="D")
    returns = np.random.normal(loc=0.001, scale=0.02, size=days)
    price_path = 100 * np.exp(np.cumsum(returns))
    df = pd.DataFrame({'Date': dates, 'Close': price_path}).set_index('Date')

    df['SMA_10'] = df['Close'].rolling(window=10).mean()
    df['SMA_30'] = df['Close'].rolling(window=30).mean()
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))

    df['Signal'] = 0
    buy_condition = (df['SMA_10'] > df['SMA_30']) & (df['RSI'] < 70)
    sell_condition = (df['SMA_10'] < df['SMA_30']) | (df['RSI'] > 70)
    df.loc[buy_condition, 'Signal'] = 1
    df.loc[sell_condition, 'Signal'] = -1
    df['Position'] = df['Signal'].replace(to_replace=0).ffill().fillna(0) # FIXED LINE
    df['Trades'] = df['Position'].diff()

    df['Market_Return'] = df['Close'].pct_change()
    df['Strategy_Return'] = df['Market_Return'] * df['Position'].shift(1)
    df['Cum_Market'] = (1 + df['Market_Return']).cumprod()
    df['Cum_Strategy'] = (1 + df['Strategy_Return']).cumprod()

    st.metric("Current Price", f"${df['Close'].iloc[-1]:.2f}")
    st.metric("Strategy Return", f"{(df['Cum_Strategy'].iloc[-1] - 1) * 100:.2f}%")

    fig, ax = plt.subplots()
    ax.plot(df.index, df['Cum_Market'], label='Buy & Hold')
    ax.plot(df.index, df['Cum_Strategy'], label='Strategy')
    ax.legend()
    st.pyplot(fig)