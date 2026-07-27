import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Configuration parameters
days = 200
seed = 42

# 1. Generate Data
np.random.seed(seed)
dates = pd.date_range(start="2023-01-01", periods=days, freq="D")
returns = np.random.normal(loc=0.001, scale=0.02, size=days)
price_path = 100 * np.exp(np.cumsum(returns))
df = pd.DataFrame({'Date': dates, 'Close': price_path}).set_index('Date')

# 2. Indicators
df['SMA_10'] = df['Close'].rolling(window=10).mean()
df['SMA_30'] = df['Close'].rolling(window=30).mean()

delta = df['Close'].diff()
gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
rs = gain / loss
df['RSI'] = 100 - (100 / (1 + rs))

# 3. Signals
df['Signal'] = 0
buy_condition = (df['SMA_10'] > df['SMA_30']) & (df['RSI'] < 70)
sell_condition = (df['SMA_10'] < df['SMA_30']) | (df['RSI'] > 70)

df.loc[buy_condition, 'Signal'] = 1
df.loc[sell_condition, 'Signal'] = -1

# Modern Pandas forward fill logic
df['Position'] = df['Signal'].replace(0, np.nan).ffill().fillna(0)
df['Trades'] = df['Position'].diff()

# 4. Backtest
df['Market_Return'] = df['Close'].pct_change()
df['Strategy_Return'] = df['Market_Return'] * df['Position'].shift(1)
df['Cum_Market'] = (1 + df['Market_Return']).cumprod()
df['Cum_Strategy'] = (1 + df['Strategy_Return']).cumprod()

# 5. Output Metrics
latest_signal = "BUY" if df['Position'].iloc[-1] == 1 else "SELL/CASH"
market_perf = (df['Cum_Market'].iloc[-1] - 1) * 100
strategy_perf = (df['Cum_Strategy'].iloc[-1] - 1) * 100

print("=" * 45)
print("           AI TRADING SIGNAL REPORT           ")
print("=" * 45)
print(f"Current Price    : ${df['Close'].iloc[-1]:.2f}")
print(f"Current RSI      : {df['RSI'].iloc[-1]:.2f}")
print(f"Latest Signal    : {latest_signal}")
print("-" * 45)
print(f"Buy & Hold Return: {market_perf:.2f}%")
print(f"Strategy Return  : {strategy_perf:.2f}%")
print("=" * 45)

# 6. Visualization
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

# Price & Trade Signals
ax1.plot(df.index, df['Close'], label='Price', color='black', alpha=0.6)
ax1.plot(df.index, df['SMA_10'], label='10-Day SMA', linestyle='--')
ax1.plot(df.index, df['SMA_30'], label='30-Day SMA', linestyle='--')

# Filter buys (trade > 0) and sells (trade < 0)
buy_signals = df[df['Trades'] > 0]
sell_signals = df[df['Trades'] < 0]

ax1.plot(buy_signals.index, buy_signals['Close'], '^', markersize=9, color='green', label='BUY Signal')
ax1.plot(sell_signals.index, sell_signals['Close'], 'v', markersize=9, color='red', label='SELL Signal')
ax1.legend(loc='upper left')
ax1.set_title('Price, Indicators & Trade Entries')
ax1.grid(True, alpha=0.3)

# RSI
ax2.plot(df.index, df['RSI'], color='purple', label='RSI (14)')
ax2.axhline(70, color='red', linestyle=':', label='Overbought (70)')
ax2.axhline(30, color='green', linestyle=':', label='Oversold (30)')
ax2.set_title('RSI Indicator')
ax2.legend(loc='upper left')
ax2.grid(True, alpha=0.3)

# Performance Benchmark
ax3.plot(df.index, df['Cum_Market'], label='Buy & Hold Benchmark', color='gray')
ax3.plot(df.index, df['Cum_Strategy'], label='Signal Strategy', color='green', linewidth=2)
ax3.set_title('Cumulative Returns')
ax3.legend(loc='upper left')
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()