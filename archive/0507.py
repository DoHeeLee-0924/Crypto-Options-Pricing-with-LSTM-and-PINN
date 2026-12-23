import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# === 환산 함수 정의 ===
def convert_payoff_to_coin_unit(payoffs, underlying_price, symbol, r, dt, steps):
    """BTC 또는 ETH 기준 가격 단위로 환산"""
    if symbol.startswith('BTC'):
        unit = 'BTC'
    elif symbol.startswith('ETH'):
        unit = 'ETH'
    else:
        raise ValueError(f"Unknown asset type in symbol: {symbol}")

    discounted_payoffs = np.exp(-r * (steps * dt)) * (payoffs / underlying_price)
    avg_price_in_coin = np.mean(discounted_payoffs)

    return avg_price_in_coin, unit

# === 데이터 로드 및 전처리 ===
df = pd.read_csv("option_data_2021.csv")
df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
df['expiration'] = pd.to_datetime(df['expiration'], errors='coerce')
df = df.dropna(subset=['timestamp', 'expiration'])
df = df.sort_values(by=['symbol', 'timestamp'])

# === 분석할 symbol 설정 ===
# target_symbol = 'ETH-23APR21-2500-C'
# target_symbol = 'BTC-3SEP21-54000-C'
target_symbol = 'BTC-31DEC21-52000-C'
# target_symbol = 'BTC-5NOV21-40000-C'
# target_symbol = 'BTC-25MAR22-18000-C'
strike_price = int(target_symbol.split('-')[2])
r = 0.0165
dt = 1 / 365
n_simulations = 10000

df_symbol = df[df['symbol'] == target_symbol].copy().sort_values(by='timestamp').reset_index(drop=True)

underlying_prices = df_symbol['underlying_price'].values
iv_series = df_symbol['mark_iv'].values * 0.011
timestamps = df_symbol['timestamp'].values
expiration = df_symbol['expiration'].values[0]
mark_prices = df_symbol['mark_price'].values
price_len = len(underlying_prices)

# === 시뮬레이션 ===
simulated_mark_prices = []

for start_idx in range(price_len):
    start_price = underlying_prices[start_idx]
    start_iv = iv_series[start_idx]
    start_time = timestamps[start_idx]

    if np.isnan(start_price) or np.isnan(start_iv):
        simulated_mark_prices.append(np.nan)
        continue

    remaining_steps = price_len - start_idx
    if remaining_steps <= 1:
        simulated_mark_prices.append(np.nan)
        continue

    paths = np.zeros((n_simulations, remaining_steps))
    paths[:, 0] = start_price

    for i in range(n_simulations):
        for j in range(1, remaining_steps):
            vol = iv_series[start_idx + j - 1]
            dW = np.random.randn()
            paths[i, j] = paths[i, j - 1] * np.exp((r - 0.5 * vol**2) * dt + vol * np.sqrt(dt) * dW)

    final_prices = paths[:, -1]
    payoffs = np.maximum(final_prices - strike_price, 0)

    # 자동 단위 환산 적용
    avg_price, unit = convert_payoff_to_coin_unit(payoffs, start_price, target_symbol, r, dt, remaining_steps)
    simulated_mark_prices.append(avg_price)

# === 결과 비교 ===
comparison_df = pd.DataFrame({
    'timestamp': timestamps,
    'mark_price': mark_prices,
    'simulated_mark_price': simulated_mark_prices,
    'mark_iv' : iv_series
})
comparison_df['error'] = comparison_df['mark_price'] - comparison_df['simulated_mark_price']

valid_df = comparison_df.dropna()


print(f"Symbol: {target_symbol}")
print(f"단위: {unit}")

# === 시각화 ===
plt.figure(figsize=(12, 6))
plt.plot(comparison_df['timestamp'], comparison_df['mark_price'], label='Actual mark_price', color='blue')
plt.plot(comparison_df['timestamp'], comparison_df['simulated_mark_price'], label='Simulated mark_price', color='orange', linestyle='--')
# plt.plot(comparison_df['timestamp'], comparison_df['mark_iv'], label='mark_iv', color='red', linestyle='--')
plt.title(f"{target_symbol} - Mark Price vs Simulated ({unit})")
plt.xlabel("Date")
plt.ylabel(f"Mark Price ({unit})")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

from IPython.display import display

# 보기 좋게 정리
display_df = comparison_df[['timestamp', 'mark_price', 'simulated_mark_price', 'error']].dropna().reset_index(drop=True)
display(display_df)

