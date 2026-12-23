import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ===== 환산 함수 (요청대로 그대로 유지) =====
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

# ===== 재현성(선택) =====
rng = np.random.default_rng(42)

# ===== 1) 데이터 로드 & 시간 전처리 =====
df = pd.read_csv("option_data_2021.csv")
# tz-aware로 통일
df['timestamp']  = pd.to_datetime(df['timestamp'],  utc=True, errors='coerce')
df['expiration'] = pd.to_datetime(df['expiration'], utc=True, errors='coerce')
df = df.dropna(subset=['timestamp','expiration'])

# ===== 2) 심볼 선택 & 필터 =====
target_symbol = 'BTC-25MAR22-18000-C'
strike_price  = int(target_symbol.split('-')[2])

df_symbol = (df[df['symbol']==target_symbol]
             .copy()
             .sort_values('timestamp')
             .reset_index(drop=True))

# 필요한 컬럼 결측 제거
df_symbol = df_symbol.dropna(subset=['underlying_price','mark_price','mark_iv'])

# ===== 3) 스무딩 =====
def smooth3(x):
    x = np.asarray(x, float)
    if len(x) < 3:
        return x
    y = np.convolve(x, np.ones(3)/3, mode='same')
    y[0]  = (x[0] + x[1]) / 2
    y[-1] = (x[-2] + x[-1]) / 2
    return y

# IV 스케일(대부분 %로 들어오니 0~1로 환산; 필요시 iv_scale만 조정)
iv_scale = 0.01
iv_raw = (df_symbol['mark_iv'].astype(float).values * iv_scale)
S_raw  = df_symbol['underlying_price'].astype(float).values

iv_smoothed = smooth3(iv_raw)
S_smoothed  = smooth3(S_raw)

df_symbol['iv_smoothed'] = iv_smoothed
df_symbol['S_smoothed']  = S_smoothed

# ===== 4) 파라미터 =====
r         = 0.0165    # 연 무위험수익률
dt        = 1/365     # 1일 스텝(연 단위)
n_sims    = 1000
max_steps = 365

# 시계열(Series 그대로 두면 시간연산이 편함)
timestamps  = df_symbol['timestamp']
expirations = df_symbol['expiration']

iv_series = df_symbol['iv_smoothed'].values
S_series  = df_symbol['S_smoothed'].values
mark_prices = df_symbol['mark_price'].astype(float).values
N = len(df_symbol)

# ===== 5) Monte Carlo (코인 단위 가격 산출) =====
simulated_mark_prices_coin = []
units_out = None

for start_idx in range(N):
    S0   = S_series[start_idx]
    vol0 = iv_series[start_idx]
    t0   = timestamps.iloc[start_idx]     # pandas.Timestamp
    exp  = expirations.iloc[start_idx]    # pandas.Timestamp

    # 남은 만기(일 단위)
    T_days = (exp - t0) / pd.Timedelta(days=1)

    # 방어 로직
    if np.any(np.isnan([S0, vol0])) or (S0 <= 0) or (vol0 <= 0) or (T_days <= 0):
        simulated_mark_prices_coin.append(np.nan)
        continue

    # 스텝/시간간격
    steps   = int(np.clip(np.ceil(T_days), 1, max_steps))
    dt_eff  = 1/365.0             # 1일 스텝
    T_years = steps * dt_eff      # 환산함수의 steps*dt와 일치

    # step별 변동성 경로 구성(부족하면 마지막 값으로 패딩)
    iv_path = iv_series[start_idx : start_idx + steps]
    if len(iv_path) < steps:
        iv_path = np.concatenate([iv_path, np.full(steps - len(iv_path), iv_path[-1])])

    # ===== GBM 경로 시뮬레이션 =====
    paths = np.zeros((n_sims, steps+1), dtype=float)
    paths[:, 0] = S0

    # 경로별 루프 (필요시 완전 벡터화로 변경 가능)
    for i in range(n_sims):
        S_val = S0
        for j in range(1, steps+1):
            vol_j = iv_path[j-1]
            dW = rng.normal() * np.sqrt(dt_eff)  # ~N(0, dt_eff)
            S_val = S_val * np.exp((r - 0.5*vol_j**2)*dt_eff + vol_j*dW)
            paths[i, j] = S_val

    final_prices = paths[:, -1]
    payoffs = np.maximum(final_prices - strike_price, 0.0)

    # === 코인 단위 환산 (함수 그대로 사용) ===
    avg_price_coin, unit = convert_payoff_to_coin_unit(
        payoffs, underlying_price=S0, symbol=target_symbol, r=r, dt=dt, steps=steps
    )
    simulated_mark_prices_coin.append(avg_price_coin)
    if units_out is None:
        units_out = unit

# ===== 6) 실제 마크프라이스를 '코인 단위'로 처리 =====
# BTC/ETH 심볼은 Deribit 등에서 mark_price가 이미 코인 단위인 경우가 일반적.
if target_symbol.startswith(('BTC','ETH')):
    mark_price_coin = mark_prices  # 그대로 사용
else:
    # 그 외 자산이라면 필요한 경우 USD→코인으로 변환
    mark_price_coin = mark_prices / S_series

comparison_df = pd.DataFrame({
    'timestamp': df_symbol['timestamp'].values,
    'underlying_price': S_series,
    'mark_price_coin': mark_price_coin,
    'simulated_mark_price_coin': simulated_mark_prices_coin,
    'iv_smoothed': iv_series
})
comparison_df['error_coin'] = comparison_df['mark_price_coin'] - comparison_df['simulated_mark_price_coin']
valid_df = comparison_df.dropna().reset_index(drop=True)

print(f"Symbol: {target_symbol}")
print(f"단위: {units_out} (시뮬레이트/실측 모두 코인 단위로 비교)")

# ===== 7) 시각화 =====
plt.figure(figsize=(12,6))
plt.plot(comparison_df['timestamp'], comparison_df['mark_price_coin'], label=f'Actual mark_price ({units_out})')
plt.plot(comparison_df['timestamp'], comparison_df['simulated_mark_price_coin'], '--', label=f'Simulated ({units_out})')
plt.title(f"{target_symbol} - Mark Price vs Simulated ({units_out})")
plt.xlabel("Date")
plt.ylabel(f"Option Price ({units_out})")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ===== 8) 표 확인 =====
from IPython.display import display
display_df = comparison_df[['timestamp','underlying_price','mark_price_coin',
                            'simulated_mark_price_coin','error_coin','iv_smoothed']].dropna().reset_index(drop=True)
display(display_df.head(10))
