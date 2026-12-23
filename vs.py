# compare_rmse_subplot.py
# 목적: 기존 파일(blackscholesmodel.py, balck_scholes_PINN.py)은 건드리지 않고
#       같은 CSV에서 BS(닫힌해) vs PINN-lite/pinn 의 RMSE 비교 + 1x2 서브플롯 생성

import os
# ---- OpenMP 충돌/성능 완화(Windows/Anaconda 환경) ----
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import math
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

# ---- Torch 스레드 제한 ----
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

# ======================
# CLI 인자
# ======================



parser = argparse.ArgumentParser()
parser.add_argument("--csv", type=str, default="option_data_2021.csv", help="CSV path")
# parser.add_argument("--symbol", type=str, default="BTC-31DEC21-52000-C", help="target option symbol")
# parser.add_argument("--symbol", type=str, default="BTC-5NOV21-40000-C", help="target option symbol")
parser.add_argument("--symbol", type=str, default='BTC-3SEP21-54000-C', help="target option symbol")

parser.add_argument("--mode", type=str, choices=["lite","pinn"], default="lite",
                    help="lite: 데이터 손실만 / pinn: teacher+관측점 PDE 잔차 포함")
parser.add_argument("--epochs", type=int, default=120, help="training epochs")
parser.add_argument("--lr", type=float, default=1e-3, help="learning rate")
parser.add_argument("--save", action="store_true", help="save summary CSV and PNG")
args = parser.parse_args()

CSV_PATH      = args.csv
TARGET_SYMBOL = args.symbol
MODE          = args.mode
EPOCHS        = args.epochs
LR            = args.lr
SAVE_OUT      = args.save

R = 0.0165  # annual risk-free rate
np.random.seed(42)
torch.manual_seed(42)

# ======================
# 1) 데이터 로드/정리
# ======================
df = pd.read_csv(CSV_PATH)
df['timestamp']  = pd.to_datetime(df['timestamp'], errors='coerce')
df['expiration'] = pd.to_datetime(df['expiration'], errors='coerce')
df = df.dropna(subset=['timestamp','expiration'])

df_sym = (df[df['symbol']==TARGET_SYMBOL]
          .copy()
          .sort_values('timestamp')
          .reset_index(drop=True))

# 필요한 컬럼 결측 제거
df_sym = df_sym.dropna(subset=['underlying_price','mark_price','mark_iv'])

S = df_sym['underlying_price'].astype(float).values
IV = (df_sym['mark_iv'].astype(float).values)/100.0   # to 0~1
ts = df_sym['timestamp'].values
exp = df_sym['expiration'].values[0]
V_obs = df_sym['mark_price'].astype(float).values     # (Deribit BTC/ETH는 보통 코인단위)
K = float(int(TARGET_SYMBOL.split('-')[2]))

# 잔존만기(년)
exp_sec  = np.datetime64(exp, 's')
time_sec = ts.astype('datetime64[s]')
tau_sec = (exp_sec - time_sec).astype('timedelta64[s]').astype(np.int64)
tau = tau_sec/(365*24*3600)

# 유효 마스크(양수 만기만)
m = (~np.isnan(S)) & (~np.isnan(IV)) & (~np.isnan(V_obs)) & (tau>0)
S, IV, V_obs, tau, ts = S[m], IV[m], V_obs[m], tau[m], ts[m]

if len(V_obs) == 0:
    raise ValueError(f"No valid samples for symbol {TARGET_SYMBOL}.")

# ======================
# 2) BS(닫힌해, 코인단위 C/S) 계산
# ======================
def bs_call_coin_np(S, K, r, tau, sigma):
    S = np.clip(S, 1e-12, None)
    sigma = np.clip(sigma, 1e-12, None)
    tau = np.clip(tau, 1e-12, None)
    sqrt_tau = np.sqrt(tau)
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*tau) / (sigma*sqrt_tau)
    d2 = d1 - sigma*sqrt_tau
    from math import erf
    Nd1 = 0.5*(1.0 + np.vectorize(erf)(d1/np.sqrt(2)))
    Nd2 = 0.5*(1.0 + np.vectorize(erf)(d2/np.sqrt(2)))
    # 코인 단위: C/S
    return Nd1 - (K/S)*np.exp(-r*tau)*Nd2

bs_coin = bs_call_coin_np(S, K, R, tau, IV)
rmse_bs = float(np.sqrt(np.nanmean((V_obs - bs_coin)**2)))

# ======================
# 3) PINN-lite / PINN (빠른 비교용)
#    - lite: 데이터 손실만 (가벼움, 빠름)
#    - pinn: 데이터 + teacher(BS) + 관측점 PDE 잔차
# ======================
device = torch.device('cpu')

# 입력 정규화
S_mean, S_std = S.mean(), S.std() + 1e-8
tau_max = tau.max() + 1e-8

def t_(x): return torch.tensor(x, dtype=torch.float32).view(-1,1)

S_in   = t_((S - S_mean)/S_std).to(device)
tau_in = t_(tau / tau_max).to(device)
V_tar  = t_(V_obs).to(device)
sig_in = t_(IV).to(device)

S_mean_t = torch.tensor(S_mean, dtype=torch.float32, device=device)
S_std_t  = torch.tensor(S_std,  dtype=torch.float32, device=device)
tau_max_t= torch.tensor(tau_max,dtype=torch.float32, device=device)

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 48), nn.SiLU(),
            nn.Linear(48, 48), nn.SiLU(),
            nn.Linear(48, 1)
        )
    def forward(self, a, b):
        return self.net(torch.cat([a,b], dim=1))

model = MLP().to(device)
opt = torch.optim.Adam(model.parameters(), lr=LR)

# teacher(BS, coin-unit)
def bs_call_coin_torch(S, K, r, tau, sigma):
    S = torch.clamp(S, 1e-8); sigma = torch.clamp(sigma, 1e-8); tau = torch.clamp(tau, 1e-12)
    sqrt_tau = torch.sqrt(tau)
    d1 = (torch.log(S/K) + (r + 0.5*sigma**2)*tau) / (sigma*sqrt_tau + 1e-12)
    d2 = d1 - sigma*sqrt_tau
    Nd1 = 0.5*(1.0 + torch.erf(d1/math.sqrt(2)))
    Nd2 = 0.5*(1.0 + torch.erf(d2/math.sqrt(2)))
    return Nd1 - (K/S)*torch.exp(-r*tau)*Nd2

# 관측점 PDE 잔차(코인단위 Vtil=V/S, r항 소거)
def pde_residual_obs(model, Sn, taun, sig_val, S_mean, S_std, tau_max):
    Sn   = Sn.clone().requires_grad_(True)
    taun = taun.clone().requires_grad_(True)
    Vtil = model(Sn, taun)
    dV_dSn   = torch.autograd.grad(Vtil, Sn,   grad_outputs=torch.ones_like(Vtil), create_graph=True)[0]
    dV_dtaun = torch.autograd.grad(Vtil, taun, grad_outputs=torch.ones_like(Vtil), create_graph=True)[0]
    d2V_dS2  = torch.autograd.grad(dV_dSn, Sn, grad_outputs=torch.ones_like(dV_dSn), create_graph=True)[0] * (1.0/(S_std**2))
    dV_dtau  = dV_dtaun * (1.0/tau_max)
    S_real   = Sn * S_std + S_mean
    return dV_dtau - 0.5 * (sig_val**2) * (S_real**2) * d2V_dS2

# 하이퍼(모드별)
lambda_pde     = 0.05 if MODE == "pinn" else 0.0
lambda_teacher = 0.20 if MODE == "pinn" else 0.0

batch  = min(128, S_in.shape[0])

for ep in range(EPOCHS):
    model.train()
    idx = torch.randint(0, S_in.shape[0], (batch,))
    Sb, taub, Vb, sigb = S_in[idx], tau_in[idx], V_tar[idx], sig_in[idx]

    pred = model(Sb, taub)
    data_loss = nn.functional.huber_loss(pred, Vb, delta=0.01)

    # 옵션: 관측점 PDE + teacher
    if MODE == "pinn":
        res = pde_residual_obs(model, Sb, taub, sigb, S_mean_t, S_std_t, tau_max_t)
        pde_loss = (res**2).mean()

        S_real   = Sb * S_std_t + S_mean_t
        tau_real = taub * tau_max_t
        teacher  = bs_call_coin_torch(S_real, torch.tensor(K, dtype=torch.float32),
                                      torch.tensor(R, dtype=torch.float32), tau_real, sigb)
        teacher_loss = nn.functional.mse_loss(pred, teacher)

        loss = data_loss + lambda_pde*pde_loss + lambda_teacher*teacher_loss
    else:
        loss = data_loss

    opt.zero_grad(); loss.backward(); opt.step()

# 예측 & RMSE
model.eval()
with torch.no_grad():
    V_pinn = model(S_in, tau_in).cpu().numpy().ravel()
rmse_pinn = float(np.sqrt(np.nanmean((V_obs - V_pinn)**2)))

# ======================
# 4) 출력 + 1x2 서브플롯
# ======================
print(f"Symbol: {TARGET_SYMBOL}")
print(f"Samples: {len(V_obs)}")
print(f"RMSE (Black–Scholes closed-form, coin): {rmse_bs:.6f}")
print(f"RMSE (PINN-{MODE}, coin): {rmse_pinn:.6f}")

fig, axes = plt.subplots(1, 2, figsize=(14,5), sharex=True)

# BS vs Actual
axes[0].plot(ts, V_obs, label='Actual (coin)', linewidth=1.5)
axes[0].plot(ts, bs_coin, '--', label='BS closed-form (coin)')
axes[0].set_title(f"BS vs Actual | RMSE={rmse_bs:.6f}")
axes[0].set_xlabel("Date"); axes[0].set_ylabel("Option Price (coin)")
axes[0].legend(); axes[0].grid(True)

# PINN vs Actual
axes[1].plot(ts, V_obs, label='Actual (coin)', linewidth=1.5)
axes[1].plot(ts, V_pinn, '--', label=f'PINN-{MODE} (coin)')
axes[1].set_title(f"PINN-{MODE} vs Actual | RMSE={rmse_pinn:.6f}")
axes[1].set_xlabel("Date")
axes[1].legend(); axes[1].grid(True)

plt.tight_layout()

if SAVE_OUT:
    out_csv = f"bs_vs_pinn_{MODE}_summary.csv"
    out_png = f"bs_vs_pinn_{MODE}_plot.png"
    pd.DataFrame({
        "timestamp": ts,
        "actual_coin": V_obs,
        "bs_coin": bs_coin,
        "pinn_coin": V_pinn
    }).to_csv(out_csv, index=False)
    plt.savefig(out_png, dpi=150)
    print(f"Saved: {out_csv}, {out_png}")

plt.show()
