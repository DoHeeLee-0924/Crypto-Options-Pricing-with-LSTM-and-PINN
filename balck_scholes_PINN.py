# =========================
# 환경 변수 (OpenMP 충돌 완화)
# =========================
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

# =========================
# 기본 라이브러리
# =========================
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

# =========================
# 데이터 로드/전처리
# =========================
df = pd.read_csv("option_data_2021.csv")
df['timestamp']  = pd.to_datetime(df['timestamp'],  errors='coerce')
df['expiration'] = pd.to_datetime(df['expiration'], errors='coerce')
df = df.dropna(subset=['timestamp', 'expiration'])
df = df.sort_values(by=['symbol', 'timestamp'])

# === 분석할 symbol 설정 ===
# target_symbol = 'ETH-23APR21-2500-C'
# target_symbol = 'BTC-3SEP21-54000-C'
target_symbol = 'BTC-31DEC21-52000-C'
# target_symbol = 'BTC-5NOV21-40000-C'
# target_symbol = 'BTC-25MAR22-18000-C'

unit = 'BTC' if target_symbol.startswith('BTC') else ('ETH' if target_symbol.startswith('ETH') else 'USD')
K = float(int(target_symbol.split('-')[2]))
r = 0.0165  # 연 이자율(상한 경계에만 사용)
dt = 1/365

df_symbol = df[df['symbol'] == target_symbol].copy().sort_values(by='timestamp').reset_index(drop=True)

S_series   = df_symbol['underlying_price'].values.astype(np.float64)      # 기초자산(USD)
IV_series  = (df_symbol['mark_iv'].values / 100.0).astype(np.float64)     # 연율
timestamps = df_symbol['timestamp'].values
expiration = df_symbol['expiration'].values[0]
V_coin_obs = df_symbol['mark_price'].values.astype(np.float64)            # 관측 옵션가격(코인)

# 잔존만기 τ (년)
exp_sec  = np.datetime64(expiration, 's')
time_sec = timestamps.astype('datetime64[s]')
tau_seconds = (exp_sec - time_sec).astype('timedelta64[s]').astype(np.int64)
tau_array = tau_seconds / (365*24*3600)

# 유효 샘플
mask = (~np.isnan(S_series)) & (~np.isnan(IV_series)) & (~np.isnan(V_coin_obs)) & (~np.isnan(tau_array))
S_data, sig_data, V_data, tau_data = S_series[mask], IV_series[mask], V_coin_obs[mask], tau_array[mask]

# =========================
# PINN (코인 단위):  Vtil = V/S
# PDE(잔존만기): dVtil/dτ - 0.5 σ^2 S^2 d²Vtil/dS² = 0
# 만기: Vtil(S,0) = max(S-K,0)/S
# S=0: 0,  S→∞: 1 - (K/S) e^{-rτ} ~ 1
# =========================

# 정규화
S_mean, S_std = S_data.mean(), S_data.std() + 1e-8
tau_max = tau_data.max() + 1e-8

def t_(x):  # [N,1] tensor
    return torch.tensor(x, dtype=torch.float32).view(-1, 1)

S_in    = t_((S_data - S_mean)/S_std)
tau_in  = t_(tau_data / tau_max)
V_tar   = t_(V_data)          # 코인 단위 타깃
sig_in  = t_(sig_data)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
S_in, tau_in, V_tar, sig_in = [z.to(device) for z in (S_in, tau_in, V_tar, sig_in)]

# 모델
class MLP(nn.Module):
    def __init__(self, in_dim=2, hidden=128, depth=4, out_dim=1):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden), nn.SiLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.SiLU()]
        layers += [nn.Linear(hidden, out_dim)]
        self.net = nn.Sequential(*layers)
    def forward(self, S_norm, tau_norm):
        x = torch.cat([S_norm, tau_norm], dim=1)
        return self.net(x)     # 출력: 코인 단위 Vtil

model = MLP().to(device)
opt = torch.optim.Adam(model.parameters(), lr=5e-4)

# 코인 단위 PDE 잔차
def pde_residual(Sn, taun, sig_val):
    Sn   = Sn.clone().requires_grad_(True)
    taun = taun.clone().requires_grad_(True)
    Vtil = model(Sn, taun)

    # 역정규화
    S = Sn * S_std + S_mean

    # 도함수
    dV_dSn   = torch.autograd.grad(Vtil, Sn,   grad_outputs=torch.ones_like(Vtil), create_graph=True)[0]
    dV_dtaun = torch.autograd.grad(Vtil, taun, grad_outputs=torch.ones_like(Vtil), create_graph=True)[0]

    dV_dS   = dV_dSn * (1.0 / S_std)
    dV_dtau = dV_dtaun * (1.0 / tau_max)
    d2V_dS2 = torch.autograd.grad(dV_dSn, Sn, grad_outputs=torch.ones_like(dV_dSn), create_graph=True)[0] * (1.0 / (S_std**2))

    # r 항 없음
    res = dV_dtau - 0.5 * (sig_val**2) * (S**2) * d2V_dS2
    return res

# 경계/만기 손실(코인 단위)
def terminal_loss(n=256, eps_tau=1e-4):
    with torch.no_grad():
        S_s  = torch.linspace(S_data.min()*0.5, S_data.max()*1.5, n)
        taue = torch.full_like(S_s, eps_tau)
    Sn   = ((S_s - S_mean)/S_std).view(-1,1).to(device)
    taun = (taue / tau_max).view(-1,1).to(device)
    Vp   = model(Sn, taun)
    payoff_coin = torch.clamp(S_s.to(device).view(-1,1) - K, min=0.0) \
                  / torch.clamp(S_s.to(device).view(-1,1), 1e-8)
    return nn.functional.mse_loss(Vp, payoff_coin)

def boundary_loss(n=256):
    with torch.no_grad():
        tau_s = torch.linspace(0, tau_data.max(), n).to(device)
    # S=0 → 0
    S0  = torch.zeros_like(tau_s)
    Sn0 = ((S0 - S_mean)/S_std).view(-1,1).to(device)
    taun = (tau_s / tau_max).view(-1,1)
    V0 = model(Sn0, taun)
    loss_s0 = (V0**2).mean()
    # S→∞: 1 - (K/S) e^{-rτ}
    S_hi  = torch.full_like(tau_s, S_data.max()*2.0)
    Sn_hi = ((S_hi - S_mean)/S_std).view(-1,1).to(device)
    V_hi  = model(Sn_hi, taun)
    target = 1.0 - (K/torch.clamp(S_hi.view(-1,1), 1e-8)) * torch.exp(-r*tau_s.view(-1,1))
    loss_shi = nn.functional.mse_loss(V_hi, target)
    return loss_s0 + loss_shi

# 내부 콜로케이션(PDE 정규화)
def interior_pde_loss(n=256):
    S_min, S_max = S_data.min()*0.8, S_data.max()*1.2
    tau_min, tau_max_loc = 0.0, tau_data.max()
    S_rand  = torch.empty(n,1).uniform_(S_min, S_max).to(device)
    tau_rand= torch.empty(n,1).uniform_(tau_min, tau_max_loc).to(device)
    Sn  = (S_rand - S_mean)/S_std
    taun= tau_rand / tau_max
    # 관측된 IV에서 샘플 (간단)
    sig_rand = torch.tensor(np.random.choice(sig_data, size=n)).float().view(-1,1).to(device)
    res = pde_residual(Sn, taun, sig_rand)
    return (res**2).mean()

# 블랙-숄즈 닫힌해(코인 단위) teacher
def bs_call_coin(S, K, r, tau, sigma):
    S = torch.clamp(S, 1e-8)
    sigma = torch.clamp(sigma, 1e-8)
    tau = torch.clamp(tau, 1e-12)
    sqrt_tau = torch.sqrt(tau)
    d1 = (torch.log(S/K) + (r + 0.5*sigma**2)*tau) / (sigma*sqrt_tau + 1e-12)
    d2 = d1 - sigma*sqrt_tau
    Nd1 = 0.5*(1.0 + torch.erf(d1/math.sqrt(2)))
    Nd2 = 0.5*(1.0 + torch.erf(d2/math.sqrt(2)))
    return Nd1 - (K/S)*torch.exp(-r*tau)*Nd2  # = C/S

# ===== 학습 파라미터 (튜닝 반영) =====
lambda_pde_base = 0.3   # PDE 비중 낮춤
lambda_bc_base  = 2e-4  # BC도 낮춤
lambda_teacher  = 0.2   # BS 닫힌해 teacher 비중
epochs = 4000
batch  = min(256, S_in.shape[0])

# =========================
# 학습 루프
# =========================
for ep in range(epochs):
    model.train()
    idx = torch.randint(0, S_in.shape[0], (batch,))
    Sb, taub = S_in[idx], tau_in[idx]
    Vb_coin, sigb = V_tar[idx], sig_in[idx]

    # (1) 데이터 손실: Huber(코인 단위)
    Vpred_coin = model(Sb, taub)
    data_loss = nn.functional.huber_loss(Vpred_coin, Vb_coin, delta=0.01)

    # (2) PDE 손실: 관측점 + 내부 콜로케이션 절반씩
    pde_obs = (pde_residual(Sb, taub, sigb)**2).mean()
    pde_int = interior_pde_loss(128)
    pde_loss = 0.5*pde_obs + 0.5*pde_int

    # (3) 경계/만기
    bc_loss = terminal_loss(128) + boundary_loss(128)

    # (4) Teacher(부드러운 이론값) 손실
    S_real  = Sb * S_std + S_mean
    tau_real= taub * tau_max
    bs_coin = bs_call_coin(S_real, torch.tensor(K, device=device), torch.tensor(r, device=device), tau_real, sigb)
    teacher_loss = nn.functional.mse_loss(Vpred_coin, bs_coin)

    # warmup
    warm = min(1.0, ep/1000.0)
    loss = data_loss + (lambda_pde_base*warm)*pde_loss + (lambda_bc_base*warm)*bc_loss + lambda_teacher*teacher_loss

    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
    opt.step()

    if (ep + 1) % 400 == 0:
        print(f"[{ep+1}/{epochs}] "
              f"total={loss.item():.6f} data={data_loss.item():.6f} pde={pde_loss.item():.6f} "
              f"bc={bc_loss.item():.6f} teacher={teacher_loss.item():.6f} warm={warm:.2f}")

# =========================
# 예측 & 시각화 (코인 단위)
# =========================
model.eval()
with torch.no_grad():
    S_all   = t_((S_series - S_mean)/S_std).to(device)
    tau_all = t_(tau_array / tau_max).to(device)
    V_pred_coin_all = model(S_all, tau_all).cpu().numpy().ravel()

comparison_df = pd.DataFrame({
    'timestamp': timestamps,
    'mark_price': V_coin_obs,
    'simulated_mark_price': V_pred_coin_all,
    'mark_iv': IV_series
})
comparison_df['error'] = comparison_df['mark_price'] - comparison_df['simulated_mark_price']
rmse = np.sqrt(np.nanmean((comparison_df['mark_price'] - comparison_df['simulated_mark_price'])**2))

print(f"Symbol: {target_symbol}")
print(f"단위: {unit}")
print(f"RMSE: {rmse:.6f} ({unit})")

plt.figure(figsize=(12,6))
plt.plot(comparison_df['timestamp'], comparison_df['mark_price'], label='Actual mark_price', linewidth=1.5)
plt.plot(comparison_df['timestamp'], comparison_df['simulated_mark_price'], label='PINN (BS PDE, coin-denominated)', linestyle='--')
plt.title(f"{target_symbol} - Mark Price vs PINN ({unit}) | RMSE={rmse:.6f}")
plt.xlabel("Date"); plt.ylabel(f"Mark Price ({unit})")
plt.legend(); plt.grid(True); plt.tight_layout(); plt.show()

from IPython.display import display
display_df = comparison_df[['timestamp','mark_price','simulated_mark_price','error']].dropna().reset_index(drop=True)
display(display_df)
