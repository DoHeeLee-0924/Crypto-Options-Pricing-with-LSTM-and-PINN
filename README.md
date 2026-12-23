# 코인 옵션 데이터 분석

> 연구 프로젝트 · LSTM과 PINN을 활용한 코인 옵션 가격 추정 및 Monte Carlo 비교

[최종 분석 노트북](ksiam_final_2.ipynb) · [포트폴리오 프로젝트 소개](https://doheelee-0924.github.io/projects/crypto-options.html)

## 01. 연구 개요

LSTM으로 기초자산 가격과 변동성을 예측하고, Black–Scholes 편미분방정식(PDE)을 반영한 PINN과 Monte Carlo의 옵션 가격 추정 오차를 비교했습니다. 연구 결과를 KSIAM 2025 Annual Meeting에서 포스터로 발표했습니다.

`Python` `TensorFlow/Keras` `PyTorch` `LSTM` `PINN` `Monte Carlo` `Black–Scholes`

## 02. 연구 배경 및 필요성

옵션 가격 추정에는 기초자산 가격과 변동성이 필요합니다. 시계열 예측값을 사용했을 때, 가격 데이터와 금융 모형의 방정식을 함께 학습하는 방식이 추정 오차에 어떤 영향을 주는지 살펴봤습니다.

## 03. 연구 목적

PINN과 Monte Carlo의 추정치를 실제 옵션 가격과 비교하고, PINN 학습에서 PDE 손실의 가중치가 평균 오차와 반복 실행 간 변동에 미치는 영향을 분석했습니다.

## 04. 연구 방법론

| 단계 | 내용 |
| --- | --- |
| 1. 데이터 전처리 | 2021년 옵션 데이터에서 대상 계약의 시계열 구성 |
| 2. 시계열 예측 | LSTM으로 기초자산 가격과 변동성 예측 |
| 3. 옵션 가격 추정 | Monte Carlo 기준선과 Black–Scholes PDE를 손실에 반영한 PINN 비교 |
| 4. 오차 평가 | 실제 옵션 가격을 기준으로 RMSE를 계산하고 평균과 분산 비교 |

## 05. 실험 설계

PDE 손실 가중치 λ를 **0, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5**로 바꾸어 반복 학습했습니다. λ가 0인 조건에서는 PDE 손실이 학습에 반영되지 않습니다. 옵션 심볼과 예측 구간별 RMSE를 집계했습니다.

## 06. 연구 결과 및 분석

비교한 실험 조건에서 **PINN의 평균 RMSE와 RMSE 분산이 Monte Carlo보다 낮았습니다.** 가중치 비교에서는 데이터 손실과 PDE 손실이 균형을 이룬 조건에서 오차가 더 안정적이었습니다. 구간별 그래프와 반복 실험 결과는 최종 노트북에 포함되어 있습니다.

## 07. 연구 수행 내용

데이터 전처리, LSTM 예측, Black–Scholes PDE를 반영한 PINN 구현과 가중치별 반복 실험을 수행했습니다. Monte Carlo 기준선을 구성하고 결과별 RMSE 평균과 분산을 시각화했습니다.

## 08. 한계 및 향후 연구

최종 노트북의 비교는 2021년 데이터에서 선택한 옵션 계약과 예측 구간에 한정됩니다. 다른 연도와 시장 변동 구간으로 범위를 넓혀 같은 경향이 유지되는지 확인할 수 있습니다.

---

### 분석 실행 방법

저장소 루트에서 다음 명령을 실행한 뒤, JupyterLab에서 `ksiam_final_2.ipynb`를 위에서부터 실행합니다. 저장된 출력으로도 그래프와 RMSE 비교를 볼 수 있습니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

| 경로 | 용도 |
| --- | --- |
| [최종 분석 노트북](ksiam_final_2.ipynb) | 전처리, 학습, 오차 비교 및 시각화 |
| [data/](data/) | 2020–2024년 옵션 CSV. 최종 노트북은 2021년 데이터 사용 |
| [checkpoints/](checkpoints/) | 기존 PINN 가중치 파일 |
| [archive/](archive/) | 이전 실험 파일. 당시 폴더 경로 사용 |
| `runs/` | 새 실행에서 생성하는 체크포인트 저장 폴더 |
