# 코인 옵션 데이터 분석

LSTM으로 기초자산 가격과 변동성을 예측하고, Black–Scholes 편미분방정식을 반영한 PINN과 Monte Carlo의 옵션 가격 추정 오차를 비교한 KSIAM 2025 포스터 프로젝트입니다.

## 실험 흐름

1. 2021년 옵션 데이터에서 대상 계약의 시계열을 구성합니다.
2. TensorFlow/Keras LSTM으로 기초자산 가격과 변동성을 예측합니다.
3. Monte Carlo 기준선과 PyTorch PINN의 옵션 가격 추정치를 관측 가격과 비교합니다.
4. PINN의 PDE 손실 가중치 λ를 0, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5로 바꿔 반복 실험하고 RMSE의 평균과 분산을 비교합니다.

## 저장소 구조

| 경로 | 내용 |
| --- | --- |
| [ksiam_final_2.ipynb](ksiam_final_2.ipynb) | 전처리, 모델 학습, RMSE 비교와 시각화를 담은 최종 노트북 |
| [data/](data/) | 2020–2024년 옵션 CSV. 최종 노트북은 2021년 파일 사용 |
| [checkpoints/](checkpoints/) | 원본 저장소의 PINN 가중치 파일 |
| [archive/](archive/) | 이전 노트북, Python 스크립트, HTML 실험 내보내기 |
| `runs/` | 최종 노트북을 실행할 때 새 체크포인트가 저장되는 로컬 폴더 |

## 실행 방법

저장소 루트에서 가상 환경을 만든 뒤 의존성을 설치하고 JupyterLab을 실행합니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

`ksiam_final_2.ipynb`를 열고 위에서부터 실행합니다. 가중치별 반복 학습에는 시간이 걸릴 수 있습니다. 노트북에는 원래 실행 결과가 포함되어 있어 재학습 전에 그래프와 RMSE 비교를 확인할 수 있습니다. `archive/`의 파일은 이전 실험을 기록한 원본으로, 당시 폴더 경로를 사용합니다.

[포트폴리오 프로젝트 소개](https://doheelee-0924.github.io/projects/crypto-options.html)
