Decomp-OpTCN Long-term Forecasting 실험 환경 PRD (Hydra + EMA 포함)
0. 목적

목표 모델: Decomp-OpTCN (연산자 기반 CNN 백본)

목표:

ETTh1 long-term forecasting에서 TCN / LSTM / Autoformer 대비

비슷하거나 더 나은 MSE/MAE

더 해석력 있는 구조 (trend/seasonal + operator bank)

실험 환경은 Hydra 기반 설정 관리 + EMA(Exponential Moving Average) 선택적 사용으로:

재현성 확보

실험 조합 관리 용이

EMA 사용의 효과를 별도 ablation으로 평가

1. 데이터셋 및 태스크 정의
1.1 데이터셋

Dataset: ETTh1 (Electricity Transformer Temperature, hourly)

형태:

다변량 시계열, 채널 수 
𝐶
C (원 데이터 기준)

시계열 길이는 전체 기간(약 2~3년)

1.2 입력/출력 설정

입력 길이:

𝐿
in
=
336
L
in
	​

=336

예측 horizon:

𝐻
∈
{
96
,
192
,
336
,
720
}
H∈{96,192,336,720}

각 실험은 (L_in=336, H=96), (336, 192), (336, 336), (336, 720) 네 가지 설정으로 수행.

1.3 데이터 분할 (Train / Val / Test)

시간 축 기준 분할 (no shuffle)

Train : Val : Test = 12 : 4 : 4 (개월 기준)

ETTh1 전체 기간을 시간순으로 나눈 뒤, 앞에서부터 순서대로 12/4/4로 분할

슬라이딩 윈도우 생성:

stride = 1

각 샘플:

입력 
𝑋
∈
𝑅
𝐿
in
×
𝐶
X∈R
L
in
	​

×C

타깃 
𝑌
∈
𝑅
𝐻
×
𝐶
Y∈R
H×C

윈도우는 각각 train/val/test 구간 내부에서만 생성 (구간 걸치는 윈도우 금지)

1.4 전처리

스케일링:

Feature-wise Standardization: 각 변수별로 mean/std 계산

통계량은 train set만 사용

동일한 변환을 val/test에 적용

결측치 처리 (있을 경우):

하나의 정책으로 통일 (예: 선형 보간 또는 forward fill)

모든 모델에서 동일하게 적용

2. 모델 및 실험 조건
2.1 비교 대상 모델

Baseline

TCN (dilated CNN, standard conv)

LSTM 또는 GRU (간단 RNN baseline)

Autoformer (trend/seasonal decomposition + Transformer)

제안 모델

Decomp-OpTCN (Autoformer-style Decomp + 연산자 bank TCN)

2.2 공통 학습 설정

Optimizer: Adam 또는 AdamW (하나로 고정)

Learning rate:

초기값 예: 
1
×
10
−
3
1×10
−3

필요 시 scheduler (CosineAnnealing, StepLR 등) 사용 가능

Batch size:

GPU 메모리에 맞춰 32 또는 64로 통일

Epoch 수:

최대 Epoch: 50–100

Early Stopping:

기준: Validation MSE

patience: 5–10 epoch

best validation 성능 기준으로 checkpoint 저장

최종 test 평가는 best checkpoint 기준 단 한 번 수행

EMA 사용 여부는 Hydra config에서 선택 (기본적으로 Decomp-OpTCN에 대해 ema.enabled = true를 검토, baseline은 기본 off + ablation용으로 on 실험 가능)

3. 평가 지표 및 리포팅
3.1 지표

MSE (Mean Squared Error)

MAE (Mean Absolute Error)

각 horizon(96, 192, 336, 720)에 대해:

모델별 MSE, MAE를 테이블로 정리

필요 시 baseline 대비 상대 개선률:

Rel. improv
=
𝑀
𝑆
𝐸
baseline
−
𝑀
𝑆
𝐸
ours
𝑀
𝑆
𝐸
baseline
×
100
%
Rel. improv=
MSE
baseline
	​

MSE
baseline
	​

−MSE
ours
	​

	​

×100%

3.2 EMA 반영 방식

ema.enabled = true인 경우:

Validation / Test 평가는 EMA 가중치 기반 모델로 수행

Early stopping 또한 EMA 모델의 validation 지표를 기준으로 수행

ema.enabled = false인 경우:

일반 모델 가중치로 평가 및 early stopping

4. 재현성 및 시드 정책
4.1 시드 정책

모든 실험에서 기본 시드: 2025

Hydra config에서 seed 필드로 관리:

seed: 2025

seed sweep을 하고 싶을 때는 Hydra multirun으로 seed를 여러 값으로 돌릴 수 있음.

4.2 시드 설정 코드
import os
import random
import numpy as np
import torch

def setup_seed(seed: int = 2025):
    # 1) Python 기본 random
    random.seed(seed)
    
    # 2) 환경 변수
    os.environ["PYTHONHASHSEED"] = str(seed)
    
    # 3) NumPy
    np.random.seed(seed)
    
    # 4) PyTorch (CPU, GPU)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    # 5) cuDNN: 결정성 모드
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


main 또는 train.py 시작 부분에서:

from omegaconf import DictConfig
import hydra

@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig):
    setup_seed(cfg.seed)
    # 이하 전체 학습 파이프라인...

if __name__ == "__main__":
    main()


DataLoader 수준 재현성 (선택적):

g = torch.Generator()
g.manual_seed(cfg.seed)

train_loader = DataLoader(
    train_dataset,
    batch_size=cfg.train.batch_size,
    shuffle=True,
    generator=g,
    worker_init_fn=lambda worker_id: np.random.seed(cfg.seed + worker_id),
)

5. Hydra 기반 설정 관리
5.1 목표

실험 조합이 많으므로(모델 × horizon × Decomp 유무 × EMA 유무) Hydra로 config를 관리:

공통 설정과 실험별 변경점을 분리

CLI에서 쉽게 override 및 multirun 실행

5.2 디렉토리 구조 (예시)
project_root/
  conf/
    config.yaml          # 기본 엔트리 포인트
    experiment/
      etth1_base.yaml
      etth1_decomp_optcn.yaml
    model/
      tcn.yaml
      lstm.yaml
      autoformer.yaml
      decomp_optcn.yaml
    train/
      base.yaml
      horizon_96.yaml
      horizon_192.yaml
      horizon_336.yaml
      horizon_720.yaml
    ema/
      off.yaml
      on_default.yaml

5.3 기본 config (config.yaml 예시)
defaults:
  - experiment: etth1_base
  - model: decomp_optcn
  - train: base
  - ema: off

seed: 2025

# 공통 로깅/출력 설정
output_dir: outputs

hydra:
  run:
    dir: ${output_dir}/${now:%Y%m%d_%H%M%S}_${experiment.name}_${model.name}_H${train.horizon}
  sweep:
    dir: ${output_dir}/multirun/${now:%Y%m%d_%H%M%S}
    subdir: ${experiment.name}/${model.name}_H${train.horizon}

5.4 experiment 설정 예시 (conf/experiment/etth1_base.yaml)
name: etth1
dataset: ETTh1
data_path: data/ETT/ETTh1.csv

input_length: 336
train_val_test_months: [12, 4, 4]

scaling:
  method: standard
  stats_from: train

5.5 train 설정 예시 (conf/train/base.yaml)
name: base_train

horizon: 96   # 필요 시 horizon_xxx.yaml로 override
batch_size: 32
max_epochs: 100

optimizer:
  name: adam
  lr: 1e-3
  weight_decay: 0.0

scheduler:
  name: none

early_stopping:
  monitor: val_mse
  mode: min
  patience: 8
  min_delta: 0.0


예: horizon별 설정 파일에서 horizon만 바꿔줄 수 있음.

# conf/train/horizon_720.yaml
defaults:
  - base

horizon: 720
batch_size: 16  # 메모리 이슈 시 별도 조정 가능

5.6 EMA 설정 (conf/ema/*.yaml)
# ema/off.yaml
enabled: false
decay: 0.999
start_step: 0
update_interval: 1
use_ema_for_eval: false

# ema/on_default.yaml
enabled: true
decay: 0.999
start_step: 100      # 예: warmup 후 EMA 시작
update_interval: 1   # 매 step마다 EMA 업데이트
use_ema_for_eval: true


Hydra에서 ema 설정을 통해 각 실험에서 EMA 사용을 쉽게 켰다가 끌 수 있음.

5.7 모델 설정 예시 (conf/model/decomp_optcn.yaml)
name: decomp_optcn

backbone:
  type: DecompOpTCN
  channels: 512
  num_layers: 4
  dilation_schedule: [1, 2, 4, 8]
  operator_bank:
    diff1: true
    diff2: true
    moving_average: true
    seasonal_diff: true

decomposition:
  enabled: true
  kernel_size: 25  # moving average window


(실제 하이퍼파라미터는 구현과 메모리 상황 보면서 조정)

5.8 CLI 사용 예시

기본 Decomp-OpTCN + horizon 96 + EMA off:

python train.py model=decomp_optcn train=horizon_96 ema=off


Autoformer baseline + horizon 336:

python train.py model=autoformer train=horizon_336 ema=off


Decomp-OpTCN + horizon 720 + EMA on:

python train.py model=decomp_optcn train=horizon_720 ema=on_default


여러 horizon에 대해 multirun:

python train.py -m train=horizon_96,train=horizon_192,train=horizon_336,train=horizon_720 model=decomp_optcn ema=on_default


seed sweep (예: 2023, 2024, 2025):

python train.py -m seed=2023,2024,2025 model=decomp_optcn train=horizon_336 ema=on_default

6. EMA (Exponential Moving Average) 세부 계획
6.1 목적

Long-horizon forecasting에서:

학습 후반부의 파라미터 noise를 줄이고

Generalization 안정화

특히 CNN/TCN 기반 모델에서 EMA는 구현 비용이 낮고, 실험적으로 성능이 올라가는 경우가 많음.

6.2 구현 개요

모든 학습 가능한 파라미터 
𝜃
θ에 대해 EMA 파라미터 
𝜃
𝐸
𝑀
𝐴
θ
EMA
 유지:

매 update 시점:

𝜃
𝐸
𝑀
𝐴
←
𝛼
⋅
𝜃
𝐸
𝑀
𝐴
+
(
1
−
𝛼
)
⋅
𝜃
θ
EMA
←α⋅θ
EMA
+(1−α)⋅θ

𝛼
=
decay
∈
[
0.99
,
0.9999
]
α=decay∈[0.99,0.9999] 정도 범위에서 설정

Hydra config (ema)로 다음을 제어:

enabled: EMA 사용 여부

decay: EMA decay 계수

start_step: 몇 step 이후부터 EMA 업데이트 시작할지 (warmup)

update_interval: 몇 step마다 EMA를 업데이트할지

use_ema_for_eval: 평가 시 EMA 파라미터 사용 여부

6.3 구현 예시 코드 스케치
class EMA:
    def __init__(self, model, decay: float = 0.999, start_step: int = 0):
        self.decay = decay
        self.start_step = start_step
        self.shadow = {}
        self.backup = {}
        self.step = 0

        # 초기 shadow 파라미터 복사
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, model):
        self.step += 1
        if self.step < self.start_step:
            # warmup 구간에서는 현재 파라미터로 초기화
            for name, param in model.named_parameters():
                if param.requires_grad:
                    self.shadow[name] = param.data.clone()
            return

        decay = self.decay
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            assert name in self.shadow
            new_avg = decay * self.shadow[name] + (1.0 - decay) * param.data
            self.shadow[name] = new_avg.clone()

    def apply_shadow(self, model):
        # 평가 전에 EMA 파라미터를 모델에 로드
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name].clone()

    def restore(self, model):
        # 평가 후 원래 파라미터로 복원
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data = self.backup[name].clone()
        self.backup = {}


학습 루프에서:

ema = None
if cfg.ema.enabled:
    ema = EMA(model, decay=cfg.ema.decay, start_step=cfg.ema.start_step)

for step, batch in enumerate(train_loader, start=1):
    loss = train_one_step(model, batch, optimizer)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if ema is not None and step % cfg.ema.update_interval == 0:
        ema.update(model)


검증/테스트 시:

def evaluate(model, data_loader, ema=None, use_ema_for_eval=False):
    if ema is not None and use_ema_for_eval:
        ema.apply_shadow(model)
    # 평가 루틴...
    metrics = compute_metrics(...)
    if ema is not None and use_ema_for_eval:
        ema.restore(model)
    return metrics


Hydra config에서:

# 예시
ema:
  enabled: true
  decay: 0.999
  start_step: 100
  update_interval: 1
  use_ema_for_eval: true

6.4 EMA 관련 ablation

실험 계획:

Decomp-OpTCN에서:

ema.enabled = false vs ema.enabled = true

(선택) TCN baseline에서도 동일 비교

평가:

horizon별 MSE/MAE 차이

안정성 (seed를 여러 개 돌렸을 때 분산 감소 여부까지 볼 수 있으면 좋음)

7. 로깅 및 결과 관리

모든 실험 로그는 Hydra run.dir 규칙에 따라 생성:

outputs/YYYYMMDD_HHMMSS_experiment_model_H{H}

각 run에 대해:

config.yaml: Hydra가 저장하는 최종 config

metrics.json 또는 results.csv: train/val/test MSE/MAE, epoch별 로그

best.ckpt: best validation 성능의 모델 (EMA 사용 시 EMA 기준)

Multirun의 경우:

outputs/multirun/... 하위에 각 run별 폴더 생성

나중에 스크립트로 모아서 테이블 생성 가능 (예: pandas로 metrics.json 모으기)

8. 요약

ETTh1, L_in=336, H ∈ {96,192,336,720}로 실험.

Train/Val/Test = 12/4/4 month split, 슬라이딩 윈도우, standard scaling.

Baseline: TCN, LSTM/GRU, Autoformer.
제안: Decomp-OpTCN.

모든 실험은 Hydra로 config 관리:

experiment, model, train, ema, seed 등을 모듈화.

시드는 2025를 기본으로 설정하고, Python/NumPy/PyTorch/CUDA에 모두 적용.

EMA(Exponential Moving Average)는:

Hydra config에서 켜고 끌 수 있게 설계.

기본적으로 Decomp-OpTCN에서 ema.enabled=true를 사용해보고, ablation으로 효과 검증.

평가 및 early stopping은 EMA 파라미터 기준으로 수행.