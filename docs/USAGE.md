# OPSD 사용 방법 (USAGE)

환경 준비부터 학습·평가·재현·문제 해결까지의 절차다. 모든 명령과 기본값은 저장소 스크립트를
직접 읽어 확인한 것이다. 코드 내부 설명은 [CODE.md](CODE.md), 설계 배경은
[ARCHITECTURE.md](ARCHITECTURE.md).

---

## 1. 요구 사항

### 1.1 하드웨어

저장소 스크립트가 전제하는 구성이다.

| 용도 | 스크립트 전제 |
|---|---|
| Qwen3-1.7B 학습 | GPU 4장 (`run_opsd_1b.sh --num_processes 4`). README는 4×H100에서 약 15분이라고 기술 |
| Qwen3-4B / 8B 학습 | GPU 8장 (`run_opsd_4b.sh`, `run_opsd_8b.sh`) |
| non-thinking 4B | GPU 4장 |
| 평가 | `run_eval.sh`가 `CUDA_VISIBLE_DEVICES=0,1,2,3` + `--tensor_parallel_size 4`. README는 체크포인트당 4×H100에서 30~50분이라고 기술 |
| fork 래퍼 | A100 프로파일은 1/2/4/8장, H100 프로파일은 1/2/3/4장 |

vLLM colocate 모드가 같은 GPU에 추론 엔진을 함께 올린다. `--vllm_gpu_memory_utilization 0.6`
이므로 GPU 메모리의 60%를 vLLM이 선점하고 나머지로 학습한다.

### 1.2 소프트웨어

`environment.yml` 기준. Python 3.10, CUDA 12.x 계열 드라이버.

핵심 핀은 서로 물려 있어 개별 변경이 어렵다.
- `vllm==0.11.0` → `torch==2.8.0`, `torchvision==0.23.0`, `torchaudio==2.8.0`,
  `xformers==0.0.32.post1` 고정
- `trl==0.26.0` → `transformers>=4.56.1` 요구, `vllm>=0.10.2,<0.12.0` 허용
- 저장소는 `transformers==4.57.1`, `triton==3.4.0`을 고정

`OPSDTrainer`가 `trl.experimental.gold.GOLDConfig`를 쓰므로 **TRL 버전을 올리면 가장 먼저
깨질 수 있다.** 핀을 유지하는 것을 권한다.

---

## 2. 환경 준비 — 두 가지 경로

### 2.1 경로 A: conda (상류 방식)

```bash
conda env create -f environment.yml
conda activate opsd
pip install flash-attn==2.8.3 --no-build-isolation
```

`flash-attn`은 `environment.yml`에 없다. 빌드 격리를 끈 채로 별도 설치해야 한다.
CUDA/PyTorch 조합에 맞는 버전은 flash-attention 릴리스 페이지에서 확인한다.

### 2.2 경로 B: venv + pip (fork 래퍼)

conda를 쓰지 않고 순수 `python -m venv` + `pip`로 구성한다. 경로·GPU 수·캐시 위치를 전부
환경변수로 다룬다.

```bash
cd <repo>

# 대용량 산출물을 둘 디스크. 지정하지 않으면 /group-volume 을 가정한다.
export GROUP_VOLUME=/path/to/large/disk

source scripts/setup_env_a100.sh 4     # A100 프로파일, GPU 4장
#   또는
source scripts/setup_env_h100.sh 4     # H100 프로파일

bash scripts/install_a100.sh           # venv 생성 + 의존성 설치 + 버전 출력
bash scripts/download_models_a100.sh 1.7b   # 또는 4b / 8b / all
bash scripts/download_data_a100.sh train eval
bash scripts/preflight_a100.sh
```

H100 프로파일의 스크립트 6개(`install_h100.sh`, `preflight_h100.sh`, `run_opsd_h100.sh`,
`eval_h100.sh`, `download_models_h100.sh`, `download_data_h100.sh`)는 각각 7줄짜리 shim으로,
`OPSD_SETUP_SCRIPT`/`OPSD_PROFILE_LABEL`만 바꿔 A100 스크립트를 `exec`한다. 따라서
`bash scripts/install_h100.sh`와 `OPSD_SETUP_SCRIPT=scripts/setup_env_h100.sh bash
scripts/install_a100.sh`는 같은 동작이다.

**셸을 새로 열 때마다 `source scripts/setup_env_*.sh`를 다시 해야 한다.** 이 스크립트는
경로가 없어도 셸을 죽이지 않고 경고만 출력하며, 마지막에 `opsd_print_env`로 확정된 값을
보여 준다.

두 프로파일의 기본 차이:

| 항목 | A100 | H100 |
|---|---|---|
| `OPSD_WORK` | `$GROUP_VOLUME/$OPSD_USER/opsd` | `$GROUP_VOLUME/$OPSD_USER/opsd-h100` |
| `OPSD_ACCELERATE_CONFIG` | `accelerate.a100.yaml` | `accelerate.h100.yaml` |
| `main_process_port` (설정 파일) | 13378 | 13379 |
| 허용 GPU 수 | 1, 2, 4, 8 | 1, 2, 3, 4 (상한 4) |
| GPU 수 자동 감지 | `nvidia-smi -L` | `CUDA_VISIBLE_DEVICES` 우선, 없으면 `nvidia-smi -L` |

venv를 따로 두는 이유는 wheel/캐시 충돌을 피하기 위한 것이고, 모델 디렉터리
(`OPSD_MODELS_DIR`)는 두 프로파일이 공유한다.

### 2.3 오프라인 환경

`setup_env_*.sh`는 `HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`을
기본으로 켠다. 다운로드 스크립트(`download_models_*.sh`, `download_data_*.sh`)와
`preflight_*.sh`의 데이터 확인 구간만 자기 프로세스 안에서 이를 0으로 되돌린다.

노드에 외부 접근이 없으면 `$HF_HOME` 캐시를 미리 채우거나 `HF_ENDPOINT` 미러를 설정한 뒤
다운로드 스크립트를 돌린다.

---

## 3. 자산 준비

### 3.1 모델

```bash
bash scripts/download_models_a100.sh 1.7b   # 1.7b | 4b | 8b | all
```

`Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`를 `$OPSD_MODELS_DIR` 아래로 내려받는다.
`config.json`이 이미 있으면 건너뛴다. `huggingface-cli download` 실패 시 `hf download`로
재시도한다. HF 저장소 ID는 `HFID_QWEN3_{17B,4B,8B}`, 로컬 경로는
`MODEL_PATH_QWEN3_{17B,4B,8B}`로 각각 덮어쓸 수 있다.

### 3.2 데이터

```bash
bash scripts/download_data_a100.sh train eval
```

- `train`: `siyanzhao/Openthoughts_math_30k_opsd` (split `train`, 컬럼 `problem`/`solution`).
  `SETUP_A100.md` 기록으로 29,434행.
- `eval`: AIME24, AIME25, HMMT25, MATH-500, AMC23, Minerva, AMO-Bench 7종을 캐시에 적재.

학습 데이터셋 ID는 `opsd_train.py` L266에 **하드코딩**되어 있다. `OPSD_TRAIN_DATASET`
환경변수는 setup 스크립트가 내보내지만 학습 코드가 읽지 않는다. 데이터셋을 바꾸려면 소스를
수정해야 한다.

### 3.3 사전 점검

```bash
bash scripts/preflight_a100.sh
```

`nvidia-smi` 출력 후 torch/CUDA 가용성, 모델 `config.json` 존재, tokenizer 로드,
학습 데이터셋 2행 로드를 확인한다.

---

## 4. 학습 실행

### 4.1 상류 스크립트 (논문 하이퍼파라미터 그대로)

경로가 상류 개발 환경 기준(`/data0/shared/...`)이므로 `--model_name_or_path`와
`--output_dir`를 자기 환경에 맞게 고쳐야 한다.

```bash
bash scripts/run_opsd_1b.sh          # Qwen3-1.7B, 4 GPU
bash scripts/run_opsd_4b.sh          # Qwen3-4B,  8 GPU
bash scripts/run_opsd_8b.sh          # Qwen3-8B,  8 GPU
bash scripts/run_opsd_4b_nonthink.sh # non-thinking, clip 1e-6
bash scripts/run_opsd_8b_nonthink.sh # non-thinking, clip 1e-7
```

다섯 스크립트가 공유하는 값: `--learning_rate 5e-6`, `--max_grad_norm 0.1`,
`--num_train_epochs 30`, `--max_completion_length 1024`, `--save_steps 25`,
`--logging_steps 2`, `--max_length 20000`, `--beta 0`, `--temperature 1.1`,
`--top_p 0.95`, `--top_k 20`, `--use_peft --lora_r 64 --lora_alpha 128`,
LoRA 타깃 7개 모듈, `--fixed_teacher`, `--use_vllm --vllm_mode colocate`,
`--vllm_gpu_memory_utilization 0.6`.

모델별 차이는 per-device 배치, gradient accumulation, `--jsd_token_clip`뿐이며
**유효 배치는 다섯 개 모두 32**다.

README의 non-thinking 결과 표에는 Qwen3-1.7B(clip 1e-6)가 있지만 대응하는
`run_opsd_1b_nonthink.sh`는 저장소에 없다. 만들려면 `run_opsd_4b_nonthink.sh`를 복사해
모델 경로와 `--jsd_token_clip 1e-6`을 맞추면 된다.

### 4.2 fork 래퍼 (경로·GPU 수 자동)

```bash
source scripts/setup_env_a100.sh          # 또는 setup_env_h100.sh

# 스모크: 2 step만 돌려 전체 경로 검증
OPSD_MAX_STEPS=2 OPSD_SAVE_STEPS=2 bash scripts/run_opsd_a100.sh 1.7b

# 본 실행
bash scripts/run_opsd_a100.sh 1.7b        # 또는 4b / 8b

# GPU 슬라이스 지정
CUDA_VISIBLE_DEVICES=0,1,2,3 OPSD_NUM_GPUS=4 bash scripts/run_opsd_a100.sh 4b

# 배치 오버라이드
OPSD_PER_DEVICE_TRAIN_BATCH_SIZE=2 OPSD_GRADIENT_ACCUMULATION_STEPS=2 \
  bash scripts/run_opsd_a100.sh 8b
```

첫 인자 뒤에 붙인 나머지 인자는 `opsd_train.py`에 그대로 전달된다.

```bash
bash scripts/run_opsd_a100.sh 4b --student_thinking False --teacher_thinking False
```

**래퍼의 기본 배치가 상류 스크립트와 다르다.**

| 모델 | 래퍼 bs / accum | 4 GPU 기준 유효 배치 | 상류 스크립트 유효 배치 |
|---|---|---:|---:|
| 1.7b | 4 / 2 | 32 | 32 |
| 4b | 2 / 2 | 16 | 32 (8 GPU) |
| 8b | 1 / 4 | 16 | 32 (8 GPU) |

상류 수치를 그대로 재현하려면 GPU 수와 배치를 명시적으로 맞춰야 한다.

### 4.3 30 epoch를 끝까지 돌리지 않는다

스크립트는 `--num_train_epochs 30`이고 `--max_steps`가 없다. 29,434행 / 유효 배치 32면
epoch당 약 920 step, 30 epoch면 약 2.8만 step이다. README는 100 step 안에서 성능이 정점을
찍는다고 기술한다. 실사용은 `--save_steps 25`로 저장된 초기 체크포인트를 평가한 뒤 수동
중단하거나, `OPSD_MAX_STEPS`(래퍼) 또는 `--max_steps`(직접 실행)로 상한을 거는 것이다.

```bash
OPSD_MAX_STEPS=100 bash scripts/run_opsd_a100.sh 1.7b
```

### 4.4 베이스라인

```bash
bash scripts/run_sft.sh    # SFT: 8 GPU, 유효 배치 64, 4 epoch, max_length 16000
bash scripts/run_grpo.sh   # GRPO: 8 GPU, 유효 배치 32, num_generations 8, temp 1.2
```

`sft_train.py`는 WandB entity/project가 소스에 문자열로 박혀 있어 CLI로 바꿀 수 없다.
`grpo_train.py`는 `Question`/`Answer` 컬럼을 요구하므로, OPSD/SFT 경로가 쓰는
`problem`/`solution`과 컬럼 이름이 다르다는 점에 주의한다. GRPO는 `output_dir`에서
`checkpoint-*`를 찾아 자동 재개한다.

### 4.5 산출물 구조

```
<output_dir>/<run_config>/
├── checkpoint-25/           adapter_model.safetensors 등 LoRA 어댑터
├── checkpoint-50/
├── ...
└── generations/
    ├── generations_step_5.json
    ├── generations_step_10.json
    └── ...                  5 step마다 {step, prompt, completion} 배열
```

`--run_config`를 주면 `output_dir` 아래로 한 단계 더 내려간다(`opsd_train.py` L133-136).
generations JSON은 메인 프로세스만, `global_step % 5 == 0`이고 gradient가 동기화된 step에서
저장한다(`opsd_trainer.py` L1444-1449, 주기는 `_generation_save_frequency = 5` 상수).

---

## 5. 설정 변경 포인트

### 5.1 OPSD 고유 인자

| 인자 | 기본값 | 효과 |
|---|---|---|
| `--fixed_teacher` | False | teacher를 step 0 정책으로 고정. **`--use_peft` 필수**. 논문 주요 결과 설정 |
| `--use_ema_teacher` | False | teacher를 student 가중치의 EMA로. `--fixed_teacher`와 배타. README 미기재 |
| `--ema_decay` | 0.999 | EMA 감쇠. 클수록 teacher가 천천히 움직인다 (권장 범위 0.99~0.9999) |
| `--beta` | (GOLDConfig) | JSD 혼합 계수. 0 = forward KL, 1 = reverse KL. 스크립트는 전부 0 |
| `--jsd_token_clip` | 0.05 | 발산 항 상한. 0이면 비활성. 실제로는 (토큰, 어휘 항목) 단위 clip |
| `--top_k_loss` | 0 | teacher 상위 k개 토큰으로 손실 제한 + 재정규화. 0이면 전체 어휘 |
| `--use_tinker_loss` | False | full-vocab JSD 대신 샘플 토큰 policy-gradient. 메모리 O(1)/토큰. `beta`/`top_k_loss`/`jsd_token_clip` 무시 |
| `--reason_first` | False | teacher가 정답 풀이를 먼저 분석 생성한 뒤 teacher 프롬프트로 사용 |
| `--student_thinking` | False | rollout 시 Qwen3 thinking 모드 |
| `--teacher_thinking` | True | teacher 채점 시 Qwen3 thinking 모드 |
| `--presence_penalty` | 0.0 | vLLM 샘플링에 전달 |
| `--run_config` | None | 출력 디렉터리 하위 이름 + WandB run 이름 |
| `--max_completion_length` | — | rollout 길이. 논문 주요 실험은 1024 |

`--jsd_token_clip` 값은 모드에 따라 스케일이 완전히 다르다. thinking 모드는 0.05~0.06,
non-thinking 모드는 1e-6~1e-7을 쓴다. 새 모델·모드에서는 초기 손실 로그를 보고 조정해야
한다.

### 5.2 어디를 바꾸면 무엇이 바뀌는가

| 바꾸고 싶은 것 | 위치 |
|---|---|
| 학습 데이터셋 | `opsd_train.py` L266 (소스 수정 필요) |
| student 프롬프트 문구 | `data_collator.py` L67 |
| teacher 프롬프트 문구 · 전환 지시문 | `data_collator.py` L37-43, L97-103 |
| reason_first 지시문 | `data_collator.py` L30-35 |
| generations 저장 주기 | `opsd_trainer.py` L239 (`_generation_save_frequency = 5`) |
| reasoning 최대 길이 | `args.max_reasoning_length` (없으면 4096, L257) |
| 샘플 출력 확률 1% | `opsd_trainer.py` L1329, L1432 |
| 새 평가 벤치마크 | `eval/evaluate_math.py` L222-246 (로더) + L304-337 (필드 매핑) |
| DeepSpeed 단계·오프로드 | `accelerate*.yaml` |
| 의존성 핀 | `environment.yml` **및** `scripts/install_a100.sh` (두 곳에 중복 관리) |

### 5.3 온도가 두 곳에 동시에 쓰인다

`--temperature`는 rollout 샘플링 온도이면서 손실 계산의 softmax 온도다
(`opsd_trainer.py` L243, L741). 코드 수정 없이 둘을 분리할 수 없다. 샘플링 다양성만 바꾸고
싶어도 손실 스케일이 함께 움직인다는 뜻이다.

---

## 6. 평가

### 6.1 상류 스크립트

```bash
cd eval
bash run_eval.sh              # thinking 모드, base + checkpoint 25/50/75/100
bash run_eval_nonthink.sh     # non-thinking 모드
```

`run_eval.sh` 안의 `BASE_MODEL`, `EXP_DIR`를 자기 경로로 고쳐야 한다.

### 6.2 fork 래퍼

```bash
source scripts/setup_env_a100.sh
bash scripts/eval_a100.sh 1.7b aime24
bash scripts/eval_a100.sh 1.7b aime25 /path/to/checkpoint-100
bash scripts/eval_a100.sh 8b hmmt25 /path/to/checkpoint-100
```

인자는 `{1.7b|4b|8b} {aime24|aime25|hmmt25|math500|amc23|minerva|amo-bench} [checkpoint_dir]`.
기본값은 `--val_n 12`, `--temperature 1.0`, `--tensor_parallel_size $OPSD_NUM_GPUS`이며
`OPSD_EVAL_VAL_N`, `OPSD_EVAL_TEMPERATURE`, `OPSD_EVAL_TP_SIZE`,
`OPSD_EVAL_NO_THINKING=1`로 덮어쓴다.

### 6.3 직접 호출

```bash
python eval/evaluate_math.py \
  --base_model /path/to/Qwen3-1.7B \
  --checkpoint_dir /path/to/checkpoint-100 \
  --dataset aime24 \
  --val_n 12 \
  --temperature 1.0 \
  --tensor_parallel_size 4
```

`--checkpoint_dir`를 생략하면 base 모델만 평가한다. 디렉터리가 없으면 즉시 종료한다
(L639-651).

### 6.4 지표 읽는 법

- **Average@n**: 전체 샘플 중 정답 비율. README 표의 `Avg@12`가 이것이다.
- **Pass@n**: 문제당 하나라도 맞으면 정답으로 센 비율.
- **Majority Vote@n**: 형식이 맞는 예측 중 최빈 답으로 채점한 비율.
- **format rate**: `\boxed{}` 추출 성공률. 이 값이 낮으면 정확도 하락이 실력 문제가 아니라
  출력 형식 붕괴(길이 초과로 잘림 등)일 수 있다.

결과 JSON에는 요약 지표와 함께 문제별 전체 생성 텍스트가 들어간다. `--val_n 12`로 긴 생성을
저장하면 파일이 커진다.

### 6.5 README 재현 시 주의

README의 평가 설정은 "temperature=1.0, thinking mode, max new tokens=38912, top-p=none,
top-k disabled, min-p=0, presence penalty=0, num samples=12"이다. 코드와 대조하면
`--top_p`를 지정하지 않을 때 thinking 모드에서는 **0.95로 자동 설정**된다
(`evaluate_math.py` L653-654). `run_eval.sh`도 `--top_p`를 넘기지 않으므로 실제 실행값은
0.95다. README의 "top-p=none" 서술과 코드 동작이 다르므로, 재현 시 어느 쪽을 쓸지 명시적으로
정하고 `--top_p`를 직접 넘기는 것이 안전하다.

`--top_k`는 기본 -1(비활성)이라 README 서술과 일치한다.

---

## 7. 재현 절차 요약

README의 Qwen3-1.7B thinking 결과(AIME24 Base 51.5% → step 100에서 57.2%)를 겨냥한 순서다.

```bash
# 1) 환경
source scripts/setup_env_a100.sh 4
bash scripts/install_a100.sh
bash scripts/download_models_a100.sh 1.7b
bash scripts/download_data_a100.sh train eval
bash scripts/preflight_a100.sh

# 2) 스모크 (2 step)
OPSD_MAX_STEPS=2 OPSD_SAVE_STEPS=2 bash scripts/run_opsd_a100.sh 1.7b

# 3) 학습 (100 step 근방까지)
OPSD_MAX_STEPS=100 bash scripts/run_opsd_a100.sh 1.7b
#   또는 상류 하이퍼파라미터 그대로:
#   bash scripts/run_opsd_1b.sh   (경로 수정 후, 수동 중단)

# 4) base 성능
bash scripts/eval_a100.sh 1.7b aime24

# 5) 체크포인트별 성능
for s in 25 50 75 100; do
  bash scripts/eval_a100.sh 1.7b aime24 "$OPSD_OUTPUT_ROOT/<run_config>/checkpoint-$s"
done
```

재현을 좌우하는 값들:
- 유효 배치 32 (GPU 수 × per-device bs × grad accum)
- `--learning_rate 5e-6`, `--max_grad_norm 0.1`
- `--beta 0` (forward KL), `--jsd_token_clip 0.05`
- `--fixed_teacher` + `--use_peft --lora_r 64 --lora_alpha 128`
- `--temperature 1.1`, `--max_completion_length 1024`
- 평가 `--val_n 12`, `--temperature 1.0`, thinking 모드

시드 관련: `opsd_train.py`는 시드를 직접 설정하지 않는다(상위 Trainer의 `--seed` 기본값을
따른다). vLLM colocate 엔진의 시드는 `process_index // vllm_tensor_parallel_size`로
결정된다(`opsd_trainer.py` L349). 평가는 `val_n`개 샘플링이라 실행마다 값이 흔들린다 —
소수점 단위 일치를 기대하기 어렵다.

---

## 8. 로깅

### 8.1 WandB

`opsd_train.py`는 `LOCAL_RANK`가 "0"이거나 미설정일 때만 `wandb.init`을 부른다.
project는 `--wandb_project`(스크립트 기본 `OPSD`), entity는 `--wandb_entity`.
run 이름은 `--run_config`가 있으면 `{run_config}_lr{lr}_bs{bs}`, 없으면
`opsd_{model}_lr{lr}_bs{bs}_tok{max_completion_length}`(+`_fixteach`)이다.

네트워크를 쓰지 않으려면 `WANDB_MODE=disabled`를 설정한다.

세 진입점 모두 `os.environ.setdefault("TRACKIO_SPACE_ID", "trl-trackio")`를 실행한다.

### 8.2 로그에 나오는 값

- `on_policy_loss`: 로깅 창(window) 동안의 평균 손실. 분산 환경에서 `all_reduce(SUM)` 후
  step 등가치로 나눈 값이다.
- `off_policy_loss`: **나타나지 않는다.** `training_step`이 `on_policy = True`로
  고정되어 있어 누산기가 비어 있다.
- `completions` 테이블: `log_completions`가 켜져 있고 메인 프로세스이며
  `global_step % log_completions_steps == 0`일 때 prompt/completion을 WandB 테이블로 올린다.

### 8.3 stdout

생성 단계마다 경과 시간·프롬프트 수·총 토큰·tok/s를 출력한다. 1% 확률로 student
프롬프트/완성 샘플을 통째로 찍는다(`reason_first`면 teacher reasoning 샘플도). 로그가
매우 길어지므로 파일로 리다이렉트하는 것을 권한다.

---

## 9. 문제 해결

### 9.1 설치

**flash-attn 빌드 실패.**
`--no-build-isolation` 없이 설치하면 실패한다. 그래도 안 되면 CUDA/torch 조합에 맞는 사전
빌드 wheel을 받거나, 설치를 건너뛴다.

```bash
OPSD_SKIP_FLASH_ATTN=1 bash scripts/install_a100.sh
# 이후 실행 시 attention 구현을 바꾼다
OPSD_ATTN_IMPLEMENTATION=sdpa bash scripts/run_opsd_a100.sh 1.7b
# 상류 스크립트를 직접 쓰는 경우: --attn_implementation sdpa
```

**torch 버전 충돌.** 노드 드라이버가 torch 2.8.0을 못 돌리면
`OPSD_TORCH_SPEC="torch==2.x.y" bash scripts/install_a100.sh`로 교체한다. 다만 vLLM 0.11.0이
torch 2.8.0을 고정하므로 vLLM 버전도 함께 조정해야 할 수 있다.

**의존성이 두 곳에 있다.** `environment.yml`과 `scripts/install_a100.sh`가 같은 핀 목록을
따로 갖고 있다. 하나만 고치면 경로에 따라 다른 환경이 만들어진다.

### 9.2 학습

**`fixed_teacher=True requires use_peft=True`.**
`--fixed_teacher`는 LoRA 어댑터를 끄는 방식으로 초기 정책을 재현한다. `--use_peft` 없이는
쓸 수 없다. PEFT를 끄면 teacher가 매 step 함께 업데이트되어 불안정해질 수 있다(README 경고).

**`use_ema_teacher=True and fixed_teacher=True are mutually exclusive`.**
teacher 전략은 하나만 고른다.

**OOM.**
확인 순서는 다음과 같다.
1. `--vllm_gpu_memory_utilization`을 0.6에서 낮춘다 (엔진이 선점하는 메모리 감소).
2. `--per_device_train_batch_size`를 줄이고 `--gradient_accumulation_steps`를 늘린다
   (유효 배치 유지).
3. `--max_completion_length`를 줄인다. 손실 텐서가 `[B, G, V]`이므로 G에 선형 비례한다.
4. `--top_k_loss 64` 등으로 어휘 축을 줄인다.
5. `--use_tinker_loss`로 full-vocab 텐서 자체를 없앤다(대신 clip·beta·top-k 무효).
6. `--gradient_checkpointing`은 스크립트에 이미 켜져 있다.

**ZeRO-3에서 LoRA 가중치가 비어 나온다.**
`evaluate_math.py` L373-376이 이 상황을 명시적으로 진단한다: "zero3 + peft 조합 문제일 수
있으니 zero2를 쓰라". 저장소의 accelerate 설정 3종이 전부 ZeRO **stage 2**인 이유다.
EMA teacher 경로에는 ZeRO-3 전용 처리가 들어 있지만(`GatheredParameters`), 학습·평가 전체
경로가 ZeRO-3에서 검증되었다는 근거는 저장소에 없다.

**vLLM colocate 초기화에서 멈춘다.**
`__init__`이 vLLM 초기화 후 `accelerator.wait_for_everyone()`을 부르는 이유가 이 문제다
(코드 주석 L356-358: 메인 프로세스만 가중치를 로드해 프로세스가 어긋나면 DeepSpeed
초기화가 멈춘다). `VLLM_WORKER_MULTIPROC_METHOD=spawn`이 setup 스크립트에 기본으로 들어
있다. `--vllm_tensor_parallel_size`는 world size를 나누어떨어져야 한다(L313-317에서 검증).

**포트 충돌.**
`accelerate launch --main_process_port`(스크립트 기본 12949) 또는 래퍼의 `MASTER_PORT`를
바꾼다. accelerate 설정 파일의 13378/13379는 실행 시 덮어써진다.

**손실이 음수로 나온다.**
`--jsd_token_clip`이 켜져 있을 때의 정상 동작이다. clip이 양수 항만 잘라 내므로 총합이
음수가 될 수 있다(README도 같은 설명). 이상 징후가 아니다.

**손실이 발산하거나 정체한다.**
`--jsd_token_clip` 값을 먼저 의심한다. thinking / non-thinking 사이에서 적정값이 4~5 자릿수
차이 난다(0.05 vs 1e-6). 그다음이 `--max_grad_norm 0.1`, `--learning_rate 5e-6`이다.

**`eval_strategy`를 켰더니 실패한다.**
`opsd_train.py`가 `eval_dataset=None`을 넘기면서 `eval_strategy != "no"`일 때
`LogCompletionsCallback`을 추가한다(L287-294). 평가를 쓰려면 eval 데이터셋을 먼저 넣어야
한다.

**`--lmbda`를 바꿔도 아무 변화가 없다.**
정상이다. Trainer가 이 값을 읽지 않는다. `training_step`이 항상 on-policy 생성을 한다.

**비-vLLM 경로에서 생성 품질이 이상하다.**
collator가 tokenizer `padding_side`를 `right`로 바꾸므로, `--use_vllm` 없이
`model.generate()`를 쓰면 decoder-only 모델에 오른쪽 패딩 프롬프트가 들어간다. 제공 스크립트는
전부 vLLM을 쓴다.

### 9.3 평가

**LoRA 어댑터가 반영되지 않는다.**
체크포인트 디렉터리에 `adapter_model.safetensors` 또는 `adapter_model.bin`이 있어야 한다.
없으면 경고만 내고 base 모델로 계속 진행하므로, 결과를 base 성능으로 오인하기 쉽다.
로그의 `Using LoRA: True/False`와 `LoRA path:` 줄을 확인한다.

**LoRA rank가 64를 넘는다.**
`evaluate_math.py` L144의 `max_lora_rank=64`가 하드코딩이다. `--lora_r`를 64보다 크게 학습했다면
이 값을 함께 고쳐야 한다.

**평가가 너무 느리다.**
thinking 모드 기본 `--max_new_tokens 38912`, `--max_model_len 40960`이 원인이다.
non-thinking 모드(`--no_thinking`)는 32768로 내려간다. `--val_n`을 줄이거나
`--tensor_parallel_size`를 늘린다. `enforce_eager=True`가 고정이라 CUDA graph 최적화는
쓰지 않는다.

**format rate가 낮다.**
생성이 `\boxed{}`에 도달하기 전에 길이 상한에 걸렸을 가능성이 크다. `--max_new_tokens`를
늘리거나 non-thinking 모드를 쓴다.

**정답인데 오답 처리된다.**
`grade_answer`는 `math_verify`의 `parse`/`verify`를 먼저 쓰고(timeout 5초), 예외가 나면
공백·`$` 제거 후 소문자 문자열 비교로 fallback한다. 비율 표기(`a:b`) 전처리는 `grpo_train.py`
쪽에만 있고 평가 스크립트에는 없다.

### 9.4 fork 환경

**`opsd_activate: venv not found`.**
`bash scripts/install_a100.sh`(또는 `_h100`)를 먼저 돌린다.

**setup 스크립트가 경고를 쏟아낸다.**
`GROUP_VOLUME`, `OPSD_VENV`, `MODEL_PATH_QWEN3_17B` 세 경로의 존재만 확인하고 경고한다.
셸은 죽지 않으며 환경변수는 정상 export된다. 각 경고에 해결 명령이 함께 출력된다.

**GPU 수가 의도와 다르다.**
`source scripts/setup_env_h100.sh 2`처럼 인자로 명시하거나 `OPSD_NUM_GPUS`를 설정한다.
H100 프로파일은 자동 감지 결과를 4로 상한한다.

**오프라인인데 데이터셋을 찾지 못한다.**
`HF_HOME` 캐시가 채워져 있는지 확인한다. 다운로드 스크립트만 오프라인 플래그를 해제하므로,
캐시가 비어 있으면 학습 시작 시점에 실패한다.

---

## 10. 빠른 참조

```bash
# 환경 (셸마다 1회)
source scripts/setup_env_a100.sh 4

# 설치 (1회)
bash scripts/install_a100.sh
bash scripts/download_models_a100.sh all
bash scripts/download_data_a100.sh train eval
bash scripts/preflight_a100.sh

# 스모크
OPSD_MAX_STEPS=2 OPSD_SAVE_STEPS=2 bash scripts/run_opsd_a100.sh 1.7b

# 학습
OPSD_MAX_STEPS=100 bash scripts/run_opsd_a100.sh 1.7b

# 평가
bash scripts/eval_a100.sh 1.7b aime24
bash scripts/eval_a100.sh 1.7b aime24 "$OPSD_OUTPUT_ROOT/<run_config>/checkpoint-100"
```

| 목적 | 환경변수 |
|---|---|
| GPU 수 | `OPSD_NUM_GPUS`, `CUDA_VISIBLE_DEVICES` |
| 스텝 상한 | `OPSD_MAX_STEPS` |
| 저장 주기 | `OPSD_SAVE_STEPS` |
| 배치 | `OPSD_PER_DEVICE_TRAIN_BATCH_SIZE`, `OPSD_GRADIENT_ACCUMULATION_STEPS` |
| clip | `OPSD_JSD_TOKEN_CLIP` |
| attention | `OPSD_ATTN_IMPLEMENTATION` |
| flash-attn 생략 | `OPSD_SKIP_FLASH_ATTN=1` |
| WandB 끄기 | `WANDB_MODE=disabled` |
| 출력 위치 | `OPSD_OUTPUT_ROOT`, `OPSD_WORK` |
| 모델 위치 | `OPSD_MODELS_DIR`, `MODEL_PATH_QWEN3_{17B,4B,8B}` |
| 평가 설정 | `OPSD_EVAL_VAL_N`, `OPSD_EVAL_TEMPERATURE`, `OPSD_EVAL_TP_SIZE`, `OPSD_EVAL_NO_THINKING` |
