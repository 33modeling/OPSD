# OPSD 설계 구조 (ARCHITECTURE)

이 문서는 저장소 코드를 직접 읽고 확인한 사실만으로 작성했다. 논문 본문(PDF)은 저장소에
포함되어 있지 않으므로, "논문 방법과 코드의 대응" 절은 README에 적힌 방법 서술과 코드
docstring을 기준으로 맞춰 본 것이며, 대조가 불가능한 항목은 그렇다고 명시했다.

관련 문서: 파일·함수 단위 상세는 [CODE.md](CODE.md), 실행 절차는 [USAGE.md](USAGE.md).

---

## 1. 저장소 규모 (실측)

`git` 추적 파일 기준으로 직접 센 값이다.

| 구분 | 파일 수 | 라인 수 |
|---|---:|---:|
| Python | 6 | 3,270 |
| Shell (`scripts/` 21개 + `eval/` 2개) | 23 | 1,092 |
| YAML (`accelerate.*.yaml` 3 + `environment.yml`) | 4 | 109 |
| Markdown (`README.md`, `SETUP_A100.md`, `SETUP_H100.md`) | 3 | 524 |
| `.gitignore` | 1 | 3 |
| **합계** | **37** | **4,998** |

Python 3,270줄 중 `opsd_trainer.py` 한 파일이 1,537줄(47%)이다. 저장소에는 테스트 코드,
CI 설정(`.github/` 등), `LICENSE` 파일, 패키징 파일(`setup.py`/`pyproject.toml`)이 없다.
`opsd_trainer.py` 상단에는 HuggingFace의 Apache-2.0 라이선스 헤더가 남아 있다.

---

## 2. OPSD가 푸는 문제

**On-Policy Self-Distillation (OPSD)** 는 별도의 대형 teacher 모델 없이, **같은 모델 하나**를
teacher와 student 양쪽으로 쓴다. 두 역할의 차이는 가중치가 아니라 **context(문맥)** 이다.

- **Student context**: 문제(problem)만 본다.
- **Teacher context**: 문제 + 정답 풀이(ground-truth solution) + 전환 지시문(transition prompt)을
  본다. 정답 풀이가 곧 privileged information(특권 정보)이다.

학습 신호는 student가 **자기 자신이 직접 생성한 토큰 시퀀스(on-policy rollout)** 위에서
teacher 분포와 student 분포의 token-level divergence를 줄이는 것이다. 정답 풀이를 그대로
모방(SFT)하는 것이 아니라, "정답을 보고 있는 나"의 다음 토큰 분포를 "정답을 못 보는 나"가
따라가게 만든다.

이 구조에서 나오는 세 가지 성질이 설계 전반을 지배한다.

1. **모델 인스턴스가 하나뿐이다.** teacher forward와 student forward가 같은 `model` 객체를
   서로 다른 입력으로 두 번 호출한다 (`opsd_trainer.py` L639, L684). teacher 메모리 사본이
   따로 없다.
2. **teacher가 student를 따라 움직인다.** 아무 조치도 하지 않으면 매 step마다 teacher도 같이
   업데이트되어 학습이 불안정해진다. 그래서 teacher를 고정하는 별도 장치(fixed teacher / EMA
   teacher)가 필요하다.
3. **student와 teacher가 같은 토큰 열을 평가해야 한다.** 두 입력의 prompt 길이가 다르므로,
   logit slicing 시점에 각자의 prompt 길이만큼 offset을 다르게 잘라 정렬을 맞춘다.

---

## 3. 전체 파이프라인

```
[0] 환경 준비
    environment.yml (conda) 또는 scripts/install_*.sh (venv+pip)
    + flash-attn 2.8.3 별도 설치
        |
[1] 자산 준비
    모델: Qwen/Qwen3-1.7B | 4B | 8B  (scripts/download_models_*.sh)
    데이터: siyanzhao/Openthoughts_math_30k_opsd (train split, problem/solution 컬럼)
        |
[2] 학습 진입점
    opsd_train.py  ──> OPSDTrainer(opsd_trainer.py) ──> SelfDistillationDataCollator
       (비교군: sft_train.py = SFT baseline, grpo_train.py = GRPO baseline)
        |
[3] 학습 스텝 루프 (training_step, 매 step 반복)
    (a) [reason_first=True인 경우만] teacher가 정답 풀이를 먼저 분석 생성
    (b) student prompt로 rollout 생성  (vLLM colocate 또는 transformers generate)
    (c) student 시퀀스 = [student prompt][generation]
        teacher 시퀀스 = [teacher prompt][동일 generation]
    (d) labels 생성: prompt 구간과 pad를 -100으로 마스킹
    (e) compute_loss: 두 번의 forward -> generalized JSD (또는 sampled-token PG loss)
    (f) backward / optimizer step (LoRA 어댑터만 업데이트)
    (g) on_step_end 콜백: EMA 갱신, vLLM 가중치 동기화
        |
[4] 산출물
    output_dir/<run_config>/checkpoint-<step>/   (LoRA adapter)
    output_dir/<run_config>/generations/generations_step_<N>.json
    WandB run (선택)
        |
[5] 평가
    eval/evaluate_math.py : vLLM + LoRARequest 로 base model + adapter 로드
    AIME24 / AIME25 / HMMT25 / MATH-500 / AMC23 / Minerva / AMO-Bench
    Avg@n, Pass@n, Majority-Vote@n 산출
```

---

## 4. 컴포넌트와 책임

| 컴포넌트 | 파일 | 책임 | 책임이 아닌 것 |
|---|---|---|---|
| 학습 진입점 | `opsd_train.py` (298줄) | CLI 파싱, run 이름·출력 경로 조립, WandB 초기화, dtype 결정, 데이터셋 로드, Trainer 조립 | 손실 계산, 생성 |
| Trainer | `opsd_trainer.py` (1,537줄) | rollout 생성, 시퀀스 조립, 라벨 마스킹, 손실 계산, teacher 전략 전환, vLLM 동기화, 로깅 | 프롬프트 문구 정의, 토큰화 |
| Collator | `data_collator.py` (206줄) | student/teacher 프롬프트 **문구 정의**, chat template 적용, 배치 단위 패딩, 실제 prompt 길이 기록 | 생성, 손실 |
| 손실 함수 | `opsd_trainer.generalized_jsd_loss` (static) | generalized JSD, top-k 제한, per-element clipping, 마스킹, reduction | 슬라이싱 정렬 |
| Teacher 전략 | `_ema_teacher_context`, `_update_ema`, PEFT `disable_adapter()` | teacher forward 시점의 가중치 결정 | 손실 형태 |
| 생성 백엔드 | `_generate_on_policy_outputs_vllm`, `generate_on_policy_outputs` | rollout 토큰 확보 | 정렬 |
| 가중치 동기화 | `_move_model_to_vllm`, `_sync_fsdp_params_to_vllm`, `GOLDVLLMSyncCallback` | 학습 가중치를 vLLM 엔진에 반영 | 학습 |
| 평가 | `eval/evaluate_math.py` (765줄) | 벤치마크 로드, vLLM 배치 추론, `\boxed{}` 추출, math_verify 채점, JSON 저장 | 학습 |
| 베이스라인 | `sft_train.py` (153줄), `grpo_train.py` (311줄) | 비교군 학습 | OPSD 경로 공유 (완전 별도) |
| 상류 실행 스크립트 | `scripts/run_opsd_{1b,4b,8b}.sh` 등 | 논문 실험 하이퍼파라미터 고정 | 이식성 |
| Fork 환경 레이어 | `scripts/setup_env_*.sh`, `install_*.sh`, `download_*.sh`, `preflight_*.sh`, `run_opsd_*100.sh`, `eval_*100.sh` | 경로·GPU 수·오프라인 캐시를 환경변수로 추상화 | 학습 로직 변경 (변경하지 않음) |

`OPSDTrainer`는 `trl.trainer.sft_trainer.SFTTrainer`를 상속하고 설정 객체로는
`trl.experimental.gold.GOLDConfig`를 쓴다. 즉 데이터로더 구성, optimizer/scheduler,
체크포인트 저장, DeepSpeed 통합은 전부 상속받고, **생성 + 손실 + teacher 전략**만 재정의한다.
재정의하는 메서드는 `_set_signature_columns_if_needed`, `compute_loss`, `training_step`,
`log` 네 개뿐이다.

---

## 5. 데이터 흐름

### 5.1 데이터셋

`opsd_train.py` L266에 데이터셋 ID가 **하드코딩**되어 있다.

```python
dataset = load_dataset("siyanzhao/Openthoughts_math_30k_opsd")
train_dataset = dataset["train"]
```

필요한 컬럼은 `problem`, `solution` 두 개다. `_set_signature_columns_if_needed`
(L368-379)가 이 두 컬럼을 signature column 목록에 추가해서, 상위 Trainer의
unused-column 제거 로직이 이를 지우지 않게 막는다. 이 훅이 없으면 collator에 도달하기 전에
컬럼이 사라진다.

`SETUP_A100.md`는 이 split의 행 수를 29,434로 기록하고 있다(오프라인 환경에서 재확인은
불가). fork 레이어의 `setup_env_*.sh`는 같은 ID를 `OPSD_TRAIN_DATASET` 환경변수로도
내보내지만, **`opsd_train.py`는 이 환경변수를 읽지 않는다.** 데이터셋을 바꾸려면 소스를
직접 고쳐야 한다.

### 5.2 Collator 단계 — 프롬프트 두 벌 만들기

`SelfDistillationDataCollator.__call__`이 배치마다 두(또는 세) 종류의 프롬프트를 만든다.

**Student 프롬프트** (`data_collator.py` L67-73):

```
Problem: {problem}

Please reason step by step, and put your final answer within \boxed{}.
```
를 `apply_chat_template(..., add_generation_prompt=True, enable_thinking=student_thinking)`로 감싼다.

**Teacher 프롬프트** (`data_collator.py` L97-109, `reason_first=False`인 기본 경로):

```
Problem: {problem}

Here is a reference solution to this problem:
=== Reference Solution Begin ===
{solution}
=== Reference Solution End ===
{transition_prompt}

Please reason step by step, and put your final answer within \boxed{}.
```

`transition_prompt`(L37-43)는 "위 참조 풀이를 읽고 각 단계의 근거를 실제로 이해하라, 베끼거나
바꿔 쓰지 말고 네 표현과 독립적 추론으로 같은 최종 답에 도달하라"는 지시문이다. 이 문장이
teacher를 "정답을 읽어 준 해설자"가 아니라 "정답을 알고 처음부터 다시 푸는 풀이자"로
위치시킨다. 정답 문자열을 그대로 이어 붙이면 teacher 분포가 복사 쪽으로 붕괴하는데, 그것을
막는 것이 이 지시문의 역할이다.

토큰화는 두 번 한다(L113-131). 먼저 `padding=False`로 토큰화해 **실제 길이**를 재고, 그
배치 최댓값으로 다시 `padding="max_length"` 토큰화한다. 결과 딕셔너리는 배치 공통 스칼라
`student_prompt_length`(= 배치 최대 prompt 길이)와 예제별 벡터
`student_prompt_lengths_per_example`을 **둘 다** 담는다. 앞의 것은 텐서 슬라이싱용, 뒤의 것은
라벨 마스킹용이다. 이 이원화가 배치 단위 벡터 연산과 예제별 정확한 마스킹을 동시에 가능하게
한다.

주의할 부작용: collator의 `__init__`(L47)이 `self.tokenizer.padding_side = "right"`로 **공유
tokenizer 객체를 변경**한다. `opsd_train.py` L252는 같은 tokenizer를 `padding_side="left"`로
만들었으므로, collator 생성 이후 시점부터는 left 설정이 무효가 된다.

### 5.3 Training step 단계 — 시퀀스 조립

`training_step`(L1288-1461)이 만드는 텐서 관계는 다음과 같다. `P_s` = student prompt 길이(배치
최대), `P_t` = teacher prompt 길이(배치 최대), `G` = `max_completion_length`.

```
student_input_ids  = [ student prompt (P_s) ][ generation (G) ]
teacher_input_ids  = [ teacher prompt (P_t) ][ 동일한 generation (G) ]
                                              ^^^^^^^^^^^^^^^^^^^^^^
                                              토큰 id가 완전히 같다
labels             = student_input_ids 복사본
                     - 예제별 실제 prompt 길이까지 -100
                     - pad_token_id인 위치 전부 -100
```

`teacher_input_ids`는 student가 만든 generation을 **그대로** 이어 붙인다(L1399). teacher가
따로 생성하지 않는다. 이것이 "on-policy" 의 의미다. teacher는 오직 채점자(scorer) 역할이다.

attention mask는 `pad_token_id` 위치를 0으로 만든 것이다(L1402-1404). prompt를 오른쪽
패딩했기 때문에 짧은 예제에서는 pad가 **시퀀스 중간**(prompt와 generation 사이)에 놓인다.
코드는 `position_ids`를 명시적으로 넘기지 않으므로 이 빈 구간이 위치 인덱스를 그대로
소비한다.

### 5.4 Loss 단계 — 정렬

`compute_loss`(L626-753)의 슬라이싱이 전체 설계에서 가장 중요한 세 줄이다.

```python
student_logits = outputs_student.logits[:, student_prompt_len - 1 : -1, :]   # L645
teacher_logits = outputs_teacher.logits[:, teacher_prompt_len - 1 : -1, :]   # L689
sampled_token_ids = inputs["student_input_ids"][:, student_prompt_len:]      # L635
```

autoregressive 모델에서 위치 `i`의 logit은 위치 `i+1` 토큰을 예측한다. 따라서
`P-1`부터 `-1` 직전까지 자르면 정확히 generation 구간 `G`개 토큰에 대한 예측 분포가 된다.
student는 `P_s`, teacher는 `P_t`로 각각 다른 offset을 쓰기 때문에, **prompt 길이가 달라도 두
logit 텐서는 같은 토큰 위치를 가리킨다.** 결과 shape은 양쪽 모두 `[B, G, V]`이며 여기서
element-wise divergence를 계산할 수 있다.

`shifted_labels = inputs["labels"][:, student_prompt_len:]`(L636)이 같은 구간의 마스크가 되고,
`generalized_jsd_loss` 안에서 `labels != -100` 위치만 남긴다.

---

## 6. 학습 흐름과 teacher 전략

### 6.1 teacher 가중치 결정 (3가지, `compute_loss` L676-681)

```python
if self.use_ema_teacher:                              # (b)
    adapter_context = self._ema_teacher_context(model)
elif self.fixed_teacher and is_peft_model(model):     # (c)
    adapter_context = self.accelerator.unwrap_model(model).disable_adapter()
else:                                                 # (a)
    adapter_context = nullcontext()
```

| 전략 | 활성 조건 | teacher 가중치 | 제약 |
|---|---|---|---|
| (a) dynamic | 기본값 | 현재 student와 동일 | teacher가 student를 계속 따라가 신호가 약해지고 불안정해질 수 있다 (README 경고) |
| (b) EMA | `--use_ema_teacher` | 학습 가능 파라미터의 지수이동평균 | `--fixed_teacher`와 상호 배타 (L202-205). 첫 optimizer step 전에는 no-op |
| (c) fixed | `--fixed_teacher` | step 0 정책 = LoRA 어댑터를 끈 base model | `use_peft=True` 필수 (L165-168, L196-200). 논문 주요 결과 설정 |

(c)가 이 저장소의 핵심 설계 결정이다. teacher 스냅샷을 위해 모델 사본을 하나 더 들고 있는
대신, **LoRA 어댑터를 끄면 그 자체가 초기 정책**이라는 성질을 이용한다. 메모리 비용이 0이고,
teacher는 정의상 완벽히 고정된다. 대가는 전체 파인튜닝(full fine-tuning)에서는 이 모드를 쓸 수
없다는 것이다 — 그래서 두 곳(진입점과 Trainer)에서 중복으로 `use_peft`를 검증한다.

(b) EMA 경로는 `param.data`를 EMA 텐서로 스왑했다가 되돌리는 방식이다(L556-624). DeepSpeed
ZeRO-3에서는 `param.data`를 직접 건드리면 shard 상태가 깨지므로, `GatheredParameters`로
전체 파라미터를 모은 상태에서만 스왑한다. 갱신 시에는 `modifier_rank=None`(읽기 전용 gather),
스왑 시에는 `modifier_rank=0`(exit 시 rank-0 값으로 재분할)을 쓴다. 추적 대상은
`requires_grad=True`인 파라미터뿐이므로, PEFT에서는 LoRA 가중치만 EMA된다.

### 6.2 rollout 백엔드

`use_vllm=True`(모든 제공 스크립트의 기본)일 때 rollout은 vLLM colocate 엔진이 만든다.
학습 프로세스와 같은 GPU에 vLLM 엔진을 함께 띄우고(`vllm_gpu_memory_utilization 0.6`),
`GOLDVLLMSyncCallback`이 `global_step % vllm_sync_frequency == 0` 이고 gradient가 동기화된
step에서 `_move_model_to_vllm()`을 호출해 학습 가중치를 엔진에 반영한다(L96-116).

여기서 나오는 설계상의 타협: **동기화 주기 사이에는 rollout이 엄밀한 on-policy가 아니다.**
vLLM은 마지막으로 동기화된 가중치로 샘플링하고, 손실은 현재 가중치로 계산한다. 코드에는
importance sampling 보정이 없다. 주기가 짧을수록 on-policy에 가깝고 동기화 오버헤드가 크다.

PEFT 모델의 동기화는 `merge_adapter()` → 파라미터 이름 정규화(`base_model.model.` 접두어와
`.base_layer` 제거) → `load_weights` → `unmerge_adapter()` 순서로 진행된다(L1191-1222).
FSDP에서는 어댑터 병합을 shard 상태로 할 수 없으므로 post-order 순회로 모듈별
`summon_full_params`를 거는 별도 경로(`_sync_fsdp_params_to_vllm`, L1146-1173)를 쓴다.

---

## 7. 손실 함수와 논문 방법의 대응

### 7.1 기본형: generalized JSD

`generalized_jsd_loss`(L382-479)는 docstring에서 GKD 논문
(`huggingface.co/papers/2306.13649`) Eq. (1)을 참조한다. 코드가 실제로 계산하는 것은
P = teacher, Q = student, 혼합분포 M = β·P + (1−β)·Q 에 대해

```
JSD_β(P || Q) = β · KL(P || M) + (1−β) · KL(Q || M)
```

이다. 구현은 로그 공간에서 `logsumexp([log Q + log(1−β), log P + log β])`로 M을 만든다(L449-452).

**엔드포인트는 특수 분기다.**

- `beta == 0` (L441-442): `F.kl_div(student_log_probs, teacher_log_probs, log_target=True)`
  → 원소별로 `p_T·(log p_T − log p_S)`, 즉 **KL(teacher ‖ student)** = forward KL.
- `beta == 1` (L443-444): **KL(student ‖ teacher)** = reverse KL.

일반식에 β=0을 대입하면 M = Q 이므로 값이 0이 된다. 즉 β→0 극한값(0)과 β=0 분기값
(forward KL)이 일치하지 않는다. β는 엔드포인트 근방에서 연속적인 보간 파라미터가 아니다.
이는 TRL GKD 구현에서 그대로 상속된 관례이며, README의 "Beta=0 means forward KL and 1 means
reverse KL" 서술과는 일치한다. 제공된 모든 OPSD 스크립트가 `--beta 0`을 쓰므로,
**실제 학습 손실은 full-vocabulary forward KL** 이다.

### 7.2 temperature

`student_logits / temperature`, `teacher_logits / temperature`로 양쪽에 같은 온도를
적용한다(L427-428). 고전적 KD의 T² 재스케일링은 없다. 그리고 이 `temperature`는
`GenerationConfig`의 샘플링 온도와 **같은 인자**(`args.temperature`, L243·L183)다. 스크립트
기본값 1.1은 rollout 샘플링 온도이면서 동시에 손실 softmax 온도다. 코드를 고치지 않고
둘을 분리할 수 없다.

### 7.3 per-token clipping의 실제 동작

README와 인자 설명은 "각 토큰의 JSD 손실을 최댓값으로 clip"이라고 쓰지만, 구현은
`jsd.clamp(max=token_clip)`을 **마스킹 이전, `[B, G, V]` 형태에서** 적용한다(L462-464).
이 시점의 `jsd`는 아직 vocabulary 축으로 합산되기 전이므로, clip은 토큰 단위 총 KL이 아니라
**(토큰, 어휘 항목) 하나하나의 summand**에 걸린다.

이 해석은 README 자신의 각주와 정합한다: "when clipping is applied, the loss can be negative
due to positive KL summand being capped". forward KL의 원소별 항 `p_T·(log p_T − log p_S)`는
`p_S > p_T`인 어휘에서 음수가 될 수 있는데, clip은 양수 항만 잘라내므로 총합이 음수가 될 수
있다. 토큰 총 KL을 clip하는 구현이었다면 이런 일은 일어나지 않는다.

효과는 README가 설명하는 동기와 같은 방향이다. 'wait', 'think' 같은 스타일 토큰은 특정
어휘에서 극단적으로 큰 summand를 만드는데, 그 항만 상한을 씌우면 수학 토큰의 신호가
묻히지 않는다. 다만 상한이 어휘당 값이므로 모델·모드별로 스케일이 크게 다르다. 실제 사용
값이 thinking 모드 0.05~0.06과 non-thinking 모드 1e-6~1e-7로 **4~5 자릿수** 차이 나는 것이
이를 보여 준다.

reduction은 `jsd.sum() / mask.sum()`(L473)이다. 분자는 어휘 축까지 합산한 값, 분모는 유효
**토큰 수**이므로 결과는 "유효 토큰당 평균 (clip된) KL"이다.

### 7.4 대안 손실: sampled-token policy gradient

`--use_tinker_loss`를 켜면 full-vocab 대신 샘플된 토큰의 log-prob만 쓴다(L705-733).

```python
advantage = (teacher_log_probs_sampled - student_log_probs_sampled).detach()
loss = -(advantage * student_log_probs_sampled_masked).mean()
```

`advantage`를 `detach()`하므로 gradient는 `−E[(log π_T − log π_S) ∇ log π_S]`가 되고, 이는
score-function 추정으로 본 reverse KL `KL(π_S ‖ π_T)`의 gradient와 부호·형태가 맞는다
(코드 주석 L706-712이 이 의도를 명시한다). 메모리는 토큰당 O(1)로, full-vocab의 O(V)보다
훨씬 작다. 대신 이 경로는 `beta`, `top_k_loss`, `jsd_token_clip`을 **전부 무시**한다 —
분기 자체가 다르기 때문이다. README가 "no clipped implemented for this variant, could be
unstable"이라고 적은 이유다.

### 7.5 top-k 제한

`--top_k_loss K`를 주면 teacher logit의 상위 K개 인덱스를 뽑아 student/teacher 양쪽을 그
인덱스로 gather한 뒤 K차원에서 log_softmax로 **재정규화**한다(L430-435). 메모리를 O(V)에서
O(K)로 줄이면서 teacher가 확신하는 영역에 증류를 집중시킨다. 제공된 스크립트는 이 옵션을
쓰지 않는다(기본 0 = 전체 어휘).

### 7.6 논문 방법 ↔ 코드 위치 대응표

논문 PDF가 저장소에 없으므로, 아래는 README의 방법 서술 및 코드 docstring과 구현의 대응이다.

| 서술된 방법 요소 | 코드 위치 | 대응 상태 |
|---|---|---|
| 하나의 모델이 student와 teacher를 겸함 | `compute_loss` L639, L684 (같은 `model` 두 번 호출) | 일치 |
| teacher만 ground-truth solution을 봄 | `data_collator.py` L97-103 | 일치 |
| student 자신의 on-policy trajectory 위에서 학습 | `training_step` L1399 (student generation을 teacher 입력에 재사용) | 일치. 단 vLLM 동기화 지연만큼 근사 |
| token-level distribution matching | `generalized_jsd_loss` + L645/L689 슬라이싱 | 일치 |
| β 보간 JSD | L441-460 | 일반식은 일치, 엔드포인트는 특수 분기 (7.1 참조) |
| fixed teacher = step 0 정책 | LoRA `disable_adapter()` L679 | 일치, PEFT 전용 |
| per-token point-wise KL clipping | L462-464 | **부분 불일치**: 실제로는 (토큰, 어휘) 항 단위 clip (7.3 참조) |
| 스타일 토큰이 수학 토큰보다 6~15배 높은 KL을 보인다는 관찰 | 해당 통계를 수집·기록하는 코드 없음 | 저장소에서 재현 불가 |

---

## 8. 설계 결정과 이유

**(1) 별도 teacher 모델 대신 context 분기.** GPU 메모리에 모델이 하나만 올라간다. 대형 teacher를
준비할 필요도, teacher/student 어휘를 맞출 필요도 없다. 대가는 teacher 품질이 student의
현재(또는 초기) 능력 상한에 묶인다는 점이다.

**(2) fixed teacher를 LoRA 어댑터 비활성화로 구현.** teacher 스냅샷 비용을 0으로 만드는
대신 PEFT 의존이 생겼다. `use_peft` 검증을 진입점(L165)과 Trainer(L196) 두 곳에 둔 것은,
Trainer를 라이브러리처럼 직접 호출하는 경우에도 같은 제약을 강제하기 위한 것이다.

**(3) 배치 최대 prompt 길이 + 예제별 실제 길이 병행 관리.** collator docstring(L10-12)이
"원본 GKD처럼 배치 단위 연산을 가능하게 하려고" 프롬프트를 배치 내 동일 길이로 패딩한다고
명시한다. 슬라이싱은 스칼라 하나로 끝나고, 마스킹만 예제별로 정확히 처리한다.

**(4) prompt는 오른쪽 패딩.** collator가 tokenizer의 `padding_side`를 강제로 `right`로
바꾼다. vLLM 경로에서는 prompt를 텍스트로 되돌린 뒤 pad 문자열을 제거하고 재토큰화하므로
실질적 영향이 없지만, `--use_vllm` 없이 `model.generate()`를 쓰는 경로에서는
decoder-only 모델에 오른쪽 패딩 프롬프트를 넣는 형태가 된다.

**(5) vLLM colocate + 주기적 가중치 동기화.** 별도 추론 서버 없이 rollout 처리량을 확보한다.
`server` 모드도 코드에 있지만(`VLLMClient`), 제공 스크립트는 전부 `colocate`다.
`max_num_seqs`는 `per_device_train_batch_size × gradient_accumulation_steps`로 잡아
학습 배치와 엔진 동시 시퀀스 수를 맞춘다(L344-345).

**(6) 메모리 우선 손실 계산.** `compute_loss`는 필요한 log-prob/logit만 뽑고 즉시 `del` +
`empty_cache()`를 반복한다(L653, L668-669, L696, L701-702, L747). `[B, G, V]` 텐서가 동시에
여러 개 살아 있으면 안 되기 때문이다. `return_outputs=True`일 때 logits를 담지 않는
`MinimalOutput` 더미 클래스를 만들어 반환하는 것(L662-666)도 같은 이유다.

**(7) 손실 함수를 `@staticmethod`로.** `generalized_jsd_loss`는 인스턴스 상태에 의존하지 않고
인자만 받는다. 단위 테스트나 외부 재사용이 쉬운 형태지만, 저장소에 테스트는 없다.

**(8) 실험 스크립트를 코드가 아닌 shell에.** 하이퍼파라미터가 전부 CLI 플래그로 노출되고
스크립트가 그 조합을 고정한다. fork 레이어는 여기에 환경변수 오버라이드
(`OPSD_*`)를 한 겹 더 씌워, 상류 스크립트의 절대경로 의존(`/data0/shared/...`)을 건드리지
않고 다른 서버에서 실행 가능하게 만들었다.

---

## 9. 미사용 경로와 확장 지점

정적 분석으로 확인한 항목이다(상세 목록과 라인 번호는 CODE.md 8절).

- **`self.lmbda`, `self.seq_kd`, `self.use_transformers_paged`, `self._total_train_tokens`,
  `self.top_p`**: `__init__`에서 대입만 되고 읽히는 곳이 없다. GKD/GOLD에서 상속된 설정
  표면이다. 특히 `--lmbda 1`은 모든 제공 스크립트가 넘기지만 코드가 읽지 않는다.
  `training_step` L1305가 `on_policy = True`로 못박혀 있어 on/off-policy 혼합 자체가 없다.
- **`off_policy_loss` 로깅**: 누산기는 있지만 `on_policy`가 항상 True라 값이 쌓이지 않고,
  따라서 이 키는 로그에 나타나지 않는다.
- **`self._metrics`**: `log()`에서 평균 내고 clear하지만 어디서도 append하지 않아 항상 비어
  있다.
- **`_textual_logs["rewards"]`, `["advantages"]`**: 생성만 되고 읽기·쓰기 모두 없다.
- **미사용 import 17개** (`opsd_trainer.py`): `pack_dataset`, `truncate_dataset`,
  `DataCollatorForChatML`, `prepare_deepspeed`, rich의 `Console/Panel/Table/Text` 등.
- **`reason_first` 경로**: 완전히 구현되어 있으나(collator, 생성, 프롬프트 재조립) 제공
  스크립트 중 이를 켜는 것이 없다. README에도 결과가 없다.
- **`use_ema_teacher`**: 구현되어 있으나 README의 인자 표에 없고 스크립트도 쓰지 않는다.
- **vLLM `server` 모드**: 코드 경로는 있으나 스크립트는 전부 `colocate`.

확장하려면 손대야 하는 지점은 다음과 같다.

| 하고 싶은 것 | 손댈 곳 |
|---|---|
| 다른 학습 데이터셋 | `opsd_train.py` L266 (하드코딩) |
| 프롬프트 문구 변경 | `data_collator.py` L30-43, L67, L97-103 |
| 새 divergence | `generalized_jsd_loss` 또는 `compute_loss`의 분기 |
| 새 teacher 전략 | `compute_loss` L676-681의 context manager 선택부 |
| 샘플링 온도와 손실 온도 분리 | `opsd_trainer.py` L183·L243 (현재 동일 인자) |
| 새 평가 벤치마크 | `eval/evaluate_math.py` L222-246(로더) + L304-337(필드 매핑) |

---

## 10. 베이스라인 두 개와의 관계

`sft_train.py`와 `grpo_train.py`는 OPSD 코드와 **공유 모듈이 없다**. 같은 데이터셋 ID를 쓰고
같은 스타일의 WandB 이름 조립 로직을 복사해 갖고 있을 뿐, TRL의 표준 `SFTTrainer` /
`GRPOTrainer`를 그대로 쓴다.

- **SFT**: `problem` → user, `solution` → assistant 로 chat template을 씌운 `text` 필드를
  만들어 표준 SFT를 돌린다. 정답 풀이를 직접 모방하는 비교군이다.
- **GRPO**: `Question`/`Answer` 컬럼을 기대하며(OPSD 경로의 `problem`/`solution`과 다르다),
  `reward_correctness`가 `\boxed{}` 추출 + `math_verify` 검증 + 공백 제거 문자열 일치
  fallback으로 0/1 보상을 준다. 정답 신호만 쓰는 RL 비교군이다.

세 방법의 차이를 신호 관점에서 정리하면: SFT는 teacher 토큰을 라벨로, GRPO는 최종 정답
정오를 스칼라 보상으로, OPSD는 teacher의 전체 분포를 student 자신의 궤적 위에서 쓴다.

---

## 11. 실측한 불일치와 주의 지점 (요약)

| # | 항목 | 실측 내용 |
|---|---|---|
| 1 | README 구조도 stale | `scripts/run_opsd.sh`를 안내하지만 존재하지 않는다. 실제로는 `run_opsd_1b/4b/8b(.sh)` 등 21개 스크립트가 있고 구조도에는 3개만 적혀 있다 |
| 2 | non-thinking 1.7B 스크립트 부재 | README가 Qwen3-1.7B non-thinking 결과(clip 1e-6)를 싣지만 `run_opsd_1b_nonthink.sh`는 없다 |
| 3 | clip 의미 | "per-token"이 아니라 (토큰, 어휘 항목) 단위 clip (7.3) |
| 4 | β 엔드포인트 | β=0/1은 일반식의 극한이 아니라 특수 분기 (7.1) |
| 5 | 평가 top-p | README는 "top-p=none"이라고 적었으나, `--top_p` 미지정 시 thinking 모드에서 0.95로 자동 설정된다 (`evaluate_math.py` L653-654) |
| 6 | `--lmbda` 무효 | 스크립트가 넘기지만 코드가 읽지 않는다 |
| 7 | 온도 결합 | rollout 샘플링 온도와 손실 온도가 같은 인자로 묶여 있다 |
| 8 | epoch 수 | 스크립트가 `--num_train_epochs 30`이지만 README는 100 step 내 최고 성능이라고 기술한다. 조기 중단이 전제다 |
| 9 | LoRA rank 상한 | `evaluate_math.py` L144가 `max_lora_rank=64` 하드코딩. r>64로 학습하면 평가에서 실패한다 |
| 10 | `boxed` 추출 불일치 | `evaluate_math.py`는 마지막 `\boxed`를(think 블록 포함), `grpo_train.py`는 마지막 `</think>` 이후 첫 `\boxed`를 찾는다 |

## 구현 구조와 검증 경로

Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models


### 실행과 구성

`data_collator.py`, `grpo_train.py`, `opsd_train.py`, `opsd_trainer.py`, `sft_train.py`, `eval/evaluate_math.py`, `eval/run_eval.sh`, `eval/run_eval_nonthink.sh`

### 모듈 연결

| 호출 또는 재노출 모듈 | 참조하는 로컬 모듈 |
|---|---|
| `opsd_train.py` | `opsd_trainer.py` |
| `opsd_trainer.py` | `data_collator.py` |

### 코드에서 찾을 수 있는 동작

| 구현 위치 | 함수 또는 타입 |
|---|---|
| `data_collator.py` | `SelfDistillationDataCollator`, `__init__`, `__call__` |
| `grpo_train.py` | `CustomScriptArguments`, `extract_boxed_answer`, `_preprocess_for_parse`, `reward_correctness`, `make_format_prompt` |
| `opsd_train.py` | `CustomScriptArguments` |
| `opsd_trainer.py` | `EMAUpdateCallback`, `__init__`, `on_step_end`, `GOLDVLLMSyncCallback`, `OPSDTrainer` |
| `sft_train.py` | `make_format_fn`, `format_example` |
| `eval/evaluate_math.py` | `extract_boxed_answer`, `grade_answer`, `load_vllm_model`, `evaluate_math500`, `main` |
| `scripts/download_data_a100.sh` | `show` |

### 적용 문서

- `docs/ARCHITECTURE.md` (473행)

### 구성요소 간 처리 흐름

- `grpo_train.py:87` · `reward_correctness` → {`extract_boxed_answer`, `_preprocess_for_parse`}
- `eval/evaluate_math.py:170` · `evaluate_math500` → {`extract_boxed_answer`, `grade_answer`}

검토 기준 커밋은 `eb1d0edf5a2f27af6609271c87624868a9ad8cd8`입니다.
