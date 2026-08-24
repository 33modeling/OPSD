# OPSD 코드 구조 (CODE)

파일·모듈·함수 단위 상세 설명이다. 모든 라인 번호와 수치는 저장소 코드를 직접 읽어 확인한
값이다. 설계 배경은 [ARCHITECTURE.md](ARCHITECTURE.md), 실행 절차는 [USAGE.md](USAGE.md).

---

## 1. 파일 인벤토리

| 경로 | 라인 | 역할 |
|---|---:|---|
| `opsd_trainer.py` | 1,537 | `OPSDTrainer` + 콜백 2종. 저장소 핵심 |
| `eval/evaluate_math.py` | 765 | vLLM 기반 수학 벤치마크 평가 |
| `grpo_train.py` | 311 | GRPO 베이스라인 진입점 |
| `opsd_train.py` | 298 | OPSD 학습 진입점 |
| `data_collator.py` | 206 | student/teacher 프롬프트 생성 collator |
| `sft_train.py` | 153 | SFT 베이스라인 진입점 |
| `scripts/setup_env_h100.sh` | 223 | H100 프로파일 환경변수 |
| `scripts/setup_env_a100.sh` | 199 | A100 프로파일 환경변수 |
| `scripts/run_opsd_a100.sh` | 104 | 모델 크기별 학습 래퍼 (H100도 이 파일로 exec) |
| `scripts/install_a100.sh` | 85 | venv 생성 + pip 스택 설치 |
| `scripts/eval_a100.sh` | 45 | 평가 래퍼 |
| `scripts/download_models_a100.sh` | 41 | Qwen3 가중치 내려받기 |
| `scripts/download_data_a100.sh` | 39 | 학습/평가 데이터셋 캐시 |
| `scripts/preflight_a100.sh` | 35 | 사전 점검 |
| `scripts/run_opsd_{1b,4b,8b}.sh` | 각 37 | 상류 논문 실험 스크립트 (thinking) |
| `scripts/run_opsd_{4b,8b}_nonthink.sh` | 각 39 | non-thinking 실험 스크립트 |
| `scripts/run_grpo.sh` | 31 | GRPO 실행 |
| `scripts/run_sft.sh` | 20 | SFT 실행 |
| `scripts/{install,preflight,run_opsd,eval,download_models,download_data}_h100.sh` | 각 7 | A100 스크립트로 `exec`하는 얇은 shim |
| `eval/run_eval.sh` | 24 | thinking 모드 평가 루프 |
| `eval/run_eval_nonthink.sh` | 15 | non-thinking 평가 |
| `accelerate.yaml` / `.a100` / `.h100` | 24 / 25 / 25 | DeepSpeed ZeRO-2 설정 |
| `environment.yml` | 35 | conda 환경 정의 |

합계 37파일 / 4,998줄. 테스트·CI·패키징 파일은 없다.

---

## 2. `opsd_trainer.py` (1,537줄)

### 2.1 파일 구조

| 심볼 | 라인 | 길이 |
|---|---|---:|
| import 블록 | 15-81 | 67 |
| `EMAUpdateCallback` | 84-93 | 10 |
| `GOLDVLLMSyncCallback` | 96-116 | 21 |
| `OPSDTrainer.__init__` | 123-366 | 244 |
| `_set_signature_columns_if_needed` | 368-379 | 12 |
| `generalized_jsd_loss` (staticmethod) | 382-479 | 98 |
| `_update_ema` | 481-554 | 74 |
| `_ema_teacher_context` (contextmanager) | 557-624 | 68 |
| `compute_loss` | 626-753 | 128 |
| `generate_teacher_reasoning` | 755-793 | 39 |
| `generate_on_policy_outputs` | 795-852 | 58 |
| `_generate_on_policy_outputs_vllm` | 855-1041 | 187 |
| `_generate_teacher_reasoning_vllm` | 1043-1144 | 102 |
| `_sync_fsdp_params_to_vllm` | 1146-1173 | 28 |
| `_move_model_to_vllm` | 1175-1245 | 71 |
| `_wake_vllm_if_needed` | 1247-1250 | 4 |
| `_save_generation_outputs` | 1252-1285 | 34 |
| `training_step` | 1288-1461 | 174 |
| `log` | 1463-1537 | 75 |

클래스 속성: `_tag_names = ["trl", "opsd"]`, `_name = "OPSD"` (L120-121).
상속: `SFTTrainer` (trl). 설정 타입: `GOLDConfig` (`trl.experimental.gold`).

### 2.2 콜백 2종

**`EMAUpdateCallback.on_step_end`** (L90-93)
`self.trainer.use_ema_teacher and self.trainer.accelerator.sync_gradients`일 때만
`_update_ema()`를 부른다. `sync_gradients` 조건이 gradient accumulation 사이클의 마지막,
즉 optimizer가 실제로 step한 시점만 골라 준다.

**`GOLDVLLMSyncCallback.on_step_end`** (L102-116)
세 조건을 모두 만족할 때 `_move_model_to_vllm()`을 호출하고 `_last_vllm_sync_step`을 갱신한다.
1. `use_vllm`
2. `state.global_step != _last_vllm_sync_step` (같은 step 중복 동기화 방지)
3. `state.global_step % vllm_sync_frequency == 0`
4. 추가로 `accelerator.sync_gradients` 확인 (DeepSpeed 안정 시점)

### 2.3 `__init__` (L123-366) — 244줄이 하는 일

순서대로 정리하면 다음과 같다.

1. **모델 식별자 보관** (L148-152). `model`이 문자열이면 그대로, 객체면 `config._name_or_path`.
   `args.student_model_revision`이 있으면 `model_init_kwargs["revision"]`에 주입한다.
2. **기본 collator 주입** (L155-162). `data_collator`가 None이면
   `SelfDistillationDataCollator(tokenizer=processing_class, max_length=args.max_length,
   reason_first=..., student_thinking=..., teacher_thinking=...)`를 만든다.
3. **`super().__init__`** (L164-176) — `SFTTrainer` 초기화. 여기서 모델 로드, PEFT 래핑,
   accelerator 준비가 끝난다.
4. **dropout 비활성화** (L178-179). `args.disable_dropout`이면 `disable_dropout_in_model`.
   student/teacher가 같은 가중치를 쓰므로 dropout이 두 forward에서 다르게 걸리면 안 된다.
5. **하이퍼파라미터 보관** (L181-193): `lmbda`, `beta`, `temperature`, `top_p`, `seq_kd`,
   `use_thinking_machines_loss`, `fixed_teacher`, `reason_first`, `top_k_loss`,
   `jsd_token_clip`, `use_ema_teacher`, `ema_decay`, `_ema_params=None`.
6. **상호 배타 검증** (L195-205):
   - `fixed_teacher=True` + `peft_config is None` → `ValueError`
   - `use_ema_teacher` + `fixed_teacher` 동시 지정 → `ValueError`
7. **모드 배너 출력** (L207-227). EMA / fixed teacher / reason first 각각.
8. **on/off-policy 손실 누산기 초기화** (L229-233).
9. **`GenerationConfig` 2개 생성** (L241-271):
   - `self.generation_config`: `max_new_tokens=args.max_completion_length`,
     `temperature=args.temperature`, `top_p`, `top_k`, `do_sample=True`,
     `pad_token_id`, `use_cache=True`. 모델에 `eos_token_id`가 있으면 복사.
   - `self.reasoning_generation_config`: `max_new_tokens=getattr(args,
     "max_reasoning_length", 4096)`. `reason_first` 전용.
10. **로깅 상태 초기화** (L273-288).
    `maxlen = num_processes × per_device_train_batch_size × steps_per_generation`으로
    `deque`를 만들어 마지막 최적화 스텝 분량만 남긴다.
11. **vLLM 초기화** (L290-366). `server`면 `VLLMClient` + `init_communicator()`.
    `colocate`면 tensor-parallel 하위 그룹 생성 → `RANK`/`LOCAL_RANK`/`WORLD_SIZE` 환경변수
    설정 → `LLM(...)` 인스턴스화. 인자 중 특기할 것:
    - `max_num_seqs = per_device_train_batch_size × gradient_accumulation_steps` (L344-345)
    - `max_model_len = args.max_length` (L346)
    - `distributed_executor_backend="external_launcher"` (L347)
    - `seed = process_index // vllm_tensor_parallel_size` (L349) — TP 그룹 내 동일 시드로
      샘플링 결과를 맞춘다
    - `enable_sleep_mode`면 즉시 `sleep(level=2)` (L353-354)
    마지막에 `accelerator.wait_for_everyone()`으로 프로세스 desync를 막고
    `GOLDVLLMSyncCallback`을 등록한다.

### 2.4 `generalized_jsd_loss` (L382-479)

시그니처:

```python
generalized_jsd_loss(student_logits, teacher_logits, labels=None, beta=0.5,
                     temperature=1.0, reduction="batchmean",
                     logits_are_probs=False, top_k=None, token_clip=None)
```

단계별 동작:

| 단계 | 라인 | 내용 |
|---|---|---|
| 확률 입력 처리 | 422-424 | `logits_are_probs=True`면 `clamp_min(1e-8)` 후 로그. (호출부 없음 — 미사용) |
| temperature | 427-428 | 양쪽 logits를 `/ temperature`. T² 보정 없음 |
| top-k | 430-435 | teacher logits의 top-k 인덱스로 양쪽 gather → `[B, G, K]` |
| log-softmax | 438-439 | 남은 축에서 정규화 (top-k면 K개 위에서 재정규화) |
| β=0 | 441-442 | `F.kl_div(student_lp, teacher_lp, log_target=True)` → `p_T(log p_T − log p_S)` = KL(T‖S) |
| β=1 | 443-444 | 인자 뒤집어 KL(S‖T) |
| 0<β<1 | 445-460 | `M = logsumexp([log p_S + log(1−β), log p_T + log β])`; `jsd = β·KL(T‖M) + (1−β)·KL(S‖M)` |
| clipping | 462-464 | `jsd.clamp(max=token_clip)` — **아직 `[B,G,V]` 형태**, 즉 어휘 항 단위 |
| 마스킹 | 466-469 | `mask = labels != -100`; `jsd = jsd[mask]` → `[N_tok, V]` |
| reduction | 471-479 | `batchmean`이면 `jsd.sum() / mask.sum()`; `sum`/`mean`/기타 원본 반환 |

`F.kl_div(input, target, log_target=True)`의 원소값은 `exp(target)·(target − input)`이다.
따라서 `F.kl_div(student_log_probs, teacher_log_probs)`는 수학적으로 KL(teacher‖student),
즉 **forward KL**이다. PyTorch 인자 순서가 수식과 반대라는 점은 코드 주석 L455에도 적혀 있다.

`batchmean` + labels 조합에서 분자는 어휘 축까지 합산한 값, 분모는 유효 토큰 수다. 즉 반환값의
단위는 "유효 토큰당 평균 KL"이다. `labels=None`이면 `jsd.sum() / jsd.size(0)`으로 배치 크기
나눗셈이 되어 의미가 달라진다(호출부는 항상 labels를 준다).

### 2.5 `_update_ema` (L481-554)

`ema = decay·ema + (1−decay)·student`를 `requires_grad=True`인 파라미터에 대해서만 적용한다.
첫 호출은 **초기화 전용**이며 decay를 적용하지 않고 `return`한다(L520, L544). 즉 EMA teacher는
첫 optimizer step 시점의 가중치에서 출발한다.

ZeRO-3 분기(L504-529)는 `deepspeed.zero.GatheredParameters(params_list)`를
`modifier_rank` 없이(= 읽기 전용 gather) 감싼다. EMA 텐서는 shard가 아닌 **전체 크기 사본**이
되며, 이는 `_ema_teacher_context`가 gather된 파라미터와 직접 교환하기 위해 필요하다.
device 불일치가 있으면 EMA 버퍼를 파라미터 쪽으로 옮긴다(L526-528, L551-553).

### 2.6 `_ema_teacher_context` (L557-624)

`@contextmanager`. `_ema_params is None`이면 아무것도 하지 않고 `yield`한다 → step 0에서는
사실상 dynamic teacher다.

- **ZeRO-3 경로** (L581-607): `GatheredParameters(params_list, modifier_rank=0)` 안에서
  `param.data.clone()`으로 student 값을 저장하고 `copy_(ema)`로 덮어쓴다. `finally`에서
  원복. `modifier_rank=0`이므로 context 종료 시 rank-0의 (복원된) 값으로 재분할된다.
- **일반 경로** (L608-624): `param.data`를 EMA 텐서로 **참조 교체**(`param.data = ema`)하고
  `finally`에서 되돌린다. clone이 없어 더 싸다.

docstring L565-569는 ZeRO-3에서 `param.data`를 직접 대입하면 shard 라이프사이클이 깨져
gradient checkpoint 재계산 시 크기 불일치 오류가 난다고 기록하고 있다. 두 경로를 나눈 이유다.

### 2.7 `compute_loss` (L626-753)

입력 딕셔너리에서 읽는 키: `student_prompt_length`, `teacher_prompt_length`,
`student_input_ids`, `student_attention_mask`, `teacher_input_ids`,
`teacher_attention_mask`, `labels`.

```python
student_prompt_len = inputs["student_prompt_length"]          # 스칼라
teacher_prompt_len = inputs["teacher_prompt_length"]          # 스칼라
sampled_token_ids  = inputs["student_input_ids"][:, student_prompt_len:]   # [B, G]
shifted_labels     = inputs["labels"][:, student_prompt_len:]              # [B, G]
```

**student forward** (L639-657). `logits[:, P_s-1:-1, :]` → `[B, G, V]`.
`use_thinking_machines_loss`면 즉시 log_softmax + gather로 `[B, G]`까지 줄이고
`del student_logits, student_log_probs`. 아니면 logits를 그대로 들고 간다.

**teacher forward** (L671-702). `torch.no_grad()` + teacher context(6절) 안에서 실행하고
`logits[:, P_t-1:-1, :]`로 자른다. 같은 방식으로 필요 없는 텐서를 즉시 해제한다.

**손실** (L704-745).
- tinker 경로: `advantage = (teacher_lp_sampled − student_lp_sampled).detach()` →
  마스킹 → `loss = -(advantage * student_lp_masked).mean()`
- 기본 경로: `generalized_jsd_loss(student_logits_for_loss, teacher_logits_for_loss,
  labels=shifted_labels, beta=self.beta, temperature=self.temperature,
  top_k=self.top_k_loss, token_clip=self.jsd_token_clip)`

`return_outputs=True`면 로컬에 정의한 `MinimalOutput` 클래스(L662-666, 필드는 `loss` 하나)에
손실만 담아 튜플로 돌려준다. logits를 반환 객체에 담지 않으려는 의도적 처리다.

메모리 해제 지점: L653, L668-669(`empty_cache`), L696, L701-702, L747.

### 2.8 생성 관련 메서드

**`generate_on_policy_outputs`** (L795-852) — transformers 경로.
`model.config.use_cache`와 `generation_config.use_cache`를 임시로 `True`로 올렸다가
`finally`에서 원복한다(gradient checkpointing이 켜져 있으면 학습 중에는 `use_cache=False`이기
때문). 생성 통계(경과 시간, prompt 수, 총 토큰, tok/s)를 stdout에 찍는다.
반환은 `(generated_tokens, new_attention_mask, new_labels)`. 이 함수가 만든 `new_labels`는
`training_step`에서 쓰이지 않고 버려진다(L1376에서 `_`로 받는다) — 라벨은 `training_step`이
다시 만든다.

**`_generate_on_policy_outputs_vllm`** (L855-1041) — vLLM 경로, 187줄.
1. `student_prompts`를 `skip_special_tokens=False`로 디코드하고 pad 토큰 **문자열**을 제거
   (L861-869).
2. 샘플링 파라미터를 `generation_config` + `self.args`에서 수집:
   `top_k`는 0/None이면 vLLM 관례인 `-1`로 변환(L885), `top_p`/`repetition_penalty`/`min_p`/
   `presence_penalty`는 `hasattr` 확인 후 `self.args`에서 읽는다(L887-890).
3. `server` 모드면 `gather_object` → 메인 프로세스만 `vllm_client.generate` →
   `broadcast_object_list` → 프로세스별 slice (L895-917).
   `colocate` 모드면 TP 그룹 내 `all_gather_object`로 프롬프트를 모으고, 생성 후
   `tp_slice`로 자기 몫만 취한다(L937-959).
4. completion을 `max_completion_length`로 **강제 패딩/절단**(L996-1018)해 길이를 통일한 뒤
   프롬프트와 `cat`한다. 이 강제 통일 때문에 `[B, P+G]` 고정 shape이 보장되고,
   `compute_loss`의 스칼라 슬라이싱이 성립한다.
5. `new_labels`, `new_attention_mask`를 만들고 completion 텍스트를 디코드해 반환.
   반환 5-튜플: `(new_input_ids, new_attention_mask, new_labels, prompts_text_with_special,
   completion_texts)`.

프롬프트 재토큰화(L981-992)는 `padding="longest"`, `add_special_tokens=False`,
`max_length = args.max_length − max_completion_length`(양수 보장)로 수행한다.

**`generate_teacher_reasoning`** (L755-793) / **`_generate_teacher_reasoning_vllm`**
(L1043-1144) — `reason_first` 전용. 후자는 프롬프트를 `skip_special_tokens=True`로
디코드하는 점이 rollout 경로와 다르다(L1052-1055). 반환은 `[prompt][reasoning]`을 이어 붙인
토큰 텐서다.

### 2.9 vLLM 가중치 동기화

**`_sync_fsdp_params_to_vllm`** (L1146-1173). 자식부터 재귀(post-order)하며 `FSDP` 인스턴스를
만나면 `summon_full_params(recurse=False, writeback=False)`로 그 레벨만 펼친다. 파라미터 이름에서
`_fsdp_wrapped_module.`, `_checkpoint_wrapped_module.` 접두어를 제거하고 `visited` 집합으로
중복 방문을 막는다. 전체를 한 번에 펼치지 않아 피크 메모리가 낮다.

**`_move_model_to_vllm`** (L1175-1245). 분기 구조:

```
zero_stage_3 여부로 gather_if_zero3 = GatheredParameters | nullcontext 결정
colocate + sleep 모드면 wake_up(tags=["weights"])
├─ PEFT 모델
│   with gather_if_zero3(all params):
│       merge_adapter()
│       ├─ FSDP  → _sync_fsdp_params_to_vllm(self.model)
│       └─ 그 외 → 이름 정규화 후 개별 load_weights
│              "base_model.model." 접두어 제거, ".base_layer" 제거
│              self.model.prefix 포함 이름 skip (LoRA 전용 텐서)
│              "original_module" 포함 이름 skip
│              "modules_to_save.default." 제거
│       unmerge_adapter()
└─ 비 PEFT
    ├─ FSDP  → _sync_fsdp_params_to_vllm
    └─ 그 외 → 파라미터별 gather 후 load_weights
마지막에 reset_prefix_cache()
```

### 2.10 `training_step` (L1288-1461)

```
1. on_policy = True                                   (L1305, 하드코딩)
2. reason_first면 REASONING PHASE                     (L1308-1362)
   - unwrap_model_for_generation 안에서 teacher reasoning 생성
   - 1% 확률로 샘플 출력                              (L1329)
   - teacher_prompts = [reasoning_prompt][reasoning][transition_tokens]  (L1345-1352)
   - teacher_prompt_attention_mask, teacher_prompt_length 갱신
3. GENERATION PHASE                                   (L1364-1385)
   - use_vllm → _wake_vllm_if_needed() 후 vLLM 경로
   - 아니면 unwrap_model_for_generation + generate_on_policy_outputs
4. 시퀀스 조립                                        (L1387-1407)
   - student_input_ids / student_attention_mask
   - teacher_input_ids = cat([teacher_prompts, generation_ids])
   - teacher_attention_mask: pad 위치 0
5. 라벨 생성                                          (L1409-1419)
   for i in range(B): labels[i, :student_prompt_lengths_per_example[i]] = -100
   labels[labels == pad_token_id] = -100
6. 텍스트 로그 적재 + generation 버퍼 축적            (L1421-1429)
7. 1% 확률로 프롬프트/완성 샘플 출력                  (L1432-1439)
8. loss = super().training_step(model, inputs, num_items_in_batch)   (L1441)
9. global_step % 5 == 0 이고 sync_gradients면 generations JSON 저장   (L1444-1449)
10. on/off-policy 손실 누산 (step_equiv = 1/grad_accum)              (L1451-1460)
```

5번의 이중 마스킹이 중요하다. 첫 줄은 예제별 **실제** prompt 길이까지 마스킹하고, 둘째 줄이
프롬프트 우측 패딩 구간과 completion 쪽 pad를 모두 처리한다.

### 2.11 `log` (L1463-1537)

1. `mode = "train" if self.model.training else "eval"`.
2. `self._metrics[mode]`의 리스트들을 평균 낸다. **이 딕셔너리에 값을 넣는 코드가 저장소에
   없으므로 항상 빈 dict다.**
3. train 모드면 on/off-policy 누산기 4개를 `float64` 텐서로 만들어 분산 환경에서
   `all_reduce(SUM)` 하고, `on_eq > 0`이면 `logs["on_policy_loss"]`,
   `off_eq > 0`이면 `logs["off_policy_loss"]`를 소수 4자리로 기록한 뒤 누산기를 리셋한다.
   `on_policy`가 항상 True이므로 **`off_policy_loss`는 실제로 기록되지 않는다.**
4. eval 모드면 metric 키에 `eval_` 접두어를 붙인다.
5. `super().log(...)` 호출 후 `_metrics[mode].clear()`.
6. 메인 프로세스이고 `log_completions`가 켜져 있고 `global_step % log_completion_steps == 0`
   이면 prompt/completion을 pandas DataFrame으로 만들어 `wandb.Table`로 올린다.
   `wandb_log_unique_prompts`면 prompt 기준 중복 제거, `num_completions_to_print`면
   `random_state=42`로 샘플링한다(L1533-1536).

---

## 3. `data_collator.py` (206줄)

클래스 하나: `SelfDistillationDataCollator`.

### 3.1 `__init__` (L15-49)

| 인자 | 기본값 | 비고 |
|---|---|---|
| `tokenizer` | — | 공유 객체. 이 생성자가 `padding_side`를 변경한다 |
| `max_length` | 2048 | `OPSDTrainer`는 `args.max_length`를 넘긴다 (스크립트 기본 20000) |
| `reason_first` | **True** | 클래스 기본값. 단 `OPSDTrainer`가 항상 명시적으로 넘기므로 실효 기본은 False |
| `student_thinking` | False | Qwen3 `enable_thinking` |
| `teacher_thinking` | True | Qwen3 `enable_thinking` |

고정 문자열 두 개를 필드로 갖는다.
- `reason_first_prompt` (L30-35): 참조 풀이를 분석·설명하되 `<think>` 태그를 쓰지 말고
  자기 풀이를 유도하지 말라는 지시.
- `transition_prompt` (L37-43): 참조 풀이를 이해했으면 베끼지 말고 자기 표현·독립 추론으로
  같은 답에 도달하라는 지시. 단계적 사고, 다른 접근 탐색, 되짚기를 권한다.

L46-49에서 `padding_side` 변경 사실과 `reason_first` 모드를 stdout에 출력한다.

### 3.2 `__call__` (L51-206)

예제별 프롬프트 문자열 생성(L60-110) → 토큰화(L112-204) 순서다.

**Student** (L67-74):
```
Problem: {problem}\n\nPlease reason step by step, and put your final answer within \boxed{}.
```
→ `apply_chat_template(tokenize=False, add_generation_prompt=True,
enable_thinking=self.student_thinking)`

**Teacher, `reason_first=False`** (L97-110): 문제 + `=== Reference Solution Begin/End ===`로
감싼 정답 풀이 + `transition_prompt` + 최종 지시문. `enable_thinking=self.teacher_thinking`.

**Teacher, `reason_first=True`** (L76-94): 대신 `teacher_reasoning_prompts`를 만든다
(`=== Reference Reasoning Start/End ===` + `reason_first_prompt`). 이때
`apply_chat_template` 호출에 `enable_thinking` 인자가 **없다**(L87-89) — 즉 이 경로는
`teacher_thinking` 설정을 따르지 않고 tokenizer 기본값을 쓴다. `teacher_prompts`에는 빈
문자열 placeholder를 넣고, 실제 teacher 프롬프트는 `training_step`이 조립한다.

**토큰화 패턴** (student 기준 L113-131, teacher/reasoning도 동일):
```python
enc_no_pad = tok(prompts, padding=False, truncation=True, max_length=self.max_length)
lengths    = [len(ids) for ids in enc_no_pad["input_ids"]]
max_len    = max(lengths)
enc        = tok(prompts, padding="max_length", truncation=True,
                 max_length=max_len, return_tensors="pt")
```
`truncation=True, max_length=self.max_length`가 1차 방어선이고, 2차 토큰화는 배치 최댓값까지만
패딩한다.

**반환 딕셔너리**

공통(L133-139): `student_prompts`, `student_prompt_attention_mask`,
`student_prompt_length`(스칼라), `student_prompt_lengths_per_example`(텐서).

`reason_first=True`(L170-177): `teacher_reasoning_prompts`,
`teacher_reasoning_attention_mask`, `teacher_reasoning_prompt_length`,
`teacher_transition_tokens`. 마지막 것은 `"\n{transition_prompt}\nPlease reason step by
step, and put your final answer within \boxed{}."`를 배치 크기만큼 복제해 토큰화한 것으로,
chat template을 씌우지 않은 raw text다(L162-168).

`reason_first=False`(L197-204): `teacher_prompts`, `teacher_prompt_attention_mask`,
`teacher_prompt_length`, `teacher_prompt_lengths_per_example`.

마지막 키 `teacher_prompt_lengths_per_example`는 어디서도 읽히지 않는다(teacher 쪽 라벨
마스킹이 필요 없기 때문).

---

## 4. `opsd_train.py` (298줄)

### 4.1 `CustomScriptArguments` (L24-108)

`trl.ScriptArguments`를 확장한 9개 필드.

| 필드 | 타입 | 기본값 | Trainer 전달 형태 |
|---|---|---|---|
| `use_tinker_loss` | bool | False | `use_thinking_machines_loss=` |
| `fixed_teacher` | bool | False | 그대로 |
| `run_config` | str | None | 전달 안 함 (run 이름·출력 경로에만 사용) |
| `presence_penalty` | float | 0.0 | `training_args.presence_penalty`에 부착 (L264) |
| `reason_first` | bool | False | 그대로 |
| `top_k_loss` | int | 0 | `>0`이면 값, 아니면 `None` (L279) |
| `jsd_token_clip` | float | **0.05** | `>0`이면 값, 아니면 `None` (L280) |
| `use_ema_teacher` | bool | False | 그대로 |
| `ema_decay` | float | 0.999 | 그대로 |
| `student_thinking` | bool | **False** | 그대로 |
| `teacher_thinking` | bool | **True** | 그대로 |

`jsd_token_clip`의 기본값 0.05는 여기(L71-77)에 있고, README 인자 표와 일치한다.

### 4.2 `__main__` 흐름 (L111-298)

1. `TrlParser((CustomScriptArguments, GOLDConfig, ModelConfig))` (L112-113).
2. **run 이름 조립** (L118-151). `lr_str = f"{lr:.0e}".replace("e-0","e-")`,
   `effective_batch_size = per_device_bs × grad_accum × WORLD_SIZE`.
   - `run_config`가 있으면 `"{run_config}_lr{lr}_bs{bs}"`, 그리고 `output_dir`이 이미 그
     이름으로 끝나지 않으면 `output_dir / run_config`로 경로를 한 단계 내린다(L133-136).
   - 없으면 `"opsd_{model_name}_lr{..}_bs{..}_tok{max_completion_length}"`, `fixed_teacher`면
     `_fixteach` 접미.
3. **검증** (L165-168): `fixed_teacher` + `use_peft=False` → `ValueError`.
4. **WandB init** (L171-199): `LOCAL_RANK`가 "0"이거나 미설정일 때만. config에 18개 키 기록.
5. **dtype 결정** (L204-223): `torch_dtype`(문자열이면 6종 매핑) → `dtype` → 기본 `bfloat16`.
6. **`model_kwargs` 구성** (L230-243): `attn_implementation`은 미지정 시 `flash_attention_2`,
   `use_cache = not gradient_checkpointing`. 양자화 설정이 있으면 `device_map` 추가.
   결과를 `training_args.model_init_kwargs`에 넣는다.
7. **tokenizer 로드** (L247-254): `padding_side="left"`. `pad_token`이 없으면 `eos_token`.
8. **데이터셋 로드** (L266-267): `siyanzhao/Openthoughts_math_30k_opsd` 하드코딩.
9. **Trainer 생성** (L269-285), **`LogCompletionsCallback` 조건부 추가** (L287-294),
   **`train()`**, **`save_model(output_dir)`**.

주의: 8단계에서 `eval_dataset=None`인데 7단계 뒤 L287이 `eval_strategy != "no"`일 때
`LogCompletionsCallback`을 붙인다. 평가 전략을 켜면 eval 데이터셋이 없어 실패한다.
또한 `save_model(training_args.output_dir)`은 `run_config`로 한 단계 내려간 경로를 쓴다.

---

## 5. `sft_train.py` (153줄) / `grpo_train.py` (311줄)

### 5.1 SFT

`make_format_fn(tokenizer)` (L23-43)이 `{problem}\n\nPlease reason step by step...`을 user,
`solution`을 assistant로 하는 2턴 메시지에 chat template을 씌워 `text` 필드를 만든다.
`add_generation_prompt`를 주지 않는다(전체 대화를 학습 대상으로 삼기 때문).

`train_test_split(test_size=0.01, seed=42)`로 1%를 eval로 뗀다(L136-138).
WandB entity/project가 소스에 문자열로 박혀 있다(L79-80) — OPSD 진입점이 CLI 인자를 쓰는 것과
다르다. tokenizer는 `padding_side="right"`, dtype은 `torch.bfloat16` 고정(L106).

### 5.2 GRPO

**`extract_boxed_answer`** (L49-74): 마지막 `</think>` **이후** 구간에서 첫 `\boxed{`를 찾고,
중괄호 깊이를 세어 중첩(`\boxed{\frac{1}{2}}`)을 처리한다.

**`_preprocess_for_parse`** (L77-84): `a:b` 비율 표기를 `\frac{a}{b}`로 바꿔 `math_verify`가
파싱할 수 있게 한다. 정규식은 `^\s*(-?\d+(\.\d+)?)\s*:\s*(-?\d+(\.\d+)?)\s*$`.

**`reward_correctness`** (L87-114): `parse(ground_truth)`와 `parse(전처리된 예측)`이 둘 다
None이 아닐 때만 `verify`를 시도하고(예외는 무시), 실패하면 공백 제거 + 소문자 문자열 일치로
fallback한다. MCQ 답("E" 등)을 위한 장치라고 주석에 적혀 있다. 보상은 0.0/1.0.

**데이터 컬럼이 다르다**: `make_format_prompt`(L117-132)가 `example["Question"]`,
`example["Answer"]`를 읽는다. OPSD/SFT 경로가 쓰는 `problem`/`solution`과 다른 이름이므로,
같은 데이터셋 ID를 쓰더라도 GRPO 경로는 그 컬럼이 있어야 동작한다.
`train_test_split(test_size=0.007, seed=42)` (L280).

**자동 재개** (L297-306): `output_dir` 안의 `checkpoint-*` 디렉터리를 번호순 정렬해 마지막
것을 `resume_from_checkpoint`로 넘긴다. OPSD 진입점에는 이 로직이 없다.

---

## 6. `eval/evaluate_math.py` (765줄)

### 6.1 함수 목록

| 함수 | 라인 | 역할 |
|---|---|---|
| `extract_boxed_answer` | 15-51 | `rfind("\\boxed")`로 **마지막** boxed를 찾아 중괄호 균형으로 추출 |
| `grade_answer` | 54-86 | `$`로 감싸 `parse(fallback_mode="no_fallback")` → `verify(timeout_seconds=5)`; 예외 시 정규화 문자열 비교 |
| `load_vllm_model` | 89-167 | vLLM `LLM` 생성 + tokenizer 로드 + dtype 정보 출력 |
| `evaluate_math500` | 170-547 | 데이터셋 로드, 프롬프트 구성, 배치 생성, 채점, 지표 집계, JSON 저장 |
| `main` | 550-762 | argparse 17개 인자, LoRARequest 구성, 실행 |

### 6.2 지원 벤치마크와 필드 매핑

| `--dataset` | HF ID | split | 문제 필드 | 정답 필드 |
|---|---|---|---|---|
| `math500` | `HuggingFaceH4/MATH-500` | test | `problem` | `solution`에서 boxed 추출 |
| `aime24` | `HuggingFaceH4/aime_2024` | train | `problem` | `answer` |
| `aime25` | `yentinglin/aime_2025` | train | `problem` | `str(answer)` |
| `hmmt25` | `MathArena/hmmt_feb_2025` | train | `problem` | `str(answer)` |
| `amc23` | `math-ai/amc23` | test | `question` | `answer` |
| `minerva` | `math-ai/minervamath` | test | `question` | `answer` |
| `amo-bench` | `meituan-longcat/AMO-Bench` | test | `prompt` | `answer` |

`aime25`, `hmmt25`는 `trust_remote_code=True`로 로드한다(L238, L241).

### 6.3 지표 3종

`val_n`개 샘플을 문제당 생성하고 세 가지를 센다.
- **Pass@n** (L429-430): 하나라도 맞으면 1.
- **Average@n** (L431, L488): 정답 개수 총합 / 전체 샘플 수. README 표의 "Avg@12"가 이것이다.
- **Majority Vote@n** (L418-426): 형식이 맞는 예측 중 `Counter.most_common(1)`로 최빈 답을
  고르고 채점.

`format_rate`는 `\boxed{}` 추출에 성공한 비율이다.

### 6.4 argparse 기본값

| 인자 | 기본값 |
|---|---|
| `--dataset` | `math500` |
| `--max_new_tokens` | 38912 |
| `--enable_thinking` | True (`--no_thinking`으로 해제) |
| `--temperature` | 1.0 |
| `--top_p` | None → thinking이면 **0.95**, 아니면 0.8로 자동 설정 (L653-654) |
| `--top_k` | -1 (비활성) |
| `--min_p` | 0.0 |
| `--presence_penalty` | 0.0 |
| `--val_n` | **6** (`run_eval.sh`는 12를 명시) |
| `--gpu_memory_utilization` | 0.9 |
| `--tensor_parallel_size` | 1 |
| `--max_model_len` | None → thinking이면 40960, 아니면 32768 (L114-119) |
| `--base_model` | 상류 개발 환경의 절대경로 문자열 |

`--output_file` 미지정 시 파일명을 자동 조립한다(L668-678):
`eval_results/eval_results_{dataset}_{base}_{ckpt_parent}_{ckpt_name}_{thinking|nonthinking}_temp{T}_valn{N}.json`.

### 6.5 LoRA 처리

`load_vllm_model`(L132-150)이 `adapter_model.safetensors` 또는 `adapter_model.bin` 존재를
확인하고, 있으면 `enable_lora=True`, **`max_lora_rank=64`**, `max_loras=1`,
`max_cpu_loras=1`을 켠다. rank 64는 하드코딩이며 학습 스크립트의 `--lora_r 64`와 맞춰져 있다.
`main`(L716-735)은 별도로 `LoRARequest("checkpoint_lora", 1, checkpoint_dir)`를 만든다.
`lora_request.lora_path`가 None이면 L373-376이 "zero3 + peft 조합 문제일 수 있으니 zero2를
쓰라"는 진단 메시지와 함께 예외를 던진다.

`enforce_eager=True`, `distributed_executor_backend="mp"`가 고정이다(L128-129).

---

## 7. 설정 파일과 스크립트

### 7.1 accelerate 설정 3종

세 파일 모두 DeepSpeed ZeRO **stage 2**, `offload_optimizer_device: cpu`,
`overlap_comm: true`, `contiguous_gradients: true`, `gradient_clip: 1`,
`gradient_accumulation_steps: auto`, `mixed_precision: bf16`, `num_machines: 1`이다.

| 파일 | `num_processes` | `main_process_port` |
|---|---:|---:|
| `accelerate.yaml` | 4 | 13378 |
| `accelerate.a100.yaml` | 1 | 13378 |
| `accelerate.h100.yaml` | 1 | 13379 |

세 파일 모두 실행 시 `--num_processes`와 `--main_process_port`로 덮어써진다.
ZeRO-2를 쓰는 이유는 6.5절의 진단 메시지가 시사한다 — ZeRO-3 + PEFT 조합에서 LoRA 가중치가
비어 나오는 문제가 관측되었다.

### 7.2 `environment.yml`

Python 3.10, 전부 pip 의존성. 핵심 핀:
`torch==2.8.0`, `torchvision==0.23.0`, `torchaudio==2.8.0`, `accelerate==1.11.0`,
`transformers==4.57.1`, `trl==0.26.0`, `datasets==3.6.0`, `deepspeed==0.18.2`,
`peft==0.17.1`, `bitsandbytes==0.48.2`, `wandb==0.22.3`, `vllm==0.11.0`,
`xformers==0.0.32.post1`, `triton==3.4.0`, `math-verify==0.8.0`.

파일 상단 주석에 호환성 근거가 적혀 있다: vLLM 0.11.0이 torch 2.8.0 계열을 고정하고,
trl 0.26.0이 `transformers>=4.56.1` 및 `vllm>=0.10.2,<0.12.0`을 요구한다.
`flash-attn==2.8.3`은 이 파일에 없고 별도 pip 설치다(빌드 격리 비활성 필요).

### 7.3 상류 실험 스크립트 공통 인자

`run_opsd_1b/4b/8b.sh`와 non-thinking 두 개가 공유하는 값:

```
--learning_rate 5e-6          --max_grad_norm 0.1
--num_train_epochs 30         --max_completion_length 1024
--save_steps 25               --logging_steps 2
--attn_implementation flash_attention_2   --torch_dtype bfloat16
--max_length 20000            --beta 0
--use_vllm --vllm_mode colocate
--vllm_gpu_memory_utilization 0.6         --vllm_tensor_parallel_size 1
--use_peft --lora_r 64 --lora_alpha 128
--lora_target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj
--temperature 1.1 --top_p 0.95 --top_k 20
--lmbda 1 --fixed_teacher     --wandb_project OPSD
```

차이가 나는 부분만 정리하면:

| 스크립트 | GPU | per-device bs | grad accum | **유효 배치** | `jsd_token_clip` | thinking |
|---|---:|---:|---:|---:|---|---|
| `run_opsd_1b.sh` (Qwen3-1.7B) | 4 | 4 | 2 | 32 | 0.05 | 기본 |
| `run_opsd_4b.sh` | 8 | 4 | 1 | 32 | 0.05 | 기본 |
| `run_opsd_8b.sh` | 8 | 2 | 2 | 32 | 0.06 | 기본 |
| `run_opsd_4b_nonthink.sh` | 4 | 4 | 2 | 32 | 1e-6 | 양쪽 False |
| `run_opsd_8b_nonthink.sh` | 8 | 2 | 2 | 32 | 1e-7 | 양쪽 False |

다섯 스크립트 모두 유효 배치 크기가 32로 같다. `--lmbda 1`은 전달되지만 코드가 읽지 않는다
(8절 참조). thinking 기본이란 `student_thinking=False`, `teacher_thinking=True`를 뜻한다.

`--num_train_epochs 30`에 `--max_steps`가 없다. `SETUP_A100.md`의 29,434행 기준으로 유효 배치
32면 epoch당 약 920 step, 30 epoch면 약 2.8만 step이다. README는 100 step 안에서 성능이
정점을 찍는다고 기술하므로, 실사용은 조기 중단을 전제한다.

`run_sft.sh`: 8 GPU × bs 2 × accum 4 = 유효 64, 4 epoch, `--max_length 16000`, `--save_steps 20`.
`run_grpo.sh`: 8 GPU × bs 1 × accum 4 = 유효 32, `--num_generations 8`,
`--max_completion_length 16000`, `--temperature 1.2`, `--num_iterations 2`,
`--loss_type grpo`, `--scale_rewards group`, `--beta 0.0`(GRPO의 `beta`는 reference 정책
KL 계수이므로 0은 KL 페널티 없음을 뜻한다. OPSD의 `--beta`와 의미가 완전히 다르다).
`CUDA_VISIBLE_DEVICES=0,...,7`을 스크립트 앞머리에 직접 박아 둔 유일한 스크립트다.

### 7.4 fork 환경 레이어

`setup_env_a100.sh`(199줄)와 `setup_env_h100.sh`(223줄)는 `source`용이다. 두 파일의 구조는
같고 기본 프로파일만 다르다.

내보내는 환경변수 그룹:
- 경로: `OPSD_REPO_ROOT`, `OPSD_WORK`, `OPSD_OUTPUT_ROOT`, `OPSD_LOG_ROOT`,
  `OPSD_DATA_ROOT`, `OPSD_VENV`, `OPSD_ACCELERATE_CONFIG`, `PIP_CACHE_DIR`
- HF 캐시: `HF_HOME`, `HF_DATASETS_CACHE`, `HF_HUB_CACHE`, `TRANSFORMERS_CACHE`
- 오프라인: `HF_HUB_OFFLINE`, `HF_DATASETS_OFFLINE`, `TRANSFORMERS_OFFLINE` 기본 1
  (다운로드 스크립트만 자기 서브프로세스에서 0으로 뒤집는다)
- 모델: `OPSD_MODELS_DIR`, `HFID_QWEN3_{17B,4B,8B}`,
  `MODEL_PATH_QWEN3_{17B,4B,8B}` (여러 후보 경로 중 실재하는 첫 항목 선택)
- 실행: `OPSD_NUM_GPUS`, `OPSD_CUDA_VISIBLE_DEVICES`, `VLLM_WORKER_MULTIPROC_METHOD=spawn`,
  `TOKENIZERS_PARALLELISM=false`, `WANDB_PROJECT`
- 그 외: `CUDA_HOME` 자동 탐색 후 `PATH`/`LD_LIBRARY_PATH` 보강, `ulimit -c 0`

정의하는 셸 함수: `opsd_activate`(venv 활성화 + `PYTHONPATH`에 repo 추가),
`opsd_print_env`(주요 변수 출력).

GPU 수 결정 로직이 두 프로파일에서 다르다.
- A100: 인자 → `OPSD_NUM_GPUS` → `nvidia-smi -L` 개수. 허용값 1/2/4/8, 벗어나면 경고.
- H100: 인자 → `OPSD_NUM_GPUS` → **`CUDA_VISIBLE_DEVICES` 항목 수** → `nvidia-smi -L`.
  최대 4로 상한을 건다. 허용값 1/2/3/4.

`setup_env_*.sh`는 필수 경로가 없어도 셸을 종료하지 않고 경고만 출력한다(`_opsd_warn`).

**H100 스크립트 6개는 전부 7줄짜리 shim**이다. `OPSD_SETUP_SCRIPT`와 `OPSD_PROFILE_LABEL`을
export한 뒤 대응하는 A100 스크립트를 `exec`한다. 즉 실제 로직은 A100 파일 하나에만 있다.

`run_opsd_a100.sh`(104줄)의 모델별 기본값:

| 인자 | 모델 경로 | bs | accum | clip | 태그 |
|---|---|---:|---:|---|---|
| `1.7b`/`1b`/`17b` | `$MODEL_PATH_QWEN3_17B` | 4 | 2 | 0.05 | `qwen3_1_7b` |
| `4b` | `$MODEL_PATH_QWEN3_4B` | 2 | 2 | 0.05 | `qwen3_4b` |
| `8b` | `$MODEL_PATH_QWEN3_8B` | 1 | 4 | 0.06 | `qwen3_8b` |

상류 스크립트와 다르다. 4 GPU 기준 유효 배치는 1.7b 32, 4b 16, 8b 16으로, 상류의 32와
차이가 난다. 오버라이드 가능한 변수는 `OPSD_PER_DEVICE_TRAIN_BATCH_SIZE`,
`OPSD_GRADIENT_ACCUMULATION_STEPS`, `OPSD_JSD_TOKEN_CLIP`, `OPSD_MAX_COMPLETION_LENGTH`,
`OPSD_MAX_LENGTH`, `OPSD_NUM_TRAIN_EPOCHS`, `OPSD_SAVE_STEPS`, `OPSD_LOGGING_STEPS`,
`OPSD_LEARNING_RATE`, `OPSD_MAX_GRAD_NORM`, `OPSD_BETA`, `OPSD_TEMPERATURE`, `OPSD_TOP_P`,
`OPSD_TOP_K`, `OPSD_LMBDA`, `OPSD_LORA_R`, `OPSD_LORA_ALPHA`,
`OPSD_VLLM_GPU_MEMORY_UTILIZATION`, `OPSD_VLLM_TENSOR_PARALLEL_SIZE`,
`OPSD_ATTN_IMPLEMENTATION`, `OPSD_RUN_CONFIG`, `OPSD_MAX_STEPS`, `MASTER_PORT`이다.
`OPSD_MAX_STEPS`가 설정되면 `--max_steps`를 추가한다. 스크립트 인자 중 첫 번째 이후는
`"$@"`로 `opsd_train.py`에 그대로 전달된다.

`install_a100.sh`는 `environment.yml`과 같은 핀 목록을 pip에 직접 나열한다(두 곳을 따로
관리해야 한다). `OPSD_TORCH_SPEC`으로 torch 스펙만 교체할 수 있고,
`OPSD_SKIP_FLASH_ATTN=1`이면 flash-attn 설치를 건너뛴다. 마지막에 8개 모듈 버전과
`torch.cuda.is_available()`을 출력한다.

`preflight_a100.sh`는 `nvidia-smi` 후 Python으로 torch/CUDA, 모델 `config.json` 존재,
tokenizer 로드, 학습 데이터셋 2행 로드를 점검한다. 이 스크립트는 데이터 확인을 위해
`HF_DATASETS_OFFLINE=0`을 서브프로세스 안에서 되돌린다.

---

## 8. 미사용 코드 · 불일치 실측

정적 분석(AST 기반 미사용 import 검출, `self.<attr>` 읽기/쓰기 카운트)과 grep으로 확인했다.

### 8.1 대입만 되고 읽히지 않는 인스턴스 속성 (`opsd_trainer.py`)

| 속성 | 대입 위치 | 비고 |
|---|---|---|
| `self.lmbda` | L181 | GKD의 on-policy 비율. `training_step` L1305가 `on_policy=True` 하드코딩이라 무의미. 모든 스크립트가 `--lmbda 1`을 넘긴다 |
| `self.seq_kd` | L185 | sequence-level KD 플래그. teacher가 학습 시퀀스를 생성하는 경로 자체가 없다 |
| `self.top_p` | L184 | 실제 사용은 `self.args.top_p` (L887, L1066) |
| `self.use_transformers_paged` | L235 | 읽는 곳 없음 |
| `self._total_train_tokens` | L275 | 0으로 초기화만 되고 증가·조회 없음 |

`self._last_vllm_sync_step`(L364)과 `self.vllm_sync_frequency`(L363)는 콜백이
`self.trainer.<attr>` 형태로 읽으므로 사용 중이다.

### 8.2 채워지지 않는 로깅 구조

| 구조 | 생성 | 사용 | 실측 |
|---|---|---|---|
| `self._metrics` | L274 | L1466(평균), L1516(clear) | append하는 코드가 없어 항상 빈 dict |
| `_textual_logs["rewards"]` | L286 | 없음 | 읽기·쓰기 모두 없음 |
| `_textual_logs["advantages"]` | L287 | 없음 | 읽기·쓰기 모두 없음 |
| `_off_policy_loss_total` / `_off_policy_step_equiv` | L231, L233 | L1459-1460 | `on_policy=True` 고정이라 도달 불가. `off_policy_loss` 키는 로그에 나타나지 않음 |

### 8.3 미사용 import

`opsd_trainer.py` 17개: `textwrap`(L17), `warnings`(L18), `PartialState`(L28),
`IterableDataset`(L30), `is_flash_attn_2_available`·`is_liger_kernel_available`(L42),
`is_conversational`·`maybe_convert_to_chatml`·`pack_dataset`·`truncate_dataset`(L49),
`prepare_deepspeed`(L53), `DataCollatorForChatML`(L56), `PeftConfig`(L68, 타입 힌트
문자열로만 사용), `Console`·`Panel`·`Table`·`Text`(L78-81).

`eval/evaluate_math.py` 3개: `torch`(L1), `re`(L4), `tqdm`(L9).

`data_collator.py`, `opsd_train.py`, `sft_train.py`, `grpo_train.py`는 미사용 import 없음.

### 8.4 문서-코드 불일치

| 위치 | 문서 서술 | 코드 실제 |
|---|---|---|
| README L57 | `scripts/run_opsd.sh` | 해당 파일 없음. `run_opsd_1b/4b/8b.sh` 등 21개 스크립트 존재 |
| README L49-63 구조도 | 스크립트 3개, `accelerate.yaml` 1개 | 스크립트 21개, accelerate 설정 3개, `SETUP_*.md` 2개 누락 |
| README L134-136 | non-thinking 학습 스크립트 4b/8b | 1.7B non-thinking 결과 표(L237-279)는 있으나 대응 스크립트 없음 |
| README L293 | "Clip the JSD loss for each token" | L462-464는 `[B,G,V]` 상태에서 clamp → (토큰, 어휘) 항 단위 |
| README L125 | 평가 "top-p=none" | `evaluate_math.py` L653-654가 thinking 모드에서 0.95로 자동 설정 |
| README 인자 표 L287-295 | 7개 인자 | `--top_k_loss`, `--use_ema_teacher`, `--ema_decay`, `--student_thinking`, `--teacher_thinking`, `--presence_penalty` 미기재 |
| `generalized_jsd_loss` docstring L415-416 | "clips per-token divergence values" | 위와 같은 (토큰, 어휘) 항 단위 |
| collator docstring L19 | `reason_first=True` 기본 | `OPSDTrainer` 기본은 False이며 항상 명시 전달 |

### 8.5 논리적 주의 지점

1. **β 엔드포인트 불연속**: 일반식에 β=0을 넣으면 0이지만 L441-442 분기는 KL(T‖S)를
   반환한다. TRL GKD 관례를 그대로 따른 것이다.
2. **온도 결합**: `args.temperature` 하나가 rollout 샘플링(L243)과 손실 softmax(L741) 양쪽에
   쓰인다.
3. **vLLM 동기화 지연**: rollout은 마지막 동기화 시점 가중치로 만들어지고 손실은 현재
   가중치로 계산된다. importance sampling 보정 코드가 없다.
4. **오른쪽 패딩 프롬프트**: collator가 tokenizer의 `padding_side`를 `right`로 강제한다
   (L47). 비-vLLM 생성 경로에서는 decoder-only 모델에 오른쪽 패딩 프롬프트가 들어간다.
   조립된 시퀀스에서 pad가 prompt와 generation 사이에 남고, `position_ids`는 명시하지 않는다.
5. **`reason_first` + `teacher_thinking`**: reason_first 경로의 `apply_chat_template`
   호출(L87-89)에 `enable_thinking` 인자가 없어 `teacher_thinking` 설정이 반영되지 않는다.
6. **`eval_strategy` 켜기**: `opsd_train.py`가 `eval_dataset=None`을 넘기면서 L287에서
   `eval_strategy != "no"`일 때 `LogCompletionsCallback`을 추가한다.
7. **`max_lora_rank=64` 하드코딩**: `evaluate_math.py` L144. r>64로 학습한 어댑터는 평가에서
   실패한다.
8. **boxed 추출 규칙 두 가지**: `evaluate_math.py`는 텍스트 전체에서 마지막 `\boxed`
   (thinking 블록 내부도 후보), `grpo_train.py`는 마지막 `</think>` 이후 첫 `\boxed`.
9. **`generate_on_policy_outputs`의 `new_labels`**: 계산되지만 호출부에서 버려진다(L1376).
10. **`logits_are_probs` 인자**: `generalized_jsd_loss`에 있으나 True로 호출하는 곳이 없다.

---

## 9. 의존 관계

### 9.1 저장소 내부

```
opsd_train.py
  └─> opsd_trainer.OPSDTrainer
        ├─> data_collator.SelfDistillationDataCollator
        ├─> trl.trainer.sft_trainer.SFTTrainer        (상속)
        ├─> trl.experimental.gold.GOLDConfig          (설정 타입)
        ├─> trl.extras.vllm_client.VLLMClient         (server 모드)
        └─> vllm.LLM / SamplingParams                 (colocate 모드)

sft_train.py   ─> trl.SFTTrainer      (OPSD 코드와 공유 없음)
grpo_train.py  ─> trl.GRPOTrainer, math_verify   (공유 없음)
eval/evaluate_math.py ─> vllm, math_verify, datasets, transformers  (공유 없음)
```

`opsd_trainer.py`가 `data_collator`를 import하는 것이 저장소 내부의 유일한 모듈 간 의존이다
(`from data_collator import SelfDistillationDataCollator`, L64). 상대 import가 아니라 최상위
이름이므로 저장소 루트가 `sys.path`에 있어야 한다 — fork의 `opsd_activate`가
`PYTHONPATH`에 repo root를 넣는 이유다.

### 9.2 외부

- **핵심**: `trl==0.26.0`(GOLDConfig는 `trl.experimental.gold`), `transformers==4.57.1`,
  `torch==2.8.0`, `accelerate==1.11.0`, `deepspeed==0.18.2`, `peft==0.17.1`,
  `vllm==0.11.0`, `datasets==3.6.0`
- **선택/보조**: `wandb`, `math_verify`(GRPO·평가), `pandas`(`log()`의 wandb 테이블),
  `flash-attn==2.8.3`(별도 설치), `rich`(import만 되고 미사용)
- 가용성 가드: `is_peft_available`, `is_wandb_available`, `is_vllm_available`,
  `is_rich_available`로 조건부 import한다(L67-81).

`trl.experimental.gold`는 실험적 네임스페이스이므로, TRL 버전을 올릴 때 가장 먼저 깨질 수 있는
지점이다. `environment.yml`이 `trl==0.26.0`으로 정확히 고정한 이유다.

### 9.3 호출 그래프 (학습 1 step)

```
Trainer.train()
 └─ OPSDTrainer.training_step                                  L1288
     ├─ [reason_first] unwrap_model_for_generation
     │    └─ generate_teacher_reasoning                        L755
     │         └─ _generate_teacher_reasoning_vllm             L1043
     ├─ _wake_vllm_if_needed                                   L1247
     ├─ _generate_on_policy_outputs_vllm                       L855
     │    └─ (또는) generate_on_policy_outputs                 L795
     ├─ (시퀀스·라벨 조립, 인라인)                              L1387-1419
     ├─ SFTTrainer.training_step  ──> OPSDTrainer.compute_loss  L626
     │    ├─ model(student_input_ids)                          L639
     │    ├─ [teacher context] model(teacher_input_ids)        L684
     │    │    └─ _ema_teacher_context 또는 disable_adapter()
     │    └─ generalized_jsd_loss                              L382
     └─ _save_generation_outputs (5 step마다)                  L1252

on_step_end 콜백
 ├─ EMAUpdateCallback   ─> _update_ema                         L481
 └─ GOLDVLLMSyncCallback ─> _move_model_to_vllm                L1175
                              └─ _sync_fsdp_params_to_vllm     L1146
```
