> **Before editing** · Read this guide and the [project overview](./README.md). Follow any more specific instructions along the path to each target file. Check the working tree for existing edits and identify the relevant tests before making changes.

<!-- repo-navigation:begin -->
# 에이전트 작업 가이드 · OPSD

Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models.

- 작업 전 읽을 문서 · `README.md`, `docs/ARCHITECTURE.md`, `docs/CODE.md`, `docs/USAGE.md`.

## 변경 지점 찾기

- 학습 — `sft_train.py` · `make_format_fn`, `format_example` · `torch`
- 학습 — `grpo_train.py` · `_preprocess_for_parse`, `extract_boxed_answer`, `make_format_prompt`, `CustomScriptArguments` · `torch`
- 학습 — `opsd_train.py` · `CustomScriptArguments` · `torch`
- 학습 — `opsd_trainer.py` · `_sync_fsdp_params_to_vllm`, `EMAUpdateCallback`, `GOLDVLLMSyncCallback`, `on_step_end` · `torch`, `json.dump`
- `data_collator.py` · `SelfDistillationDataCollator` · `torch`
- 평가 — `eval/run_eval.sh`
- 평가 — `scripts/eval_a100.sh`
- 평가 — `scripts/eval_h100.sh`

## 함께 추적할 참조

- `opsd_train.py`에서 참조하는 경로 · `opsd_trainer.py`.
- `opsd_trainer.py`에서 참조하는 경로 · `data_collator.py`.
- 이름이나 형식을 바꾸기 전에 참조 측의 기본값과 경로 해석을 확인한다. 직접 적힌 참조만으로 동적 로딩이나 모든 호출 관계가 드러나지는 않는다.
- 작성 당시 변경 이력에서 함께 살펴볼 파일 · `environment.yml`, `scripts/install_a100.sh`, `SETUP_H100.md`. 작업 시점에는 `git log -5 --oneline -- .`에서 범위를 다시 확인한다.

## 작업 순서와 회귀 기준

- `grpo_train.py`의 `reward_correctness` 본문에서 `extract_boxed_answer`, `_preprocess_for_parse` 호출을 확인한다. 반환 형식이나 예외 처리를 바꾸면 이 호출부의 분기도 검토한다.
- 작은 고정 입력으로 전처리 전후 표본 수, 분할 키, 텐서 모양과 누락 처리부터 확인한다. 지표 변경은 수작업으로 계산 가능한 예에서 분모와 집계 순서를 대조한다.
- 기준군과 변경군의 시드·설정·데이터 버전·평가 예산을 맞춘다. 기존 산출물을 덮지 않는다. 짧은 로컬 검증으로 전체 실험 결과를 추론하지 않고 유료 자원이나 장시간 학습을 시작하지 않는다.
- `opsd_trainer.py` · 저장 직전 실패를 가정해 원본 보존 여부를 확인한다. 새 결과를 다시 읽어 키와 항목 수를 대조한다.
- `sft_train.py` · 장치와 자료형, 배치 축을 명시하고 작은 고정 예제에서 수치 허용 오차를 정한다.

## 검증과 인계

- 빠른 구문 검사 · `python3 -m py_compile sft_train.py`, `python3 -m py_compile grpo_train.py`. 파싱 성공만으로 동작을 판정하지 않는다.
- 변경 전후의 같은 입력으로 결과를 비교한다. 자동 검사가 확인되지 않은 동작은 재현 순서·기대값·실제값을 기록한다.
- 작업 전후 `git status --short`로 기존 변경을 구분한다. `git diff --cached --check`와 `git diff --cached --stat`으로 커밋 범위를 확인한다. 실행한 검사와 미실행 사유를 구분하고 인증값과 개인 자료는 제외한다.
<!-- repo-navigation:end -->
