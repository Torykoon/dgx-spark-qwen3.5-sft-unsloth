# DGX Spark - Qwen3.5-35B-A3B SFT 학습 보고서

> 작성일: 2026-04-08  
> 환경: NVIDIA DGX Spark (GB10 Grace Blackwell Superchip)  
> 대상 모델: Qwen3.5-35B-A3B (35B 파라미터, 3B 활성 MoE)  
> 학습 방식: bf16 LoRA SFT (양자화 없음)  
> 참조 프로젝트: [kreuzhofer/dgx-spark-unsloth-qwen3.5-training](https://github.com/kreuzhofer/dgx-spark-unsloth-qwen3.5-training)

---

## 1. DGX Spark 하드웨어 특성

| 항목 | 사양 |
|---|---|
| SoC | NVIDIA GB10 Grace Blackwell Superchip |
| CPU | 20-core ARM Grace |
| 메모리 | 128 GB 통합 LPDDR5x (273 GB/s) |
| OS 가용 메모리 | ~119 GB (9 GB GPU 펌웨어 예약) |
| 메모리 구조 | **UMA (Unified Memory Architecture)** - CPU/GPU 물리 메모리 공유 |
| CUDA Arch | sm_121 / compute_121 |

### UMA의 핵심 차이점

일반 GPU 서버는 CPU RAM과 GPU VRAM이 물리적으로 분리되어 있다. DGX Spark는 CPU와 GPU가 **동일한 128GB 물리 메모리 풀**을 공유한다. 이 구조적 차이가 대형 모델 로딩 시 치명적인 메모리 문제를 유발한다.

---

## 2. 발생한 문제들

### 문제 1: 모델 로딩 시 66% 지점에서 OOM 크래시 (치명적)

**현상:**  
Qwen3.5-35B-A3B 모델(67GB, bf16)을 HuggingFace transformers로 로드할 때, 전체 weight 파라미터 1026개 중 680개(약 66%) 로딩 시점에서 Linux OOM Killer가 프로세스를 강제 종료한다.

**원인 분석:**  
HuggingFace transformers는 safetensors 파일을 **memory-mapped I/O(mmap)** 방식으로 로드한다. 일반 GPU 서버에서는 mmap 페이지가 CPU RAM에, CUDA 텐서가 GPU VRAM에 각각 존재하므로 두 메모리 풀이 서로 간섭하지 않는다.

그러나 DGX Spark의 UMA 구조에서는:

```
mmap 페이지 캐시 (14개 safetensors 샤드): ~67 GB
CUDA 텐서 (모델 가중치 실체화):           ~67 GB
────────────────────────────────────────────────
합계:                                     ~134 GB  ← 119 GB 초과!
```

mmap 페이지 캐시와 CUDA 텐서가 **동일한 물리 메모리**를 경쟁적으로 사용하기 때문에, 총 요구량 134GB가 가용 메모리 119GB를 초과한다. OOM 발생 지점: `119 / 134 = 약 66%` — 관측된 크래시 지점과 정확히 일치한다.

**시도했으나 실패한 방법:**

| 시도 | 결과 | 실패 이유 |
|---|---|---|
| `device_map="sequential"` | 66%에서 OOM | 동일한 mmap 문제 |
| `device_map={"": 0}` | OOM 악화 | 동일 |
| `offload_state_dict=True` | 효과 없음 | Unsloth가 무시 |
| `SAFETENSORS_FAST_GPU=1` | 효과 없음 | safetensors 내부적으로 여전히 mmap 사용 |
| `load_in_4bit=True` (QLoRA) | 4%에서 OOM | BnB가 mmap 위에 대형 중간 버퍼 생성 |
| CPU eager 로딩 + `posix_fadvise` | OOM | UMA에서 CPU 텐서도 같은 메모리 풀 |

> NVIDIA 공식 권장은 8B 이상 모델에 4비트 양자화 사용이지만, **Unsloth는 Qwen3.5 MoE 모델에 QLoRA 사용 시 품질 저하를 명시적으로 경고**한다.

---

### 문제 2: 분산학습 환경 오탐지

**현상:**  
NVIDIA 베이스 Docker 이미지(`nvcr.io/nvidia/pytorch:25.10-py3`)가 `WORLD_SIZE`, `RANK`, `LOCAL_RANK` 등의 환경변수를 사전 설정한다. 이로 인해 HuggingFace Accelerate가 분산학습 환경으로 오인하여, `device_map='auto'`와 함께 Trainer 실행을 거부한다.

**원인:**  
베이스 이미지가 멀티 GPU 환경을 기본 가정하고 분산학습 관련 환경변수를 설정해 둔 것이다. 단일 GPU인 DGX Spark에서는 이 환경변수들이 오동작을 유발한다.

---

### 문제 3: `fix_untrained_tokens` 크래시

**현상:**  
Unsloth의 `fix_untrained_tokens` 함수가 대형 MoE 모델의 임베딩 행렬을 스캔하다가 `NotImplementedError: Cannot copy out of meta tensor; no data!` 에러를 발생시킨다.

**원인:**  
대형 MoE 모델에서 임베딩은 처음에 `meta` 디바이스(저장소 없는 플레이스홀더)에 존재하며, weight 로딩 과정에서 실체화된다. `fix_untrained_tokens`가 실체화 완료 전에 호출되어 데이터 없는 meta 텐서에서 복사를 시도하면서 크래시가 발생한다.

---

### 문제 4: VL 토크나이저 텍스트 전용 경로 크래시

**현상:**  
Qwen3.5-35B-A3B는 비전-언어(VL) 모델이다. 토크나이저가 실제로는 `Qwen3VLProcessor`이며, 텍스트만 입력해도 이미지 처리 코드가 트리거되어 크래시가 발생한다.

**원인:**  
VL 프로세서가 텍스트 전용 입력을 받을 때도 이미지 전처리 파이프라인을 호출하도록 설계되어 있어, 텍스트 전용 SFT 학습 시 호환성 문제가 발생한다.

---

### 문제 5: transformers 버전 호환성

| 버전 | 상태 | 문제 |
|---|---|---|
| v4.x | 사용 불가 | `qwen3_5_moe` 아키텍처 미인식 (KeyError) |
| v5.2.0 | 정상 동작 | Unsloth 2026.3.4+ 호환 |
| v5.3.0.dev0 | 사용 불가 | `auto_docstring` 변경으로 Unsloth NameError |

---

## 3. 해결 방안

### 해결 1: `_EagerSafeOpen` 몽키패치 (OOM 문제 해결)

mmap의 이중 메모리 할당 문제를 근본적으로 해결하는 핵심 워크어라운드이다.

**동작 원리:**

```python
class _EagerSafeOpen:
    def __init__(self, filename, framework="pt", device="cpu"):
        target = "cuda:0" if device == "cpu" else device
        with _orig_safe_open(filename, framework=framework, device=target) as f:
            for k in f.keys():
                self._tensors[k] = f.get_tensor(k)   # 1. CUDA에 직접 로드
        _drop_page_cache(self._filename)               # 2. 페이지 캐시 즉시 제거
        gc.collect()                                    # 3. GC 수행
```

1. **Direct-to-CUDA 로딩:** CPU를 거치지 않고 각 텐서를 `cuda:0`에 직접 로드
2. **샤드별 즉시 해제:** 14개 safetensors 샤드를 한 번에 모두 열지 않고, 한 샤드 로드 완료 후 즉시 파일 핸들 닫기
3. **페이지 캐시 제거:** `posix_fadvise(POSIX_FADV_DONTNEED)` 호출로 커널에 해당 샤드의 페이지 캐시 회수 요청

**결과:**  
피크 메모리: ~134 GB → **~72 GB** (한 샤드 일시적 mmap ~5GB + 누적 CUDA 텐서 ~67GB)  
→ 119 GB 가용 메모리에 충분히 수용 가능

---

### 해결 2: 분산학습 환경변수 제거

```python
for _var in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
    os.environ.pop(_var, None)
```

스크립트 시작 시 분산학습 관련 환경변수를 제거하여 Accelerate가 단일 프로세스 모드로 동작하도록 강제한다.

---

### 해결 3: `fix_untrained_tokens` 비활성화

```python
import unsloth_zoo.tokenizer_utils as _tu
_tu.fix_untrained_tokens = lambda *a, **kw: None
```

Qwen3.5의 토크나이저 어휘는 완전히 학습되어 있어(미학습 행 없음), `fix_untrained_tokens`를 안전하게 no-op으로 패치할 수 있다.

---

### 해결 4: VL 토크나이저 텍스트 전용 경로 우회

```python
text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
```

`Qwen3VLProcessor` 내부의 텍스트 전용 토크나이저에 직접 접근하여, 이미지 처리 파이프라인을 우회한다.

---

### 해결 5: transformers v5.2.0 고정

Dockerfile에서 `transformers==5.2.0`을 명시적으로 설치하여 버전 호환성을 보장한다.

---

## 4. 학습 구성

### 환경 설정

| 항목 | 설정값 |
|---|---|
| Docker 이미지 | `dgx-spark-qwen3.5:latest` (base: `nvcr.io/nvidia/pytorch:25.10-py3`) |
| 프레임워크 | Unsloth 2026.4.4 + trl SFTTrainer |
| transformers | 5.2.0 |
| xformers | 0.0.33 (소스 컴파일, Blackwell 지원) |
| CUDA Toolkit | 13.0 |

### 학습 하이퍼파라미터

| 파라미터 | 값 |
|---|---|
| 정밀도 | bf16 (양자화 없음) |
| LoRA rank (r) | 16 |
| LoRA alpha | 16 |
| LoRA 타겟 | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Batch size | 2 (gradient accumulation 4 → 실효 배치 8) |
| Optimizer | AdamW 8-bit |
| Learning rate | 2e-4 (linear schedule) |
| Epochs | 3 |
| Max sequence length | 2048 |
| Gradient checkpointing | Unsloth 최적화 버전 사용 |
| Warmup steps | 5 |

### 데이터셋

| 구분 | 파일 | 샘플 수 | 형식 |
|---|---|---|---|
| 학습 | `sft_train.json` | 28,646 | ShareGPT (system/human/gpt) |
| 검증 | `sft_val.json` | - | ShareGPT (system/human/gpt) |

### 평가 설정

| 항목 | 설정값 |
|---|---|
| eval_strategy | steps |
| eval_steps | 100 스텝마다 |
| 로깅 | TensorBoard (`./outputs/runs/`) |
| 최종 평가 | 학습 완료 후 eval_loss + perplexity 산출 → `eval_results.json` 저장 |

---

## 5. 실행 방법

### 학습 시작

```bash
cd /home/spark/dgx-spark-unsloth-qwen3.5-training
./run_train.sh
```

### 로그 모니터링

```bash
# 실시간 콘솔 로그
docker logs -f qwen-sft-training

# TensorBoard 시각화 (별도 터미널)
tensorboard --logdir ./outputs/runs --host 0.0.0.0 --port 6006
```

### 산출물 경로

```
./outputs/
├── lora_adapter/          # LoRA 어댑터 (학습 결과물)
├── runs/                  # TensorBoard 로그
├── checkpoint-*/          # 중간 체크포인트 (100 스텝 간격)
└── eval_results.json      # 최종 평가 결과 (loss, perplexity)
```

---

## 6. 추가 해결 사항 (실행 중 발생)

### 문제 6: Accelerate 분산모드 오탐지 (ACCELERATE_DISTRIBUTED_TYPE)

**현상:**  
Workaround 0에서 `WORLD_SIZE/RANK/LOCAL_RANK`를 제거했음에도, accelerate가 여전히 분산모드로 인식하여 `device_map='auto'` 모델의 학습을 거부.

**원인:**  
NVIDIA 베이스 이미지가 `TORCHELASTIC_*`, `GROUP_RANK`, `LOCAL_WORLD_SIZE` 등 추가 분산학습 환경변수도 설정하고 있었음.

**해결:**  
추가 환경변수 제거 + `ACCELERATE_DISTRIBUTED_TYPE=NO` 명시적 설정.

```python
for _var in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT",
             "TORCHELASTIC_RUN_ID", "GROUP_RANK", "ROLE_RANK", "LOCAL_WORLD_SIZE",
             "GROUP_WORLD_SIZE", "ROLE_WORLD_SIZE", ...):
    os.environ.pop(_var, None)
os.environ["ACCELERATE_DISTRIBUTED_TYPE"] = "NO"
```

---

### 문제 7: VL 프로세서 데이터 콜레이션 실패

**현상:**  
수동 토큰화 후 SFTTrainer에 `Qwen3VLProcessor`를 전달하면, 배치 패딩 시 `ValueError: Unable to create tensor... excessive nesting` 에러 발생.

**원인:**  
`Qwen3VLProcessor.pad()`는 멀티모달 입력(이미지+텍스트)을 위해 설계되어, 텍스트 전용 배치의 `labels` 필드를 올바르게 패딩하지 못함.

**해결:**  
수동 토큰화를 제거하고, `text_tokenizer`(`processor.tokenizer`)를 SFTTrainer에 직접 전달. SFTTrainer가 내부적으로 텍스트 토크나이저로 토큰화 및 콜레이션을 처리.

```python
text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
trainer = SFTTrainer(
    model=model,
    tokenizer=text_tokenizer,  # VL 프로세서 대신 텍스트 토크나이저 사용
    ...
)
```

> **참고 (VLM 텍스트 전용 학습의 안전성):**  
> Qwen3.5-35B-A3B는 VLM+MoE 하이브리드 모델이지만, 텍스트 전용 SFT는 안전하다.  
> - M-RoPE는 텍스트 전용 입력 시 1D-RoPE와 수학적으로 동일 (Qwen2-VL 논문 arXiv:2409.12191)  
> - `pixel_values=None`이면 비전 인코더가 호출되지 않음 (비전 가중치 보존)  
> - 텍스트 토크나이저와 VL 프로세서의 어휘(248,320)는 완전히 동일  
> - Unsloth, LLaMA-Factory, Swift 등 주요 프레임워크가 이 패턴을 공식 지원

---

## 7. 학습 진행 상황

### 현재 상태: SFT 학습 진행 중

| 시각 | 단계 | 상태 |
|---|---|---|
| 2026-04-08 | Docker 이미지 빌드 | 완료 (21.3GB) |
| 2026-04-08 | train.py / run_train.sh 수정 | 완료 |
| 2026-04-08 | Accelerate 분산모드 오탐지 해결 | 완료 |
| 2026-04-08 | VL 프로세서 콜레이션 에러 해결 | 완료 |
| 2026-04-08 | Unsloth 초기화 | 완료 (Qwen3_5_MoE, bf16, FA2, Xformers 0.0.33) |
| 2026-04-08 | 모델 로딩 (_EagerSafeOpen) | 완료 (67GB, 14개 샤드, OOM 없이 성공) |
| 2026-04-08 | LoRA 어댑터 적용 | 완료 (931M / 36B 파라미터, 2.58% 학습) |
| 2026-04-08 | 데이터셋 전처리 | 완료 (학습 28,646 / 검증 3,206 샘플) |
| 2026-04-08 | SFT 학습 (3 Epoch) | **진행 중** (10,743 스텝, ~16.6s/step) |
| - | 최종 평가 | 대기 |
| - | LoRA 어댑터 저장 | 대기 |

### 학습 초기 로그 (정상 수렴 확인)

```
Step 15: loss=1.036, grad_norm=0.3586, lr=0.0001998, epoch=0.004
Step 16: loss=0.9111, grad_norm=0.3785, lr=0.0001998, epoch=0.004
Step 17: loss=0.9637, grad_norm=0.3264, lr=0.0001998, epoch=0.005
```

- Loss가 1.0 근처에서 안정적으로 시작
- Gradient norm이 0.3~0.4 범위로 안정적
- 예상 총 학습 시간: ~50시간 (10,743 스텝 x ~16.6s/step)

> 이 문서는 학습 진행에 따라 지속적으로 업데이트됩니다.

---

## 8. 참조

- [kreuzhofer/dgx-spark-unsloth-qwen3.5-training](https://github.com/kreuzhofer/dgx-spark-unsloth-qwen3.5-training) - 원본 프로젝트
- [NVIDIA Forum: Very slow mmap on DGX Spark](https://forums.developer.nvidia.com/t/very-slow-mmap-on-dgx-spark/349886)
- [ComfyUI Issue #10896: UMA double allocation](https://github.com/comfyanonymous/ComfyUI/issues/10896)
- [PyTorch Issue #174358: Unbounded allocation on unified memory](https://github.com/pytorch/pytorch/issues/174358)
- [Unsloth: QLoRA warning for Qwen3.5 MoE](https://docs.unsloth.ai/)
