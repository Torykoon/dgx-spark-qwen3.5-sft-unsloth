# DGX Spark - Qwen3.5-35B-A3B SFT Fine-Tuning (Unsloth)

bf16 LoRA SFT fine-tuning of [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) (35B-total / 3B-active MoE vision-language model) on a single NVIDIA DGX Spark — **without quantization**.

> Based on [kreuzhofer/dgx-spark-unsloth-qwen3.5-training](https://github.com/kreuzhofer/dgx-spark-unsloth-qwen3.5-training) (MIT License).  
> Customized with additional workarounds, eval support, and TensorBoard monitoring.

## Why This Exists

DGX Spark's unified memory architecture (UMA) causes a **fatal OOM at 66%** when loading a 67 GB bf16 model via HuggingFace transformers' default mmap path. NVIDIA's official playbooks only work around this by using 4-bit quantization, but Unsloth explicitly warns against QLoRA for Qwen3.5 MoE models due to quality degradation.

This project solves it by monkey-patching the safetensors loading path to avoid the mmap double-allocation problem, enabling full bf16 LoRA training.

## Quick Start

```bash
# 1. Build the Docker image (first build is slow — xformers compiles from source)
docker build -t dgx-spark-qwen3.5:latest .

# 2. Place your training data in ./data/ (ShareGPT format, JSON or JSONL)

# 3. Run training
./run_train.sh

# 4. Monitor (in separate terminals)
docker logs -f qwen-sft-training
tensorboard --logdir ./outputs/runs --host 0.0.0.0 --port 6006
```

## The Core Problem: OOM at 66%

### DGX Spark Hardware

| | |
|---|---|
| **System** | NVIDIA DGX Spark (GB10 Grace Blackwell Superchip) |
| **GPU** | 1x Blackwell, 20-core ARM Grace CPU |
| **Memory** | 128 GB unified LPDDR5x (shared CPU/GPU, 273 GB/s) |
| **OS visible RAM** | ~119 GB (9 GB reserved by GPU firmware) |
| **CUDA arch** | sm_121 / compute_121 |

### Why It Fails

HuggingFace transformers loads safetensors via **memory-mapped I/O (mmap)**. On discrete GPU systems, mmap pages live in CPU RAM while CUDA tensors live in separate GPU VRAM — no conflict. On DGX Spark's UMA:

```
Page cache (mmap'd 14 shards):   ~67 GB  ← shared memory pool
CUDA tensors (materialized):     ~67 GB  ← SAME shared memory pool
                                 -------
Total needed:                    ~134 GB
Available:                       ~119 GB  ← OOM at 119/134 = 66%
```

### What Doesn't Work

| Approach | Result |
|---|---|
| `device_map="sequential"` | Same OOM at 66% |
| `offload_state_dict=True` | Unsloth ignores it |
| `SAFETENSORS_FAST_GPU=1` | safetensors still mmaps internally |
| `load_in_4bit=True` (QLoRA) | OOM at 4% (BnB intermediate buffers) |
| CPU eager loading + `posix_fadvise` | Same OOM (CPU tensors in same UMA pool) |

## Solutions & Workarounds

### Workaround 0: Force Single-Process Mode

NVIDIA base Docker image sets `WORLD_SIZE/RANK/LOCAL_RANK` + additional `TORCHELASTIC_*` env vars that cause Accelerate to detect a distributed environment. We remove all of them and explicitly set `ACCELERATE_DISTRIBUTED_TYPE=NO`.

### Workaround 1: `fix_untrained_tokens` Crash

Unsloth's `fix_untrained_tokens` crashes on MoE models with `meta` device embeddings. Patched to no-op — safe for Qwen3.5 (fully trained vocabulary).

### Workaround 2: `_EagerSafeOpen` (Core OOM Fix)

Monkey-patches `transformers.modeling_utils.safe_open` to:
1. Load each tensor **directly to CUDA** (no CPU intermediate on UMA)
2. **Close each shard immediately** after loading (don't hold all 14 open)
3. **Evict page cache** via `posix_fadvise(POSIX_FADV_DONTNEED)` per shard

Peak memory: **~72 GB** instead of ~134 GB — fits in 119 GB.

### Workaround 3: VL Processor Text-Only Path

Qwen3.5-35B-A3B is a VLM. Its tokenizer is a `Qwen3VLProcessor` that crashes on text-only input. We extract the underlying text tokenizer and pass it directly to SFTTrainer:

```python
text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
trainer = SFTTrainer(model=model, tokenizer=text_tokenizer, ...)
```

> **Note:** Text-only SFT is safe — M-RoPE is mathematically equivalent to 1D-RoPE for text inputs (Qwen2-VL paper, arXiv:2409.12191). Vision encoder is not invoked when `pixel_values=None`.

### transformers Version Pin

- **v4.x**: `KeyError: 'qwen3_5_moe'`
- **v5.2.0**: Works correctly
- **v5.3.0.dev0**: Breaks Unsloth (`auto_docstring` NameError)

## Training Configuration

| Parameter | Default | Notes |
|---|---|---|
| Precision | bf16 | NOT QLoRA — Unsloth warns against 4-bit for Qwen3.5 MoE |
| LoRA rank | 16 | Applied to q/k/v/o_proj + gate/up/down_proj |
| Batch size | 2 | Per-device, gradient accumulation = 4 (effective = 8) |
| Optimizer | AdamW 8-bit | Via bitsandbytes |
| Learning rate | 2e-4 | Linear schedule |
| Epochs | 3 | Configurable via `--num_train_epochs` |
| Sequence length | 2048 | |
| Eval | Every 100 steps | On validation dataset if `--eval_dataset` provided |
| Logging | TensorBoard | Logs saved to `./outputs/runs/` |

All parameters are overridable via CLI arguments to `run_train.sh`.

## Dataset Format

Training data in `./data/` as JSON array or JSONL in [ShareGPT format](https://huggingface.co/docs/trl/dataset_formats#sharegpt-format):

```json
{"conversations": [
  {"from": "system", "value": "You are a helpful assistant."},
  {"from": "human", "value": "What is 2+2?"},
  {"from": "gpt", "value": "4."}
]}
```

## Project Structure

```
.
├── train.py                          # Training script with all UMA workarounds
├── run_train.sh                      # Docker run wrapper
├── Dockerfile                        # Based on nvcr.io/nvidia/pytorch:25.10-py3
├── pyproject.toml                    # Dependencies managed by uv
├── uv.lock                          # Locked dependency versions
├── DGX_SPARK_SFT_TRAINING_REPORT.md # Detailed training report (KR)
├── data/
│   └── (your training data here)     # ShareGPT format, JSON or JSONL
├── model/                            # HuggingFace model cache (gitignored)
└── outputs/                          # Checkpoints and LoRA adapters (gitignored)
    ├── lora_adapter/                 # Final LoRA adapter
    ├── runs/                         # TensorBoard logs
    ├── checkpoint-*/                 # Intermediate checkpoints (every 100 steps)
    └── eval_results.json             # Final evaluation results
```

## Volume Mounts

`run_train.sh` mounts three directories into the container:

| Host | Container | Purpose |
|---|---|---|
| `$MODEL_PATH` (default: `/home/spark/models/Qwen3.5-35B-A3B`) | `/workspace/model` | Pre-downloaded model weights |
| `./data/` | `/workspace/data/` | Training & validation data |
| `./outputs/` | `/workspace/outputs/` | Checkpoints, logs, LoRA adapter |

## Environment Variables

| Variable | Purpose |
|---|---|
| `IMAGE` | Docker image name (default: `dgx-spark-qwen3.5:latest`) |
| `MODEL_PATH` | Host path to model directory (default: `/home/spark/models/Qwen3.5-35B-A3B`) |
| `WANDB_API_KEY` | Weights & Biases logging (optional) |
| `HF_TOKEN` | HuggingFace token for gated models (optional) |

## Monitoring

```bash
# Real-time console log
docker logs -f qwen-sft-training

# TensorBoard visualization (train/eval loss, learning rate)
tensorboard --logdir ./outputs/runs --host 0.0.0.0 --port 6006
```

## References

- [kreuzhofer/dgx-spark-unsloth-qwen3.5-training](https://github.com/kreuzhofer/dgx-spark-unsloth-qwen3.5-training) — Original project (MIT License)
- [NVIDIA Forum: mmap slowness on DGX Spark](https://forums.developer.nvidia.com/t/very-slow-mmap-on-dgx-spark-that-affects-model-loading-questions-to-nvidia/349886)
- [ComfyUI #10896](https://github.com/comfyanonymous/ComfyUI/issues/10896) — UMA double-allocation documented
- [PyTorch #174358](https://github.com/pytorch/pytorch/issues/174358) — Unbounded allocation on unified memory
- [Unsloth Qwen3.5 docs](https://docs.unsloth.ai/basics/qwen3-how-to-run-and-fine-tune) — QLoRA not recommended for MoE
- [Qwen2-VL Paper (arXiv:2409.12191)](https://arxiv.org/abs/2409.12191) — M-RoPE text equivalence

## License

MIT — see [LICENSE](LICENSE).
