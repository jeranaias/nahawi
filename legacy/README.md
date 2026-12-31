# Nahawi (نحوي) - Arabic Grammar Correction

<div align="center">

**v1: a 124M-parameter research prototype. Its scores were not measured with the standard scorer: see the note below.**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

[Scoreboard](../SCOREBOARD.md) | [Demo](#web-demo) | [Installation](#installation) | [Results](#results) | [Training](#training) | [Architecture](#architecture)

</div>

---

> **This is version 1, kept as a record.** The project itself is [here](../README.md).
>
> **A note on the scores (29 December 2026).** The 78.84% F0.5 this README used to lead with is not a QALB-2014
> score. It came from a home-made measure, which matched output words to answer words by position, sentence by
> sentence, on the first 500 sentences of a dev file. The same 500 sentences chose the best training epoch. None of
> v1's scripts runs the standard M2 scorer, and this repo holds no result of v1 on the QALB-2014 test set.
>
> The same is true of every F0.5 below, with or without punctuation, and of the two-pass result. The comparisons with
> published systems and with Word and Google Docs cannot be reproduced from this repo, and the per-category accuracies
> have no recorded source. They are kept as the history of the project, not as results.
>
> A rebuilt Nahawi v2, meant to run in the browser beside [Harakat](https://github.com/jeranaias/harakat), is in
> progress. It will claim no score until one is measured with the standard scorer on the official test set.
>
> **The test sentences are gone (30 December 2026).** Programs had collected most of them from Arabic Wikipedia, UN documents and news,
> and nobody had read them all. The pages and programs in `benchmark/` still speak of them. None came from QALB.
>
> Who is ahead on that test today, how large those systems are, and how to count them yourself:
> [SCOREBOARD.md](../SCOREBOARD.md).

## Overview

Nahawi is an Arabic grammatical error correction (GEC) system: a 124M-parameter encoder-decoder, fine-tuned with LoRA adapters on about 37K real correction pairs plus synthetic data.

### Development numbers (home-made measure, not comparable to published scores)

| Metric | Nahawi v1 |
|--------|-----------|
| F0.5 with punctuation, first 500 dev sentences | 78.84% |
| F0.5 without punctuation, same sentences | 91.89% |
| Parameters | 124M (LoRA adapters: 7.7M) |
| Real training data | 37K pairs |
| Training compute | 1x A100 (6 hrs) |

### Comparison with Word and Google Docs

An earlier version of this README compared detection rates with Microsoft Word and Google Docs. The repo's own records
give different numbers for the same test, and none of them can be reproduced from the repo, so the comparison has been
withdrawn.

---

## The Technical Journey

*Every F0.5 in this section uses the home-made measure described in the note at the top.*

### The Problem: Metric Mismatch

We initially reported **81% F0.5** - seemingly near SOTA. Then we discovered a critical error: we were evaluating **without punctuation**, while SOTA evaluates **with punctuation**.

```
What we thought:  81% F0.5 (no punct)   → 1.6 points from SOTA
Reality:          55% F0.5 (with punct) → 27 points from SOTA
```

### Root Cause Analysis

Our training data had a **1:1800 ratio** problem:
- 37K QALB pairs (real Arabic errors from readers' comments)
- 66M synthetic pairs (programmatically generated)

This ratio taught the model synthetic error patterns instead of real Arabic errors. Punctuation was especially broken - the model learned punctuation patterns from synthetic data that don't match real Arabic writing.

### The Solution: Punct-Aware Data Strategy

**Key insight:** Punctuation placement must be learned exclusively from real data.

| Data Source | Volume | Use Case | Punctuation |
|-------------|--------|----------|-------------|
| QALB (real) | 37K × 50 repeats | All error types | **Preserved** |
| Synthetic | 150K stratified | Content errors | **Stripped** |
| **Final ratio** | **86.5% : 13.5%** | — | — |

### Training Progression

| Stage | F0.5 (w/ punct) | F0.5 (no punct) | Delta |
|-------|-----------------|-----------------|-------|
| V15 Baseline | 71.82% | 87.63% | — |
| + Hamza LoRA | ~74% | ~89% | +2.2 |
| + Punct-aware Epoch 1 | 78.11% | 91.47% | +4.1 |
| + Punct-aware Epoch 2 | 78.52% | 91.95% | +0.4 |
| **+ Punct-aware Epoch 3** | **78.84%** | **91.89%** | **+0.3** |
| + Punct-aware Epoch 4 | 77.96% | 91.87% | -0.9 |

**Training chain:** V15 base → Hamza LoRA → Punct-aware LoRA (3 epochs)

**Finding:** Two-pass correction (running inference twice) **hurts** performance (-2.04% on QALB). Single pass is optimal.

---

## Architecture

### Model Configuration

```
┌────────────────────────────────────────────────────────────┐
│                    Nahawi 124M + LoRA                       │
├────────────────────────────────────────────────────────────┤
│                                                             │
│  Encoder-Decoder Transformer (124M params):                │
│  ┌─────────────────┐    ┌─────────────────┐               │
│  │ Encoder (6L)    │    │ Decoder (6L)    │               │
│  │ d_model: 768    │───▶│ d_model: 768    │               │
│  │ heads: 12       │    │ heads: 12       │               │
│  │ FFN: 3072       │    │ FFN: 3072       │               │
│  └─────────────────┘    └─────────────────┘               │
│                                                             │
│  LoRA Adapters (7.7M trainable):                           │
│  ├── Rank: 64                                              │
│  ├── Alpha: 128 (scaling = 2.0)                            │
│  ├── Dropout: 0.05                                         │
│  └── Targets: attn.out_proj, FFN.linear1, FFN.linear2     │
│                                                             │
│  Tokenizer: SentencePiece (32K vocab, Arabic-optimized)    │
│                                                             │
└────────────────────────────────────────────────────────────┘
```

### Why LoRA?

| Approach | Trainable Params | GPU Memory | Training Time |
|----------|------------------|------------|---------------|
| Full fine-tune | 124M (100%) | ~40GB | ~24 hours |
| **LoRA (ours)** | **7.7M (6%)** | **~16GB** | **~6 hours** |

LoRA allows rapid iteration while preserving the base model's learned representations.

---

## Error Categories

FASIH v3 is the project's own benchmark (18 categories, 1,482 test samples). The accuracy figures below have no recorded source in this repo, and its own MODEL_GAP_ANALYSIS.md contradicts the agreement figures, so treat them as unmeasured:

### Orthographic Errors (Strong Performance)

| Category | Arabic | Example | Accuracy |
|----------|--------|---------|----------|
| Hamza | همزة | اعلنت → أعلنت | 95%+ |
| Hamza Wasl | همزة الوصل | الإستقلال → الاستقلال | 93%+ |
| Taa Marbuta | التاء المربوطة | الحكومه → الحكومة | 97%+ |
| Alif Maqsura | الألف المقصورة | الى → إلى | 97%+ |
| Alif Madda | ألف المد | القران → القرآن | 95%+ |

### Phonetic Confusions (Good Performance)

| Category | Arabic | Example | Accuracy |
|----------|--------|---------|----------|
| Dad/Za | ض vs ظ | الظرب → الضرب | 90%+ |
| Dal/Thal | د vs ذ | هدا → هذا | 88%+ |
| Spacing | المسافات | لا يمكن → لايمكن | 85%+ |

### Grammatical Errors (Moderate Performance)

| Category | Arabic | Example | Accuracy |
|----------|--------|---------|----------|
| Gender Agreement | المطابقة | كتاب جديدة → كتاب جديد | 75%+ |
| Prepositions | حروف الجر | ذهب المدرسة → ذهب إلى المدرسة | 70%+ |

---

## Installation

*The weights of v1 were never published and no longer exist, so v1 cannot be run. This section, Usage and Training are a record of how it worked.*

### Requirements

- Python 3.9+
- PyTorch 2.0+
- CUDA 11.8+ (for GPU inference)
- 4GB+ GPU memory (inference) / 16GB+ (training)

### Setup

```bash
# Clone repository
git clone https://github.com/jeranaias/nahawi.git
cd nahawi

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install torch>=2.0 sentencepiece fastapi uvicorn pydantic tqdm

# Verify installation
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
```

### Model Files

The code expected these files. They are gone, except the tokenizer:

```bash
# Required files (2GB total):
models/base/fasih_v15_model.pt      # 1.4GB - Base model
models/punct_aware_lora/epoch_3.pt  # 30MB  - Best LoRA
nahawi_spm.model                    # 900KB - Tokenizer
```

---

## Usage

### Python Inference

```python
import torch
import torch.nn as nn
import sentencepiece as spm
import math

# Load tokenizer
tokenizer = spm.SentencePieceProcessor()
tokenizer.Load('nahawi_spm.model')

# Load model (see web/backend/api/routes.py for full implementation)
model = load_nahawi_with_lora(
    base_path='models/base/fasih_v15_model.pt',
    lora_path='models/punct_aware_lora/epoch_3.pt'
)
model.eval().cuda()

# Correct text
def correct(text: str) -> str:
    # Tokenize: [BOS] + tokens + [EOS]
    tokens = [2] + tokenizer.Encode(text)[:254] + [3]
    src = torch.tensor([tokens], device='cuda')

    # Generate
    with torch.no_grad():
        output_ids = model.generate(src, max_len=256)

    # Decode (skip BOS, stop at EOS)
    result = tokenizer.Decode(output_ids[0].tolist()[1:])
    return result.replace('</s>', '').strip()

# Example
source = "اعلنت الحكومه عن خطه جديده لتطوير التعليم"
corrected = correct(source)
print(f"Source:    {source}")
print(f"Corrected: {corrected}")
# Output: أعلنت الحكومة عن خطة جديدة لتطوير التعليم
```

### Web Demo

```bash
# Terminal 1: Start backend (FastAPI)
cd web/backend
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000

# Terminal 2: Start frontend (React + Vite)
cd web/frontend
npm install
npm run dev

# Open http://localhost:5173
```

Features:
- Real-time Arabic text correction
- Error highlighting with color coding
- Side-by-side comparison view
- Per-error-type breakdown
- RTL interface optimized for Arabic

### REST API

```bash
# Health check
curl http://localhost:8000/api/health

# Correct text
curl -X POST http://localhost:8000/api/correct \
  -H "Content-Type: application/json" \
  -d '{"text": "اعلنت الحكومه عن خطه جديده"}'

# Response:
{
  "original": "اعلنت الحكومه عن خطه جديده",
  "corrected": "أعلنت الحكومة عن خطة جديدة",
  "corrections": [
    {"original": "اعلنت", "corrected": "أعلنت", "type": "hamza"},
    {"original": "الحكومه", "corrected": "الحكومة", "type": "taa_marbuta"},
    {"original": "خطه", "corrected": "خطة", "type": "taa_marbuta"},
    {"original": "جديده", "corrected": "جديدة", "type": "taa_marbuta"}
  ],
  "processing_time_ms": 45
}
```

---

## Training

### Hardware Used

- **GPU:** NVIDIA GH200 (96GB VRAM) / A100 (40GB) compatible
- **Training time:** ~6 hours for 3 epochs on GH200
- **Inference:** 4GB+ GPU memory sufficient

### Data Preparation

```bash
# Create punct-aware training data
python scripts/prepare_punct_aware_data.py \
  --qalb_path data/qalb_real_train.json \
  --synthetic_path data/synthetic_filtered.json \
  --output_path data/punct_aware_train.json \
  --qalb_repeats 50 \
  --synthetic_samples 150000

# Output statistics:
# - Total samples: ~2M
# - QALB (with punct): 86.5%
# - Synthetic (no punct): 13.5%
```

### LoRA Fine-tuning

```bash
python scripts/train_lora_punct_aware.py \
  --base_model models/base/fasih_v15_model.pt \
  --train_data data/punct_aware_train.json \
  --output_dir models/punct_aware_lora \
  --lora_rank 64 \
  --lora_alpha 128 \
  --batch_size 224 \
  --learning_rate 2e-4 \
  --epochs 3 \
  --warmup_steps 500

# Training logs:
# Epoch 1: loss=0.42, F0.5=78.11%
# Epoch 2: loss=0.38, F0.5=78.52%
# Epoch 3: loss=0.35, F0.5=78.84% ← Best
# Epoch 4: loss=0.33, F0.5=77.96% ← Overfitting
```

### Evaluation

```bash
# Evaluate on QALB dev (500 samples)
# Note: scripts/eval_model.py is not in this repo; its F0.5 was the home-made measure in the note at the top.
python scripts/eval_model.py \
  --model models/base/fasih_v15_model.pt \
  --lora models/punct_aware_lora/epoch_3.pt \
  --test_data data/qalb_real_dev.json \
  --num_samples 500

# Output:
# F0.5 (with punct): 78.84%
# F0.5 (no punct):   91.89%
# Precision: 82.3%
# Recall: 71.2%
```

---

## Project Structure

```
nahawi/
├── README.md                     # This file
├── LICENSE                       # MIT License
├── nahawi_spm.model              # SentencePiece tokenizer (32K vocab)
│
├── models/
│   ├── base/
│   │   ├── nahawi_base.pt        # 496MB - Pretrained LM (23M sentences)
│   │   ├── fasih_v15_model.pt    # 1.4GB - GEC fine-tuned base
│   │   └── nahawi_base_config.json
│   ├── punct_aware_lora/
│   │   ├── epoch_3.pt            # 30MB - BEST (78.84% F0.5)
│   │   ├── epoch_1.pt            # 30MB - Training checkpoint
│   │   ├── epoch_2.pt            # 30MB - Training checkpoint
│   │   └── best_lora.pt          # 30MB - Alias
│   └── README.md                 # Model documentation
│
├── benchmark/
│   ├── fasih/v3/                 # Primary benchmark
│   │   ├── test.json             # 1,482 samples, 18 categories
│   │   ├── dev.json              # 269 samples
│   │   └── rubric.json           # Category definitions
│   └── competitive/              # Word vs Google comparison
│       ├── test_set_v4.json      # 100 sentences, 520 errors
│       └── ANALYSIS_REPORT.md    # Detailed results
│
├── web/                          # Web demo application
│   ├── backend/                  # FastAPI server
│   │   ├── main.py               # Entry point
│   │   ├── api/routes.py         # API endpoints + model loading
│   │   └── requirements.txt
│   ├── frontend/                 # React + Vite + Tailwind
│   │   ├── src/App.jsx           # Main component
│   │   ├── src/components/       # UI components
│   │   └── package.json
│   └── README.md
│
├── scripts/                      # Production scripts
│   ├── train_lora_punct_aware.py # LoRA training
│   ├── prepare_punct_aware_data.py
│   └── eval_model.py
│
├── lora_experiment/              # Research scripts
│   ├── train_lora_v2.py
│   ├── eval_combined.py
│   └── [40+ experimental scripts]
│
└── archive/                      # Historical experiments
    ├── old_scripts/              # Deprecated training code
    └── old_models/               # Previous model versions
```

---

## Benchmarks

### QALB-2014 (Primary Metric)

The Qatar Arabic Language Bank 2014 shared task dataset:
- **Source:** Readers' comments on Al Jazeera articles, corrected by hand
- **Size:** 19,411 comments for training, 1,017 for development, 968 for the test
- **Metric:** F0.5 (precision-weighted, β=0.5)

This repo holds no score of Nahawi v1 on the QALB-2014 test set with the standard M2 scorer, so it is not compared here
with published systems. Their figures are on the [scoreboard](../SCOREBOARD.md).

### FASIH v3 (Diagnostic)

Custom benchmark for fine-grained error analysis:
- **18 error categories** (orthographic, spacing, agreement, prepositions)
- **1,482 test samples** from MSA corpus (Wikipedia, news)
- **Purpose:** Identify model strengths and weaknesses

### Reproducibility

All evaluation uses the same methodology:
1. Tokenize with `nahawi_spm.model`
2. Generate with greedy decoding (no beam search)
3. Compute F0.5 at word level with punctuation included
4. 500 sample evaluation on QALB dev set

---

## Lessons Learned

### What Failed

| Approach | Result | Why |
|----------|--------|-----|
| Cascaded models (1 per error type) | Poor | Error propagation, complexity |
| 1:1800 real:synthetic ratio | 55% F0.5 | Model learned synthetic patterns |
| Post-processing punct classifier | -4% to -14% | Cascading errors |
| Two-pass correction | -2% | Over-correction |
| Training beyond epoch 3 | -1% | Overfitting |
| Rule-based punct insertion | -0.77% | Doesn't match real patterns |

### What Worked

| Approach | Impact | Why |
|----------|--------|-----|
| Punct-aware data split | +23.8 pts | Real punct patterns only |
| LoRA fine-tuning | Efficient | 6hr training, 24% params |
| 86:14 QALB:synthetic ratio | Stable | Real data anchors learning |
| Single unified seq2seq | Clean | No error propagation |
| Early stopping (epoch 3) | +0.9 pts | Avoid overfitting |

---

## Roadmap

### v1.0 - research prototype (not scored with the standard scorer)
- [x] Punct-aware LoRA training pipeline
- [x] FASIH v3 benchmark (18 categories)
- [x] Web demo with RTL support
- [x] Comprehensive documentation

### v2 - in progress

Built again from scratch, small enough for the browser. The earlier plans for a 350M-parameter v2 are dropped.

---

## Citation

```bibtex
@software{nahawi2025,
  title     = {Nahawi: Efficient Arabic Grammatical Error Correction},
  author    = {Nahawi Team},
  year      = {2025},
  url       = {https://github.com/jeranaias/nahawi},
  note      = {Research prototype, 124M parameters}
}
```

## References

- [QALB-2014 Shared Task](https://aclanthology.org/W14-3605/)
- [LoRA: Low-Rank Adaptation](https://arxiv.org/abs/2106.09685)
- [ArbESC+](https://arxiv.org/abs/2511.14230) - Alrehili and Alhothali, 2025

---

## License

MIT License - see [LICENSE](../LICENSE) for details.

---

<div align="center">

### نحوي
**Arabic grammar correction**

*Nahawi v1: a 124M-parameter research prototype. v2 is in progress.*

---

Built with PyTorch, FastAPI, React, and determination.

</div>
