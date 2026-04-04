# LLM-Rec-GRPO: Generative Recommendation with GRPO Reinforcement Learning

Reproduction and extension of [MiniOneRec](https://github.com/AkaliKong/MiniOneRec) ([arXiv:2510.24431](https://arxiv.org/abs/2510.24431)) — a generative recommendation framework using Semantic IDs + LLM + RL.

This project reproduces the core SFT pipeline and extends it with **GRPO-based reinforcement learning**, including a systematic study of the **accuracy–diversity tradeoff** caused by KL penalty tuning.

---

## Key Results

### Phase 1: SFT + GRPO RL

Evaluated on Amazon Review 2018, using **Qwen2.5-1.5B** (base) as the backbone LLM.

| Domain | Method | HR@10 | NDCG@10 | vs SFT |
|---|---|---|---|---|
| Industrial | SFT baseline | 0.1297 | 0.0866 | — |
| Industrial | **+ GRPO RL** (beta=0.001) | **0.1538** | **0.1075** | **+18.6% / +24.1%** |
| Office | SFT baseline | 0.1428 | 0.0961 | — |
| Office | **+ GRPO RL** | **0.1459** | **0.1064** | +2.2% / +10.7% |

Both domains significantly outperform traditional baselines (GRU4Rec, Caser, SASRec) reported in the original paper.

### Phase 2: Diversity Fix — KL Beta Tuning

RL with low KL penalty (beta=0.001) causes **beam search prefix collapse**: the model converges to a few dominant prefixes, reducing recommendation diversity by 68% (Prefix Clusters@50: 10.1 → 3.2).

| Config | HR@10 | HR@50 | Prefix@50 | Note |
|---|---|---|---|---|
| SFT baseline | 0.1297 | 0.2369 | 10.1 | Full diversity |
| RL beta=0.001 | 0.1538 | 0.1649 | 3.2 | Diversity collapsed |
| RL beta=0.01 +rerank | 0.1510 | 0.2013 | 4.0 | Insufficient |
| **RL beta=0.05 +rerank** | **0.1518** | **0.2371** | **8.1** | **Best tradeoff** |
| RL beta=0.1 +rerank | 0.1447 | 0.2412 | 10.1 | Diversity recovered, accuracy drops |

**Best config (beta=0.05 +rerank):** maintains +17% HR@10 over SFT while fully recovering HR@50 and restoring 80% of diversity.

---

## What I Did vs. Original Paper

| | Original MiniOneRec | This Repo |
|---|---|---|
| Base model | Qwen2.5-Instruct | Qwen2.5-1.5B (base) |
| Compute | 8× H100 | 1–4× H200 |
| SFT | Reproduced | Reproduced (4 compat fixes for transformers 5.x) |
| RL (GRPO) | Part of framework | Extended: multi-beta study, diversity analysis |
| Diversity analysis | Not covered | **New**: prefix collapse diagnosis + KL beta tuning |
| Cross-domain | Reported | Reproduced on Office with ceiling effect analysis |
| Evaluation | HR/NDCG | Extended: Prefix Clusters, Coverage, beam+rerank |

---

## Project Structure

```
├── sft.py                  # SFT training (with transformers 5.x compat fixes)
├── rl.py                   # GRPO RL training
├── minionerec_trainer.py   # GRPO trainer for generative recommendation
├── evaluate.py             # Evaluation with beam search + rerank support
├── calc.py                 # Metrics: HR@K, NDCG@K, Prefix Clusters, Coverage
├── rerank_existing.py      # Post-hoc reranking script
├── LogitProcessor.py       # Constrained decoding for valid SID generation
├── data.py                 # Data pipeline (SFT + RL)
├── configs/                # Training configs
├── rq/                     # RQ-VAE / SID construction
│   ├── rqvae.py
│   ├── models/             # VQ, RQ model implementations
│   └── text2emb/           # Text → embedding pipeline
├── data/Amazon/            # Preprocessed data + SID indices
└── results/                # All evaluation results (JSON)
```

---

## Quick Reproduction

### 1. Environment

```bash
pip install -r requirements.txt
```

### 2. SFT Training

```bash
# Uses pre-built SID indices included in data/Amazon/
python sft.py \
    --base_model Qwen/Qwen2.5-1.5B \
    --train_file data/Amazon/train/Industrial_and_Scientific_*.csv \
    --eval_file data/Amazon/valid/Industrial_and_Scientific_*.csv \
    --sid_index_path data/Amazon/index/Industrial_and_Scientific.index.json \
    --item_meta_path data/Amazon/index/Industrial_and_Scientific.item.json \
    --batch_size 64 --micro_batch_size 4 --num_epochs 10 \
    --output_dir ./output/E1_sft
```

### 3. GRPO RL

```bash
python rl.py \
    --model_path ./output/E1_sft \
    --beta 0.05 \
    --output_dir ./output/E3_rl_beta005
```

### 4. Evaluation

```bash
python evaluate.py \
    --exp_name ./output/E3_rl_beta005 \
    --beam_size 100 --rerank_topk 50
```

---

## Acknowledgements

- Original framework: [MiniOneRec](https://github.com/AkaliKong/MiniOneRec) by Kong et al. ([arXiv:2510.24431](https://arxiv.org/abs/2510.24431))
- Built with [TRL](https://github.com/huggingface/trl) (GRPO trainer) and [Hugging Face Transformers](https://github.com/huggingface/transformers)
