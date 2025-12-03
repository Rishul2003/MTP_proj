# Semantic Communication with RLHLF and DPO

This repository implements the end-to-end experimental framework from the paper:
**"Reinforcement Learning from Human-like Feedback Enhances Semantic Communication with Multimodal LLMs"**

## Overview

This project reproduces and extends the semantic communication pipeline with four experimental combinations:
1. **RLHLF + JSCC** (baseline from paper)
2. **DPO + Transformer**
3. **RLHLF + Transformer**
4. **DPO + JSCC**

## Project Structure

```
.
├── README.md
├── requirements.txt
├── config.yaml
├── train.py                    # Main training script
├── eval.py                     # Evaluation and plotting
├── smoke_test.py              # Quick verification test
├── datasets.py                # COCO dataset loader
├── rlhlf.py                   # RLHLF implementation
├── dpo.py                     # DPO implementation
├── models/
│   ├── __init__.py
│   ├── jscc.py               # Deep JSCC codec
│   ├── transformer_codec.py  # Transformer codec
│   ├── extractor.py          # Semantic extractor
│   ├── optimizer.py          # MLLM optimizer/feedback
│   └── generator.py          # Image generator
├── utils/
│   ├── __init__.py
│   ├── channel.py            # AWGN channel simulation
│   ├── metrics.py            # Compression ratio, etc.
│   ├── checkpoint.py         # Save/load utilities
│   └── logging.py            # Logging utilities
├── prompts/
│   └── rlhlf_templates.txt   # Prompt templates from paper
└── notebooks/
    └── demo.ipynb            # Interactive demo
```

## Installation

### Requirements
- Python 3.8+
- CUDA 11.7+ (recommended for GPU)
- 16GB+ RAM (24GB+ for 1024x1024 images)

### Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Configuration

Edit `config.yaml` to adjust:
- Image size (1024 for paper, 512 for lower memory)
- Batch size
- Number of RLHLF/DPO iterations
- SNR evaluation range

## Quick Start

### Smoke Test (5-10 minutes)
Run a minimal test on 8 images to verify the pipeline:

```bash
python smoke_test.py
```

### Single Experiment
Run one of the four experimental combinations:

```bash
# RLHLF + JSCC (baseline)
python train.py --mode rlhlf_jscc --epochs 10 --output runs/rlhlf_jscc

# DPO + Transformer
python train.py --mode dpo_transformer --epochs 10 --output runs/dpo_transformer

# RLHLF + Transformer
python train.py --mode rlhlf_transformer --epochs 10 --output runs/rlhlf_transformer

# DPO + JSCC
python train.py --mode dpo_jscc --epochs 10 --output runs/dpo_jscc
```

### Run All Experiments
Execute the full experimental grid:

```bash
python train.py --mode all --epochs 20 --output runs
```

This will:
- Train all 4 combinations
- Evaluate on SNR range [0, 2, 5, 10, 15, 20, 25, 30] dB
- Generate all plots and metrics

## Usage Details

### Command-Line Arguments

```bash
python train.py [OPTIONS]

Options:
  --mode {rlhlf_jscc,dpo_transformer,rlhlf_transformer,dpo_jscc,all}
                        Experimental combination to run
  --config PATH         Path to config file (default: config.yaml)
  --epochs INT          Number of training epochs (default: 10)
  --batch_size INT      Batch size (default: from config)
  --lr FLOAT            Learning rate (default: 1e-4)
  --snr FLOAT           Training SNR in dB (default: 20)
  --image_size INT      Image size (default: 1024)
  --output PATH         Output directory (default: runs)
  --seed INT            Random seed (default: 42)
  --device {cuda,cpu}   Device to use (default: cuda)
  --quick               Run quick version with fewer samples
  --mllm_mode {simulated,real}
                        MLLM mode (default: simulated)
```

### Examples

**Quick test run (512x512, 100 images, 5 iterations):**
```bash
python train.py --mode rlhlf_jscc --quick --image_size 512
```

**Full research-grade run (1024x1024, all images, 8 iterations):**
```bash
python train.py --mode rlhlf_jscc --epochs 20 --image_size 1024
```

**Use real MLLM (requires API key):**
```bash
export OPENAI_API_KEY="your_key_here"
python train.py --mode rlhlf_jscc --mllm_mode real
```

## Outputs

Each experiment produces:

### Metrics Files
- `metrics_summary_<exp_name>.csv` - Full metrics table (image_id, snr, iteration, lpips, psnr, ssim, compression_ratio)
- `compression_ratios_<exp_name>.txt` - Compression ratio per image

### Plots
- `psnr_vs_iteration_<exp_name>.png` - PSNR vs RL/DPO iteration
- `lpips_vs_snr_<exp_name>.png` - LPIPS vs channel SNR
- `combined_metrics_plot.png` - Comparison of all four methods

### Model Checkpoints
- `checkpoint_epoch_<N>.pt` - Model weights at epoch N
- `best_model.pt` - Best model by validation LPIPS

### Example Output Structure
```
runs/
├── rlhlf_jscc/
│   ├── metrics_summary_rlhlf_jscc.csv
│   ├── compression_ratios_rlhlf_jscc.txt
│   ├── psnr_vs_iteration_rlhlf_jscc.png
│   ├── lpips_vs_snr_rlhlf_jscc.png
│   ├── checkpoints/
│   │   ├── checkpoint_epoch_10.pt
│   │   └── best_model.pt
│   └── logs/
│       └── training.log
├── dpo_transformer/
│   └── ...
└── combined_metrics_plot.png
```

## Implementation Details

### RLHLF (Reinforcement Learning from Human-Like Feedback)

Implements Algorithm 1 & 2 from the paper:
- **Iterative Q-learning loop**: Extractor Φ and Optimizer Θ exchange prompts
- **Reward update**: `Q(s_t, a_t) = (1-m) * Q(s_t, a_t) + m * r_t`
  where `m` is the modification ratio (computed as L2 distance between consecutive states)
- **Two modes**:
  - **Simulated**: Trainable neural network emits feedback scores
  - **Real**: Calls multimodal LLM APIs (GPT-4V, LLaMA-Vision, etc.)

### DPO (Direct Preference Optimization)

Adapted from language model literature to multimodal semantic communication:
- **Preference learning**: Train preference model comparing two outputs
- **Loss function**: `L_DPO = -log σ(β * (log π_θ(y_w|x) - log π_ref(y_w|x) - log π_θ(y_l|x) + log π_ref(y_l|x)))`
  where `y_w` is preferred (winner), `y_l` is dispreferred (loser)
- **Application**: Compare semantic representations by perceptual quality and compression efficiency

### Deep JSCC (Joint Source-Channel Coding)

Neural implementation of JSC encoder-decoder:
- **Encoder**: Convolutional layers map image → channel symbols
- **Channel**: AWGN with configurable SNR
- **Decoder**: Transposed convolutions reconstruct image from noisy symbols
- **End-to-end training**: Optimized jointly for reconstruction + semantic quality

### Transformer Codec

Alternative to JSCC using attention mechanisms:
- **Encoder**: Multi-head self-attention over image patches → channel symbols
- **Positional encoding**: Learnable position embeddings
- **Channel interface**: Same as JSCC (real/complex-valued symbols through AWGN)
- **Decoder**: Cross-attention + self-attention reconstruct image

### AWGN Channel Simulation

```python
# SNR (dB) to noise standard deviation
sigma = sqrt(signal_power / (10^(SNR_dB/10)))

# Add noise
noisy_signal = signal + sigma * randn(signal.shape)
```

### Compression Ratio

Two definitions computed and saved:
1. **Bytes ratio**: `CR = transmitted_bytes / original_image_bytes`
2. **Percentage**: `CR% = 100 * transmitted_bytes / original_image_bytes`

Where:
- `transmitted_bytes = num_symbols * sizeof(float32)`
- `original_image_bytes` = PNG/JPEG compressed size

Paper reports ~4% compression ratio.

### MLLM Integration

**Simulated Mode (default, runs offline):**
- Trainable neural network simulates MLLM feedback
- Emits feedback scores and suggested semantic edits
- No API keys required

**Real Mode (requires setup):**
1. Install model: `pip install transformers[sentencepiece]`
2. Set environment variable: `export OPENAI_API_KEY=xxx` (for GPT-4V)
   or configure HuggingFace models in `models/optimizer.py`
3. Run with `--mllm_mode real`

See `prompts/rlhlf_templates.txt` for exact prompt formats.

## Metrics

### LPIPS (Learned Perceptual Image Patch Similarity)
- Uses pretrained AlexNet features (default) or VGG
- Range: [0, 1], lower is better
- Computed via `lpips` package

### PSNR (Peak Signal-to-Noise Ratio)
- Range: [0, ∞], higher is better (typical: 20-40 dB)
- Computed via `skimage.metrics.peak_signal_noise_ratio`

### SSIM (Structural Similarity Index)
- Range: [0, 1], higher is better
- Computed via `skimage.metrics.structural_similarity`

## Reproducing Paper Results

The paper reports:
- **Compression ratio**: ~4%
- **LPIPS improvement**: 30-40% over baseline at low SNR
- **PSNR**: 25-35 dB at high SNR

To reproduce:
1. Run RLHLF + JSCC baseline: `python train.py --mode rlhlf_jscc --epochs 20`
2. Check `metrics_summary_rlhlf_jscc.csv` for results
3. Compare compression ratios in `compression_ratios_rlhlf_jscc.txt`

## Troubleshooting

### Out of Memory (OOM)
- Reduce `image_size` to 512 in `config.yaml`
- Reduce `batch_size` to 2 or 1
- Enable gradient checkpointing (set in config)

### Slow Training
- Use `--quick` flag for fast verification
- Reduce `num_train_samples` in config
- Use smaller model dimensions

### CUDA Errors
- Check CUDA version: `python -c "import torch; print(torch.cuda.is_available())"`
- Install correct PyTorch: https://pytorch.org/get-started/locally/

### Missing LPIPS Weights
- Run once to download: `python -c "import lpips; lpips.LPIPS(net='alex')"`

## Experimental Grid Runtime Estimates

**Quick mode** (--quick flag):
- Per experiment: ~20 minutes (GPU) / ~2 hours (CPU)
- All 4 experiments: ~1.5 hours (GPU)

**Full mode** (research-grade):
- Per experiment: ~8 hours (GPU) / ~48 hours (CPU)
- All 4 experiments: ~32 hours (GPU)

Hardware tested:
- NVIDIA RTX 3090 (24GB VRAM)
- AMD Ryzen 9 5950X
- 64GB RAM

## Citation

If you use this code, please cite:

```bibtex
@article{semantic_comm_rlhlf_2024,
  title={Reinforcement Learning from Human-like Feedback Enhances Semantic Communication with Multimodal LLMs},
  author={[Authors from paper]},
  journal={[Journal/Conference]},
  year={2024}
}
```

## License

MIT License - See LICENSE file

## Contact

For issues or questions:
- Open an issue on GitHub
- Check `notebooks/demo.ipynb` for interactive examples

---

## Appendix: RLHLF vs DPO

**RLHLF (Reinforcement Learning from Human-Like Feedback):**
- Iterative Q-learning with human/MLLM feedback loop
- Explicitly models value function Q(s,a)
- Requires interaction: extractor → optimizer → feedback → update
- More sample-efficient when feedback is accurate
- From paper: leverages MLLM's multimodal understanding

**DPO (Direct Preference Optimization):**
- Directly optimizes policy from preference data
- No explicit value function or RL loop
- Learns from pairwise comparisons (y_w vs y_l)
- More stable training (no RL instability)
- Adapted from LLM literature to this multimodal task

**Why compare both?**
- RLHLF tests paper's hypothesis about iterative feedback
- DPO provides simpler, potentially more stable alternative
- Comparison reveals whether iterative refinement is necessary
- Different trade-offs: sample efficiency vs training stability
- Informs future semantic communication system design
