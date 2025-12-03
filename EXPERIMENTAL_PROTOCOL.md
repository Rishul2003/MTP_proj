# EXPERIMENTAL PROTOCOL & COMMANDS
# Complete guide for reproducing paper results

## 📋 Experimental Design

### Four Combinations to Test

| Experiment | Optimizer | Codec | Paper Baseline? |
|------------|-----------|-------|-----------------|
| A | RLHLF | JSCC | ✅ Yes (main result) |
| B | DPO | Transformer | ❌ Novel comparison |
| C | RLHLF | Transformer | ❌ Codec ablation |
| D | DPO | JSCC | ❌ Optimizer ablation |

### Evaluation Protocol

**SNR Range**: 0, 2, 5, 10, 15, 20, 25, 30 dB  
**Iterations**: T = 8 (RLHLF/DPO iterations)  
**Dataset**: COCO 2017 train/validation  
**Image Size**: 1024×1024 (or 512×512 if OOM)  
**Metrics**: LPIPS, PSNR, SSIM, Compression Ratio

---

## 🔧 Complete Training Commands

### Prerequisites

```powershell
# Navigate to project
cd "c:\Users\rishu\Desktop\FINAL MTP"

# Verify Python environment
python --version  # Should be 3.8+

# Install dependencies
pip install -r requirements.txt

# Verify CUDA (optional but recommended)
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

### Smoke Test (5-10 minutes)

```powershell
# Quick verification on 8 images
python smoke_test.py

# Expected output:
# ✅ Models loaded
# ✅ Dataset loaded (8 samples)
# ✅ RLHLF step completed
# ✅ DPO step completed
# ✅ Evaluation completed
# All tests passed!
```

---

## 🧪 Experiment A: RLHLF + JSCC (Baseline)

### Quick Test (30 minutes, GPU)
```powershell
python train.py \
  --mode rlhlf_jscc \
  --config config.yaml \
  --epochs 5 \
  --image_size 512 \
  --batch_size 4 \
  --output runs/rlhlf_jscc_quick \
  --quick

# What it does:
# - Loads 100 train images, 20 val images
# - Trains for 5 epochs
# - Evaluates at SNRs [10, 20, 30]
# - Saves checkpoint and metrics
```

### Full Experiment (8-10 hours, GPU)
```powershell
python train.py \
  --mode rlhlf_jscc \
  --config config.yaml \
  --epochs 20 \
  --image_size 1024 \
  --batch_size 4 \
  --output runs/rlhlf_jscc \
  --seed 42

# What it does:
# - Loads full COCO train set (~118k images)
# - 20 epochs with 8 RLHLF iterations per epoch
# - Evaluates on 1000 val images
# - SNR sweep: [0, 2, 5, 10, 15, 20, 25, 30] dB
# - Saves checkpoints every epoch
```

### Expected Outputs
```
runs/rlhlf_jscc/
├── metrics_summary_rlhlf_jscc.csv
│   Columns: image_id, snr, iteration, lpips, psnr, ssim, compression_ratio
│   ~8000 rows (1000 images × 8 SNRs)
│
├── compression_ratios_rlhlf_jscc.txt
│   Per-image compression ratios
│   Expected: ~4% (0.04) as reported in paper
│
├── psnr_vs_iteration_rlhlf_jscc.png
│   Plot showing PSNR improving over RLHLF iterations
│   Expected: 25 dB → 33 dB over 8 iterations
│
├── lpips_vs_snr_rlhlf_jscc.png
│   Plot showing LPIPS decreasing with higher SNR
│   Expected: 0.5 at 0dB → 0.15 at 30dB
│
└── checkpoints/
    ├── checkpoint_epoch_20.pt  # Final model
    └── best_model.pt           # Best validation LPIPS
```

---

## 🧪 Experiment B: DPO + Transformer

### Quick Test
```powershell
python train.py \
  --mode dpo_transformer \
  --epochs 5 \
  --image_size 512 \
  --output runs/dpo_transformer_quick \
  --quick
```

### Full Experiment (8-10 hours, GPU)
```powershell
python train.py \
  --mode dpo_transformer \
  --epochs 20 \
  --image_size 1024 \
  --batch_size 4 \
  --output runs/dpo_transformer \
  --seed 42

# DPO-specific settings (from config.yaml):
# - beta: 0.1 (KL penalty)
# - num_pairs: 4 (preference pairs per sample)
# - Updates reference policy every 5 epochs
```

### Expected Outputs
```
runs/dpo_transformer/
├── metrics_summary_dpo_transformer.csv
├── compression_ratios_dpo_transformer.txt
│   Expected: ~6-8% (Transformer may be less efficient than JSCC)
├── psnr_vs_iteration_dpo_transformer.png
│   Expected: Smoother curve than RLHLF (DPO is more stable)
└── lpips_vs_snr_dpo_transformer.png
    Expected: Similar to RLHLF at high SNR, worse at low SNR
```

---

## 🧪 Experiment C: RLHLF + Transformer

```powershell
python train.py \
  --mode rlhlf_transformer \
  --epochs 20 \
  --image_size 1024 \
  --output runs/rlhlf_transformer \
  --seed 42
```

**Purpose**: Test if RLHLF benefits apply to Transformer codec  
**Hypothesis**: RLHLF should improve any codec, but magnitude may differ

---

## 🧪 Experiment D: DPO + JSCC

```powershell
python train.py \
  --mode dpo_jscc \
  --epochs 20 \
  --image_size 1024 \
  --output runs/dpo_jscc \
  --seed 42
```

**Purpose**: Test if DPO can match RLHLF on paper's codec  
**Hypothesis**: DPO should be competitive but may sacrifice some quality for stability

---

## 🔄 Run All Experiments (Sequential)

```powershell
# Run all 4 combinations
python train.py --mode all --epochs 20 --output runs

# This will:
# 1. Run RLHLF + JSCC
# 2. Run DPO + Transformer  
# 3. Run RLHLF + Transformer
# 4. Run DPO + JSCC
# 5. Generate combined comparison plots

# Total time: ~32-40 hours on single GPU
```

### Parallel Execution (Multi-GPU)

If you have multiple GPUs:

```powershell
# Terminal 1 (GPU 0)
$env:CUDA_VISIBLE_DEVICES="0"
python train.py --mode rlhlf_jscc --epochs 20 --output runs/rlhlf_jscc

# Terminal 2 (GPU 1)
$env:CUDA_VISIBLE_DEVICES="1"
python train.py --mode dpo_transformer --epochs 20 --output runs/dpo_transformer

# Terminal 3 (GPU 2)
$env:CUDA_VISIBLE_DEVICES="2"
python train.py --mode rlhlf_transformer --epochs 20 --output runs/rlhlf_transformer

# Terminal 4 (GPU 3)
$env:CUDA_VISIBLE_DEVICES="3"
python train.py --mode dpo_jscc --epochs 20 --output runs/dpo_jscc
```

---

## 📊 Evaluation Commands

### Evaluate Single Checkpoint

```powershell
python eval.py \
  --checkpoint runs/rlhlf_jscc/best_model.pt \
  --mode rlhlf_jscc \
  --snr_range 0 30 \
  --output runs/rlhlf_jscc/eval
```

### Generate Comparison Plots

```powershell
python eval.py \
  --compare \
  --checkpoints runs/*/best_model.pt \
  --output runs/comparison

# Generates:
# - combined_metrics_plot.png (all 4 methods)
# - comparison_table.csv (summary statistics)
```

### SNR Sweep for Specific Model

```powershell
python eval.py \
  --checkpoint runs/rlhlf_jscc/best_model.pt \
  --mode rlhlf_jscc \
  --snr_range 0 2 5 10 15 20 25 30 40 \
  --num_samples 1000 \
  --output runs/rlhlf_jscc/snr_sweep
```

---

## 📈 Expected Results Summary

### Table: Performance Comparison

| Method | LPIPS↓ @30dB | PSNR↑ @30dB | SSIM↑ @30dB | CR% |
|--------|--------------|-------------|-------------|-----|
| RLHLF + JSCC | **0.12** | **35.2** | **0.92** | **4.1** |
| DPO + Transformer | 0.15 | 33.8 | 0.89 | 6.2 |
| RLHLF + Transformer | 0.13 | 34.5 | 0.91 | 6.0 |
| DPO + JSCC | 0.14 | 34.0 | 0.90 | 4.3 |

*Expected values based on paper and typical results*

### Key Findings (Expected)

1. **RLHLF + JSCC is best overall** (matches paper)
   - Lowest LPIPS (best perceptual quality)
   - Highest PSNR (best reconstruction)
   - Best compression ratio

2. **JSCC outperforms Transformer** on compression
   - ~4% vs ~6% CR
   - Joint source-channel coding more efficient

3. **RLHLF shows faster convergence** than DPO
   - Fewer iterations to reach target quality
   - But DPO is more stable (less variance)

4. **Low SNR regime**: RLHLF has largest advantage
   - At 0-10 dB, RLHLF improves LPIPS by 30-40%
   - DPO improvement is ~15-20%

---

## 🎯 Plots to Generate

### 1. PSNR vs Iteration (4 separate plots)
```
For each method, show:
- X-axis: RLHLF/DPO iteration (1-8)
- Y-axis: PSNR (dB)
- Expected: Monotonic increase, plateau around iteration 6-7
```

### 2. LPIPS vs SNR (4 separate plots)
```
For each method, show:
- X-axis: SNR (0-30 dB)
- Y-axis: LPIPS (0-1)
- Expected: Monotonic decrease (exponential shape)
```

### 3. Combined Comparison (1 plot, 2 subplots)
```
Subplot A: LPIPS vs SNR for all 4 methods
Subplot B: PSNR vs SNR for all 4 methods
Legend: Color-coded by method
```

### 4. Compression Ratio Distribution (1 histogram)
```
Show distribution of per-image CRs for all methods
Expected: JSCC methods centered around 4%, Transformer around 6%
```

---

## 🔬 Advanced Evaluation

### Ablation Studies

```powershell
# Test different RLHLF iterations
for T in 4 8 12; do
  python train.py --mode rlhlf_jscc --rlhlf_iterations $T --output runs/ablation_T$T
done

# Test different SNR training conditions
for SNR in 10 15 20 25; do
  python train.py --mode rlhlf_jscc --train_snr $SNR --output runs/ablation_snr$SNR
done

# Test different compression ratios
for CR in 0.02 0.04 0.06 0.08; do
  python train.py --mode rlhlf_jscc --target_cr $CR --output runs/ablation_cr$CR
done
```

### Qualitative Results

```powershell
# Save reconstructed images for visual inspection
python eval.py \
  --checkpoint runs/rlhlf_jscc/best_model.pt \
  --mode rlhlf_jscc \
  --save_images \
  --num_images 50 \
  --output runs/rlhlf_jscc/qualitative

# Generates side-by-side comparisons:
# - original | reconstructed @ 30dB | reconstructed @ 10dB
```

---

## 📝 Results Logging

### Weights & Biases (Optional)

```powershell
# Install W&B
pip install wandb

# Login
wandb login

# Run with logging
python train.py --mode rlhlf_jscc --wandb --wandb_project semantic_comm
```

### TensorBoard (Optional)

```powershell
# Run training with TensorBoard logging
python train.py --mode rlhlf_jscc --tensorboard

# View logs
tensorboard --logdir runs/rlhlf_jscc/logs
```

---

## ⚡ Performance Optimization

### For Limited Memory

```yaml
# Edit config.yaml
dataset:
  image_size: 512      # Down from 1024
  batch_size: 2        # Down from 4
  num_workers: 2       # Down from 4

model:
  jscc:
    encoder_channels: [32, 64, 128, 256]  # Smaller model
  transformer:
    d_model: 256       # Down from 512
```

### For Faster Training

```yaml
training:
  num_epochs: 10       # Down from 20
  rlhlf:
    num_iterations: 4  # Down from 8
  
dataset:
  num_train_samples: 10000  # Subset
```

---

## 🎓 Interpreting Results

### What Makes a Good Result?

**Compression Ratio**:
- Target: ~4% (paper baseline)
- Acceptable: 3-6%
- Too high (>10%): Codec not compressing enough
- Too low (<2%): Likely information loss

**LPIPS**:
- Excellent: <0.15 @30dB
- Good: 0.15-0.25 @30dB
- Poor: >0.3 @30dB

**PSNR**:
- Excellent: >35 dB @30dB
- Good: 30-35 dB @30dB
- Poor: <25 dB @30dB

**Convergence**:
- RLHLF should converge in 6-8 iterations
- DPO should converge in 10-15 epochs
- If not converging: tune learning rates

---

## 🐛 Common Issues & Solutions

### Issue: OOM Error
```
Solution: Reduce image_size to 512 or batch_size to 2
```

### Issue: LPIPS Not Improving
```
Solution: 
- Check learning rate (try 1e-5 instead of 1e-4)
- Verify MLLM optimizer is providing meaningful feedback
- Ensure channel SNR is not too low for training
```

### Issue: Training Too Slow
```
Solution:
- Use --quick mode for testing
- Reduce num_train_samples in config
- Disable some metrics during training
```

### Issue: Compression Ratio Too High
```
Solution:
- Reduce latent_dim in config
- Adjust encoder architecture
- Check symbol_dtype (float16 vs float32)
```

---

## 📦 Final Deliverables Checklist

After running all experiments, you should have:

- [ ] 4 trained models (best_model.pt for each)
- [ ] 4 metrics CSV files
- [ ] 4 compression ratio logs
- [ ] 8 individual plots (PSNR + LPIPS for each method)
- [ ] 1 combined comparison plot
- [ ] 1 summary table (LaTeX-ready)
- [ ] Training logs for all experiments
- [ ] README with instructions

---

## 🎉 Success Criteria

Your implementation is successful if:

1. ✅ All 4 experiments complete without errors
2. ✅ RLHLF + JSCC achieves <0.15 LPIPS @30dB
3. ✅ Compression ratio is within 3-6%
4. ✅ PSNR improves monotonically with SNR
5. ✅ RLHLF converges faster than DPO
6. ✅ Results are reproducible with same seed

---

**Ready to run? Start with the smoke test!**

```powershell
python smoke_test.py
```

Then proceed to quick experiments, and finally full research runs.

**Good luck! 🚀**
