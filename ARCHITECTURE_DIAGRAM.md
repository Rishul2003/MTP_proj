# 🏗️ System Architecture Diagram

This document provides visual diagrams of the system architecture.

---

## 📊 High-Level System Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                     SEMANTIC COMMUNICATION                        │
│                          FRAMEWORK                                │
└─────────────────────────────────────────────────────────────────┘
                              │
                ┌─────────────┴─────────────┐
                │                           │
        ┌───────▼────────┐         ┌───────▼────────┐
        │   TRAINING     │         │   EVALUATION   │
        │   PIPELINE     │         │    PIPELINE    │
        └───────┬────────┘         └───────┬────────┘
                │                           │
    ┌───────────┴───────────┐       ┌──────┴──────┐
    │                       │       │             │
┌───▼───┐            ┌──────▼─────┐ │   ┌────────▼────────┐
│ RLHLF │            │    DPO     │ │   │    METRICS      │
│Trainer│            │  Trainer   │ │   │  Computation    │
└───┬───┘            └──────┬─────┘ │   │ (LPIPS/PSNR)    │
    │                       │       │   └────────┬────────┘
    └───────────┬───────────┘       │            │
                │                   │   ┌────────▼────────┐
        ┌───────▼────────┐          │   │     PLOTS      │
        │     MODELS     │◄─────────┘   │  Generation    │
        └────────────────┘               └─────────────────┘
```

---

## 🔄 Training Pipeline Flow

```
INPUT: COCO Images (1024×1024 or 512×512)
    │
    ├──► [Semantic Extractor (Φ)]
    │         │ output: semantic_features (512-dim vector)
    │         │
    ├──► [JSCC/Transformer Codec]
    │         │ encode → latent (256 symbols)
    │         │
    ├──► [AWGN Channel]
    │         │ add noise based on SNR
    │         │
    │    [JSCC/Transformer Codec]
    │         │ decode → reconstructed_features
    │         │
    ├──► [Image Generator (G)]
    │         │ output: reconstructed_image
    │         │
    ├──► [MLLM Optimizer (Θ)]
    │         │ output: feedback (quality score, suggestions)
    │         │
    └──► [RLHLF/DPO Algorithm]
              │ compute rewards/preferences
              │ update models
              │
              ▼
         Updated Models
```

---

## 🧠 Model Architecture Details

### Semantic Extractor (Φ)

```
Input: RGB Image (3 × H × W)
    │
    ├──► Conv2d(3 → 64) + BN + ReLU
    │
    ├──► ResidualBlock(64 → 64) × 2
    │
    ├──► Conv2d(64 → 128) + BN + ReLU + MaxPool
    │
    ├──► ResidualBlock(128 → 128) × 2
    │
    ├──► Conv2d(128 → 256) + BN + ReLU + MaxPool
    │
    ├──► ResidualBlock(256 → 256) × 3
    │
    ├──► Global Average Pooling
    │
    └──► Linear(256 → 512)
         │
         ▼
Output: Semantic Features (512-dim)
```

### JSCC Codec

```
ENCODER:
Input Image (3 × H × W)
    │
    ├──► Conv2d(3 → 64) + BN + ReLU
    ├──► Conv2d(64 → 128) + BN + ReLU
    ├──► Conv2d(128 → 256) + BN + ReLU
    ├──► Conv2d(256 → 512) + BN + ReLU
    │
    ├──► Flatten
    └──► Linear → 256 symbols
         │
         ▼
    Transmitted Symbols

DECODER:
Received Symbols (256-dim)
    │
    ├──► Linear → reshape
    │
    ├──► ConvTranspose2d(512 → 256) + BN + ReLU
    ├──► ConvTranspose2d(256 → 128) + BN + ReLU
    ├──► ConvTranspose2d(128 → 64) + BN + ReLU
    └──► ConvTranspose2d(64 → 3) + Tanh
         │
         ▼
Output Image (3 × H × W)
```

### Transformer Codec

```
ENCODER:
Input Image (3 × H × W)
    │
    ├──► Patch Embedding (16×16 patches)
    │    output: (N_patches, d_model)
    │
    ├──► Add Positional Encoding
    │
    ├──► Concatenate Symbol Tokens (N_symbols = 256)
    │
    ├──► Transformer Encoder (L=6 layers)
    │    - Multi-head Attention (8 heads)
    │    - Feed-forward Network
    │    - Layer Normalization
    │
    └──► Extract Symbol Tokens
         │
         ▼
    Transmitted Symbols (256, d_model)

DECODER:
Received Symbols (256, d_model)
    │
    ├──► Learnable Patch Queries (N_patches)
    │
    ├──► Transformer Decoder (L=6 layers)
    │    - Self-Attention
    │    - Cross-Attention with symbols
    │    - Feed-forward Network
    │
    ├──► Linear Projection → patch pixels
    │
    └──► Rearrange patches → image
         │
         ▼
Output Image (3 × H × W)
```

### Image Generator (G)

```
Input: Semantic Features (512-dim)
    │
    ├──► Linear(512 → 512×4×4)
    │
    ├──► Reshape → (512, 4, 4)
    │
    ├──► ConvTranspose2d(512 → 512) + BN + ReLU
    │    upsample to 8×8
    │
    ├──► ConvTranspose2d(512 → 256) + BN + ReLU
    │    upsample to 16×16
    │
    ├──► ConvTranspose2d(256 → 128) + BN + ReLU
    │    upsample to 32×32
    │
    ├──► Continue upsampling...
    │
    └──► ConvTranspose2d(64 → 3) + Tanh
         │
         ▼
Output Image (3 × H × W)
```

---

## 🔬 Algorithm Flow Diagrams

### RLHLF Algorithm

```
┌─────────────────────────────────────────────────┐
│             RLHLF Training Loop                 │
└─────────────────────────────────────────────────┘

FOR each iteration t = 1 to T:
    
    1. EXTRACT FEATURES
       ┌─────────────────┐
       │ Image → Φ(img) │ → semantic_features
       └─────────────────┘
    
    2. ENCODE & TRANSMIT
       ┌────────────────────────┐
       │ Codec → Channel → Recv │ → received_symbols
       └────────────────────────┘
    
    3. GENERATE OUTPUT
       ┌─────────────────────┐
       │ G(semantic_features)│ → reconstructed_image
       └─────────────────────┘
    
    4. GET FEEDBACK
       ┌─────────────────────────┐
       │ Θ(img, reconstructed)  │ → quality_score, suggestions
       └─────────────────────────┘
    
    5. COMPUTE MODIFICATION RATIO
       ┌──────────────────────────┐
       │ m = ||Δs|| / ||s||       │
       └──────────────────────────┘
    
    6. COMPUTE REWARD
       ┌─────────────────────────────────────┐
       │ r = w₁·recon + w₂·semantic + w₃·cr │
       └─────────────────────────────────────┘
    
    7. UPDATE Q-VALUE
       ┌──────────────────────────────────┐
       │ Q(s,a) = (1-m)·Q(s,a) + m·r     │
       └──────────────────────────────────┘
    
    8. UPDATE MODELS
       ┌────────────────────────────┐
       │ Gradient descent on Q-loss │
       │ Update Φ, Codec, G         │
       └────────────────────────────┘

END FOR
```

### DPO Algorithm

```
┌─────────────────────────────────────────────────┐
│              DPO Training Loop                  │
└─────────────────────────────────────────────────┘

FOR each batch:
    
    1. GENERATE OUTPUTS
       ┌──────────────────────────┐
       │ Current policy: π_θ      │
       │ Reference policy: π_ref  │
       └──────────────────────────┘
       
       For each image:
           img → Φ → semantic_features
           img → Codec → Channel → decoded
           decoded → G → reconstruction
    
    2. CREATE PREFERENCE PAIRS
       ┌─────────────────────────────────┐
       │ Compare reconstructions:        │
       │ - Compute quality metrics       │
       │ - Label winner vs loser         │
       │ - Form pairs (y_w, y_l)        │
       └─────────────────────────────────┘
    
    3. COMPUTE LOG PROBABILITIES
       ┌────────────────────────────────┐
       │ log π_θ(y_w | x)              │
       │ log π_θ(y_l | x)              │
       │ log π_ref(y_w | x)            │
       │ log π_ref(y_l | x)            │
       └────────────────────────────────┘
    
    4. COMPUTE DPO LOSS
       ┌──────────────────────────────────────────┐
       │ L = -log σ(β·(                          │
       │     log π_θ(y_w|x) - log π_ref(y_w|x) - │
       │     log π_θ(y_l|x) + log π_ref(y_l|x)   │
       │ ))                                       │
       └──────────────────────────────────────────┘
    
    5. UPDATE MODELS
       ┌────────────────────────────┐
       │ Backpropagate DPO loss     │
       │ Update Φ, Codec, G         │
       └────────────────────────────┘
    
    6. UPDATE REFERENCE POLICY
       ┌───────────────────────────────┐
       │ Every K epochs:               │
       │ π_ref ← copy of π_θ          │
       └───────────────────────────────┘

END FOR
```

---

## 📦 File Dependency Graph

```
train.py
├── imports: datasets.py
├── imports: rlhlf.py
│   ├── imports: models/extractor.py
│   ├── imports: models/jscc.py OR models/transformer_codec.py
│   ├── imports: models/optimizer.py
│   ├── imports: models/generator.py
│   ├── imports: utils/channel.py
│   └── imports: utils/metrics.py
├── imports: dpo.py
│   ├── imports: models/extractor.py
│   ├── imports: models/jscc.py OR models/transformer_codec.py
│   ├── imports: models/generator.py
│   ├── imports: utils/channel.py
│   └── imports: utils/metrics.py
├── imports: utils/checkpoint.py
└── imports: utils/logging.py

eval.py
├── imports: datasets.py
├── imports: models/extractor.py
├── imports: models/jscc.py OR models/transformer_codec.py
├── imports: models/generator.py
├── imports: utils/channel.py
├── imports: utils/metrics.py
└── imports: utils/checkpoint.py
```

---

## 🎯 Four Experimental Configurations

```
┌─────────────────────────────────────────────────────────┐
│           EXPERIMENT COMBINATIONS MATRIX                │
└─────────────────────────────────────────────────────────┘

                    ┌──────────┬───────────────┐
                    │   JSCC   │  Transformer  │
    ┌───────────────┼──────────┼───────────────┤
    │               │    A     │      C        │
    │    RLHLF      │ ✅ Paper │   Novel       │
    │               │ Baseline │  Ablation     │
    ├───────────────┼──────────┼───────────────┤
    │               │    D     │      B        │
    │     DPO       │  Novel   │   Novel       │
    │               │ Ablation │ Comparison    │
    └───────────────┴──────────┴───────────────┘

Experiment A: RLHLF + JSCC
    - Paper's main result
    - Target: LPIPS < 0.12 @ 30dB
    - Compression: ~4%

Experiment B: DPO + Transformer
    - Alternative optimization + codec
    - Expected: Slightly worse quality, more stable

Experiment C: RLHLF + Transformer
    - Codec ablation
    - Test: Does RLHLF work with Transformer?

Experiment D: DPO + JSCC
    - Optimizer ablation
    - Test: Can DPO match RLHLF?
```

---

## 📊 Data Flow Diagram

```
┌──────────────┐
│ COCO Dataset │
│  ~118k imgs  │
└──────┬───────┘
       │
       ├─► DataLoader (batch_size=4)
       │
       ▼
┌────────────────┐
│  Preprocessing │
│  - Resize      │
│  - Normalize   │
│  - ToTensor    │
└────────┬───────┘
         │
         ▼
┌─────────────────────────────────────────┐
│         Training Pipeline               │
│  ┌──────────────────────────────────┐   │
│  │  Forward Pass                    │   │
│  │  Image → Features → Encoded →   │   │
│  │  Channel → Decoded → Generated  │   │
│  └──────────────────────────────────┘   │
│  ┌──────────────────────────────────┐   │
│  │  Feedback Loop                   │   │
│  │  MLLM → Reward/Preference       │   │
│  └──────────────────────────────────┘   │
│  ┌──────────────────────────────────┐   │
│  │  Optimization                    │   │
│  │  Update model parameters         │   │
│  └──────────────────────────────────┘   │
└─────────────────────────────────────────┘
         │
         ▼
┌─────────────────┐
│  Checkpoints    │
│  - best_model   │
│  - epoch_N      │
└─────────────────┘
         │
         ▼
┌─────────────────┐
│   Evaluation    │
│  - SNR sweep    │
│  - Metrics      │
│  - Plots        │
└─────────────────┘
```

---

## 🔧 Configuration Hierarchy

```
config.yaml
│
├── dataset
│   ├── name: "coco"
│   ├── image_size: 1024
│   ├── batch_size: 4
│   └── num_workers: 4
│
├── model
│   ├── extractor
│   │   ├── input_channels: 3
│   │   ├── hidden_channels: [64, 128, 256]
│   │   └── output_dim: 512
│   │
│   ├── jscc
│   │   ├── encoder_channels: [64, 128, 256, 512]
│   │   └── latent_dim: 256
│   │
│   ├── transformer
│   │   ├── d_model: 512
│   │   ├── nhead: 8
│   │   └── num_layers: 6
│   │
│   ├── mllm
│   │   └── hidden_dim: 256
│   │
│   └── generator
│       └── hidden_channels: [512, 256, 128, 64]
│
└── training
    ├── num_epochs: 20
    ├── rlhlf
    │   ├── num_iterations: 8
    │   ├── alpha: 0.1
    │   └── gamma: 0.99
    └── dpo
        ├── beta: 0.1
        └── num_pairs: 4
```

---

## 🎯 Execution Flow

```
User Command:
    python train.py --mode rlhlf_jscc --epochs 20

         │
         ▼
┌─────────────────┐
│ Parse Arguments │
│ Load Config     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Create Models   │
│ - Extractor     │
│ - JSCC Codec    │
│ - MLLM          │
│ - Generator     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Load Dataset    │
│ - COCO train    │
│ - COCO val      │
└────────┬────────┘
         │
         ▼
┌──────────────────────┐
│ Training Loop        │
│ FOR epoch in epochs: │
│   FOR batch in data: │
│     - Forward        │
│     - Feedback       │
│     - Backward       │
│     - Update         │
│   Validate           │
│   Save checkpoint    │
└──────────┬───────────┘
           │
           ▼
┌──────────────────┐
│ Save Results     │
│ - best_model.pt  │
│ - metrics.csv    │
│ - logs           │
└──────────────────┘
```

---

## 📈 Metrics Computation Flow

```
Original Image & Reconstructed Image
         │
         ├──► LPIPS Computation
         │    ├─► Load AlexNet features
         │    ├─► Extract features
         │    └─► Compute perceptual distance
         │         │
         │         ▼
         │    LPIPS Score (0-1, lower better)
         │
         ├──► PSNR Computation
         │    ├─► Compute MSE
         │    └─► PSNR = 10·log₁₀(MAX²/MSE)
         │         │
         │         ▼
         │    PSNR Score (dB, higher better)
         │
         ├──► SSIM Computation
         │    ├─► Luminance comparison
         │    ├─► Contrast comparison
         │    └─► Structure comparison
         │         │
         │         ▼
         │    SSIM Score (0-1, higher better)
         │
         └──► Compression Ratio
              ├─► Count transmitted symbols
              ├─► Count original pixels
              └─► CR = transmitted/original
                   │
                   ▼
              Compression Ratio (%, lower better)
```

---

## 🎨 Directory Structure After Training

```
FINAL MTP/
│
├── runs/
│   ├── rlhlf_jscc/
│   │   ├── best_model.pt              (Best checkpoint)
│   │   ├── metrics.csv                (Training metrics)
│   │   ├── train.log                  (Detailed logs)
│   │   └── checkpoints/
│   │       ├── checkpoint_epoch_1.pt
│   │       ├── checkpoint_epoch_2.pt
│   │       └── ...
│   │
│   ├── dpo_transformer/
│   ├── rlhlf_transformer/
│   └── dpo_jscc/
│
├── eval_results/
│   ├── metrics_summary_rlhlf_jscc.csv
│   ├── lpips_vs_snr_rlhlf_jscc.png
│   └── psnr_vs_snr_rlhlf_jscc.png
│
└── comparison_results/
    ├── comparison_lpips.png
    ├── comparison_psnr.png
    └── comparison_summary.csv
```

---

## 🔗 Component Interaction Map

```
        ┌──────────────────────────────────┐
        │    Configuration (config.yaml)   │
        └────────────┬─────────────────────┘
                     │
        ┌────────────┴────────────┐
        │                         │
┌───────▼────────┐       ┌────────▼──────┐
│   train.py     │       │    eval.py    │
└────┬─────┬─────┘       └───────┬───────┘
     │     │                     │
     │     └──────────┬──────────┤
     │                │          │
┌────▼─────┐    ┌────▼────┐ ┌───▼────┐
│ rlhlf.py │    │ dpo.py  │ │metrics │
└────┬─────┘    └────┬────┘ └───┬────┘
     │               │          │
     └───────┬───────┴──────────┘
             │
     ┌───────▼─────────┐
     │ Model Directory │
     │  - extractor    │
     │  - jscc         │
     │  - transformer  │
     │  - optimizer    │
     │  - generator    │
     └─────────────────┘
```

---

## 📊 Memory and Computation Requirements

```
┌─────────────────────────────────────────────────┐
│            Resource Requirements                │
└─────────────────────────────────────────────────┘

Image Size: 1024×1024
    ├─► GPU Memory: ~16 GB
    ├─► Training Time: ~10 hours
    └─► Disk Space: ~30 GB

Image Size: 512×512
    ├─► GPU Memory: ~8 GB
    ├─► Training Time: ~4 hours
    └─► Disk Space: ~20 GB

Batch Size: 4
    ├─► Memory per batch: ~2-4 GB
    └─► Processing time: ~1-2 sec/batch

Models (total):
    ├─► Extractor: ~10M params
    ├─► JSCC: ~20M params
    ├─► Transformer: ~50M params
    ├─► Generator: ~15M params
    └─► Total: ~95M params
```

---

This diagram document provides a visual overview of the entire system architecture. Use it to understand how components interact and data flows through the system.

**For interactive exploration, see `notebooks/demo.ipynb`**

---

**Last Updated**: November 18, 2025
