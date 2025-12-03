"""
DPO (Direct Preference Optimization) Implementation

Adapted from language model literature to multimodal semantic communication.

Reference:
"Direct Preference Optimization: Your Language Model is Secretly a Reward Model"
Rafailov et al., 2023

Key idea:
- Learn from preference pairs (y_w, y_l) where y_w is preferred over y_l
- Directly optimize policy without explicit reward model
- Loss: -log σ(β * (log π_θ(y_w|x) - log π_ref(y_w|x) - 
                        log π_θ(y_l|x) + log π_ref(y_l|x)))

Adaptation to semantic communication:
- x: input image
- y_w: better semantic representation (higher quality reconstruction)
- y_l: worse semantic representation (lower quality reconstruction)
- Preference determined by perceptual metrics (LPIPS, SSIM, etc.)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from typing import Dict, Tuple, List, Optional
import numpy as np
from tqdm import tqdm

from utils.metrics import compute_lpips, compute_psnr, compute_ssim


class PreferenceModel(nn.Module):
    """
    Learned preference model for semantic representations
    
    Compares two semantic representations and predicts which is better.
    This is used to generate training data for DPO.
    """
    
    def __init__(self, semantic_dim: int = 512, hidden_dim: int = 512):
        super().__init__()
        
        self.semantic_dim = semantic_dim
        
        # Process each semantic representation (reduced size)
        self.encoder = nn.Sequential(
            nn.Linear(semantic_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True)
        )
        
        # Compare two representations (reduced size)
        self.comparator = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 4, 1),
            nn.Sigmoid()  # Probability that first is better
        )
    
    def forward(self, sem1: torch.Tensor, sem2: torch.Tensor) -> torch.Tensor:
        """
        Compare two semantic representations
        
        Args:
            sem1: First semantic representation [B, semantic_dim]
            sem2: Second semantic representation [B, semantic_dim]
        
        Returns:
            pref_score: Probability that sem1 is better than sem2 [B, 1]
        """
        feat1 = self.encoder(sem1)
        feat2 = self.encoder(sem2)
        
        # Concatenate features
        combined = torch.cat([feat1, feat2], dim=1)
        
        # Predict preference
        pref_score = self.comparator(combined)
        
        return pref_score


class DPOTrainer:
    """
    DPO Training for Semantic Communication
    
    Algorithm:
    ----------
    1. Generate semantic representations using extractor Φ
    2. Create preference pairs by comparing quality metrics
    3. Optimize extractor using DPO loss
    4. No explicit reward model needed (unlike RLHLF)
    
    DPO Loss (paper equation):
    L_DPO = -log σ(β * (log π_θ(y_w|x) - log π_ref(y_w|x) - 
                         log π_θ(y_l|x) + log π_ref(y_l|x)))
    
    Where:
    - π_θ: Current policy (extractor)
    - π_ref: Reference policy (frozen copy of initial extractor)
    - y_w: Preferred semantic representation
    - y_l: Dispreferred semantic representation
    - β: KL penalty coefficient
    """
    
    def __init__(self,
                 extractor: nn.Module,
                 codec: nn.Module,
                 generator: nn.Module,
                 preference_model: Optional[PreferenceModel] = None,
                 semantic_dim: int = 512,
                 lr_extractor: float = 1e-4,
                 lr_preference: float = 1e-4,
                 beta: float = 0.1,
                 num_pairs: int = 4,
                 device: str = "cuda"):
        
        self.extractor = extractor
        self.codec = codec
        self.generator = generator
        self.device = device
        
        # DPO hyperparameters
        self.beta = beta  # KL penalty coefficient (paper default: 0.1)
        self.num_pairs = num_pairs  # Number of preference pairs per sample
        
        # Reference policy (frozen copy of extractor)
        self.extractor_ref = self._copy_model(extractor)
        self.extractor_ref.eval()
        for param in self.extractor_ref.parameters():
            param.requires_grad = False
        
        # Preference model (optional - can use metrics directly)
        if preference_model is None:
            preference_model = PreferenceModel(semantic_dim=semantic_dim)
        self.preference_model = preference_model.to(device)
        
        # Optimizers
        self.opt_extractor = Adam(extractor.parameters(), lr=lr_extractor)
        self.opt_preference = Adam(preference_model.parameters(), lr=lr_preference)
        
        # Loss functions
        self.mse_loss = nn.MSELoss()
        self.bce_loss = nn.BCELoss()
    
    def _copy_model(self, model: nn.Module) -> nn.Module:
        """Create a deep copy of the model"""
        import copy
        return copy.deepcopy(model)
    
    def update_reference_policy(self):
        """
        Update reference policy to current extractor
        
        Call this periodically (e.g., every N epochs) to update the reference.
        """
        self.extractor_ref = self._copy_model(self.extractor)
        self.extractor_ref.eval()
        for param in self.extractor_ref.parameters():
            param.requires_grad = False
        print("[DPO] Reference policy updated")
    
    def generate_preference_pairs(self,
                                 images: torch.Tensor,
                                 channel_fn: Optional[callable] = None) -> Tuple[List, List, List]:
        """
        Generate preference pairs (y_w, y_l) by comparing quality metrics
        
        Strategy:
        1. Generate multiple semantic representations (with noise/variations)
        2. Reconstruct images for each
        3. Compute quality metrics (LPIPS, MSE, etc.)
        4. Rank and create pairs
        
        Args:
            images: Batch of images [B, C, H, W]
            channel_fn: Channel simulation function
        
        Returns:
            winners: List of preferred semantic representations
            losers: List of dispreferred semantic representations
            original: List of corresponding original images
        """
        batch_size = images.shape[0]
        
        winners = []
        losers = []
        originals = []
        
        for i in range(batch_size):
            img = images[i:i+1]  # [1, C, H, W]
            
            # Generate multiple candidate semantic representations
            candidates = []
            reconstructions = []
            
            for _ in range(self.num_pairs):
                # Add small random perturbations to create variations
                with torch.no_grad():
                    sem = self.extractor.extract_semantics(img)
                
                # Add exploration noise
                noise = torch.randn_like(sem) * 0.1
                sem_noisy = sem + noise
                sem_noisy = torch.tanh(sem_noisy)  # Keep in valid range
                
                # Reconstruct via codec and generator
                symbols = sem_noisy
                if channel_fn is not None:
                    symbols = channel_fn(symbols)
                
                recon = self.generator(symbols)
                
                candidates.append(sem_noisy)
                reconstructions.append(recon)
            
            # Compute quality scores for each candidate
            # Using MSE as proxy (could use LPIPS for better perceptual quality)
            scores = []
            for recon in reconstructions:
                mse = F.mse_loss(recon, img)
                score = -mse.item()  # Higher is better
                scores.append(score)
            
            # Rank candidates
            sorted_indices = np.argsort(scores)[::-1]  # Descending order
            
            # Create pairs: best vs others
            best_idx = sorted_indices[0]
            for j in range(1, len(sorted_indices)):
                worse_idx = sorted_indices[j]
                
                winners.append(candidates[best_idx].squeeze(0))
                losers.append(candidates[worse_idx].squeeze(0))
                originals.append(img.squeeze(0))
        
        return winners, losers, originals
    
    def compute_log_prob(self, 
                        semantics: torch.Tensor,
                        image: torch.Tensor,
                        extractor: nn.Module) -> torch.Tensor:
        """
        Compute log probability log π(y|x)
        
        For semantic communication, this is the negative reconstruction loss
        (higher quality = higher probability)
        
        Args:
            semantics: Semantic representation [B, semantic_dim]
            image: Original image [B, C, H, W]
            extractor: Extractor model
        
        Returns:
            log_prob: [B, 1]
        """
        # Reconstruct using given semantics
        recon = self.generator(semantics)
        
        # Compute reconstruction loss (negative log likelihood)
        mse = F.mse_loss(recon, image, reduction='none')
        mse = mse.mean(dim=[1, 2, 3], keepdim=True)
        
        # Log probability (higher quality = higher prob)
        log_prob = -mse
        
        return log_prob
    
    def compute_dpo_loss(self,
                        sem_winner: torch.Tensor,
                        sem_loser: torch.Tensor,
                        image: torch.Tensor) -> torch.Tensor:
        """
        Compute DPO loss (paper equation)
        
        L_DPO = -log σ(β * (log π_θ(y_w|x) - log π_ref(y_w|x) - 
                             log π_θ(y_l|x) + log π_ref(y_l|x)))
        
        Args:
            sem_winner: Preferred semantic representation [B, semantic_dim]
            sem_loser: Dispreferred semantic representation [B, semantic_dim]
            image: Original image [B, C, H, W]
        
        Returns:
            loss: Scalar DPO loss
        """
        # Log probabilities for current policy π_θ
        log_prob_w_theta = self.compute_log_prob(sem_winner, image, self.extractor)
        log_prob_l_theta = self.compute_log_prob(sem_loser, image, self.extractor)
        
        # Log probabilities for reference policy π_ref
        with torch.no_grad():
            log_prob_w_ref = self.compute_log_prob(sem_winner, image, self.extractor_ref)
            log_prob_l_ref = self.compute_log_prob(sem_loser, image, self.extractor_ref)
        
        # DPO loss (paper equation)
        log_ratio = (log_prob_w_theta - log_prob_w_ref - 
                    log_prob_l_theta + log_prob_l_ref)
        
        loss = -F.logsigmoid(self.beta * log_ratio).mean()
        
        return loss
    
    def train_step(self,
                  images: torch.Tensor,
                  channel_fn: Optional[callable] = None) -> Dict[str, float]:
        """
        Single DPO training step
        
        Args:
            images: Batch of images [B, C, H, W]
            channel_fn: Channel simulation function
        
        Returns:
            Dict of losses and metrics
        """
        # ========================================
        # Step 1: Generate preference pairs
        # ========================================
        winners, losers, originals = self.generate_preference_pairs(images, channel_fn)
        
        if len(winners) == 0:
            return {'dpo_loss': 0.0, 'preference_loss': 0.0}
        
        # Stack pairs
        sem_winners = torch.stack(winners).to(self.device)
        sem_losers = torch.stack(losers).to(self.device)
        imgs = torch.stack(originals).to(self.device)
        
        # ========================================
        # Step 2: Update preference model (optional)
        # ========================================
        pref_pred = self.preference_model(sem_winners, sem_losers)
        pref_target = torch.ones_like(pref_pred)  # Winners should be preferred
        
        preference_loss = self.bce_loss(pref_pred, pref_target)
        
        self.opt_preference.zero_grad()
        preference_loss.backward(retain_graph=True)
        self.opt_preference.step()
        
        # ========================================
        # Step 3: Compute DPO loss
        # ========================================
        # Re-extract semantics with gradients
        sem_w_new = []
        sem_l_new = []
        
        for img in imgs:
            img_batch = img.unsqueeze(0)
            
            # Winner (reconstruct with current extractor)
            sem_w = self.extractor.extract_semantics(img_batch)
            sem_w_new.append(sem_w.squeeze(0))
            
            # Loser (use stored version + small noise)
            idx = len(sem_w_new) - 1
            if idx < len(losers):
                sem_l_new.append(sem_losers[idx])
        
        sem_w_new = torch.stack(sem_w_new)
        sem_l_new = torch.stack(sem_l_new)
        
        dpo_loss = self.compute_dpo_loss(sem_w_new, sem_l_new, imgs)
        
        # ========================================
        # Step 4: Update extractor using DPO
        # ========================================
        self.opt_extractor.zero_grad()
        dpo_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.extractor.parameters(), 1.0)
        self.opt_extractor.step()
        
        # ========================================
        # Return metrics
        # ========================================
        return {
            'dpo_loss': dpo_loss.item(),
            'preference_loss': preference_loss.item(),
            'num_pairs': len(winners)
        }
    
    def train_epoch(self,
                   dataloader: torch.utils.data.DataLoader,
                   channel_fn: Optional[callable] = None,
                   epoch: int = 0,
                   update_ref_every: int = 5) -> Dict[str, float]:
        """
        Train for one epoch using DPO
        
        Args:
            dataloader: Training dataloader
            channel_fn: Channel simulation function
            epoch: Current epoch number
            update_ref_every: Update reference policy every N epochs
        
        Returns:
            Dict of average metrics
        """
        self.extractor.train()
        self.preference_model.train()
        
        # Update reference policy periodically
        if epoch > 0 and epoch % update_ref_every == 0:
            self.update_reference_policy()
        
        metrics_sum = {}
        num_batches = 0
        
        pbar = tqdm(dataloader, desc=f"DPO Epoch {epoch}")
        
        for batch in pbar:
            if isinstance(batch, dict):
                images = batch['image'].to(self.device)
            else:
                images = batch[0].to(self.device) if isinstance(batch, (list, tuple)) else batch.to(self.device)
            
            # Training step
            metrics = self.train_step(images, channel_fn)
            
            # Accumulate metrics
            for key, val in metrics.items():
                metrics_sum[key] = metrics_sum.get(key, 0.0) + val
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({
                'dpo_loss': f"{metrics['dpo_loss']:.4f}",
                'pref_loss': f"{metrics['preference_loss']:.4f}"
            })
        
        # Average metrics
        metrics_avg = {key: val / num_batches for key, val in metrics_sum.items()}
        
        return metrics_avg

    @torch.no_grad()
    def validate(self,
                 dataloader: torch.utils.data.DataLoader,
                 channel_fn: Optional[callable] = None) -> Dict[str, float]:
        """Validation loop for DPO (no gradient updates).

        Computes reconstruction loss plus perceptual metrics to
        match the reporting used during training.
        """
        self.extractor.eval()
        self.preference_model.eval()

        num_batches = 0
        metrics_sum: Dict[str, float] = {'recon_loss': 0.0}
        lpips_sum = 0.0
        psnr_sum = 0.0
        ssim_sum = 0.0

        for batch in dataloader:
            if isinstance(batch, dict):
                images = batch['image'].to(self.device)
            else:
                images = batch[0].to(self.device) if isinstance(batch, (list, tuple)) else batch.to(self.device)

            semantics = self.extractor.extract_semantics(images)
            if channel_fn is not None:
                semantics = channel_fn(semantics)

            recon = self.generator(semantics)

            recon_loss = F.mse_loss(recon, images).item()
            metrics_sum['recon_loss'] += recon_loss
            num_batches += 1

            try:
                lpips_sum += compute_lpips(images, recon)
                psnr_sum += compute_psnr(images, recon, data_range=2.0)
                ssim_sum += compute_ssim(images, recon, data_range=2.0)
            except Exception:
                # Optional metrics; skip gracefully if dependencies missing
                pass

        if num_batches == 0:
            return {}

        metrics_avg = {k: v / num_batches for k, v in metrics_sum.items()}

        if lpips_sum > 0.0:
            metrics_avg['lpips'] = lpips_sum / num_batches
        if psnr_sum > 0.0:
            metrics_avg['psnr'] = psnr_sum / num_batches
        if ssim_sum > 0.0:
            metrics_avg['ssim'] = ssim_sum / num_batches

        return metrics_avg


def create_dpo_trainer(config: dict, models: dict, device: str = "cuda") -> DPOTrainer:
    """
    Factory function to create DPO trainer from config
    
    Args:
        config: Configuration dict
        models: Dict with keys: 'extractor', 'codec', 'generator'
        device: Device string
    
    Returns:
        DPOTrainer instance
    """
    trainer = DPOTrainer(
        extractor=models['extractor'],
        codec=models['codec'],
        generator=models['generator'],
        preference_model=None,  # Will create default
        semantic_dim=config['model']['extractor']['hidden_dim'],
        lr_extractor=config['training']['learning_rate'],
        lr_preference=config['training']['dpo']['preference_lr'],
        beta=config['training']['dpo']['beta'],
        num_pairs=config['training']['dpo']['num_pairs'],
        device=device
    )
    
    return trainer


# Example usage
if __name__ == "__main__":
    print("DPO Implementation Test")
    print("=" * 50)
    print("\nDirect Preference Optimization")
    print("Adapted from language model literature")
    print("\nKey equation (DPO Loss):")
    print("L = -log σ(β * (log π_θ(y_w|x) - log π_ref(y_w|x)")
    print("              - log π_θ(y_l|x) + log π_ref(y_l|x)))")
    print("\nwhere:")
    print("  y_w = preferred semantic representation")
    print("  y_l = dispreferred semantic representation")
    print("  β = KL penalty coefficient")
    print("=" * 50)
