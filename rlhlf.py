"""
RLHLF (Reinforcement Learning from Human-Like Feedback) Implementation

Based on Algorithms 1 & 2 from the paper:
"Reinforcement Learning from Human-like Feedback Enhances Semantic Communication 
with Multimodal LLMs"

Key components:
1. Extractor model Φ: Generates semantic representations
2. Optimizer model Θ: Provides feedback and suggestions
3. Q-value function: Tracks quality of semantic states
4. Reward update rule: Q(s_t, a_t) = (1-m) * Q(s_t, a_t) + m * r_t
   where m is the modification ratio
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from typing import Dict, Tuple, List, Optional
import numpy as np
from tqdm import tqdm

from utils.metrics import compute_lpips, compute_psnr, compute_ssim


class QLearningTable:
    """
    Q-value table for RLHLF
    
    Stores Q(s, a) values where:
    - s: semantic state (vector)
    - a: action (modification to semantic state)
    
    For continuous state/action spaces, we use a neural Q-network.
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 512):
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Q-network: Q(s, a) -> scalar
        self.q_network = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def get_q_value(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Get Q-value for state-action pair
        
        Args:
            state: [B, state_dim]
            action: [B, action_dim]
        
        Returns:
            q_value: [B, 1]
        """
        sa = torch.cat([state, action], dim=1)
        return self.q_network(sa)
    
    def update(self, state: torch.Tensor, action: torch.Tensor, 
               target_q: torch.Tensor, optimizer: torch.optim.Optimizer):
        """
        Update Q-network via gradient descent
        
        Args:
            state: [B, state_dim] - DETACHED for Q update only
            action: [B, action_dim] - DETACHED for Q update only
            target_q: [B, 1] - target Q-value
            optimizer: PyTorch optimizer
        """
        # Detach inputs to prevent gradient flow to extractor
        state_detach = state.detach() if state.requires_grad else state
        action_detach = action.detach() if action.requires_grad else action
        
        pred_q = self.get_q_value(state_detach, action_detach)
        loss = F.mse_loss(pred_q, target_q.detach())
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        return loss.item()
    
    def to(self, device):
        self.q_network = self.q_network.to(device)
        return self


class RLHLFTrainer:
    """
    RLHLF Training Loop
    
    Implements Algorithm 1 from paper:
    -----------------------------------
    Algorithm 1: RLHLF Training
    
    Input: Dataset D, extractor Φ, optimizer Θ, iterations T
    Initialize: Q-table, hyperparameters α, γ
    
    for t = 1 to T do:
        # Sample batch
        (x, y) ~ D
        
        # Extract semantic state
        s_t = Φ(x)
        
        # Get feedback from optimizer
        f_t = Θ(s_t, x)
        a_t = sample_action(f_t)
        
        # Apply action
        s_{t+1} = s_t + a_t
        
        # Compute reward
        r_t = reward_function(s_t, s_{t+1}, y, f_t)
        
        # Compute modification ratio
        m = ||s_{t+1} - s_t|| / ||s_t||
        
        # Update Q-value (paper equation)
        Q(s_t, a_t) = (1-m) * Q(s_t, a_t) + m * r_t
        
        # Update extractor Φ
        ∇_Φ L = -Q(s_t, a_t) + λ * reconstruction_loss
        
        # Update optimizer Θ
        ∇_Θ L = -r_t
    
    end for
    -----------------------------------
    """
    
    def __init__(self,
                 extractor: nn.Module,
                 optimizer_model: nn.Module,
                 codec: nn.Module,
                 generator: nn.Module,
                 semantic_dim: int = 512,
                 lr_extractor: float = 1e-4,
                 lr_optimizer: float = 1e-4,
                 lr_q: float = 1e-3,
                 alpha: float = 0.1,
                 gamma: float = 0.99,
                 device: str = "cuda"):
        
        self.extractor = extractor
        self.optimizer_model = optimizer_model
        self.codec = codec
        self.generator = generator
        self.device = device
        
        # Hyperparameters from paper
        self.alpha = alpha  # Q-learning rate
        self.gamma = gamma  # Discount factor
        
        # Q-table
        self.q_table = QLearningTable(
            state_dim=semantic_dim,
            action_dim=semantic_dim
        ).to(device)
        
        # Optimizers
        self.opt_extractor = Adam(extractor.parameters(), lr=lr_extractor)
        self.opt_optimizer = Adam(optimizer_model.parameters(), lr=lr_optimizer)
        self.opt_q = Adam(self.q_table.q_network.parameters(), lr=lr_q)
        
        # Loss functions
        self.mse_loss = nn.MSELoss()
        self.l1_loss = nn.L1Loss()
    
    def compute_modification_ratio(self, 
                                   state_old: torch.Tensor,
                                   state_new: torch.Tensor) -> torch.Tensor:
        """
        Compute modification ratio m as in paper
        
        m = ||s_{t+1} - s_t|| / (||s_t|| + ε)
        
        Args:
            state_old: [B, D]
            state_new: [B, D]
        
        Returns:
            m: [B, 1]
        """
        delta = state_new - state_old
        delta_norm = torch.norm(delta, dim=1, keepdim=True)
        state_norm = torch.norm(state_old, dim=1, keepdim=True)
        
        m = delta_norm / (state_norm + 1e-8)
        
        # Clip to [0, 1]
        m = torch.clamp(m, 0.0, 1.0)
        
        return m
    
    def compute_reward(self,
                      image_orig: torch.Tensor,
                      image_recon: torch.Tensor,
                      feedback: Dict[str, torch.Tensor],
                      compression_ratio: float) -> torch.Tensor:
        """
        Compute reward signal combining multiple objectives
        
        Paper reward components:
        1. Reconstruction quality (MSE, perceptual)
        2. Semantic fidelity (from optimizer feedback)
        3. Compression efficiency
        
        Args:
            image_orig: Original image [B, C, H, W]
            image_recon: Reconstructed image [B, C, H, W]
            feedback: Feedback dict from optimizer
            compression_ratio: Scalar compression ratio
        
        Returns:
            reward: [B, 1]
        """
        batch_size = image_orig.shape[0]
        
        # 1. Reconstruction quality (negative MSE as reward)
        mse = F.mse_loss(image_recon, image_orig, reduction='none')
        mse = mse.mean(dim=[1, 2, 3], keepdim=True)  # [B, 1]
        recon_reward = -mse  # Higher is better
        
        # 2. Semantic quality from optimizer (ensure [B, 1] shape)
        semantic_reward = feedback['feedback_score']  # Should be [B, 1]
        if semantic_reward.dim() > 2:
            semantic_reward = semantic_reward.view(batch_size, 1)
        elif semantic_reward.dim() == 1:
            semantic_reward = semantic_reward.unsqueeze(1)
        
        # 3. Compression bonus (encourage efficiency)
        # Lower compression ratio is better
        compression_bonus = (1.0 - compression_ratio) * torch.ones(
            batch_size, 1, device=self.device, dtype=torch.float32)
        
        # Combine rewards (weighted sum)
        w_recon = 1.0
        w_semantic = 2.0  # Paper emphasizes semantic quality
        w_compress = 0.5
        
        reward = (w_recon * recon_reward + 
                 w_semantic * semantic_reward + 
                 w_compress * compression_bonus)
        
        return reward
    
    def train_step(self,
                  images: torch.Tensor,
                  channel_fn: Optional[callable] = None) -> Dict[str, float]:
        """
        Single RLHLF training step (Algorithm 1, one iteration)
        
        Args:
            images: Batch of images [B, C, H, W]
            channel_fn: Channel simulation function
        
        Returns:
            Dict of losses and metrics
        """
        batch_size = images.shape[0]
        
        # ========================================
        # Step 1: Extract initial semantic state
        # ========================================
        semantics_t = self.extractor.extract_semantics(images)  # s_t
        
        # ========================================
        # Step 2: Get feedback from optimizer Θ
        # ========================================
        with torch.no_grad():
            feedback = self.optimizer_model(semantics_t, images)
        
        # Sample action (modification to semantics)
        # Paper uses optimizer's suggestion with exploration noise
        action = feedback['suggested_edit']
        
        # Add exploration noise (ε-greedy style)
        exploration_noise = torch.randn_like(action) * 0.1
        action = action + exploration_noise
        
        # ========================================
        # Step 3: Apply action to get new state
        # ========================================
        semantics_t1 = semantics_t + action  # s_{t+1}
        
        # Normalize to valid range
        semantics_t1 = torch.tanh(semantics_t1)
        
        # ========================================
        # Step 4: Reconstruct image via codec
        # ========================================
        # Encode semantics through channel
        if hasattr(self.codec, 'encode'):
            # For codecs that work with images, we need to generate image first
            # then encode. For now, we'll use semantics directly as if from a
            # semantic-to-symbol encoder
            symbols = semantics_t1  # Simplified: treat semantics as symbols
        else:
            symbols = semantics_t1
        
        # Pass through channel
        if channel_fn is not None:
            symbols_rx = channel_fn(symbols)
        else:
            symbols_rx = symbols
        
        # Generate reconstructed image at receiver
        image_recon = self.generator(symbols_rx)
        
        # ========================================
        # Step 5: Compute reward
        # ========================================
        compression_ratio = 0.04  # Target from paper (can compute dynamically)
        reward = self.compute_reward(images, image_recon, feedback, compression_ratio)
        
        # ========================================
        # Step 6: Compute modification ratio m
        # ========================================
        m = self.compute_modification_ratio(semantics_t, semantics_t1)
        
        # ========================================
        # Step 7: Update extractor Φ 
        # Loss = -reward (maximize reward for quality)
        # IMPORTANT: Do this FIRST before Q-network update
        # to avoid autograd graph conflicts
        # ========================================
        # Reconstruction loss (penalizes deviation from original)
        recon_loss = self.mse_loss(image_recon, images)
        
        # Reward-based loss: maximize reward
        reward_loss = -reward.mean()
        
        # Combined extractor loss
        lambda_recon = 0.1  # Weight for reconstruction term
        extractor_loss = reward_loss + lambda_recon * recon_loss
        
        self.opt_extractor.zero_grad()
        extractor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.extractor.parameters(), 1.0)
        self.opt_extractor.step()
        
        # ========================================
        # Step 8: Update Q-value (paper equation)
        # Q(s_t, a_t) = (1-m) * Q(s_t, a_t) + m * r_t
        # ========================================
        # This happens AFTER extractor update, on detached tensors
        q_old = self.q_table.get_q_value(semantics_t.detach(), action.detach())  # [B,1]

        # Ensure m is [B,1]
        m_update = m.detach()
        if m_update.dim() == 1:
            m_update = m_update.unsqueeze(1)
        m_update = torch.clamp(m_update, 0.0, 1.0)

        # Ensure reward is [B,1]
        reward_update = reward.detach()
        if reward_update.dim() == 1:
            reward_update = reward_update.unsqueeze(1)

        # Targets have shape [B,1]
        q_target = (1.0 - m_update) * q_old.detach() + m_update * reward_update

        # Update Q-network (all tensors detached)
        q_loss = self.q_table.update(
            semantics_t.detach(), action.detach(), q_target.detach(), self.opt_q
        )
        
        # ========================================
        # Step 9: Update optimizer Θ
        # Loss = -reward (maximize reward)
        # ========================================
        # Re-compute feedback and reward for optimizer training
        # Use detached semantics to prevent graph loops
        with torch.no_grad():
            semantics_t1_detach = semantics_t1.detach()
            image_recon_detach = self.generator(semantics_t1_detach)
        
        # Only compute gradients for optimizer_model
        feedback_train = self.optimizer_model(semantics_t1_detach, images)
        reward_train = self.compute_reward(images, image_recon_detach, 
                                          feedback_train, compression_ratio)
        
        optimizer_loss = -reward_train.mean()
        
        self.opt_optimizer.zero_grad()
        optimizer_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.optimizer_model.parameters(), 1.0)
        self.opt_optimizer.step()
        
        # ========================================
        # Return metrics
        # ========================================
        return {
            'q_loss': q_loss,
            'extractor_loss': extractor_loss.item(),
            'optimizer_loss': optimizer_loss.item(),
            'recon_loss': recon_loss.item(),
            'reward_mean': reward.mean().item(),
            'modification_ratio': m.mean().item()
        }
    
    def train_epoch(self,
                   dataloader: torch.utils.data.DataLoader,
                   channel_fn: Optional[callable] = None,
                   epoch: int = 0) -> Dict[str, float]:
        """
        Train for one epoch
        
        Args:
            dataloader: Training dataloader
            channel_fn: Channel simulation function
            epoch: Current epoch number
        
        Returns:
            Dict of average metrics
        """
        self.extractor.train()
        self.optimizer_model.train()
        
        metrics_sum = {}
        num_batches = 0
        
        pbar = tqdm(dataloader, desc=f"RLHLF Epoch {epoch}")
        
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
                'reward': f"{metrics['reward_mean']:.3f}",
                'recon': f"{metrics['recon_loss']:.4f}",
                'q_loss': f"{metrics['q_loss']:.4f}"
            })
        
        # Average metrics
        metrics_avg = {key: val / num_batches for key, val in metrics_sum.items()}
        
        return metrics_avg

    def validate(self,
                 dataloader: torch.utils.data.DataLoader,
                 channel_fn: Optional[callable] = None) -> Dict[str, float]:
        """Validation loop for RLHLF.

        Runs a forward pass without gradients and computes
        average reward, reconstruction loss, and perceptual
        metrics (LPIPS, PSNR, SSIM).
        """
        self.extractor.eval()
        self.optimizer_model.eval()

        metrics_sum: Dict[str, float] = {}
        num_batches = 0
        lpips_sum = 0.0
        psnr_sum = 0.0
        ssim_sum = 0.0

        with torch.no_grad():
            for batch in dataloader:
                if isinstance(batch, dict):
                    images = batch['image'].to(self.device)
                else:
                    images = batch[0].to(self.device) if isinstance(batch, (list, tuple)) else batch.to(self.device)

                batch_size = images.shape[0]

                # Extract semantics and optimizer feedback
                semantics_t = self.extractor.extract_semantics(images)
                feedback = self.optimizer_model(semantics_t, images)

                # Apply suggested edit and normalize
                action = feedback['suggested_edit']
                semantics_t1 = torch.tanh(semantics_t + action)

                # Simple codec/channel/generator path (match train_step simplification)
                symbols = semantics_t1
                if channel_fn is not None:
                    symbols_rx = channel_fn(symbols)
                else:
                    symbols_rx = symbols

                image_recon = self.generator(symbols_rx)

                compression_ratio = 0.04
                reward = self.compute_reward(images, image_recon, feedback, compression_ratio)
                recon_loss = self.mse_loss(image_recon, images)

                # Aggregate scalar metrics
                vals = {
                    'reward_mean': reward.mean().item(),
                    'recon_loss': recon_loss.item(),
                }

                for k, v in vals.items():
                    metrics_sum[k] = metrics_sum.get(k, 0.0) + v
                num_batches += 1

                # Perceptual metrics (batch-level averages)
                try:
                    lpips_val = compute_lpips(images, image_recon)
                    psnr_val = compute_psnr(images, image_recon, data_range=2.0)
                    ssim_val = compute_ssim(images, image_recon, data_range=2.0)
                    lpips_sum += lpips_val
                    psnr_sum += psnr_val
                    ssim_sum += ssim_val
                except Exception:
                    # If LPIPS or skimage not available, skip gracefully
                    pass

        if num_batches == 0:
            return {}

        metrics_avg = {k: v / num_batches for k, v in metrics_sum.items()}

        # Add perceptual metrics if computed
        if lpips_sum > 0.0:
            metrics_avg['lpips'] = lpips_sum / num_batches
        if psnr_sum > 0.0:
            metrics_avg['psnr'] = psnr_sum / num_batches
        if ssim_sum > 0.0:
            metrics_avg['ssim'] = ssim_sum / num_batches

        return metrics_avg


def create_rlhlf_trainer(config: dict, models: dict, device: str = "cuda") -> RLHLFTrainer:
    """
    Factory function to create RLHLF trainer from config
    
    Args:
        config: Configuration dict
        models: Dict with keys: 'extractor', 'optimizer', 'codec', 'generator'
        device: Device string
    
    Returns:
        RLHLFTrainer instance
    """
    trainer = RLHLFTrainer(
        extractor=models['extractor'],
        optimizer_model=models['optimizer'],
        codec=models['codec'],
        generator=models['generator'],
        semantic_dim=config['model']['extractor']['hidden_dim'],
        lr_extractor=config['training']['learning_rate'],
        lr_optimizer=config['training']['learning_rate'],
        lr_q=config['training']['learning_rate'],
        alpha=config['training']['rlhlf']['alpha'],
        gamma=config['training']['rlhlf']['gamma'],
        device=device
    )
    
    return trainer


# Example usage
if __name__ == "__main__":
    print("RLHLF Implementation Test")
    print("=" * 50)
    print("\nThis implements Algorithm 1 from the paper:")
    print("Reinforcement Learning from Human-like Feedback")
    print("\nKey equation:")
    print("Q(s_t, a_t) = (1-m) * Q(s_t, a_t) + m * r_t")
    print("where m is the modification ratio")
    print("=" * 50)
