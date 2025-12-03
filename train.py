"""
Main training script for semantic communication experiments.
Supports four combinations: RLHLF+JSCC, DPO+Transformer, RLHLF+Transformer, DPO+JSCC
"""

import argparse
import os
import yaml
import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Any

from data_loader import create_dataloaders
from models.extractor import SemanticExtractor
from models.jscc import JSCC
from models.transformer_codec import TransformerCodec
from models.optimizer import SimulatedMLLM, RealMLLM
from models.generator import ImageGenerator
from rlhlf import RLHLFTrainer
from dpo import DPOTrainer
from utils.channel import AWGNChannel
from utils.checkpoint import save_checkpoint, save_best_checkpoint, cleanup_old_checkpoints
from utils.logging import setup_logger, log_metrics, log_config, MetricsLogger, TensorBoardLogger


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_models(config: Dict[str, Any], device: str, mode: str):
    """
    Create models based on experiment mode.
    
    Args:
        config: Configuration dictionary
        device: Device to create models on
        mode: One of ['rlhlf_jscc', 'dpo_transformer', 'rlhlf_transformer', 'dpo_jscc']
    
    Returns:
        Tuple of (extractor, codec, optimizer, generator, channel)
    """
    # Create semantic extractor
    extractor = SemanticExtractor(
        in_channels=3,  # RGB images
        hidden_dim=config['model']['extractor']['hidden_dim'],
        num_layers=config['model']['extractor']['num_layers'],
        dropout=config['model']['extractor']['dropout'],
        semantic_dim=config['model']['extractor']['hidden_dim']  # Use config dimension
    ).to(device)
    
    # Create codec based on mode
    if 'jscc' in mode:
        codec = JSCC(
            in_channels=3,  # RGB images
            encoder_channels=config['model']['jscc']['encoder_channels'],
            decoder_channels=config['model']['jscc']['decoder_channels'],
            latent_dim=config['model']['jscc']['latent_dim'],
            image_size=config['dataset']['image_size']
        ).to(device)
    else:  # transformer
        codec = TransformerCodec(
            image_size=config['dataset']['image_size'],
            patch_size=config['model']['transformer'].get('patch_size', 16),
            in_channels=3,  # RGB
            latent_dim=config['model']['jscc']['latent_dim'],  # Use same latent dim
            d_model=config['model']['transformer']['d_model'],
            nhead=config['model']['transformer']['nhead'],
            num_encoder_layers=config['model']['transformer']['num_encoder_layers'],
            num_decoder_layers=config['model']['transformer']['num_decoder_layers'],
            dim_feedforward=config['model']['transformer']['dim_feedforward'],
            dropout=config['model']['transformer']['dropout']
        ).to(device)
    
    # Create MLLM optimizer
    use_real_mllm = config['model']['mllm'].get('mode', 'simulated') == 'real'
    if use_real_mllm:
        mllm_optimizer = RealMLLM(
            model_name=config['model']['mllm']['model_name'],
            api_key=os.environ.get('OPENAI_API_KEY')
        )
    else:
        mllm_optimizer = SimulatedMLLM(
            semantic_dim=config['model']['extractor']['hidden_dim'],  # Match extractor semantic_dim
            hidden_dim=config['model']['mllm']['feedback_dim']
        ).to(device)
    
    # Create image generator
    generator = ImageGenerator(
        semantic_dim=config['model']['extractor']['hidden_dim'],  # Match extractor semantic_dim
        image_size=config['dataset']['image_size'],
        hidden_dim=config['model']['generator']['hidden_dim'],
        num_layers=config['model']['generator']['num_layers']
    ).to(device)
    
    # Create channel
    channel = AWGNChannel(snr_db=config['channel']['snr_train'])
    
    return extractor, codec, mllm_optimizer, generator, channel


def train_rlhlf(
    config: Dict[str, Any],
    train_loader,
    val_loader,
    extractor,
    codec,
    mllm_optimizer,
    generator,
    channel,
    output_dir: str,
    logger,
    device: str
):
    """Train using RLHLF algorithm."""
    logger.info("Starting RLHLF training...")
    
    # Parse learning rates
    lr_extractor = float(config['training']['learning_rate'])
    lr_q = 1e-3
    
    # Create RLHLF trainer
    trainer = RLHLFTrainer(
        extractor=extractor,
        optimizer_model=mllm_optimizer,
        codec=codec,
        generator=generator,
        semantic_dim=getattr(extractor, 'semantic_dim', config['model']['extractor']['hidden_dim']),
        lr_extractor=lr_extractor,
        lr_optimizer=lr_extractor,
        lr_q=lr_q,
        alpha=float(config['training']['rlhlf']['alpha']),
        gamma=float(config['training']['rlhlf']['gamma']),
        device=device
    )
    
    # Metrics logger
    metrics_logger = MetricsLogger(os.path.join(output_dir, 'metrics.csv'))
    
    # Training loop
    num_epochs = config['training']['num_epochs']
    best_lpips = float('inf')
    
    for epoch in range(num_epochs):
        logger.info(f"\n{'='*60}")
        logger.info(f"Epoch {epoch + 1}/{num_epochs}")
        logger.info(f"{'='*60}")
        
        # Training
        train_metrics = trainer.train_epoch(train_loader, channel_fn=channel, epoch=epoch)
        log_metrics(logger, train_metrics, prefix='Train', step=epoch)
        
        # Validation
        val_metrics = trainer.validate(val_loader, channel_fn=channel)
        log_metrics(logger, val_metrics, prefix='Val', step=epoch)
        
        # Log metrics
        metrics_logger.log(epoch, {**train_metrics, **val_metrics})
        
        # Save checkpoint
        checkpoint_path = os.path.join(output_dir, 'checkpoints', f'checkpoint_epoch_{epoch + 1}.pt')
        save_checkpoint(
            checkpoint_path,
            epoch=epoch + 1,
            model_state_dict={
                'extractor': extractor.state_dict(),
                'codec': codec.state_dict(),
                'mllm_optimizer': mllm_optimizer.state_dict() if hasattr(mllm_optimizer, 'state_dict') else None,
                'generator': generator.state_dict()
            },
            metrics=val_metrics,
            config=config
        )
        
        # Save best model (prefer LPIPS if available, otherwise reward)
        val_lpips = val_metrics.get('lpips', None)
        if val_lpips is not None:
            if val_lpips < best_lpips:
                best_lpips = val_lpips
                best_path = os.path.join(output_dir, 'best_model.pt')
                save_best_checkpoint(
                    best_path,
                    epoch=epoch + 1,
                    model_state_dict={
                        'extractor': extractor.state_dict(),
                        'codec': codec.state_dict(),
                        'mllm_optimizer': mllm_optimizer.state_dict() if hasattr(mllm_optimizer, 'state_dict') else None,
                        'generator': generator.state_dict()
                    },
                    metric_value=best_lpips,
                    metric_name='lpips',
                    config=config
                )
        else:
            # Fallback: use reward_mean to select best model
            best_reward = locals().get('best_reward', -float('inf'))
            reward_val = val_metrics.get('reward_mean', None)
            if reward_val is not None and reward_val > best_reward:
                best_reward = reward_val
                best_path = os.path.join(output_dir, 'best_model.pt')
                save_best_checkpoint(
                    best_path,
                    epoch=epoch + 1,
                    model_state_dict={
                        'extractor': extractor.state_dict(),
                        'codec': codec.state_dict(),
                        'mllm_optimizer': mllm_optimizer.state_dict() if hasattr(mllm_optimizer, 'state_dict') else None,
                        'generator': generator.state_dict()
                    },
                    metric_value=best_reward,
                    metric_name='reward_mean',
                    config=config
                )
        
        # Cleanup old checkpoints
        cleanup_old_checkpoints(os.path.join(output_dir, 'checkpoints'), keep_last_n=3)
    
    # Save metrics
    metrics_logger.save()
    logger.info("RLHLF training completed!")


def train_dpo(
    config: Dict[str, Any],
    train_loader,
    val_loader,
    extractor,
    codec,
    mllm_optimizer,
    generator,
    channel,
    output_dir: str,
    logger,
    device: str
):
    """Train using DPO algorithm."""
    logger.info("Starting DPO training...")
    
    # Create DPO trainer
    trainer = DPOTrainer(
        extractor=extractor,
        codec=codec,
        generator=generator,
        semantic_dim=config['model']['extractor']['hidden_dim'],  # Use config dimension
        lr_extractor=float(config['training']['learning_rate']),
        lr_preference=float(config['training']['dpo']['preference_lr']),
        beta=config['training']['dpo']['beta'],
        num_pairs=config['training']['dpo']['num_pairs'],
        device=device
    )
    
    # Metrics logger
    metrics_logger = MetricsLogger(os.path.join(output_dir, 'metrics.csv'))
    
    # Training loop
    num_epochs = config['training']['num_epochs']
    best_lpips = float('inf')
    
    for epoch in range(num_epochs):
        logger.info(f"\n{'='*60}")
        logger.info(f"Epoch {epoch + 1}/{num_epochs}")
        logger.info(f"{'='*60}")
        
        # Training
        train_metrics = trainer.train_epoch(train_loader)
        log_metrics(logger, train_metrics, prefix='Train', step=epoch)
        
        # Validation
        val_metrics = trainer.validate(val_loader)
        log_metrics(logger, val_metrics, prefix='Val', step=epoch)
        
        # Log metrics
        metrics_logger.log(epoch, {**train_metrics, **val_metrics})
        
        # Save checkpoint
        checkpoint_path = os.path.join(output_dir, 'checkpoints', f'checkpoint_epoch_{epoch + 1}.pt')
        save_checkpoint(
            checkpoint_path,
            epoch=epoch + 1,
            model_state_dict={
                'extractor': extractor.state_dict(),
                'codec': codec.state_dict(),
                'generator': generator.state_dict()
            },
            metrics=val_metrics,
            config=config
        )
        
        # Save best model
        if val_metrics['lpips'] < best_lpips:
            best_lpips = val_metrics['lpips']
            best_path = os.path.join(output_dir, 'best_model.pt')
            save_best_checkpoint(
                best_path,
                epoch=epoch + 1,
                model_state_dict={
                    'extractor': extractor.state_dict(),
                    'codec': codec.state_dict(),
                    'generator': generator.state_dict()
                },
                metric_value=best_lpips,
                metric_name='lpips',
                config=config
            )
        
        # Cleanup old checkpoints
        cleanup_old_checkpoints(os.path.join(output_dir, 'checkpoints'), keep_last_n=3)
    
    # Save metrics
    metrics_logger.save()
    logger.info("DPO training completed!")


def main():
    parser = argparse.ArgumentParser(description='Train semantic communication models')
    parser.add_argument('--mode', type=str, required=True,
                        choices=['rlhlf_jscc', 'dpo_transformer', 'rlhlf_transformer', 'dpo_jscc', 'all'],
                        help='Training mode')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='Path to config file')
    parser.add_argument('--output', type=str, default='runs',
                        help='Output directory')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Number of epochs (overrides config)')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Batch size (overrides config)')
    parser.add_argument('--image_size', type=int, default=None,
                        help='Image size (overrides config)')
    parser.add_argument('--quick', action='store_true',
                        help='Quick mode: use small dataset subset')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--tensorboard', action='store_true',
                        help='Enable TensorBoard logging')
    parser.add_argument('--wandb', action='store_true',
                        help='Enable Weights & Biases logging')
    parser.add_argument('--wandb_project', type=str, default='semantic_comm',
                        help='W&B project name')
    
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # Load config
    config = load_config(args.config)
    
    # Override config with command line args
    if args.epochs is not None:
        config['training']['num_epochs'] = args.epochs
    if args.batch_size is not None:
        config['dataset']['batch_size'] = args.batch_size
    if args.image_size is not None:
        config['dataset']['image_size'] = args.image_size
    if args.quick:
        config['dataset']['num_train_samples'] = 100
        config['dataset']['num_val_samples'] = 20
    
    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Modes to run
    if args.mode == 'all':
        modes = ['rlhlf_jscc', 'dpo_transformer', 'rlhlf_transformer', 'dpo_jscc']
    else:
        modes = [args.mode]
    
    # Run each experiment
    for mode in modes:
        print(f"\n{'='*80}")
        print(f"Running experiment: {mode.upper()}")
        print(f"{'='*80}\n")
        
        # Create output directory
        output_dir = os.path.join(args.output, mode)
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Setup logger
        log_file = os.path.join(output_dir, 'train.log')
        logger = setup_logger(f'train_{mode}', log_file)
        
        logger.info(f"Starting experiment: {mode}")
        logger.info(f"Output directory: {output_dir}")
        logger.info("Configuration:")
        log_config(logger, config)
        
        # Create dataloaders
        logger.info("Loading dataset...")
        train_loader, val_loader = create_dataloaders(
            config=config,
            quick_mode=args.quick
        )
        logger.info(f"Train samples: {len(train_loader.dataset)}")
        logger.info(f"Val samples: {len(val_loader.dataset)}")
        
        # Create models
        logger.info("Creating models...")
        extractor, codec, mllm_optimizer, generator, channel = create_models(config, device, mode)
        
        # Count parameters
        total_params = sum(p.numel() for p in extractor.parameters()) + \
                      sum(p.numel() for p in codec.parameters()) + \
                      sum(p.numel() for p in generator.parameters())
        logger.info(f"Total parameters: {total_params:,}")
        
        # Train
        if mode.startswith('rlhlf'):
            train_rlhlf(config, train_loader, val_loader, extractor, codec,
                       mllm_optimizer, generator, channel, output_dir, logger, device)
        else:  # dpo
            train_dpo(config, train_loader, val_loader, extractor, codec,
                     mllm_optimizer, generator, channel, output_dir, logger, device)
        
        logger.info(f"Experiment {mode} completed successfully!")
    
    print("\n" + "="*80)
    print("All experiments completed!")
    print("="*80)


if __name__ == '__main__':
    main()
