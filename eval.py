"""
Evaluation script for semantic communication experiments.
Generates plots and metrics for trained models.
"""

import argparse
import copy
import os
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple

from data_loader import create_dataloaders
from models.extractor import SemanticExtractor
from models.jscc import JSCC
from models.transformer_codec import TransformerCodec
from models.generator import ImageGenerator
from utils.channel import AWGNChannel
from utils.metrics import compute_lpips, compute_psnr, compute_ssim, compute_compression_ratio
from utils.checkpoint import load_checkpoint
from utils.logging import setup_logger


def load_models_from_checkpoint(checkpoint_path: str, device: str, mode: str, config: Dict):
    """Load models from checkpoint.

    This must mirror the architecture used in train.py so that
    state_dict keys match. We therefore construct models with the
    same hard-coded arguments as `create_models` in train.py.
    """
    checkpoint = load_checkpoint(checkpoint_path, device)

    # Semantic extractor (same as in train.py:create_models)
    extractor = SemanticExtractor(
        in_channels=3,  # RGB images
        hidden_dim=config['model']['extractor']['hidden_dim'],
        num_layers=config['model']['extractor']['num_layers'],
        dropout=config['model']['extractor']['dropout'],
        semantic_dim=config['model']['extractor']['hidden_dim'],  # Use config dimension
    ).to(device)

    # Codec: JSCC or Transformer, matching train.py
    if 'jscc' in mode:
        codec = JSCC(
            in_channels=3,  # RGB images
            encoder_channels=config['model']['jscc']['encoder_channels'],
            decoder_channels=config['model']['jscc']['decoder_channels'],
            latent_dim=config['model']['jscc']['latent_dim'],
            image_size=config['dataset']['image_size'],
        ).to(device)
    else:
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
            dropout=config['model']['transformer']['dropout'],
        ).to(device)

    # Image generator (same as in train.py:create_models)
    generator = ImageGenerator(
        semantic_dim=config['model']['extractor']['hidden_dim'],  # Match extractor semantic_dim
        image_size=config['dataset']['image_size'],
        hidden_dim=config['model']['generator']['hidden_dim'],
        num_layers=config['model']['generator']['num_layers'],
    ).to(device)
    
    # Load state dicts
    extractor.load_state_dict(checkpoint['model_state_dict']['extractor'])
    codec.load_state_dict(checkpoint['model_state_dict']['codec'])
    generator.load_state_dict(checkpoint['model_state_dict']['generator'])
    
    # Set to eval mode
    extractor.eval()
    codec.eval()
    generator.eval()
    
    return extractor, codec, generator


def evaluate_snr_sweep(
    extractor,
    codec,
    generator,
    dataloader,
    snr_range: List[float],
    device: str,
    logger
) -> pd.DataFrame:
    """
    Evaluate model across SNR range.
    
    Returns:
        DataFrame with columns: snr, lpips, psnr, ssim, compression_ratio
    """
    results = []
    
    # Attempt to initialize LPIPS once (optional metric)
    lpips_model = None
    try:
        import lpips  # type: ignore
        lpips_model = lpips.LPIPS(net='alex')
        if device == 'cuda':
            lpips_model = lpips_model.to(device)
        lpips_model.eval()
    except ImportError:
        logger.warning("LPIPS not available; LPIPS metric will be skipped.")
        lpips_model = None

    with torch.no_grad():
        for snr_db in snr_range:
            logger.info(f"Evaluating at SNR = {snr_db} dB")
            
            # Create channel
            channel = AWGNChannel(snr_db=snr_db)
            
            # Accumulators
            lpips_scores = []
            psnr_scores = []
            ssim_scores = []
            compression_ratios = []
            
            for batch_idx, batch in enumerate(dataloader):
                if isinstance(batch, dict):
                    images = batch['image'].to(device)
                else:
                    images = batch[0].to(device) if isinstance(batch, (list, tuple)) else batch.to(device)
                
                # Forward pass
                semantic_features = extractor.extract_semantics(images) if hasattr(extractor, 'extract_semantics') else extractor(images)['semantics']
                symbols = semantic_features
                transmitted = channel(symbols)
                reconstructed = generator(transmitted)
                
                # Compute metrics
                if lpips_model is not None:
                    try:
                        lpips_val = compute_lpips(reconstructed, images, lpips_model)
                        lpips_scores.append(lpips_val)
                    except Exception:
                        pass
                else:
                    # Provide placeholder NaN so downstream averaging works if any metric computed
                    lpips_scores.append(float('nan'))

                try:
                    psnr = compute_psnr(reconstructed, images, data_range=2.0)
                    psnr_scores.append(psnr)
                except Exception:
                    pass

                try:
                    ssim = compute_ssim(reconstructed, images, data_range=2.0)
                    ssim_scores.append(ssim)
                except Exception:
                    pass

                num_symbols = transmitted.shape[1] if transmitted.ndim == 2 else transmitted[0].numel()
                cr_info = compute_compression_ratio(int(num_symbols), int(images.shape[-1]))
                compression_ratios.append(cr_info['ratio'])
                
                if batch_idx % 10 == 0:
                    psnr_disp = psnr_scores[-1] if psnr_scores else float('nan')
                    ssim_disp = ssim_scores[-1] if ssim_scores else float('nan')
                    lpips_disp = lpips_scores[-1] if lpips_scores else float('nan')
                    logger.info(
                        f"  Batch {batch_idx}/{len(dataloader)}: "
                        f"LPIPS={lpips_disp:.4f}, PSNR={psnr_disp:.2f}, SSIM={ssim_disp:.4f}"
                    )
            
            # Average metrics
            results.append({
                'snr': snr_db,
                'lpips': float(np.nanmean(lpips_scores)) if lpips_scores else float('nan'),
                'lpips_std': float(np.nanstd(lpips_scores)) if lpips_scores else float('nan'),
                'psnr': float(np.mean(psnr_scores)) if psnr_scores else float('nan'),
                'psnr_std': float(np.std(psnr_scores)) if psnr_scores else float('nan'),
                'ssim': float(np.mean(ssim_scores)) if ssim_scores else float('nan'),
                'ssim_std': float(np.std(ssim_scores)) if ssim_scores else float('nan'),
                'compression_ratio': float(np.mean(compression_ratios)) if compression_ratios else float('nan'),
                'compression_ratio_std': float(np.std(compression_ratios)) if compression_ratios else float('nan')
            })
            
            logger.info(f"  Average: LPIPS={results[-1]['lpips']:.4f}, "
                       f"PSNR={results[-1]['psnr']:.2f}, SSIM={results[-1]['ssim']:.4f}")
    
    return pd.DataFrame(results)


def plot_lpips_vs_snr(df: pd.DataFrame, output_path: str, title: str):
    """Plot LPIPS vs SNR."""
    plt.figure(figsize=(10, 6))
    plt.errorbar(df['snr'], df['lpips'], yerr=df['lpips_std'], 
                 marker='o', capsize=5, linewidth=2, markersize=8)
    plt.xlabel('SNR (dB)', fontsize=14)
    plt.ylabel('LPIPS (↓)', fontsize=14)
    plt.title(title, fontsize=16)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved plot: {output_path}")


def plot_psnr_vs_snr(df: pd.DataFrame, output_path: str, title: str):
    """Plot PSNR vs SNR."""
    plt.figure(figsize=(10, 6))
    plt.errorbar(df['snr'], df['psnr'], yerr=df['psnr_std'],
                 marker='o', capsize=5, linewidth=2, markersize=8)
    plt.xlabel('SNR (dB)', fontsize=14)
    plt.ylabel('PSNR (dB) (↑)', fontsize=14)
    plt.title(title, fontsize=16)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved plot: {output_path}")


def plot_comparison(results_dict: Dict[str, pd.DataFrame], output_dir: str):
    """
    Create comparison plots for multiple methods.
    
    Args:
        results_dict: Dictionary mapping method names to DataFrames
        output_dir: Directory to save plots
    """
    # LPIPS comparison
    plt.figure(figsize=(12, 6))
    for method, df in results_dict.items():
        plt.plot(df['snr'], df['lpips'], marker='o', linewidth=2, 
                markersize=8, label=method.replace('_', ' ').upper())
    plt.xlabel('SNR (dB)', fontsize=14)
    plt.ylabel('LPIPS (↓)', fontsize=14)
    plt.title('LPIPS vs SNR Comparison', fontsize=16)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'comparison_lpips.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved comparison plot: comparison_lpips.png")
    
    # PSNR comparison
    plt.figure(figsize=(12, 6))
    for method, df in results_dict.items():
        plt.plot(df['snr'], df['psnr'], marker='o', linewidth=2,
                markersize=8, label=method.replace('_', ' ').upper())
    plt.xlabel('SNR (dB)', fontsize=14)
    plt.ylabel('PSNR (dB) (↑)', fontsize=14)
    plt.title('PSNR vs SNR Comparison', fontsize=16)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'comparison_psnr.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved comparison plot: comparison_psnr.png")
    
    # Create summary table
    summary_data = []
    for method, df in results_dict.items():
        # Get metrics at best SNR (30 dB or highest available)
        best_snr_idx = df['snr'].idxmax()
        summary_data.append({
            'Method': method.replace('_', ' ').upper(),
            'LPIPS@30dB': f"{df.loc[best_snr_idx, 'lpips']:.4f}",
            'PSNR@30dB': f"{df.loc[best_snr_idx, 'psnr']:.2f}",
            'SSIM@30dB': f"{df.loc[best_snr_idx, 'ssim']:.4f}",
            'Compression Ratio': f"{df['compression_ratio'].mean():.2%}"
        })
    
    summary_df = pd.DataFrame(summary_data)
    summary_path = os.path.join(output_dir, 'comparison_summary.csv')
    summary_df.to_csv(summary_path, index=False)
    print(f"✅ Saved summary table: {summary_path}")
    
    # Print table
    print("\n" + "="*80)
    print("SUMMARY TABLE")
    print("="*80)
    print(summary_df.to_string(index=False))
    print("="*80)


def main():
    parser = argparse.ArgumentParser(description='Evaluate semantic communication models')
    parser.add_argument('--checkpoint', type=str, required=False,
                        help='Path to checkpoint file')
    parser.add_argument('--mode', type=str, required=False,
                        choices=['rlhlf_jscc', 'dpo_transformer', 'rlhlf_transformer', 'dpo_jscc'],
                        help='Model mode')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='Path to config file')
    parser.add_argument('--output', type=str, default='eval_results',
                        help='Output directory')
    parser.add_argument('--snr_range', type=float, nargs='+',
                        default=[0, 2, 5, 10, 15, 20, 25, 30],
                        help='SNR values to evaluate')
    parser.add_argument('--num_samples', type=int, default=1000,
                        help='Number of samples to evaluate')
    parser.add_argument('--compare', action='store_true',
                        help='Compare multiple checkpoints')
    parser.add_argument('--checkpoints', type=str, nargs='+',
                        help='Paths to multiple checkpoints for comparison')
    
    args = parser.parse_args()
    
    # Load config
    config = yaml.safe_load(open(args.config))
    
    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Create output directory
    Path(args.output).mkdir(parents=True, exist_ok=True)
    
    # Setup logger
    logger = setup_logger('eval', os.path.join(args.output, 'eval.log'))
    
    if args.compare and args.checkpoints:
        # Compare multiple models
        logger.info("Running comparison evaluation...")
        
        results_dict = {}
        
        for checkpoint_path in args.checkpoints:
            # Infer mode from path
            if 'rlhlf_jscc' in checkpoint_path:
                mode = 'rlhlf_jscc'
            elif 'dpo_transformer' in checkpoint_path:
                mode = 'dpo_transformer'
            elif 'rlhlf_transformer' in checkpoint_path:
                mode = 'rlhlf_transformer'
            elif 'dpo_jscc' in checkpoint_path:
                mode = 'dpo_jscc'
            else:
                logger.warning(f"Could not infer mode from {checkpoint_path}, skipping")
                continue
            
            logger.info(f"Evaluating {mode} from {checkpoint_path}")
            
            # Load models
            extractor, codec, generator = load_models_from_checkpoint(
                checkpoint_path, device, mode, config
            )
            
            eval_config = copy.deepcopy(config)
            if args.num_samples is not None:
                eval_config['dataset']['num_val_samples'] = args.num_samples
                eval_config['dataset']['num_train_samples'] = args.num_samples

            _, val_loader = create_dataloaders(eval_config, quick_mode=False)
            
            # Evaluate
            df = evaluate_snr_sweep(extractor, codec, generator, val_loader,
                                   args.snr_range, device, logger)
            results_dict[mode] = df
            
            # Save individual results
            df.to_csv(os.path.join(args.output, f'{mode}_metrics.csv'), index=False)
        
        # Create comparison plots
        plot_comparison(results_dict, args.output)
        
    else:
        # Single model evaluation
        if not args.checkpoint or not args.mode:
            parser.error("--checkpoint and --mode are required for single model evaluation")
        
        logger.info(f"Evaluating {args.mode} from {args.checkpoint}")
        
        # Load models
        extractor, codec, generator = load_models_from_checkpoint(
            args.checkpoint, device, args.mode, config
        )
        
        eval_config = copy.deepcopy(config)
        if args.num_samples is not None:
            eval_config['dataset']['num_val_samples'] = args.num_samples
            eval_config['dataset']['num_train_samples'] = args.num_samples

        _, val_loader = create_dataloaders(eval_config, quick_mode=False)
        
        # Evaluate
        df = evaluate_snr_sweep(extractor, codec, generator, val_loader,
                               args.snr_range, device, logger)
        
        # Save results
        csv_path = os.path.join(args.output, f'metrics_summary_{args.mode}.csv')
        df.to_csv(csv_path, index=False)
        logger.info(f"✅ Metrics saved to {csv_path}")
        
        # Create plots
        plot_lpips_vs_snr(
            df,
            os.path.join(args.output, f'lpips_vs_snr_{args.mode}.png'),
            f'LPIPS vs SNR - {args.mode.upper()}'
        )
        
        plot_psnr_vs_snr(
            df,
            os.path.join(args.output, f'psnr_vs_snr_{args.mode}.png'),
            f'PSNR vs SNR - {args.mode.upper()}'
        )
    
    logger.info("Evaluation completed!")


if __name__ == '__main__':
    main()
