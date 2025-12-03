"""
Checkpoint utilities for saving and loading model states.
"""

import os
import torch
from pathlib import Path
from typing import Dict, Any, Optional


def save_checkpoint(
    checkpoint_path: str,
    epoch: int,
    model_state_dict: Dict[str, Any],
    optimizer_state_dict: Optional[Dict[str, Any]] = None,
    metrics: Optional[Dict[str, float]] = None,
    config: Optional[Dict[str, Any]] = None,
    **kwargs
) -> None:
    """
    Save model checkpoint with metadata.
    
    Args:
        checkpoint_path: Path to save checkpoint
        epoch: Current epoch number
        model_state_dict: Model state dictionary (can contain multiple models)
        optimizer_state_dict: Optimizer state dictionary (optional)
        metrics: Dictionary of metrics (e.g., {'lpips': 0.15, 'psnr': 35.2})
        config: Configuration dictionary
        **kwargs: Additional metadata to save
    """
    # Create directory if needed
    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Build checkpoint dictionary
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model_state_dict,
    }
    
    if optimizer_state_dict is not None:
        checkpoint['optimizer_state_dict'] = optimizer_state_dict
    
    if metrics is not None:
        checkpoint['metrics'] = metrics
    
    if config is not None:
        checkpoint['config'] = config
    
    # Add any additional metadata
    checkpoint.update(kwargs)
    
    # Save checkpoint
    torch.save(checkpoint, checkpoint_path)
    print(f"✅ Checkpoint saved to {checkpoint_path}")


def load_checkpoint(
    checkpoint_path: str,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
) -> Dict[str, Any]:
    """
    Load model checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        device: Device to load checkpoint to
    
    Returns:
        Dictionary containing checkpoint data
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    print(f"✅ Checkpoint loaded from {checkpoint_path}")
    
    # Print checkpoint info
    if 'epoch' in checkpoint:
        print(f"   Epoch: {checkpoint['epoch']}")
    if 'metrics' in checkpoint:
        print(f"   Metrics: {checkpoint['metrics']}")
    
    return checkpoint


def save_best_checkpoint(
    checkpoint_path: str,
    epoch: int,
    model_state_dict: Dict[str, Any],
    metric_value: float,
    metric_name: str = 'lpips',
    optimizer_state_dict: Optional[Dict[str, Any]] = None,
    config: Optional[Dict[str, Any]] = None,
    **kwargs
) -> None:
    """
    Save checkpoint only if it's the best so far.
    
    Args:
        checkpoint_path: Path to save checkpoint (e.g., 'runs/exp/best_model.pt')
        epoch: Current epoch
        model_state_dict: Model state dict
        metric_value: Current metric value
        metric_name: Name of metric (for logging)
        optimizer_state_dict: Optimizer state (optional)
        config: Configuration dict
        **kwargs: Additional metadata
    """
    # Check if this is the best checkpoint
    best_metric_path = checkpoint_path.replace('.pt', '_best_metric.txt')
    
    is_best = False
    if os.path.exists(best_metric_path):
        with open(best_metric_path, 'r') as f:
            best_metric = float(f.read().strip())
        
        # Lower is better for LPIPS, higher is better for PSNR/SSIM
        if metric_name.lower() == 'lpips':
            is_best = metric_value < best_metric
        else:
            is_best = metric_value > best_metric
    else:
        is_best = True  # First checkpoint
    
    if is_best:
        # Save new best checkpoint
        save_checkpoint(
            checkpoint_path,
            epoch,
            model_state_dict,
            optimizer_state_dict,
            metrics={metric_name: metric_value},
            config=config,
            **kwargs
        )
        
        # Update best metric file
        with open(best_metric_path, 'w') as f:
            f.write(str(metric_value))
        
        print(f"🌟 New best {metric_name}: {metric_value:.4f}")


def get_latest_checkpoint(checkpoint_dir: str) -> Optional[str]:
    """
    Get the path to the most recent checkpoint in a directory.
    
    Args:
        checkpoint_dir: Directory containing checkpoints
    
    Returns:
        Path to latest checkpoint, or None if no checkpoints found
    """
    checkpoint_dir = Path(checkpoint_dir)
    
    if not checkpoint_dir.exists():
        return None
    
    # Find all checkpoint files
    checkpoints = list(checkpoint_dir.glob('checkpoint_epoch_*.pt'))
    
    if not checkpoints:
        return None
    
    # Sort by epoch number
    checkpoints.sort(key=lambda x: int(x.stem.split('_')[-1]))
    
    return str(checkpoints[-1])


def cleanup_old_checkpoints(checkpoint_dir: str, keep_last_n: int = 5) -> None:
    """
    Remove old checkpoints, keeping only the last N.
    
    Args:
        checkpoint_dir: Directory containing checkpoints
        keep_last_n: Number of recent checkpoints to keep
    """
    checkpoint_dir = Path(checkpoint_dir)
    
    if not checkpoint_dir.exists():
        return
    
    # Find all checkpoint files (excluding best_model.pt)
    checkpoints = list(checkpoint_dir.glob('checkpoint_epoch_*.pt'))
    
    if len(checkpoints) <= keep_last_n:
        return  # Nothing to clean up
    
    # Sort by epoch number
    checkpoints.sort(key=lambda x: int(x.stem.split('_')[-1]))
    
    # Remove old checkpoints
    for checkpoint in checkpoints[:-keep_last_n]:
        os.remove(checkpoint)
        print(f"🗑️  Removed old checkpoint: {checkpoint.name}")


if __name__ == '__main__':
    # Test checkpoint utilities
    import tempfile
    
    print("Testing checkpoint utilities...")
    
    # Create temporary directory
    with tempfile.TemporaryDirectory() as tmpdir:
        checkpoint_path = os.path.join(tmpdir, 'checkpoints', 'test_checkpoint.pt')
        
        # Test saving
        model_state = {
            'extractor': {'weight': torch.randn(10, 10)},
            'codec': {'weight': torch.randn(5, 5)}
        }
        
        save_checkpoint(
            checkpoint_path,
            epoch=10,
            model_state_dict=model_state,
            metrics={'lpips': 0.15, 'psnr': 35.2}
        )
        
        # Test loading
        checkpoint = load_checkpoint(checkpoint_path)
        assert checkpoint['epoch'] == 10
        assert 'metrics' in checkpoint
        
        # Test best checkpoint
        best_path = os.path.join(tmpdir, 'checkpoints', 'best_model.pt')
        save_best_checkpoint(
            best_path,
            epoch=10,
            model_state_dict=model_state,
            metric_value=0.15,
            metric_name='lpips'
        )
        
        # Should update
        save_best_checkpoint(
            best_path,
            epoch=11,
            model_state_dict=model_state,
            metric_value=0.12,  # Better
            metric_name='lpips'
        )
        
        # Should not update
        save_best_checkpoint(
            best_path,
            epoch=12,
            model_state_dict=model_state,
            metric_value=0.18,  # Worse
            metric_name='lpips'
        )
        
        print("✅ All checkpoint tests passed!")
