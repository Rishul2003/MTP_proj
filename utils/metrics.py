"""
Evaluation Metrics for Semantic Communication

Implements:
- LPIPS (Learned Perceptual Image Patch Similarity)
- PSNR (Peak Signal-to-Noise Ratio)
- SSIM (Structural Similarity Index)
- Compression Ratio
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
import os


def _clamp_metric(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    """Clamp floating-point metric values to a specified range."""
    return float(max(lower, min(upper, value)))


def compute_lpips(img1: torch.Tensor, 
                 img2: torch.Tensor,
                 lpips_model=None) -> float:
    """
    Compute LPIPS (Learned Perceptual Image Patch Similarity)
    
    Lower is better (0 = identical, higher = more different)
    
    Args:
        img1: Image tensor [B, C, H, W] or [C, H, W], range [-1, 1]
        img2: Image tensor same shape as img1
        lpips_model: Pre-loaded LPIPS model (if None, will create)
    
    Returns:
        lpips_score: Scalar score (averaged over batch if B > 1)
    """
    try:
        import lpips
    except ImportError:
        raise ImportError("Please install lpips: pip install lpips")
    
    # Create model if not provided
    if lpips_model is None:
        lpips_model = lpips.LPIPS(net='alex')  # or 'vgg'
        if torch.cuda.is_available():
            lpips_model = lpips_model.cuda()
    
    # Ensure batch dimension
    if img1.ndim == 3:
        img1 = img1.unsqueeze(0)
    if img2.ndim == 3:
        img2 = img2.unsqueeze(0)
    
    # Move to same device as model
    device = next(lpips_model.parameters()).device
    img1 = img1.to(device)
    img2 = img2.to(device)
    
    # Compute LPIPS
    with torch.no_grad():
        score = lpips_model(img1, img2)
    
    return score.mean().item()


def compute_psnr(img1, 
                img2,
                data_range: float = 2.0) -> float:
    """
    Compute PSNR (Peak Signal-to-Noise Ratio)
    
    Higher is better (typical range: 20-40 dB)
    
    Args:
        img1: Image tensor/array [B,C,H,W] or [C,H,W], range [-1,1]
        img2: Image tensor/array same shape as img1
        data_range: Range of the data (2.0 for [-1,1], 1.0 for [0,1], 255 for [0,255])
    
    Returns:
        psnr: PSNR in dB (averaged over batch if present)
    """
    try:
        from skimage.metrics import peak_signal_noise_ratio
    except ImportError:
        raise ImportError("Please install scikit-image: pip install scikit-image")
    
    # Convert torch tensor to numpy if needed
    if torch.is_tensor(img1):
        img1 = img1.detach().cpu().numpy()
    if torch.is_tensor(img2):
        img2 = img2.detach().cpu().numpy()
    
    # Handle batch dimension
    if img1.ndim == 4:  # [B, C, H, W]
        psnr_values = []
        for i in range(img1.shape[0]):
            img1_i = img1[i]  # [C, H, W]
            img2_i = img2[i]
            if img1_i.shape[0] == 3:
                img1_i = np.transpose(img1_i, (1, 2, 0))
                img2_i = np.transpose(img2_i, (1, 2, 0))
            psnr_values.append(peak_signal_noise_ratio(img1_i, img2_i, data_range=data_range))
        return float(np.mean(psnr_values))
    else:  # [C, H, W] or [H, W]
        if img1.ndim == 3 and img1.shape[0] == 3:
            img1 = np.transpose(img1, (1, 2, 0))
            img2 = np.transpose(img2, (1, 2, 0))
        psnr = peak_signal_noise_ratio(img1, img2, data_range=data_range)
        return float(psnr)


def compute_ssim(img1,
                img2,
                data_range: float = 2.0) -> float:
    """
    Compute SSIM (Structural Similarity Index)
    
    Higher is better (range [0, 1])
    
    Args:
        img1: Image tensor/array [B,C,H,W] or [C,H,W], range [-1,1]
        img2: Image tensor/array same shape as img1
        data_range: Range of the data
    
    Returns:
        ssim: SSIM score (averaged over batch if present)
    """
    try:
        from skimage.metrics import structural_similarity
    except ImportError:
        raise ImportError("Please install scikit-image: pip install scikit-image")
    
    # Convert torch tensor to numpy if needed
    if torch.is_tensor(img1):
        img1 = img1.detach().cpu().numpy()
    if torch.is_tensor(img2):
        img2 = img2.detach().cpu().numpy()
    
    # Handle batch dimension
    if img1.ndim == 4:  # [B, C, H, W]
        ssim_values = []
        for i in range(img1.shape[0]):
            img1_i = img1[i]  # [C, H, W]
            img2_i = img2[i]
            if img1_i.shape[0] == 3:
                img1_i = np.transpose(img1_i, (1, 2, 0))
                img2_i = np.transpose(img2_i, (1, 2, 0))
            # Use smaller win_size for small images
            min_dim = min(img1_i.shape[:2]) if img1_i.ndim == 3 else min(img1_i.shape)
            win_size = min(11, (min_dim // 2) * 2 - 1)
            win_size = max(3, win_size)
            ssim_val = structural_similarity(
                img1_i, img2_i,
                channel_axis=2 if img1_i.ndim == 3 else None,
                data_range=data_range,
                win_size=win_size if win_size % 2 == 1 else win_size - 1
            )
            ssim_values.append(_clamp_metric(ssim_val))
        return float(np.mean(ssim_values))
    else:  # [C, H, W] or [H, W]
        if img1.ndim == 3 and img1.shape[0] == 3:
            img1 = np.transpose(img1, (1, 2, 0))
            img2 = np.transpose(img2, (1, 2, 0))
        # Use smaller win_size for small images
        min_dim = min(img1.shape[:2]) if img1.ndim == 3 else min(img1.shape)
        win_size = min(11, (min_dim // 2) * 2 - 1)
        win_size = max(3, win_size)
        ssim = structural_similarity(
            img1, img2,
            channel_axis=2 if img1.ndim == 3 else None,
            data_range=data_range,
            win_size=win_size if win_size % 2 == 1 else win_size - 1
        )
        return _clamp_metric(ssim)


def compute_compression_ratio(num_symbols: int,
                             image_size: int,
                             num_channels: int = 3,
                             symbol_dtype_bytes: int = 4) -> Dict[str, float]:
    """
    Compute compression ratio
    
    Two definitions:
    1. Ratio = transmitted_bytes / original_bytes
    2. Percentage = 100 * ratio
    
    Args:
        num_symbols: Number of transmitted symbols
        image_size: Image dimension (assumes square image)
        num_channels: Number of color channels (RGB = 3)
        symbol_dtype_bytes: Bytes per symbol (float32 = 4)
    
    Returns:
        Dict with 'ratio', 'percentage', 'transmitted_bytes', 'original_bytes',
        'bits_per_pixel', 'symbols_per_pixel'
    """
    # Transmitted size
    transmitted_bytes = num_symbols * symbol_dtype_bytes
    transmitted_bits = transmitted_bytes * 8
    
    # Original size (uncompressed pixels)
    original_pixels = image_size * image_size * num_channels
    original_bytes = original_pixels  # 1 byte per pixel value (uint8)
    
    # Ratios
    ratio = transmitted_bytes / original_bytes
    percentage = 100.0 * ratio
    
    # Additional metrics
    bits_per_pixel = transmitted_bits / (image_size * image_size)
    symbols_per_pixel = num_symbols / (image_size * image_size)
    
    return {
        'ratio': ratio,
        'percentage': percentage,
        'transmitted_bytes': transmitted_bytes,
        'original_bytes': original_bytes,
        'bits_per_pixel': bits_per_pixel,
        'symbols_per_pixel': symbols_per_pixel
    }


def evaluate_batch(images_orig: torch.Tensor,
                  images_recon: torch.Tensor,
                  num_symbols: int,
                  lpips_model=None) -> Dict[str, float]:
    """
    Evaluate a batch of images with all metrics
    
    Args:
        images_orig: Original images [B, C, H, W], range [-1, 1]
        images_recon: Reconstructed images [B, C, H, W]
        num_symbols: Number of transmitted symbols per image
        lpips_model: Pre-loaded LPIPS model
    
    Returns:
        Dict with averaged metrics: lpips, psnr, ssim, compression_ratio
    """
    batch_size = images_orig.shape[0]
    image_size = images_orig.shape[2]
    
    # Initialize accumulators
    lpips_sum = 0.0
    psnr_sum = 0.0
    ssim_sum = 0.0
    
    # Compute metrics for each image in batch
    for i in range(batch_size):
        img_orig = images_orig[i]
        img_recon = images_recon[i]
        
        # LPIPS (on tensors)
        lpips_sum += compute_lpips(img_orig, img_recon, lpips_model)
        
        # PSNR and SSIM (on numpy arrays)
        psnr_sum += compute_psnr(img_orig, img_recon, data_range=2.0)
        ssim_sum += compute_ssim(img_orig, img_recon, data_range=2.0)
    
    # Average over batch
    metrics = {
        'lpips': lpips_sum / batch_size,
        'psnr': psnr_sum / batch_size,
        'ssim': ssim_sum / batch_size,
    }
    
    # Compression ratio (same for all images)
    cr_info = compute_compression_ratio(num_symbols, image_size)
    metrics.update(cr_info)
    
    return metrics


def save_metrics_csv(metrics_list: List[Dict],
                    filepath: str):
    """
    Save metrics to CSV file
    
    Args:
        metrics_list: List of metric dicts
        filepath: Output CSV file path
    """
    import pandas as pd
    
    df = pd.DataFrame(metrics_list)
    df.to_csv(filepath, index=False)
    print(f"[Metrics] Saved to {filepath}")


# Test code
if __name__ == "__main__":
    print("Testing Evaluation Metrics")
    print("=" * 50)
    
    # Create test images
    batch_size = 2
    image_size = 256
    
    img_orig = torch.randn(batch_size, 3, image_size, image_size) * 0.5
    img_recon = img_orig + torch.randn_like(img_orig) * 0.1
    
    print(f"\nTest images: {img_orig.shape}")
    print(f"Value range: [{img_orig.min():.2f}, {img_orig.max():.2f}]")
    
    # Test LPIPS
    print("\n1. Testing LPIPS...")
    try:
        lpips_score = compute_lpips(img_orig, img_recon)
        print(f"   LPIPS: {lpips_score:.4f}")
    except ImportError as e:
        print(f"   Skipped: {e}")
    
    # Test PSNR
    print("\n2. Testing PSNR...")
    try:
        psnr = compute_psnr(img_orig[0], img_recon[0])
        print(f"   PSNR: {psnr:.2f} dB")
    except ImportError as e:
        print(f"   Skipped: {e}")
    
    # Test SSIM
    print("\n3. Testing SSIM...")
    try:
        ssim = compute_ssim(img_orig[0], img_recon[0])
        print(f"   SSIM: {ssim:.4f}")
    except ImportError as e:
        print(f"   Skipped: {e}")
    
    # Test Compression Ratio
    print("\n4. Testing Compression Ratio...")
    cr_info = compute_compression_ratio(num_symbols=256, image_size=256)
    print(f"   Ratio: {cr_info['ratio']:.4f}")
    print(f"   Percentage: {cr_info['percentage']:.2f}%")
    print(f"   Bits/pixel: {cr_info['bits_per_pixel']:.2f}")
    
    # Test batch evaluation
    print("\n5. Testing Batch Evaluation...")
    try:
        metrics = evaluate_batch(img_orig, img_recon, num_symbols=256)
        print("   Metrics:")
        for key, val in metrics.items():
            if isinstance(val, float):
                print(f"     {key}: {val:.4f}")
    except ImportError as e:
        print(f"   Skipped: {e}")
    
    print("\n" + "=" * 50)
    print("Metrics test passed!")
    print("\nNote: Install lpips and scikit-image for full functionality:")
    print("  pip install lpips scikit-image")
