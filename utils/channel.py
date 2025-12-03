"""
Channel simulation utilities

Implements AWGN (Additive White Gaussian Noise) channel model for testing
semantic communication systems under various SNR conditions.
"""

import torch
import numpy as np
from typing import Union, Optional


def snr_to_sigma(snr_db: float, signal_power: Optional[float] = None) -> float:
    """
    Convert SNR (dB) to noise standard deviation
    
    Formula:
        SNR_linear = 10^(SNR_dB / 10)
        σ = sqrt(signal_power / SNR_linear)
    
    Args:
        snr_db: Signal-to-Noise Ratio in dB
        signal_power: Average signal power (if None, assumes normalized to 1.0)
    
    Returns:
        sigma: Standard deviation of noise
    
    Example:
        >>> sigma = snr_to_sigma(20.0)  # 20 dB SNR
        >>> print(f"Noise std: {sigma:.4f}")
    """
    if signal_power is None:
        signal_power = 1.0
    
    snr_linear = 10.0 ** (snr_db / 10.0)
    sigma = np.sqrt(signal_power / snr_linear)
    
    return sigma


def sigma_to_snr(sigma: float, signal_power: Optional[float] = None) -> float:
    """
    Convert noise standard deviation to SNR (dB)
    
    Inverse of snr_to_sigma
    
    Args:
        sigma: Standard deviation of noise
        signal_power: Average signal power
    
    Returns:
        snr_db: Signal-to-Noise Ratio in dB
    """
    if signal_power is None:
        signal_power = 1.0
    
    snr_linear = signal_power / (sigma ** 2)
    snr_db = 10.0 * np.log10(snr_linear)
    
    return snr_db


class AWGNChannel:
    """
    Additive White Gaussian Noise (AWGN) Channel
    
    Simulates transmission through a noisy channel:
        y = x + n
    where n ~ N(0, σ²I)
    
    The SNR is defined as:
        SNR_dB = 10 * log10(P_signal / P_noise)
    
    Usage:
        >>> channel = AWGNChannel(snr_db=20.0)
        >>> signal_tx = torch.randn(batch_size, signal_dim)
        >>> signal_rx = channel(signal_tx)
    """
    
    def __init__(self, 
                 snr_db: float = 20.0,
                 signal_type: str = "real",
                 normalize_power: bool = True):
        """
        Initialize AWGN channel
        
        Args:
            snr_db: Signal-to-Noise Ratio in dB
            signal_type: "real" or "complex"
            normalize_power: Whether to normalize signal power before adding noise
        """
        self.snr_db = snr_db
        self.signal_type = signal_type
        self.normalize_power = normalize_power
        
        if signal_type not in ["real", "complex"]:
            raise ValueError(f"signal_type must be 'real' or 'complex', got {signal_type}")
    
    def set_snr(self, snr_db: float):
        """Update SNR value"""
        self.snr_db = snr_db
    
    def __call__(self, signal: torch.Tensor) -> torch.Tensor:
        """
        Pass signal through AWGN channel
        
        Args:
            signal: Input signal [B, D] or [B, C, H, W]
        
        Returns:
            noisy_signal: Output signal with added noise
        """
        return self.forward(signal)
    
    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through channel
        
        Args:
            signal: Input signal tensor
        
        Returns:
            noisy_signal: Signal with added AWGN
        """
        device = signal.device
        dtype = signal.dtype
        
        # Compute signal power
        if self.normalize_power:
            signal_power = torch.mean(signal ** 2).item()
        else:
            signal_power = 1.0
        
        # Compute noise standard deviation
        sigma = snr_to_sigma(self.snr_db, signal_power)
        
        # Generate noise
        if self.signal_type == "real":
            noise = torch.randn_like(signal) * sigma
        elif self.signal_type == "complex":
            # For complex signals, add noise to both real and imaginary parts
            # Each with power σ²/2
            noise_real = torch.randn_like(signal) * (sigma / np.sqrt(2))
            noise_imag = torch.randn_like(signal) * (sigma / np.sqrt(2))
            noise = torch.complex(noise_real, noise_imag)
        
        # Add noise to signal
        noisy_signal = signal + noise
        
        return noisy_signal
    
    def get_capacity(self) -> float:
        """
        Compute channel capacity (Shannon capacity)
        
        For AWGN channel:
            C = log2(1 + SNR_linear) bits per channel use
        
        Returns:
            capacity: Channel capacity in bits
        """
        snr_linear = 10.0 ** (self.snr_db / 10.0)
        capacity = np.log2(1 + snr_linear)
        return capacity
    
    def __repr__(self) -> str:
        return (f"AWGNChannel(snr_db={self.snr_db:.1f}, "
                f"signal_type={self.signal_type}, "
                f"capacity={self.get_capacity():.2f} bits)")


def create_channel_function(snr_db: float, 
                            signal_type: str = "real",
                            normalize_power: bool = True):
    """
    Factory function to create channel function
    
    Returns a callable that can be passed to codec forward()
    
    Args:
        snr_db: Signal-to-Noise Ratio in dB
        signal_type: "real" or "complex"
        normalize_power: Whether to normalize signal power
    
    Returns:
        channel_fn: Callable channel function
    
    Example:
        >>> channel_fn = create_channel_function(snr_db=20.0)
        >>> codec = JSCC(...)
        >>> x_recon, symbols = codec(x, channel_fn=channel_fn)
    """
    channel = AWGNChannel(snr_db=snr_db, 
                         signal_type=signal_type,
                         normalize_power=normalize_power)
    return channel


# Test and examples
if __name__ == "__main__":
    print("Testing AWGN Channel")
    print("=" * 50)
    
    # Test SNR conversion
    print("\n1. SNR to sigma conversion:")
    for snr_db in [0, 10, 20, 30]:
        sigma = snr_to_sigma(snr_db)
        snr_back = sigma_to_snr(sigma)
        print(f"  SNR={snr_db:2d} dB -> σ={sigma:.4f} -> SNR={snr_back:.1f} dB")
    
    # Test AWGN channel
    print("\n2. AWGN Channel simulation:")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    batch_size = 10
    signal_dim = 256
    
    for snr_db in [10, 20, 30]:
        channel = AWGNChannel(snr_db=snr_db)
        signal = torch.randn(batch_size, signal_dim).to(device)
        
        noisy_signal = channel(signal)
        
        # Measure actual SNR
        noise = noisy_signal - signal
        power_signal = torch.mean(signal ** 2).item()
        power_noise = torch.mean(noise ** 2).item()
        measured_snr = 10 * np.log10(power_signal / power_noise)
        
        print(f"  Target SNR={snr_db} dB, Measured SNR={measured_snr:.2f} dB")
        print(f"    Capacity: {channel.get_capacity():.2f} bits per channel use")
    
    # Test channel function creation
    print("\n3. Channel function:")
    channel_fn = create_channel_function(snr_db=15.0)
    signal = torch.randn(5, 128).to(device)
    noisy = channel_fn(signal)
    print(f"  Input shape: {signal.shape}")
    print(f"  Output shape: {noisy.shape}")
    print(f"  Channel: {channel_fn}")
    
    print("\n" + "=" * 50)
    print("AWGN Channel test passed!")
