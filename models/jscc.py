"""
Deep Joint Source-Channel Coding (JSCC) implementation
Based on paper's neural JSC encoder/decoder architecture

The JSCC codec maps images directly to channel symbols and back,
jointly optimizing source compression and channel coding.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class JSCCEncoder(nn.Module):
    """
    JSCC Encoder: Image → Channel Symbols
    
    Architecture:
    - Convolutional layers with increasing channels
    - Progressive downsampling (stride=2)
    - Maps image to compact latent representation (channel symbols)
    """
    
    def __init__(self, 
                 in_channels: int = 3,
                 encoder_channels: list = [64, 128, 256, 512],
                 latent_dim: int = 256,
                 image_size: int = 1024):
        super().__init__()
        
        self.in_channels = in_channels
        self.encoder_channels = encoder_channels
        self.latent_dim = latent_dim
        self.image_size = image_size
        
        # Build encoder layers
        layers = []
        prev_channels = in_channels
        
        for channels in encoder_channels:
            layers.extend([
                nn.Conv2d(prev_channels, channels, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            ])
            prev_channels = channels
        
        self.encoder = nn.Sequential(*layers)
        
        # Calculate spatial size after convolutions
        # Each conv with stride=2 halves the spatial dimension
        num_downsamples = len(encoder_channels)
        self.spatial_size = image_size // (2 ** num_downsamples)
        
        # Final projection to channel symbols
        self.to_symbols = nn.Sequential(
            nn.Flatten(),
            nn.Linear(encoder_channels[-1] * self.spatial_size * self.spatial_size, latent_dim),
            nn.Tanh()  # Normalize symbol range
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input images [B, C, H, W]
        
        Returns:
            symbols: Channel symbols [B, latent_dim]
        """
        features = self.encoder(x)
        symbols = self.to_symbols(features)
        return symbols
    
    def get_num_symbols(self) -> int:
        """Return number of channel symbols transmitted"""
        return self.latent_dim


class JSCCDecoder(nn.Module):
    """
    JSCC Decoder: Channel Symbols → Image
    
    Architecture:
    - Linear projection from symbols to spatial features
    - Transposed convolutions with decreasing channels
    - Progressive upsampling to original image size
    """
    
    def __init__(self,
                 latent_dim: int = 256,
                 decoder_channels: list = [512, 256, 128, 64],
                 out_channels: int = 3,
                 image_size: int = 1024):
        super().__init__()
        
        self.latent_dim = latent_dim
        self.decoder_channels = decoder_channels
        self.out_channels = out_channels
        self.image_size = image_size
        
        # Calculate initial spatial size
        num_upsamples = len(decoder_channels)
        self.spatial_size = image_size // (2 ** num_upsamples)
        
        # Project symbols to spatial features
        self.from_symbols = nn.Sequential(
            nn.Linear(latent_dim, decoder_channels[0] * self.spatial_size * self.spatial_size),
            nn.ReLU(inplace=True)
        )
        
        # Build decoder layers
        layers = []
        prev_channels = decoder_channels[0]
        
        for channels in decoder_channels[1:]:
            layers.extend([
                nn.ConvTranspose2d(prev_channels, channels, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            ])
            prev_channels = channels
        
        self.decoder = nn.Sequential(*layers)
        
        # Final layer to output image
        self.to_image = nn.ConvTranspose2d(decoder_channels[-1], out_channels, 
                                           kernel_size=4, stride=2, padding=1)
    
    def forward(self, symbols: torch.Tensor) -> torch.Tensor:
        """
        Args:
            symbols: Channel symbols [B, latent_dim]
        
        Returns:
            x_recon: Reconstructed images [B, C, H, W]
        """
        batch_size = symbols.shape[0]
        
        # Project to spatial features
        features = self.from_symbols(symbols)
        features = features.view(batch_size, self.decoder_channels[0], 
                                self.spatial_size, self.spatial_size)
        
        # Decode
        x = self.decoder(features)
        x_recon = self.to_image(x)
        
        # Ensure output is in valid range
        x_recon = torch.tanh(x_recon)
        
        return x_recon


class JSCC(nn.Module):
    """
    Complete JSCC System: Encoder + Channel + Decoder
    
    This module encapsulates the full joint source-channel coding pipeline.
    It can be used with or without channel simulation.
    """
    
    def __init__(self,
                 in_channels: int = 3,
                 encoder_channels: list = [64, 128, 256, 512],
                 decoder_channels: list = [512, 256, 128, 64],
                 latent_dim: int = 256,
                 image_size: int = 1024):
        super().__init__()
        
        self.encoder = JSCCEncoder(
            in_channels=in_channels,
            encoder_channels=encoder_channels,
            latent_dim=latent_dim,
            image_size=image_size
        )
        
        self.decoder = JSCCDecoder(
            latent_dim=latent_dim,
            decoder_channels=decoder_channels,
            out_channels=in_channels,
            image_size=image_size
        )
        
        self.latent_dim = latent_dim
    
    def forward(self, x: torch.Tensor, 
                channel_fn: Optional[callable] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through JSCC system
        
        Args:
            x: Input images [B, C, H, W]
            channel_fn: Optional channel simulation function (e.g., AWGN)
                       Signature: symbols_noisy = channel_fn(symbols)
        
        Returns:
            x_recon: Reconstructed images [B, C, H, W]
            symbols: Channel symbols before noise (for analysis)
        """
        # Encode
        symbols = self.encoder(x)
        
        # Apply channel
        if channel_fn is not None:
            symbols_rx = channel_fn(symbols)
        else:
            symbols_rx = symbols
        
        # Decode
        x_recon = self.decoder(symbols_rx)
        
        return x_recon, symbols
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode only"""
        return self.encoder(x)
    
    def decode(self, symbols: torch.Tensor) -> torch.Tensor:
        """Decode only"""
        return self.decoder(symbols)
    
    def get_compression_info(self) -> dict:
        """
        Calculate compression ratio information
        
        Returns dict with:
            - num_symbols: Number of transmitted symbols
            - symbol_bytes: Bytes if symbols are float32
            - symbols_per_pixel: Transmission efficiency
        """
        num_symbols = self.latent_dim
        symbol_bytes = num_symbols * 4  # float32 = 4 bytes
        
        # Calculate for the configured image size
        image_size = self.encoder.image_size
        total_pixels = image_size * image_size * 3  # RGB
        symbols_per_pixel = num_symbols / total_pixels
        
        return {
            'num_symbols': num_symbols,
            'symbol_bytes': symbol_bytes,
            'symbols_per_pixel': symbols_per_pixel,
        }


# Example usage and tests
if __name__ == "__main__":
    # Test JSCC
    print("Testing JSCC codec...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Create model
    jscc = JSCC(
        in_channels=3,
        encoder_channels=[64, 128, 256, 512],
        decoder_channels=[512, 256, 128, 64],
        latent_dim=256,
        image_size=256  # Small for testing
    ).to(device)
    
    # Test input
    batch_size = 2
    x = torch.randn(batch_size, 3, 256, 256).to(device)
    print(f"Input shape: {x.shape}")
    
    # Forward pass
    x_recon, symbols = jscc(x)
    print(f"Reconstructed shape: {x_recon.shape}")
    print(f"Symbols shape: {symbols.shape}")
    
    # Compression info
    info = jscc.get_compression_info()
    print(f"\nCompression info:")
    for key, val in info.items():
        print(f"  {key}: {val}")
    
    # Calculate parameter count
    total_params = sum(p.numel() for p in jscc.parameters())
    print(f"\nTotal parameters: {total_params:,}")
    
    print("\nJSCC test passed!")
