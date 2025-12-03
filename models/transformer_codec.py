"""
Transformer-based codec for semantic communication
Alternative to JSCC using attention mechanisms

The Transformer codec uses self-attention and cross-attention to
encode/decode images through the channel, replacing convolutional JSCC.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for Transformer
    """
    
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, seq_len, d_model]
        Returns:
            x with positional encoding added
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class PatchEmbedding(nn.Module):
    """
    Split image into patches and embed them
    Similar to Vision Transformer (ViT)
    """
    
    def __init__(self, image_size: int = 1024, patch_size: int = 16, 
                 in_channels: int = 3, embed_dim: int = 512):
        super().__init__()
        
        self.image_size = image_size
        self.patch_size = patch_size
        self.n_patches = (image_size // patch_size) ** 2
        
        # Convolutional patch embedding
        self.proj = nn.Conv2d(in_channels, embed_dim, 
                             kernel_size=patch_size, stride=patch_size)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, H, W]
        Returns:
            patches: [B, n_patches, embed_dim]
        """
        x = self.proj(x)  # [B, embed_dim, H/p, W/p]
        x = x.flatten(2)  # [B, embed_dim, n_patches]
        x = x.transpose(1, 2)  # [B, n_patches, embed_dim]
        return x


class TransformerEncoder(nn.Module):
    """
    Transformer Encoder: Image patches → Channel symbols
    
    Architecture:
    - Patch embedding (ViT-style)
    - Positional encoding
    - Multi-head self-attention layers
    - Compression to channel symbol sequence
    """
    
    def __init__(self,
                 image_size: int = 1024,
                 patch_size: int = 16,
                 in_channels: int = 3,
                 d_model: int = 512,
                 nhead: int = 8,
                 num_layers: int = 6,
                 dim_feedforward: int = 2048,
                 dropout: float = 0.1,
                 latent_dim: int = 256):
        super().__init__()
        
        self.d_model = d_model
        self.latent_dim = latent_dim
        
        # Patch embedding
        self.patch_embed = PatchEmbedding(image_size, patch_size, in_channels, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, max_len=self.patch_embed.n_patches, 
                                             dropout=dropout)
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Compress to channel symbols
        # Use learnable compression tokens (similar to BERT [CLS] token)
        self.num_symbol_tokens = latent_dim // d_model
        if self.num_symbol_tokens == 0:
            self.num_symbol_tokens = 1
        
        self.symbol_tokens = nn.Parameter(torch.randn(1, self.num_symbol_tokens, d_model))
        
        # Project to final symbol dimension
        self.to_symbols = nn.Sequential(
            nn.Linear(d_model * self.num_symbol_tokens, latent_dim),
            nn.Tanh()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input images [B, C, H, W]
        Returns:
            symbols: Channel symbols [B, latent_dim]
        """
        batch_size = x.shape[0]
        
        # Patch embedding
        x = self.patch_embed(x)  # [B, n_patches, d_model]
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Prepend symbol tokens
        symbol_tokens = self.symbol_tokens.expand(batch_size, -1, -1)
        x = torch.cat([symbol_tokens, x], dim=1)  # [B, num_symbol_tokens + n_patches, d_model]
        
        # Transformer encoding
        x = self.transformer(x)
        
        # Extract symbol tokens and project
        symbol_features = x[:, :self.num_symbol_tokens, :]  # [B, num_symbol_tokens, d_model]
        symbol_features = symbol_features.flatten(1)  # [B, num_symbol_tokens * d_model]
        symbols = self.to_symbols(symbol_features)  # [B, latent_dim]
        
        return symbols


class TransformerDecoder(nn.Module):
    """
    Transformer Decoder: Channel symbols → Image
    
    Architecture:
    - Symbol embedding
    - Cross-attention with learnable patch queries
    - Multi-head self-attention layers
    - Reconstruction to image patches
    """
    
    def __init__(self,
                 image_size: int = 1024,
                 patch_size: int = 16,
                 out_channels: int = 3,
                 d_model: int = 512,
                 nhead: int = 8,
                 num_layers: int = 6,
                 dim_feedforward: int = 2048,
                 dropout: float = 0.1,
                 latent_dim: int = 256):
        super().__init__()
        
        self.d_model = d_model
        self.latent_dim = latent_dim
        self.image_size = image_size
        self.patch_size = patch_size
        self.n_patches = (image_size // patch_size) ** 2
        
        # Project symbols to embedding space
        self.from_symbols = nn.Linear(latent_dim, d_model)
        
        # Learnable patch queries
        self.patch_queries = nn.Parameter(torch.randn(1, self.n_patches, d_model))
        
        # Positional encoding for patches
        self.pos_decoder = PositionalEncoding(d_model, max_len=self.n_patches, dropout=dropout)
        
        # Transformer decoder layers
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # Reconstruct patches to image
        self.to_pixels = nn.Linear(d_model, patch_size * patch_size * out_channels)
        self.out_channels = out_channels
    
    def forward(self, symbols: torch.Tensor) -> torch.Tensor:
        """
        Args:
            symbols: Channel symbols [B, latent_dim]
        Returns:
            x_recon: Reconstructed images [B, C, H, W]
        """
        batch_size = symbols.shape[0]
        
        # Project symbols to memory
        memory = self.from_symbols(symbols)  # [B, d_model]
        memory = memory.unsqueeze(1)  # [B, 1, d_model]
        
        # Prepare patch queries
        queries = self.patch_queries.expand(batch_size, -1, -1)  # [B, n_patches, d_model]
        queries = self.pos_decoder(queries)
        
        # Transformer decoding (cross-attention with symbols)
        x = self.transformer(queries, memory)  # [B, n_patches, d_model]
        
        # Reconstruct patches
        x = self.to_pixels(x)  # [B, n_patches, patch_size^2 * C]
        
        # Reshape to image
        x = x.view(batch_size, self.n_patches, self.patch_size, self.patch_size, self.out_channels)
        
        # Rearrange patches to form image
        # [B, n_patches, p, p, C] -> [B, C, H, W]
        patches_per_side = self.image_size // self.patch_size
        x = x.view(batch_size, patches_per_side, patches_per_side, 
                  self.patch_size, self.patch_size, self.out_channels)
        
        # Permute and reshape
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()  # [B, C, h, p, w, p]
        x = x.view(batch_size, self.out_channels, self.image_size, self.image_size)
        
        # Normalize output
        x = torch.tanh(x)
        
        return x


class TransformerCodec(nn.Module):
    """
    Complete Transformer Codec System: Encoder + Channel + Decoder
    
    This is an alternative to JSCC using attention mechanisms.
    Interface is identical to JSCC for fair comparison.
    """
    
    def __init__(self,
                 image_size: int = 1024,
                 patch_size: int = 16,
                 in_channels: int = 3,
                 d_model: int = 512,
                 nhead: int = 8,
                 num_encoder_layers: int = 6,
                 num_decoder_layers: int = 6,
                 dim_feedforward: int = 2048,
                 dropout: float = 0.1,
                 latent_dim: int = 256):
        super().__init__()
        
        self.encoder = TransformerEncoder(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            latent_dim=latent_dim
        )
        
        self.decoder = TransformerDecoder(
            image_size=image_size,
            patch_size=patch_size,
            out_channels=in_channels,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            latent_dim=latent_dim
        )
        
        self.latent_dim = latent_dim
        self.image_size = image_size
    
    def forward(self, x: torch.Tensor,
                channel_fn: Optional[callable] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through Transformer codec
        
        Args:
            x: Input images [B, C, H, W]
            channel_fn: Optional channel simulation function
        
        Returns:
            x_recon: Reconstructed images [B, C, H, W]
            symbols: Channel symbols before noise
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
        """Calculate compression ratio information"""
        num_symbols = self.latent_dim
        symbol_bytes = num_symbols * 4  # float32
        
        total_pixels = self.image_size * self.image_size * 3
        symbols_per_pixel = num_symbols / total_pixels
        
        return {
            'num_symbols': num_symbols,
            'symbol_bytes': symbol_bytes,
            'symbols_per_pixel': symbols_per_pixel,
        }


# Example usage and tests
if __name__ == "__main__":
    print("Testing Transformer codec...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Create model
    codec = TransformerCodec(
        image_size=256,  # Small for testing
        patch_size=16,
        in_channels=3,
        d_model=256,
        nhead=8,
        num_encoder_layers=3,
        num_decoder_layers=3,
        dim_feedforward=1024,
        dropout=0.1,
        latent_dim=256
    ).to(device)
    
    # Test input
    batch_size = 2
    x = torch.randn(batch_size, 3, 256, 256).to(device)
    print(f"Input shape: {x.shape}")
    
    # Forward pass
    x_recon, symbols = codec(x)
    print(f"Reconstructed shape: {x_recon.shape}")
    print(f"Symbols shape: {symbols.shape}")
    
    # Compression info
    info = codec.get_compression_info()
    print(f"\nCompression info:")
    for key, val in info.items():
        print(f"  {key}: {val}")
    
    # Parameter count
    total_params = sum(p.numel() for p in codec.parameters())
    print(f"\nTotal parameters: {total_params:,}")
    
    print("\nTransformer codec test passed!")
