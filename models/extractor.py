"""
Semantic Extractor Model
Extracts semantic features from images for RLHLF optimization

This model corresponds to Φ (Phi) in the paper's notation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional


class SemanticExtractor(nn.Module):
    """
    Semantic Extractor: Extracts high-level semantic features from images
    
    In the RLHLF framework (paper Algorithm 1), this is the model Φ that:
    - Takes an image as input
    - Extracts semantic representation s_t
    - Passes to optimizer Θ for feedback
    - Updates based on reward signal
    
    Architecture:
    - Convolutional feature extractor (ResNet-style blocks)
    - Semantic embedding layer
    - Optional text-conditional branch (for multimodal semantics)
    """
    
    def __init__(self,
                 in_channels: int = 3,
                 hidden_dim: int = 512,
                 num_layers: int = 4,
                 dropout: float = 0.1,
                 semantic_dim: int = 512):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.semantic_dim = semantic_dim
        
        # Initial convolution
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim // 4, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(hidden_dim // 4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        
        # Residual blocks with guaranteed channel progression to hidden_dim
        self.blocks = nn.ModuleList()
        channels = hidden_dim // 4  # Start with hidden_dim//4
        
        # Calculate channel progression to ensure we end at hidden_dim
        channel_progression = []
        if num_layers == 1:
            channel_progression = [hidden_dim]
        elif num_layers == 2:
            channel_progression = [hidden_dim // 2, hidden_dim]
        elif num_layers == 3:
            channel_progression = [hidden_dim // 2, hidden_dim // 2, hidden_dim]
        else:  # num_layers >= 4
            channel_progression = [hidden_dim // 2] * (num_layers - 1) + [hidden_dim]
        
        for i in range(num_layers):
            out_channels = channel_progression[i]
            self.blocks.append(
                ResidualBlock(channels, out_channels, stride=2 if i > 0 else 1, dropout=dropout)
            )
            channels = out_channels
        
        # Ensure final channels = hidden_dim
        self.final_channels = channels
        
        # Global pooling
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Semantic embedding (input inherits actual channel size)
        self.semantic_head = nn.Sequential(
            nn.Linear(self.final_channels, semantic_dim),
            nn.Tanh()  # Normalize semantic features
        )

        # Optional: Quality prediction head (for self-assessment)
        self.quality_head = nn.Sequential(
            nn.Linear(self.final_channels, 1),
            nn.Sigmoid()  # Quality score in [0, 1]
        )
    
    def forward(self, x: torch.Tensor, return_quality: bool = False) -> Dict[str, torch.Tensor]:
        """
        Extract semantic features from image
        
        Args:
            x: Input images [B, C, H, W]
            return_quality: Whether to return quality prediction
        
        Returns:
            Dict with:
                - semantics: Semantic features [B, semantic_dim]
                - quality (optional): Quality score [B, 1]
        """
        # Extract features
        x = self.stem(x)
        
        for block in self.blocks:
            x = block(x)
        
        # Global pooling
        x = self.pool(x)
        x = x.flatten(1)  # [B, hidden_dim]
        
        # Semantic embedding
        semantics = self.semantic_head(x)
        
        output = {'semantics': semantics}
        
        if return_quality:
            quality = self.quality_head(x)
            output['quality'] = quality
        
        return output
    
    def extract_semantics(self, x: torch.Tensor) -> torch.Tensor:
        """Convenience method to extract just semantic features"""
        return self.forward(x, return_quality=False)['semantics']


class ResidualBlock(nn.Module):
    """
    Residual block with optional downsampling
    """
    
    def __init__(self, in_channels: int, out_channels: int, 
                 stride: int = 1, dropout: float = 0.1):
        super().__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout2d(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, 
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # Shortcut connection
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, 
                         stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.dropout(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out += identity
        out = F.relu(out)
        
        return out


class MultimodalSemanticExtractor(nn.Module):
    """
    Extended semantic extractor with text conditioning
    
    Can incorporate text descriptions/captions to guide semantic extraction.
    This aligns with the paper's use of MLLMs that process both image and text.
    """
    
    def __init__(self,
                 image_channels: int = 3,
                 hidden_dim: int = 512,
                 num_layers: int = 4,
                 dropout: float = 0.1,
                 semantic_dim: int = 512,
                 text_embed_dim: int = 768):  # e.g., BERT embedding size
        super().__init__()
        
        # Image encoder
        self.image_extractor = SemanticExtractor(
            in_channels=image_channels,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            semantic_dim=semantic_dim
        )
        
        # Text encoder projection (if using pre-encoded text features)
        self.text_proj = nn.Sequential(
            nn.Linear(text_embed_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, semantic_dim)
        )
        
        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(semantic_dim * 2, semantic_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(semantic_dim, semantic_dim),
            nn.Tanh()
        )
    
    def forward(self, 
                image: torch.Tensor,
                text_features: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Extract multimodal semantic features
        
        Args:
            image: Input images [B, C, H, W]
            text_features: Optional text embeddings [B, text_embed_dim]
        
        Returns:
            semantics: Fused semantic features [B, semantic_dim]
        """
        # Extract image semantics
        image_sem = self.image_extractor.extract_semantics(image)
        
        if text_features is not None:
            # Project text features
            text_sem = self.text_proj(text_features)
            
            # Fuse modalities
            combined = torch.cat([image_sem, text_sem], dim=1)
            semantics = self.fusion(combined)
        else:
            semantics = image_sem
        
        return semantics


# Example usage and tests
if __name__ == "__main__":
    print("Testing Semantic Extractor...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Test basic extractor
    extractor = SemanticExtractor(
        in_channels=3,
        hidden_dim=512,
        num_layers=4,
        dropout=0.1,
        semantic_dim=512
    ).to(device)
    
    # Test input
    batch_size = 2
    x = torch.randn(batch_size, 3, 256, 256).to(device)
    print(f"Input shape: {x.shape}")
    
    # Forward pass
    output = extractor(x, return_quality=True)
    print(f"Semantics shape: {output['semantics'].shape}")
    print(f"Quality shape: {output['quality'].shape}")
    print(f"Quality values: {output['quality'].squeeze()}")
    
    # Test multimodal extractor
    print("\nTesting Multimodal Extractor...")
    mm_extractor = MultimodalSemanticExtractor(
        image_channels=3,
        hidden_dim=512,
        num_layers=4,
        semantic_dim=512,
        text_embed_dim=768
    ).to(device)
    
    text_features = torch.randn(batch_size, 768).to(device)
    semantics = mm_extractor(x, text_features)
    print(f"Multimodal semantics shape: {semantics.shape}")
    
    # Parameter count
    total_params = sum(p.numel() for p in extractor.parameters())
    print(f"\nTotal parameters: {total_params:,}")
    
    print("\nSemantic Extractor test passed!")
