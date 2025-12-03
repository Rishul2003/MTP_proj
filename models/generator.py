"""
Image Generator / Decoder
Reconstructs images from semantic representations at the receiver

Supports two modes:
1. Neural: Trainable decoder network
2. Stable Diffusion: Pretrained diffusion model conditioned on semantics
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class NeuralGenerator(nn.Module):
    """
    Neural network-based image generator
    
    This is the DEFAULT mode - runs completely offline.
    Generates images from semantic vectors through learned decoding.
    
    Architecture:
    - Projects semantic features to spatial feature map
    - Progressive upsampling with transposed convolutions
    - Similar to JSCC decoder but with different input
    """
    
    def __init__(self,
                 semantic_dim: int = 512,
                 hidden_dim: int = 512,
                 num_layers: int = 4,
                 out_channels: int = 3,
                 image_size: int = 1024):
        super().__init__()
        
        self.semantic_dim = semantic_dim
        self.hidden_dim = hidden_dim
        self.image_size = image_size
        
        # Calculate initial spatial size
        self.num_upsamples = num_layers
        self.init_size = image_size // (2 ** self.num_upsamples)
        
        # Project semantic vector to spatial features
        self.fc = nn.Sequential(
            nn.Linear(semantic_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim * self.init_size * self.init_size),
            nn.ReLU(inplace=True)
        )
        
        # Upsampling blocks
        self.blocks = nn.ModuleList()
        in_channels = hidden_dim
        
        for i in range(num_layers):
            # Decrease channels as we upsample
            out_ch = max(hidden_dim // (2 ** (i + 1)), 64)
            
            self.blocks.append(
                UpsampleBlock(in_channels, out_ch, dropout=0.1)
            )
            in_channels = out_ch
        
        # Final convolution to RGB
        self.to_rgb = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
    
    def forward(self, semantics: torch.Tensor) -> torch.Tensor:
        """
        Generate image from semantic features
        
        Args:
            semantics: Semantic features [B, semantic_dim]
        
        Returns:
            image: Generated image [B, C, H, W]
        """
        batch_size = semantics.shape[0]
        
        # Project to spatial features
        x = self.fc(semantics)
        x = x.view(batch_size, self.hidden_dim, self.init_size, self.init_size)
        
        # Progressive upsampling
        for block in self.blocks:
            x = block(x)
        
        # Convert to RGB
        image = self.to_rgb(x)
        image = torch.tanh(image)  # Normalize to [-1, 1]
        
        return image


class UpsampleBlock(nn.Module):
    """
    Upsampling block with transposed convolution
    """
    
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.1):
        super().__init__()
        
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.upsample(x)


class StableDiffusionGenerator(nn.Module):
    """
    Stable Diffusion-based image generator
    
    Uses pretrained latent diffusion model conditioned on semantic features.
    
    REQUIRES:
    - diffusers library
    - Pretrained SD weights (downloaded automatically first time)
    - More VRAM (recommend 12GB+)
    
    To use:
    1. pip install diffusers
    2. Run with generator_type="stable_diffusion" in config
    """
    
    def __init__(self,
                 semantic_dim: int = 512,
                 model_name: str = "runwayml/stable-diffusion-v1-5",
                 image_size: int = 1024):
        super().__init__()
        
        self.semantic_dim = semantic_dim
        self.model_name = model_name
        self.image_size = image_size
        
        # Lazy loading of diffusion model
        self.pipe = None
        
        # Semantic conditioning network
        # Projects semantic features to text embedding space
        self.semantic_to_text = nn.Sequential(
            nn.Linear(semantic_dim, 768),
            nn.ReLU(inplace=True),
            nn.Linear(768, 768),  # CLIP text embedding size
        )
        
        print(f"[StableDiffusionGenerator] Initialized (model will be loaded on first use)")
        print(f"[StableDiffusionGenerator] This requires ~4GB download and 12GB+ VRAM")
    
    def _load_pipeline(self):
        """Lazy load Stable Diffusion pipeline"""
        if self.pipe is None:
            try:
                from diffusers import StableDiffusionPipeline
                import torch
                
                print(f"[StableDiffusionGenerator] Loading {self.model_name}...")
                self.pipe = StableDiffusionPipeline.from_pretrained(
                    self.model_name,
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
                )
                
                if torch.cuda.is_available():
                    self.pipe = self.pipe.to("cuda")
                
                print(f"[StableDiffusionGenerator] Model loaded successfully")
            except Exception as e:
                print(f"[StableDiffusionGenerator] Failed to load: {e}")
                print(f"[StableDiffusionGenerator] Install: pip install diffusers")
                raise
    
    def forward(self, semantics: torch.Tensor, 
                num_inference_steps: int = 50,
                guidance_scale: float = 7.5) -> torch.Tensor:
        """
        Generate images using Stable Diffusion
        
        Args:
            semantics: Semantic features [B, semantic_dim]
            num_inference_steps: Number of diffusion steps
            guidance_scale: Classifier-free guidance scale
        
        Returns:
            images: Generated images [B, C, H, W]
        """
        self._load_pipeline()
        
        batch_size = semantics.shape[0]
        device = semantics.device
        
        # Convert semantics to text embeddings
        text_embeddings = self.semantic_to_text(semantics)  # [B, 768]
        
        # Generate images (batch processing)
        images = []
        
        for i in range(batch_size):
            # Use text embedding as conditioning
            # In practice, you'd modify the pipeline to accept embedding directly
            # Here we use a simplified approach with a dummy prompt
            
            # Note: This is a simplified example
            # Real implementation would inject text_embeddings into the UNet
            image = self.pipe(
                prompt_embeds=text_embeddings[i:i+1],
                height=self.image_size,
                width=self.image_size,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
            ).images[0]
            
            # Convert PIL to tensor
            image_tensor = self._pil_to_tensor(image, device)
            images.append(image_tensor)
        
        images = torch.stack(images)
        return images
    
    def _pil_to_tensor(self, pil_image, device):
        """Convert PIL Image to tensor"""
        import torchvision.transforms as T
        
        transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # [-1, 1]
        ])
        
        return transform(pil_image).to(device)


class ImageGenerator(nn.Module):
    """
    Wrapper class that selects generator type
    
    Provides unified interface for different generator backends.
    """
    
    def __init__(self,
                 generator_type: str = "neural",
                 semantic_dim: int = 512,
                 hidden_dim: int = 512,
                 num_layers: int = 4,
                 out_channels: int = 3,
                 image_size: int = 1024,
                 **kwargs):
        super().__init__()
        
        self.generator_type = generator_type
        
        if generator_type == "neural":
            self.generator = NeuralGenerator(
                semantic_dim=semantic_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                out_channels=out_channels,
                image_size=image_size
            )
        elif generator_type == "stable_diffusion":
            self.generator = StableDiffusionGenerator(
                semantic_dim=semantic_dim,
                image_size=image_size,
                **kwargs
            )
        else:
            raise ValueError(f"Unknown generator type: {generator_type}")
    
    def forward(self, semantics: torch.Tensor, **kwargs) -> torch.Tensor:
        """Generate images from semantics"""
        return self.generator(semantics, **kwargs)


# Example usage and tests
if __name__ == "__main__":
    print("Testing Image Generator...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Test neural generator
    print("\n=== Testing Neural Generator ===")
    neural_gen = NeuralGenerator(
        semantic_dim=512,
        hidden_dim=512,
        num_layers=4,
        out_channels=3,
        image_size=256  # Small for testing
    ).to(device)
    
    batch_size = 2
    semantics = torch.randn(batch_size, 512).to(device)
    print(f"Input semantics shape: {semantics.shape}")
    
    # Generate
    images = neural_gen(semantics)
    print(f"Generated images shape: {images.shape}")
    print(f"Image value range: [{images.min():.3f}, {images.max():.3f}]")
    
    # Parameter count
    total_params = sum(p.numel() for p in neural_gen.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Test wrapper
    print("\n=== Testing Generator Wrapper ===")
    gen = ImageGenerator(
        generator_type="neural",
        semantic_dim=512,
        hidden_dim=512,
        num_layers=4,
        image_size=256
    ).to(device)
    
    images = gen(semantics)
    print(f"Generated via wrapper: {images.shape}")
    
    print("\nImage Generator test passed!")
    print("\nTo use Stable Diffusion:")
    print("  pip install diffusers")
    print("  Set generator_type='stable_diffusion' in config")
