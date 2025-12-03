"""
COCO Dataset Loader for Semantic Communication Experiments

Loads COCO 2017 dataset from Hugging Face and provides PyTorch DataLoader interface.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from PIL import Image
from typing import Optional, Dict, Tuple, List
from pathlib import Path
import numpy as np


class COCODataset(Dataset):
    """
    COCO Dataset wrapper for semantic communication experiments
    
    Loads images from COCO 2017 via Hugging Face datasets library.
    Preprocesses images to specified size and normalizes to [-1, 1] range.
    """
    
    def __init__(self,
                 split: str = 'train',
                 image_size: int = 1024,
                 subset_size: Optional[int] = None,
                 local_root: Optional[str] = None,
                 cache_dir: Optional[str] = None):
        """
        Initialize COCO dataset
        
        Args:
            split: 'train' or 'validation'
            image_size: Target image size (will resize to image_size × image_size)
            subset_size: If specified, use only first N samples (for quick runs)
        """
        self.split = split
        self.image_size = image_size
        self.local_root = Path(local_root) if local_root else None
        self.cache_dir = cache_dir
        
        if self.local_root and self.local_root.exists():
            split_dir = 'train2017' if split == 'train' else 'val2017'
            image_dir = self.local_root / split_dir
            if not image_dir.exists():
                raise FileNotFoundError(f"COCO split directory not found at {image_dir}")

            self.image_files: List[Path] = sorted(image_dir.glob('*.jpg'))
            if subset_size is not None:
                self.image_files = self.image_files[:subset_size]

            print(f"[COCODataset] Loaded {len(self.image_files)} images from {image_dir}")
            self.dataset = None
        else:
            # Import here to avoid requiring datasets if not used
            try:
                from datasets import load_dataset
            except ImportError:
                raise ImportError(
                    "Please install datasets: pip install datasets, or provide dataset.local_root"
                )

            print(f"[COCODataset] Loading COCO 2017 {split} split from Hugging Face...")
            print(f"[COCODataset] This may take a while on first run (downloading dataset)...")

            hf_split = 'train' if split == 'train' else 'val'
            self.dataset = load_dataset(
                'detection-datasets/coco',
                split=hf_split,
                cache_dir=self.cache_dir
            )

            if subset_size is not None and hasattr(self.dataset, 'select'):
                self.dataset = self.dataset.select(range(min(subset_size, len(self.dataset))))

            print(f"[COCODataset] Loaded {len(self.dataset)} images")
        
        # Image transforms
        self.transform = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # Scale to [-1, 1]
        ])
    
    def __len__(self) -> int:
        return len(self.dataset)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get dataset item
        
        Returns:
            Dict with:
                - image: Preprocessed image tensor [3, H, W]
                - image_id: Image ID for tracking
                - original_size: Original image dimensions (for computing CR)
        """
        if self.dataset is None:
            image_path = self.image_files[idx]
            image = Image.open(image_path)
        else:
            item = self.dataset[idx]
            
            if 'image' in item:
                image = item['image']
            elif 'img' in item:
                image = item['img']
            else:
                image = list(item.values())[0]
        
        # Convert to PIL if needed
        if not isinstance(image, Image.Image):
            if isinstance(image, np.ndarray):
                image = Image.fromarray(image)
            else:
                # Try to convert tensor to PIL
                image = T.ToPILImage()(image)
        
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Store original size for compression ratio calculation
        original_size = image.size  # (width, height)
        
        # Transform
        image_tensor = self.transform(image)
        
        sample = {
            'image': image_tensor,
            'image_id': idx,
            'original_size': torch.tensor(original_size, dtype=torch.int32)
        }

        if self.dataset is None:
            sample['source_path'] = str(image_path)

        return sample


def create_dataloaders(config: Dict,
                      quick_mode: bool = False) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation dataloaders from config
    
    Args:
        config: Configuration dictionary
        quick_mode: If True, use small subset for quick testing
    
    Returns:
        train_loader, val_loader
    """
    dataset_config = config['dataset']
    
    # Determine subset sizes
    if quick_mode:
        train_subset = 100
        val_subset = 20
        print("[DataLoaders] Quick mode: using small subsets")
    else:
        train_subset = dataset_config.get('num_train_samples', None)
        val_subset = dataset_config.get('num_val_samples', None)
        if train_subset == -1:
            train_subset = None  # Use all samples
    
    # Create datasets
    train_dataset = COCODataset(
        split='train',
        image_size=dataset_config['image_size'],
        subset_size=train_subset,
        local_root=dataset_config.get('local_root'),
        cache_dir=dataset_config.get('cache_dir')
    )
    
    val_dataset = COCODataset(
        split='validation',
        image_size=dataset_config['image_size'],
        subset_size=val_subset,
        local_root=dataset_config.get('local_root'),
        cache_dir=dataset_config.get('cache_dir')
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=dataset_config['batch_size'],
        shuffle=True,
        num_workers=dataset_config['num_workers'],
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=dataset_config['batch_size'],
        shuffle=False,
        num_workers=dataset_config['num_workers'],
        pin_memory=True,
        drop_last=False
    )
    
    print(f"[DataLoaders] Train: {len(train_dataset)} images, "
          f"{len(train_loader)} batches")
    print(f"[DataLoaders] Val: {len(val_dataset)} images, "
          f"{len(val_loader)} batches")
    
    return train_loader, val_loader


# Test code
if __name__ == "__main__":
    print("Testing COCO Dataset Loader")
    print("=" * 50)
    
    # Test dataset creation
    dataset = COCODataset(
        split='train',
        image_size=256,
        subset_size=10  # Just 10 images for testing
    )
    
    print(f"\nDataset size: {len(dataset)}")
    
    # Test __getitem__
    sample = dataset[0]
    print(f"\nSample keys: {sample.keys()}")
    print(f"Image shape: {sample['image'].shape}")
    print(f"Image value range: [{sample['image'].min():.2f}, {sample['image'].max():.2f}]")
    print(f"Image ID: {sample['image_id']}")
    print(f"Original size: {sample['original_size']}")
    
    # Test dataloader
    loader = DataLoader(dataset, batch_size=2, shuffle=True)
    batch = next(iter(loader))
    
    print(f"\nBatch image shape: {batch['image'].shape}")
    print(f"Batch image_id shape: {batch['image_id'].shape}")
    
    print("\n" + "=" * 50)
    print("Dataset test passed!")
