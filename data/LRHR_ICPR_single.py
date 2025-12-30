"""
ICPR Dataset for RCDM Standalone Training
Single LR → HR pairs (no multi-frame)
"""

import os
from glob import glob
from torch.utils.data import Dataset
from data import aug
import torch
from torchvision import transforms
import numpy as np
from PIL import Image
import logging

logger = logging.getLogger('base')


class ICPRDatasetSingle(Dataset):
    """
    Dataset for RCDM standalone training.
    Returns single LR-HR pairs (uses all 5 pairs per track = 5x more data).
    """
    def __init__(self, opt, phase):
        super(ICPRDatasetSingle, self).__init__()
        self.opt = opt
        self.phase = phase
        height = opt['height']
        width = opt['width']
        
        self.pairs = []  # List of (lr_path, hr_path) tuples
        dataroot = opt['dataroot']
        
        # Collect all LR-HR pairs from all tracks
        scenarios = ['Scenario-A', 'Scenario-B']
        regions = ['Brazilian', 'Mercosur']
        
        for scenario in scenarios:
            for region in regions:
                folder = os.path.join(dataroot, scenario, region)
                if os.path.exists(folder):
                    for track in sorted(os.listdir(folder)):
                        track_path = os.path.join(folder, track)
                        if os.path.isdir(track_path):
                            # Add all LR-HR pairs from this track
                            for i in range(1, 6):
                                lr_path = os.path.join(track_path, f'lr-00{i}.png')
                                hr_path = os.path.join(track_path, f'hr-00{i}.png')
                                if os.path.exists(lr_path) and os.path.exists(hr_path):
                                    self.pairs.append((lr_path, hr_path))
        
        # Train/Val split (90/10)
        split_idx = int(len(self.pairs) * 0.9)
        if phase == 'train':
            self.pairs = self.pairs[:split_idx]
        else:  # val
            self.pairs = self.pairs[split_idx:]
        
        # Limit samples if max_samples is set
        max_samples = opt.get('max_samples', None)
        if max_samples is not None and len(self.pairs) > max_samples:
            self.pairs = self.pairs[:max_samples]
        
        # Transforms
        self.transform_fn = aug.get_transforms(size=(height, width))
        self.normalize_fn = aug.get_normalize()
        
        logger.info(f'ICPR Single Dataset [{phase}] created with {len(self.pairs)} pairs')
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        lr_path, hr_path = self.pairs[idx]
        
        # Load images
        lr_image = Image.open(lr_path).convert('RGB')
        hr_image = Image.open(hr_path).convert('RGB')
        
        # Convert to numpy
        lr_image = np.array(lr_image)
        hr_image = np.array(hr_image)
        
        # Resize to target size (height, width)
        lr_image = self.transform_fn(lr_image)
        hr_image = self.transform_fn(hr_image)
        
        # Normalize to [-1, 1]
        lr_image = self.normalize_fn(lr_image)
        hr_image = self.normalize_fn(hr_image)
        
        # Convert to tensor [C, H, W]
        lr_image = transforms.ToTensor()(lr_image)
        hr_image = transforms.ToTensor()(hr_image)
        
        return {
            'LR': lr_image,
            'HR': hr_image,
            'path': hr_path
        }


if __name__ == '__main__':
    # Test dataset
    opt = {
        'dataroot': r'D:\ICPR\train',
        'height': 112,
        'width': 224
    }
    
    dataset = ICPRDatasetSingle(opt, 'train')
    print(f'Dataset size: {len(dataset)}')
    
    if len(dataset) > 0:
        sample = dataset[0]
        print(f'LR shape: {sample["LR"].shape}')
        print(f'HR shape: {sample["HR"].shape}')
        print(f'Path: {sample["path"]}')
