"""
ICPR License Plate Dataset for LP-Diff
Adapted from LRHR.py for ICPR data format

Structure:
    dataroot/
    └── Scenario-A/
        ├── Brazilian/
        │   └── track_XXXXX/
        │       ├── lr-001.png, lr-002.png, ..., lr-005.png (5 LR frames)
        │       ├── hr-001.png, hr-002.png, ..., hr-005.png (5 HR frames)
        │       └── annotations.json
        └── Mercosur/
            └── ...
    └── Scenario-B/
        └── ...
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


class ICPRDataset(Dataset):
    def __init__(self, opt, phase):
        super(ICPRDataset, self).__init__()
        self.opt = opt
        self.phase = phase
        height = opt['height']
        width = opt['width']
        
        self.tracks = []
        dataroot = opt['dataroot']
        
        # Collect all track folders from both scenarios and regions
        scenarios = ['Scenario-A', 'Scenario-B']
        regions = ['Brazilian', 'Mercosur']
        
        for scenario in scenarios:
            for region in regions:
                folder = os.path.join(dataroot, scenario, region)
                if os.path.exists(folder):
                    for track in sorted(os.listdir(folder)):
                        track_path = os.path.join(folder, track)
                        if os.path.isdir(track_path):
                            # Verify track has required files
                            lr_files = glob(os.path.join(track_path, 'lr-*.png'))
                            hr_files = glob(os.path.join(track_path, 'hr-*.png'))
                            if len(lr_files) >= 3 and len(hr_files) >= 1:
                                self.tracks.append(track_path)
        
        # Train/Val split (90/10)
        split_idx = int(len(self.tracks) * 0.9)
        if phase == 'train':
            self.tracks = self.tracks[:split_idx]
        else:  # val
            self.tracks = self.tracks[split_idx:]
        
        # Transforms
        self.transform_fn = aug.get_transforms(size=(height, width))
        self.normalize_fn = aug.get_normalize()
        
        logger.info(f'ICPR Dataset [{phase}] created with {len(self.tracks)} samples')
    
    def __len__(self):
        return len(self.tracks)
    
    def __getitem__(self, idx):
        track_path = self.tracks[idx]
        
        # Load 3 LR frames (use frames 1, 3, 5 for temporal diversity)
        # If less than 5 frames, adapt accordingly
        lr_files = sorted(glob(os.path.join(track_path, 'lr-*.png')))
        num_lr = len(lr_files)
        
        if num_lr >= 5:
            lr_indices = [0, 2, 4]  # lr-001, lr-003, lr-005
        elif num_lr >= 3:
            lr_indices = [0, 1, 2]  # lr-001, lr-002, lr-003
        else:
            lr_indices = [0, 0, 0]  # Duplicate if only 1-2 frames
        
        lr_image_1 = Image.open(lr_files[lr_indices[0]]).convert('RGB')
        lr_image_2 = Image.open(lr_files[lr_indices[1]]).convert('RGB')
        lr_image_3 = Image.open(lr_files[lr_indices[2]]).convert('RGB')
        
        # Load HR (use middle frame as ground truth)
        hr_files = sorted(glob(os.path.join(track_path, 'hr-*.png')))
        hr_idx = len(hr_files) // 2  # Middle frame
        hr_image = Image.open(hr_files[hr_idx]).convert('RGB')
        
        # Convert to numpy
        lr_image_1 = np.array(lr_image_1)
        lr_image_2 = np.array(lr_image_2)
        lr_image_3 = np.array(lr_image_3)
        hr_image = np.array(hr_image)
        
        # Resize to target size (height, width)
        lr_image_1 = self.transform_fn(lr_image_1)
        lr_image_2 = self.transform_fn(lr_image_2)
        lr_image_3 = self.transform_fn(lr_image_3)
        hr_image = self.transform_fn(hr_image)
        
        # Normalize to [-1, 1]
        lr_image_1 = self.normalize_fn(lr_image_1)
        lr_image_2 = self.normalize_fn(lr_image_2)
        lr_image_3 = self.normalize_fn(lr_image_3)
        hr_image = self.normalize_fn(hr_image)
        
        # Convert to tensor [C, H, W]
        lr_image_1 = transforms.ToTensor()(lr_image_1)
        lr_image_2 = transforms.ToTensor()(lr_image_2)
        lr_image_3 = transforms.ToTensor()(lr_image_3)
        hr_image = transforms.ToTensor()(hr_image)
        
        return {
            'LR1': lr_image_1,
            'LR2': lr_image_2, 
            'LR3': lr_image_3,
            'HR': hr_image,
            'path': track_path
        }


if __name__ == '__main__':
    # Test dataset
    import argparse
    
    opt = {
        'dataroot': r'D:\ICPR\train',
        'height': 112,
        'width': 224
    }
    
    dataset = ICPRDataset(opt, 'train')
    print(f'Dataset size: {len(dataset)}')
    
    if len(dataset) > 0:
        sample = dataset[0]
        print(f'LR1 shape: {sample["LR1"].shape}')
        print(f'LR2 shape: {sample["LR2"].shape}')
        print(f'LR3 shape: {sample["LR3"].shape}')
        print(f'HR shape: {sample["HR"].shape}')
        print(f'Path: {sample["path"]}')
