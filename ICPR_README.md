# LP-Diff Training on ICPR Dataset

## Files Created/Modified

### New Files:
- `data/LRHR_ICPR.py` - Dataset class for ICPR format
- `config/LP-Diff-ICPR.json` - Config for ICPR training

### Modified Files:
- `data/__init__.py` - Added ICPR dataset support

## How to Train

### 1. Install dependencies (if not already done)
```bash
pip install -r requirements.txt
```

### 2. Test dataset loading
```bash
cd D:\ICPR\LP-Diff
python -c "
from data.LRHR_ICPR import ICPRDataset
opt = {'dataroot': 'D:/ICPR/train', 'height': 112, 'width': 224}
ds = ICPRDataset(opt, 'train')
print(f'Dataset size: {len(ds)}')
"
```

### 3. Start training
```bash
python run.py -p train -c ./config/LP-Diff-ICPR.json
```

### 4. Monitor training
- TensorBoard: `tensorboard --logdir experiments/ICPR/tb_logger`
- Logs: `experiments/ICPR/logs/`

### 5. Validation
```bash
python run.py -p val -c ./config/LP-Diff-ICPR.json
```

### 6. Results
- Checkpoints: `experiments/ICPR/checkpoint/`
- Visual results: `experiments/ICPR/results/`

## Notes

- **Data format**: Uses tracks from `train/Scenario-A/` and `train/Scenario-B/`
- **LR frames**: Uses frames 1, 3, 5 (lr-001, lr-003, lr-005) for temporal diversity
- **HR frame**: Uses middle frame (hr-003) as ground truth
- **Train/Val split**: 90% train, 10% validation
- **Image size**: Resized to 112x224 (height x width)

## Troubleshooting

If you get DLL errors with PyTorch, try:
1. Use a conda environment with proper CUDA setup
2. Reinstall PyTorch: `pip install torch torchvision --force-reinstall`
