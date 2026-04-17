# Jittor ModelNet40 Point Cloud Classification

Point cloud classification on ModelNet40 using Jittor framework, with attention mechanisms and EdgeConv for local feature extraction.

## Requirements

- Python 3.12+
- Jittor 1.3.10.0
- CUDA 12.2 (with g++-12 compiler)
- numpy

Install dependencies:
```bash
pip install jittor numpy
```

**Important**: Set environment variables for CUDA compilation:
```bash
export cc_path=/usr/bin/g++-12
export CC=/usr/bin/gcc-12
export CXX=/usr/bin/g++-12
```

## Data Preparation

Place the dataset in `data/data/` with the following structure:
```
data/data/
├── train_points.npy   # (9843, 2048, 3)
├── train_labels.npy   # (9843,)
├── test_points.npy    # (2468, 2048, 3)
└── categories.txt     # 40 class names
```

## Model Versions

- **V7**: MLP → MultiHeadSelfAttention ×2 → MaxPool → FC (Baseline: 0.8699 val acc)
- **V15**: V7 + EdgeConv (KNN + edge features) → 0.8882 val acc, 0.8562 test score

## Training

```bash
python3 pct_baseline.py
```

Training configuration:
- Batch size: 16
- Epochs: 100
- Learning rate: 0.001 (decay at 50→0.0005, 80→0.0001)
- Data augmentation: random rotation, scaling, jitter

## Results

| Version | Val Acc | Test Score |
|---------|---------|------------|
| V7      | 0.8699  | 0.8464     |
| V15     | 0.8882  | 0.8562     |

## Submission

Generate submission file:
```bash
zip -r result.zip result.json
```

## License

MIT License

## Acknowledgments

- Jittor framework (https://github.com/Jittor/jittor)
- EdgeConv paper: Wang et al., "Dynamic Graph CNN for Learning on Point Clouds"
- Multi-head attention from "Attention Is All You Need"
