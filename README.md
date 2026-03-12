# LUMEN – Hybrid Explainable Deep Ensemble CNN

Multi-label pulmonary abnormality detection from chest CT scans using ensemble deep learning.

## Features

- **Multi-label Classification**: Detect Nodules, Infections, and Fibrosis
- **Hybrid Architecture**: Custom LungMaxViT combining CNN stem + SE blocks + MaxViT backbone
- **Ensemble Learning**: Combines LungMaxViT, EfficientNet, and DenseNet
- **Medical Preprocessing**: MONAI-based lung windowing and normalization
- **Explainability**: Grad-CAM visualizations for interpretability
- **Production Ready**: Mixed precision training, checkpointing, comprehensive metrics

## Architecture

### Models

1. **LungMaxViT** (Custom Hybrid)
   - CNN stem for initial feature extraction
   - Squeeze-and-Excitation blocks for channel attention
   - MaxViT backbone from timm
   - Custom classifier head

2. **EfficientNet-B0** (Transfer Learning)
   - Pretrained on ImageNet
   - Adapted for medical imaging

3. **DenseNet-121** (Transfer Learning)
   - Pretrained on ImageNet
   - Dense connections for feature reuse

### Ensemble Strategy

- Averages sigmoid probabilities from all models
- Configurable threshold (default 0.5)
- Improved robustness and accuracy

## Installation

```bash
pip install -r requirements.txt
```

## Project Structure

```
lumen/
├── dataset.py          # MONAI preprocessing & PyTorch Dataset
├── models.py           # Model architectures (LungMaxViT, EfficientNet, DenseNet)
├── train.py            # Training pipeline with mixed precision
├── evaluate.py         # Comprehensive evaluation metrics
├── ensemble.py         # Ensemble inference
├── gradcam.py          # Grad-CAM explainability
├── utils.py            # Utilities (seed, device, checkpointing)
├── main.py             # Complete pipeline orchestrator
└── requirements.txt    # Dependencies
```

## Usage

### Quick Start (with dummy data)

```bash
# Full pipeline with dummy data
python main.py --mode full --use-dummy-data --num-epochs 5

# Train only
python main.py --mode train --use-dummy-data --num-epochs 10

# Evaluate only
python main.py --mode evaluate

# Ensemble inference
python main.py --mode ensemble

# Generate Grad-CAM
python main.py --mode gradcam
```

### With Real Data

Prepare your data:
- CSV files with columns: `image_id`, `nodules`, `infections`, `fibrosis`
- CT images in a directory

```bash
python main.py --mode train \
    --config config.json \
    --num-epochs 50 \
    --batch-size 32
```

### Individual Components

```python
# Training
from train import Trainer
from dataset import create_dataloaders

train_loader, val_loader = create_dataloaders(
    train_csv='data/train.csv',
    val_csv='data/val.csv',
    image_dir='data/images',
    batch_size=16
)

trainer = Trainer(
    model_name='lungmaxvit',
    num_classes=3,
    learning_rate=1e-4,
    num_epochs=50
)

model = trainer.train(train_loader, val_loader)
```

```python
# Evaluation
from evaluate import Evaluator

evaluator = Evaluator(model, threshold=0.5)
results = evaluator.evaluate(val_loader)
evaluator.plot_confusion_matrices(results)
```

```python
# Ensemble
from ensemble import load_ensemble_from_checkpoints

checkpoint_paths = {
    'lungmaxvit': 'checkpoints/lungmaxvit/best_checkpoint.pth',
    'efficientnet': 'checkpoints/efficientnet/best_checkpoint.pth',
    'densenet': 'checkpoints/densenet/best_checkpoint.pth'
}

ensemble = load_ensemble_from_checkpoints(checkpoint_paths)
probs, predictions, labels = ensemble.predict_dataloader(val_loader)
```

```python
# Grad-CAM
from gradcam import GradCAM, get_target_layer

model = create_model('lungmaxvit', num_classes=3)
target_layer = get_target_layer(model, 'lungmaxvit')

gradcam = GradCAM(model, target_layer)
gradcam.visualize(image, class_idx=0, save_path='gradcam.png')
```

## Configuration

Create a `config.json`:

```json
{
    "mode": "full",
    "seed": 42,
    "train_csv": "data/train.csv",
    "val_csv": "data/val.csv",
    "image_dir": "data/images",
    "batch_size": 32,
    "num_epochs": 50,
    "learning_rate": 0.0001,
    "weight_decay": 0.00001,
    "threshold": 0.5,
    "checkpoint_dir": "checkpoints",
    "results_dir": "results"
}
```

## Preprocessing Pipeline (MONAI)

1. Load CT image
2. Resample to target spacing (1.5mm)
3. Apply lung windowing (HU: -1350 to 150)
4. Normalize intensity
5. Resize to 224×224
6. Convert to 3-channel tensor

## Training Features

- **Mixed Precision Training**: Automatic with `torch.cuda.amp`
- **Learning Rate Scheduling**: CosineAnnealingLR
- **Loss Function**: BCEWithLogitsLoss (multi-label)
- **Optimizer**: AdamW with weight decay
- **Checkpointing**: Saves best and last models
- **GPU Support**: Automatic detection and usage

## Evaluation Metrics

- **Overall**: Exact Match Ratio, Hamming Loss, Jaccard Score
- **Per-Class**: Accuracy, Precision, Recall, F1-Score, AUC-ROC
- **Averaged**: Macro and Micro metrics
- **Visualizations**: Confusion matrices, metric comparisons

## Grad-CAM Explainability

- Visualize model attention regions
- Support for all three models
- Multi-class visualization
- Heatmap overlays on original images

## GPU Requirements

- Recommended: 8GB+ VRAM
- Mixed precision reduces memory usage
- Adjust batch size based on available memory

## Notes

- Models use transfer learning with ImageNet pretrained weights
- MONAI handles medical image preprocessing
- All models output logits (use sigmoid for probabilities)
- Ensemble averages probabilities, not logits
- Grad-CAM requires storing gradients (eval mode disabled)

## Citation

```
LUMEN – Hybrid Explainable Deep Ensemble CNN
Multi-Label Pulmonary Abnormality Detection from Chest CT Scans
```

## License

Production-ready research code for medical imaging applications.
