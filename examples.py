"""
LUMEN - Complete Example
Demonstrates full pipeline usage with dummy data
"""

import torch
import numpy as np
from pathlib import Path

from utils import set_seed, get_device
from dataset import SimpleCTDataset, create_dummy_data
from models import create_model
from train import Trainer
from evaluate import Evaluator
from ensemble import create_ensemble
from gradcam import GradCAM, MultiModelGradCAM, get_target_layer
from torch.utils.data import DataLoader


def example_training():
    """Example: Train a single model"""
    print("\n" + "="*70)
    print("EXAMPLE 1: Training a Single Model")
    print("="*70 + "\n")
    
    set_seed(42)
    
    # Create dummy data
    num_train = 200
    num_val = 50
    
    train_images = np.random.randn(num_train, 3, 224, 224).astype(np.float32)
    train_labels = np.random.randint(0, 2, (num_train, 3)).astype(np.float32)
    val_images = np.random.randn(num_val, 3, 224, 224).astype(np.float32)
    val_labels = np.random.randint(0, 2, (num_val, 3)).astype(np.float32)
    
    train_dataset = SimpleCTDataset(train_images, train_labels)
    val_dataset = SimpleCTDataset(val_images, val_labels)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    
    # Train LungMaxViT
    trainer = Trainer(
        model_name='lungmaxvit',
        num_classes=3,
        learning_rate=1e-4,
        num_epochs=3,
        checkpoint_dir='example_checkpoints',
        use_amp=True
    )
    
    model = trainer.train(train_loader, val_loader)
    
    print("\n✓ Training completed!")
    return model, val_loader


def example_evaluation(model, val_loader):
    """Example: Evaluate a trained model"""
    print("\n" + "="*70)
    print("EXAMPLE 2: Evaluating a Model")
    print("="*70 + "\n")
    
    evaluator = Evaluator(model, threshold=0.5)
    results = evaluator.evaluate(val_loader)
    
    # Plot visualizations
    evaluator.plot_confusion_matrices(
        results,
        save_path='example_results/confusion_matrices.png'
    )
    
    evaluator.plot_metrics_comparison(
        results,
        save_path='example_results/metrics_comparison.png'
    )
    
    print("\n✓ Evaluation completed!")
    return results


def example_ensemble():
    """Example: Create and use ensemble"""
    print("\n" + "="*70)
    print("EXAMPLE 3: Ensemble Inference")
    print("="*70 + "\n")
    
    set_seed(42)
    
    # Create dummy data
    val_images = np.random.randn(50, 3, 224, 224).astype(np.float32)
    val_labels = np.random.randint(0, 2, (50, 3)).astype(np.float32)
    val_dataset = SimpleCTDataset(val_images, val_labels)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    
    # Create ensemble (using pretrained models without training)
    ensemble = create_ensemble(
        num_classes=3,
        pretrained=False,  # Set to True for real usage
        threshold=0.5
    )
    
    # Get predictions
    probs, predictions, labels = ensemble.predict_dataloader(val_loader)
    
    print(f"\nEnsemble predictions shape: {predictions.shape}")
    print(f"Sample predictions:\n{predictions[:5]}")
    
    # Compare models
    comparison = ensemble.compare_models(val_loader)
    
    print("\n✓ Ensemble inference completed!")
    return ensemble, probs, predictions


def example_gradcam():
    """Example: Generate Grad-CAM visualizations"""
    print("\n" + "="*70)
    print("EXAMPLE 4: Grad-CAM Visualization")
    print("="*70 + "\n")
    
    set_seed(42)
    
    # Create a model
    model = create_model('lungmaxvit', num_classes=3, pretrained=False)
    
    # Get target layer
    target_layer = get_target_layer(model, 'lungmaxvit')
    
    # Create Grad-CAM
    gradcam = GradCAM(model, target_layer)
    
    # Generate visualization for dummy image
    dummy_image = torch.randn(1, 3, 224, 224)
    
    gradcam.visualize(
        dummy_image,
        class_idx=0,
        save_path='example_results/gradcam_single.png',
        class_names=['Nodules', 'Infections', 'Fibrosis']
    )
    
    print("\n✓ Grad-CAM visualization completed!")


def example_multi_model_gradcam():
    """Example: Generate Grad-CAM for all models"""
    print("\n" + "="*70)
    print("EXAMPLE 5: Multi-Model Grad-CAM")
    print("="*70 + "\n")
    
    set_seed(42)
    
    # Create models
    models_dict = {}
    for model_name in ['lungmaxvit', 'efficientnet', 'densenet']:
        model = create_model(model_name, num_classes=3, pretrained=False)
        target_layer = get_target_layer(model, model_name)
        models_dict[model_name] = (model, target_layer)
    
    # Create multi-model Grad-CAM
    multi_gradcam = MultiModelGradCAM(models_dict)
    
    # Generate visualization
    dummy_image = torch.randn(1, 3, 224, 224)
    
    multi_gradcam.visualize_all_models(
        dummy_image,
        class_idx=0,
        save_dir='example_results/gradcam_multi'
    )
    
    print("\n✓ Multi-model Grad-CAM completed!")


def example_inference_on_single_image():
    """Example: Inference on a single CT image"""
    print("\n" + "="*70)
    print("EXAMPLE 6: Single Image Inference")
    print("="*70 + "\n")
    
    set_seed(42)
    device = get_device()
    
    # Create model
    model = create_model('lungmaxvit', num_classes=3, pretrained=False)
    model = model.to(device)
    model.eval()
    
    # Create dummy CT image
    ct_image = torch.randn(1, 3, 224, 224).to(device)
    
    # Inference
    with torch.no_grad():
        logits = model(ct_image)
        probabilities = torch.sigmoid(logits)
        predictions = (probabilities > 0.5).float()
    
    # Print results
    class_names = ['Nodules', 'Infections', 'Fibrosis']
    
    print("\nPrediction Results:")
    print("-" * 50)
    for i, class_name in enumerate(class_names):
        prob = probabilities[0, i].item()
        pred = predictions[0, i].item()
        status = "POSITIVE" if pred == 1 else "NEGATIVE"
        print(f"{class_name:15s}: {prob:.4f} ({status})")
    
    print("\n✓ Single image inference completed!")


def example_custom_preprocessing():
    """Example: Custom preprocessing with MONAI"""
    print("\n" + "="*70)
    print("EXAMPLE 7: Custom Preprocessing Pipeline")
    print("="*70 + "\n")
    
    from dataset import LungCTPreprocessor
    
    # Create preprocessor
    preprocessor = LungCTPreprocessor(
        target_size=(224, 224),
        target_spacing=(1.5, 1.5, 1.5)
    )
    
    print("Preprocessing pipeline created:")
    print(f"  Target size: {preprocessor.target_size}")
    print(f"  Target spacing: {preprocessor.target_spacing}")
    print(f"  Lung window: HU [{preprocessor.min_hu}, {preprocessor.max_hu}]")
    
    # In real usage, you would load actual CT images:
    # processed_image = preprocessor("/path/to/ct_scan.nii.gz")
    
    print("\n✓ Preprocessing pipeline ready!")


def example_save_and_load_checkpoint():
    """Example: Save and load model checkpoint"""
    print("\n" + "="*70)
    print("EXAMPLE 8: Checkpoint Save/Load")
    print("="*70 + "\n")
    
    from utils import save_checkpoint, load_checkpoint
    
    # Create model
    model = create_model('lungmaxvit', num_classes=3, pretrained=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    
    # Save checkpoint
    checkpoint = {
        'epoch': 10,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_val_loss': 0.25,
    }
    
    save_checkpoint(checkpoint, 'example_checkpoints/test_checkpoint.pth')
    
    # Load checkpoint
    new_model = create_model('lungmaxvit', num_classes=3, pretrained=False)
    new_optimizer = torch.optim.AdamW(new_model.parameters(), lr=1e-4)
    
    loaded_checkpoint = load_checkpoint(
        'example_checkpoints/test_checkpoint.pth',
        new_model,
        new_optimizer
    )
    
    print(f"Loaded checkpoint from epoch {loaded_checkpoint['epoch']}")
    print(f"Best validation loss: {loaded_checkpoint['best_val_loss']}")
    
    print("\n✓ Checkpoint save/load completed!")


def run_all_examples():
    """Run all examples"""
    print("\n" + "#"*70)
    print("# LUMEN - COMPLETE EXAMPLES")
    print("#"*70)
    
    # Example 1: Training
    model, val_loader = example_training()
    
    # Example 2: Evaluation
    results = example_evaluation(model, val_loader)
    
    # Example 3: Ensemble
    ensemble, probs, predictions = example_ensemble()
    
    # Example 4: Grad-CAM
    example_gradcam()
    
    # Example 5: Multi-model Grad-CAM
    example_multi_model_gradcam()
    
    # Example 6: Single image inference
    example_inference_on_single_image()
    
    # Example 7: Custom preprocessing
    example_custom_preprocessing()
    
    # Example 8: Checkpoint save/load
    example_save_and_load_checkpoint()
    
    print("\n" + "#"*70)
    print("# ALL EXAMPLES COMPLETED SUCCESSFULLY!")
    print("#"*70 + "\n")


if __name__ == '__main__':
    run_all_examples()
