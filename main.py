"""
LUMEN - Main Pipeline
Complete end-to-end pipeline for training, evaluation, and inference
"""

import argparse
import torch
from pathlib import Path
import json

from utils import set_seed, get_device, ensure_dir, save_config
from dataset import create_dataloaders, create_dummy_data
from models import create_model
from train import Trainer, train_all_models
from evaluate import Evaluator, evaluate_model
from ensemble import create_ensemble, load_ensemble_from_checkpoints
from gradcam import GradCAM, MultiModelGradCAM, get_target_layer


class LUMENPipeline:
    """Complete LUMEN pipeline orchestrator"""
    
    def __init__(self, config):
        """
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.device = get_device()
        
        # Set seed
        set_seed(config.get('seed', 42))
        
        # Create directories
        ensure_dir(config['checkpoint_dir'])
        ensure_dir(config['results_dir'])
        
        # Save config
        save_config(config, Path(config['results_dir']) / 'config.json')
        
        print(f"\n{'='*70}")
        print("LUMEN PIPELINE INITIALIZED")
        print(f"{'='*70}")
        print(f"Mode: {config['mode']}")
        print(f"Device: {self.device}")
        print(f"Checkpoint Dir: {config['checkpoint_dir']}")
        print(f"Results Dir: {config['results_dir']}")
        print(f"{'='*70}\n")
    
    def prepare_data(self):
        """Prepare dataloaders"""
        print("\n" + "="*70)
        print("DATA PREPARATION")
        print("="*70 + "\n")
        
        if self.config.get('use_dummy_data', False):
            print("Creating dummy data for testing...")
            train_csv, image_dir = create_dummy_data(
                num_samples=self.config.get('num_dummy_samples', 200),
                image_dir=self.config['image_dir'],
                csv_path=self.config['train_csv']
            )
            
            val_csv, _ = create_dummy_data(
                num_samples=self.config.get('num_dummy_samples', 200) // 4,
                image_dir=image_dir,
                csv_path=self.config['val_csv']
            )
        
        # Create dataloaders
        train_loader, val_loader = create_dataloaders(
            train_csv=self.config['train_csv'],
            val_csv=self.config['val_csv'],
            image_dir=self.config['image_dir'],
            batch_size=self.config['batch_size'],
            num_workers=self.config.get('num_workers', 4),
            target_size=(self.config['image_size'], self.config['image_size'])
        )
        
        print(f"Train samples: {len(train_loader.dataset)}")
        print(f"Val samples: {len(val_loader.dataset)}")
        print(f"Batch size: {self.config['batch_size']}")
        
        return train_loader, val_loader
    
    def train_models(self, train_loader, val_loader):
        """Train all models"""
        print("\n" + "="*70)
        print("TRAINING PHASE")
        print("="*70 + "\n")
        
        if self.config.get('train_all_models', True):
            # Train all three models
            trained_models = train_all_models(
                train_loader=train_loader,
                val_loader=val_loader,
                num_epochs=self.config['num_epochs'],
                learning_rate=self.config['learning_rate'],
                checkpoint_dir=self.config['checkpoint_dir']
            )
        else:
            # Train single model
            trainer = Trainer(
                model_name=self.config['model_name'],
                num_classes=self.config['num_classes'],
                learning_rate=self.config['learning_rate'],
                weight_decay=self.config['weight_decay'],
                num_epochs=self.config['num_epochs'],
                checkpoint_dir=self.config['checkpoint_dir'],
                use_amp=self.config.get('use_amp', True)
            )
            
            model = trainer.train(train_loader, val_loader)
            trained_models = {self.config['model_name']: model}
        
        return trained_models
    
    def evaluate_models(self, val_loader):
        """Evaluate individual models"""
        print("\n" + "="*70)
        print("EVALUATION PHASE")
        print("="*70 + "\n")
        
        results = {}
        
        model_names = self.config.get('models_to_evaluate', ['lungmaxvit', 'efficientnet', 'densenet'])
        
        for model_name in model_names:
            print(f"\nEvaluating {model_name}...")
            
            checkpoint_path = Path(self.config['checkpoint_dir']) / model_name / 'best_checkpoint.pth'
            
            if checkpoint_path.exists():
                result = evaluate_model(
                    model_path=str(checkpoint_path),
                    dataloader=val_loader,
                    model_name=model_name,
                    num_classes=self.config['num_classes'],
                    threshold=self.config.get('threshold', 0.5),
                    save_dir=self.config['results_dir']
                )
                results[model_name] = result
            else:
                print(f"Checkpoint not found: {checkpoint_path}")
        
        return results
    
    def ensemble_inference(self, val_loader):
        """Perform ensemble inference"""
        print("\n" + "="*70)
        print("ENSEMBLE INFERENCE")
        print("="*70 + "\n")
        
        # Check if checkpoints exist
        checkpoint_paths = {}
        for model_name in ['lungmaxvit', 'efficientnet', 'densenet']:
            checkpoint_path = Path(self.config['checkpoint_dir']) / model_name / 'best_checkpoint.pth'
            if checkpoint_path.exists():
                checkpoint_paths[model_name] = str(checkpoint_path)
        
        if len(checkpoint_paths) >= 2:
            # Load ensemble from checkpoints
            ensemble = load_ensemble_from_checkpoints(
                checkpoint_paths=checkpoint_paths,
                num_classes=self.config['num_classes'],
                threshold=self.config.get('threshold', 0.5)
            )
        else:
            # Create ensemble with pretrained models
            print("Checkpoints not found. Creating ensemble with pretrained models...")
            ensemble = create_ensemble(
                num_classes=self.config['num_classes'],
                pretrained=True,
                threshold=self.config.get('threshold', 0.5)
            )
        
        # Get ensemble predictions
        probs, predictions, labels = ensemble.predict_dataloader(val_loader)
        
        # Compare models
        comparison = ensemble.compare_models(val_loader)
        
        return ensemble, comparison
    
    def generate_gradcam(self, val_loader):
        """Generate Grad-CAM visualizations"""
        print("\n" + "="*70)
        print("GRAD-CAM VISUALIZATION")
        print("="*70 + "\n")
        
        # Get a sample image
        images, labels = next(iter(val_loader))
        sample_image = images[0]
        
        # Create models dict for Grad-CAM
        models_dict = {}
        
        for model_name in ['lungmaxvit', 'efficientnet', 'densenet']:
            checkpoint_path = Path(self.config['checkpoint_dir']) / model_name / 'best_checkpoint.pth'
            
            if checkpoint_path.exists():
                from utils import load_checkpoint
                model = create_model(model_name, num_classes=self.config['num_classes'], pretrained=False)
                load_checkpoint(str(checkpoint_path), model)
                target_layer = get_target_layer(model, model_name)
                models_dict[model_name] = (model, target_layer)
            else:
                print(f"Checkpoint not found for {model_name}, using pretrained model...")
                model = create_model(model_name, num_classes=self.config['num_classes'], pretrained=True)
                target_layer = get_target_layer(model, model_name)
                models_dict[model_name] = (model, target_layer)
        
        if models_dict:
            # Create multi-model Grad-CAM
            multi_gradcam = MultiModelGradCAM(models_dict)
            
            # Generate visualizations for each class
            save_dir = Path(self.config['results_dir']) / 'gradcam'
            
            for class_idx in range(self.config['num_classes']):
                print(f"Generating Grad-CAM for class {class_idx}...")
                multi_gradcam.visualize_all_models(
                    sample_image,
                    class_idx=class_idx,
                    save_dir=str(save_dir)
                )
        
        print("Grad-CAM visualizations complete!")
    
    def run(self):
        """Run complete pipeline"""
        
        if self.config['mode'] == 'train':
            # Prepare data
            train_loader, val_loader = self.prepare_data()
            
            # Train models
            self.train_models(train_loader, val_loader)
            
            print("\nTraining complete!")
        
        elif self.config['mode'] == 'evaluate':
            # Prepare data
            _, val_loader = self.prepare_data()
            
            # Evaluate models
            self.evaluate_models(val_loader)
            
            print("\nEvaluation complete!")
        
        elif self.config['mode'] == 'ensemble':
            # Prepare data
            _, val_loader = self.prepare_data()
            
            # Ensemble inference
            self.ensemble_inference(val_loader)
            
            print("\nEnsemble inference complete!")
        
        elif self.config['mode'] == 'gradcam':
            # Prepare data
            _, val_loader = self.prepare_data()
            
            # Generate Grad-CAM
            self.generate_gradcam(val_loader)
            
            print("\nGrad-CAM generation complete!")
        
        elif self.config['mode'] == 'full':
            # Full pipeline
            train_loader, val_loader = self.prepare_data()
            
            # Train
            self.train_models(train_loader, val_loader)
            
            # Evaluate
            self.evaluate_models(val_loader)
            
            # Ensemble
            self.ensemble_inference(val_loader)
            
            # Grad-CAM
            self.generate_gradcam(val_loader)
            
            print("\nFull pipeline complete!")
        
        else:
            raise ValueError(f"Unknown mode: {self.config['mode']}")


def get_default_config():
    """Get default configuration"""
    return {
        'mode': 'full',
        'seed': 42,
        
        # Data
        'train_csv': 'data/train.csv',
        'val_csv': 'data/val.csv',
        'image_dir': 'data/images',
        'use_dummy_data': True,
        'num_dummy_samples': 200,
        
        # Model
        'model_name': 'lungmaxvit',
        'num_classes': 3,
        'train_all_models': True,
        'models_to_evaluate': ['lungmaxvit', 'efficientnet', 'densenet'],
        
        # Training
        'batch_size': 16,
        'num_epochs': 10,
        'learning_rate': 1e-4,
        'weight_decay': 1e-5,
        'image_size': 224,
        'num_workers': 4,
        'use_amp': True,
        
        # Inference
        'threshold': 0.5,
        
        # Paths
        'checkpoint_dir': 'checkpoints',
        'results_dir': 'results',
    }


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='LUMEN - Hybrid Explainable Deep Ensemble CNN')
    parser.add_argument('--mode', type=str, default='full',
                        choices=['train', 'evaluate', 'ensemble', 'gradcam', 'full'],
                        help='Pipeline mode')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to config file')
    parser.add_argument('--use-dummy-data', action='store_true',
                        help='Use dummy data for testing')
    parser.add_argument('--num-epochs', type=int, default=10,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=16,
                        help='Batch size')
    
    args = parser.parse_args()
    
    # Load or create config
    if args.config and Path(args.config).exists():
        with open(args.config, 'r') as f:
            config = json.load(f)
    else:
        config = get_default_config()
    
    # Override with command line arguments
    config['mode'] = args.mode
    if args.use_dummy_data:
        config['use_dummy_data'] = True
    if args.num_epochs:
        config['num_epochs'] = args.num_epochs
    if args.batch_size:
        config['batch_size'] = args.batch_size
    
    # Run pipeline
    pipeline = LUMENPipeline(config)
    pipeline.run()


if __name__ == '__main__':
    main()
