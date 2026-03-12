# LUMEN GUI - User Guide

## Complete Graphical User Interface for LUMEN System

### Overview
The LUMEN GUI provides a complete graphical interface for the Hybrid Explainable Deep Ensemble CNN system, addressing all research objectives and assessment criteria from your thesis.

---

## Features

### 1. **Home Tab**
- System overview and introduction
- Quick start guide
- Current system status

### 2. **Training Tab**
Addresses: *Objectives 1-3 (Preprocessing, CNN architectures, Ensemble)*

**Features:**
- Select models to train (LungMaxViT, EfficientNet, DenseNet)
- Configure hyperparameters:
  - Number of epochs
  - Batch size (recommended: 4 for your GPU)
  - Learning rate
- Toggle dummy data for testing
- Real-time training progress
- Live training logs
- Automatic checkpoint saving

**How to Use:**
1. Select which models to train (check boxes)
2. Set training parameters
3. Check "Use Dummy Data" for testing
4. Click "Start Training"
5. Monitor progress in real-time

### 3. **Evaluation Tab**
Addresses: *Objective 5 (Performance metrics)*

**Metrics Displayed:**
- ✓ Accuracy
- ✓ Precision  
- ✓ Recall
- ✓ F1-Score
- ✓ AUC-ROC

**Features:**
- Evaluate all models automatically
- Compare individual models vs ensemble
- Export results to JSON
- Comprehensive metrics table

**How to Use:**
1. Click "Run Evaluation"
2. Wait for completion
3. View results in table
4. Export results if needed

### 4. **Inference Tab**
Addresses: *Clinical deployment and usability*

**Features:**
- Load CT scan images
- Select model (Ensemble or individual)
- Adjust classification threshold
- View predictions for all 3 abnormalities:
  - Nodules
  - Infections
  - Fibrosis
- See probability scores
- Get positive/negative classifications

**How to Use:**
1. Click "Browse" to load CT image
2. Select model type
3. Adjust threshold (default 0.5)
4. Click "Run Inference"
5. View predictions in table

### 5. **Visualization Tab**
Addresses: *Objective 4 (Grad-CAM explainability)*

**Features:**
- Generate Grad-CAM heatmaps
- Select target abnormality class
- Visual explanations of model decisions
- Multi-model comparison

**How to Use:**
1. Select target class (Nodules/Infections/Fibrosis)
2. Click "Generate Grad-CAM"
3. View heatmap overlays
4. Compare attention regions across models

### 6. **Clinical Assessment Tab**
Addresses: *Research Questions 4 & 5 (IT and Medical evaluation)*

**IT Professional Assessment:**
- Technical Usability (1-5 rating)
- Reliability (1-5 rating)
- Scalability (1-5 rating)
- Overall System Performance

**Medical Practitioner Assessment:**
- Accuracy of Abnormality Detection
- Clarity of Grad-CAM Visual Explanations
- Potential as Decision-Support Tool
- Clinical Usefulness Overall

**How to Use:**
1. Fill in assessment forms
2. Provide ratings (1-5 scale)
3. Add detailed comments
4. Click "Save Assessment"
5. Export as JSON for analysis

### 7. **Performance Metrics Tab**
Addresses: *Objective 6 (Computational performance)*

**Metrics Tracked:**
- Inference time (single image)
- Inference time (batch processing)
- GPU memory usage
- Model parameters count
- Throughput (images/second)

**Features:**
- Real-time performance monitoring
- Comparison across models
- Resource utilization analysis

---

## Installation & Setup

### Step 1: Install Dependencies
```bash
cd lumen
pip install -r requirements.txt
```

### Step 2: Install PyTorch with CUDA (for your GPU)
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Step 3: Launch GUI
```bash
python run_gui.py
```

Or:
```bash
python gui.py
```

---

## Quick Start Guide

### For Testing (Recommended First Run):

1. **Launch the GUI**
   ```bash
   python run_gui.py
   ```

2. **Go to Training Tab**
   - Keep all 3 models selected
   - Set Epochs: 5
   - Set Batch Size: 4 (for your 4GB GPU)
   - Check "Use Dummy Data"
   - Click "Start Training"

3. **Go to Evaluation Tab**
   - Click "Run Evaluation"
   - View results in table
   - Export results

4. **Complete Assessment Forms**
   - Go to Clinical Assessment tab
   - Fill in IT and Medical forms
   - Save assessment

---

## Research Objectives Coverage

### ✅ Objective 1: Preprocessing Pipeline
- Implemented in backend (MONAI)
- Noise reduction via normalization
- Lung windowing applied
- Automatic resampling

### ✅ Objective 2: CNN Architectures
- LungMaxViT (hybrid CNN-Transformer)
- EfficientNet-B0
- DenseNet-121
- Transfer learning enabled

### ✅ Objective 3: Ensemble Approach
- Probability averaging method
- Multi-model combination
- Improved robustness

### ✅ Objective 4: Grad-CAM Integration
- Visual heatmap generation
- Class-specific attention
- Interpretability for clinicians

### ✅ Objective 5: Performance Evaluation
Complete metrics:
- Accuracy
- Precision
- Recall
- F1-Score
- AUC-ROC

### ✅ Objective 6: Computational Analysis
- Processing time tracking
- Resource usage monitoring
- Performance profiling

---

## Statement of the Problem - Answers

### Problem 1: Detection Performance
**How well can the model detect abnormalities?**

- View in **Evaluation Tab**
- Metrics table shows all 5 metrics
- Ensemble comparison available
- Per-class breakdown provided

### Problem 2: Decision-Support Function
**How can it function as a decision-support tool?**

- **Inference Tab**: Real-time predictions
- **Visualization Tab**: Explainable heatmaps
- **Assessment Tab**: Clinical usability ratings

### Problem 3: Computational Efficiency
**What is the computational efficiency?**

- **Performance Metrics Tab**: 
  - Processing time
  - Resource requirements
  - Throughput metrics

### Problem 4: IT Professional Evaluation
**How do IT professionals evaluate the system?**

- **Clinical Assessment Tab** (IT section):
  - Technical Usability
  - Reliability
  - Scalability
  - System Performance

### Problem 5: Medical Practitioner Evaluation
**How do medical practitioners assess clinical usefulness?**

- **Clinical Assessment Tab** (Medical section):
  - Accuracy ratings
  - Grad-CAM clarity
  - Decision-support value

---

## Recommended Workflow for Your Thesis

### Phase 1: System Development (GUI Ready)
1. ✓ Launch GUI
2. ✓ Train all models (Training Tab)
3. ✓ Evaluate performance (Evaluation Tab)
4. ✓ Export results

### Phase 2: Data Collection
1. Generate Grad-CAM visualizations (Visualization Tab)
2. Collect IT professional assessments (Assessment Tab - IT section)
3. Collect medical practitioner assessments (Assessment Tab - Medical section)
4. Record computational metrics (Performance Metrics Tab)

### Phase 3: Analysis
1. Export all evaluation results (JSON)
2. Compile assessment scores
3. Analyze performance metrics
4. Generate tables for thesis

---

## Screenshots Guide

### For Your Thesis Documentation:

1. **Figure 1**: Home tab showing system overview
2. **Figure 2**: Training tab with configuration
3. **Figure 3**: Evaluation results table
4. **Figure 4**: Inference predictions display
5. **Figure 5**: Grad-CAM heatmap visualization
6. **Figure 6**: Clinical assessment forms
7. **Figure 7**: Performance metrics dashboard

---

## Troubleshooting

### GUI Won't Launch
```bash
# Install PyQt5
pip install PyQt5

# Or try
pip install PyQt5-sip
```

### Training Fails
- Reduce batch size to 2
- Use dummy data first
- Check GPU availability

### Slow Performance
- Normal on GTX 960M
- Reduce epochs for testing
- Use smaller batch size

---

## Data Export Formats

### Evaluation Results (JSON)
```json
{
  "lungmaxvit": {
    "accuracy": 0.85,
    "precision": 0.83,
    "recall": 0.87,
    "f1_score": 0.85,
    "auc_roc": 0.89
  },
  "ensemble": {
    "accuracy": 0.88,
    "f1_macro": 0.86,
    "auc_macro": 0.91
  }
}
```

### Assessment Data (JSON)
```json
{
  "timestamp": "2024-03-12T10:30:00",
  "it_assessment": {
    "technical_usability": 4,
    "reliability": 5,
    "scalability": 4
  },
  "medical_assessment": {
    "accuracy": 4,
    "grad_cam_clarity": 5,
    "decision_support": 4
  }
}
```

---

## Advanced Features

### Custom Dataset Integration
1. Prepare CSV files with labels
2. Place CT images in directory
3. Uncheck "Use Dummy Data"
4. Specify paths in Training tab

### Model Checkpoint Management
- Automatic saving to `checkpoints/`
- Best model preservation
- Load from checkpoints for evaluation

### Batch Processing
- Process multiple CT scans
- Export predictions
- Generate reports

---

## Support for Your Thesis

This GUI addresses:
- ✅ All 6 research objectives
- ✅ All 5 statement of the problem questions
- ✅ IT professional evaluation criteria
- ✅ Medical practitioner evaluation criteria
- ✅ Computational performance analysis
- ✅ Complete metrics suite
- ✅ Explainability requirements

---

## Next Steps

1. **Test the system** with dummy data
2. **Collect assessments** from IT professionals
3. **Gather feedback** from medical practitioners
4. **Document results** in thesis chapters
5. **Generate visualizations** for presentation

---

## Contact & Updates

For issues or questions:
- Check console output for errors
- Verify GPU detection on startup
- Ensure all dependencies installed

The GUI is ready for your thesis demonstration and data collection!
