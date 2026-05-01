# Quantifying Background Dependence in Static ASL Alphabet Classification

**Author:** Marina Gerges  
**Course:** CSCI 6620 — Middle Tennessee State University  
**Date:** April 2026

---

## Overview

This repository contains all source code, analysis scripts, and supplementary figures for the research paper:

> *Quantifying Background Dependence in Static ASL Alphabet Classification*  
> Marina Gerges, MTSU Department of Computer Science, 2026

The study investigates whether ResNet-18 classifiers trained on the Kaggle ASL Alphabet dataset rely on hand shape or background context to achieve their high accuracy. A Background Reliance Score (BRS) based on Grad-CAM attribution is introduced to quantify this dependence, and background randomization using MS-COCO scenes is evaluated as a mitigation strategy.

---

## Repository Structure

```
├── ASL_Phase1_2_Baseline_5.py     # Phase 1 & 2: Baseline ResNet-18 training + Grad-CAM analysis
├── ASL_Phase3_Randomized.py       # Phase 3: Background randomization + randomized model training
├── ASL_Phase4_Analysis.py         # Phase 4: Statistical comparison + paper figures
├── ASL_BRS_Fix.py                 # Utility: Recomputes BRS scores across all saved checkpoints
├── ASL_GradCAM_BRS_Local.ipynb    # Jupyter notebook: Local Grad-CAM and BRS exploration
├── figures/
│   ├── figure2_sample_images.png          # Sample ASL dataset images (all 29 classes)
│   ├── figure3_segmentation_masks.png     # HSV skin-tone segmentation masks
│   ├── figure5_training_curves_baseline.png
│   ├── figure5_training_curves_randomized.png
│   ├── figure7_performance_comparison.png # Accuracy & F1 bar chart
│   ├── figure9_gradcam_baseline.png       # Grad-CAM maps — baseline model
│   ├── figure9_gradcam_randomized.png     # Grad-CAM maps — randomized model
│   └── figure9_gradcam_comparison.png     # Side-by-side Grad-CAM comparison
└── README.md
```

---

## Pipeline

The project is organized into four sequential phases:

### Phase 1 & 2 — Baseline Training (`ASL_Phase1_2_Baseline_5.py`)
- Loads and splits the [Kaggle ASL Alphabet dataset](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) (87K images, 29 classes) using a stratified 70/15/15 train/val/test split with seed 42
- Trains a ResNet-18 (pretrained on ImageNet) with standard augmentations: random horizontal flip, ±15° rotation, color jitter, and random resized crop
- Runs 10 independent seeds; saves model checkpoints and per-run metrics
- Computes Grad-CAM attribution maps and Background Reliance Score (BRS) for each run

### Phase 3 — Background Randomization (`ASL_Phase3_Randomized.py`)
- Downloads MS-COCO val2017 images as the background pool
- Generates HSV-based skin-tone segmentation masks for all training images
- Composites hand regions onto randomly sampled COCO backgrounds
- Trains a second ResNet-18 on the randomized dataset using the same split and hyperparameters as Phase 2

### Phase 4 — Statistical Analysis (`ASL_Phase4_Analysis.py`)
- Reads all per-run metrics JSON files from baseline and randomized output folders
- Computes mean ± std for accuracy, macro-F1, and BRS across 10 runs
- Runs paired two-sided t-tests between conditions
- Generates all comparison figures used in the paper

### BRS Fix Utility (`ASL_BRS_Fix.py`)
- Standalone script to recompute BRS scores from saved model checkpoints
- Useful if checkpoints are saved separately from the main training run

---

## Requirements

```
Python >= 3.8
torch >= 1.12
torchvision
numpy
matplotlib
scikit-learn
scipy
opencv-python (cv2)
Pillow
tqdm
seaborn
grad-cam
```

Install dependencies:
```bash
pip install torch torchvision numpy matplotlib scikit-learn scipy opencv-python Pillow tqdm seaborn grad-cam
```

---

## Running on HPC (SLURM / Apptainer)

The scripts were developed and run on MTSU's Babbage HPC cluster using an Apptainer container.

```bash
# Baseline training (one run per seed)
srun apptainer exec --nv /home/shared/sif/csci-2025-Fall.sif \
    python3 ASL_Phase1_2_Baseline_5.py --seed 42

# Randomized training
srun apptainer exec --nv /home/shared/sif/csci-2025-Fall.sif \
    python3 ASL_Phase3_Randomized.py

# Statistical analysis and figure generation
python3 ASL_Phase4_Analysis.py \
    --baseline_dir ./outputs \
    --randomized_dir ./outputs

# Recompute BRS from checkpoints
srun apptainer exec --nv /home/shared/sif/csci-2025-Fall.sif \
    python3 ASL_BRS_Fix.py \
    --baseline_outputs   ./outputs \
    --randomized_outputs ./Randomized/outputs \
    --data_root          ./data/asl_alphabet_train \
    --out_dir            ./compare
```

---

## Dataset

**Kaggle ASL Alphabet Dataset**  
Grassknoted (2018). *ASL Alphabet*. Kaggle.  
https://www.kaggle.com/datasets/grassknoted/asl-alphabet

~87,000 labeled RGB images across 29 classes (A–Z + space, del, nothing).  
The dataset is **not included** in this repository. Download it from Kaggle and place it at:
```
./data/asl_alphabet/asl_alphabet_train/asl_alphabet_train/
```

---

## Key Results

| Metric | Baseline | Randomized | p-value |
|--------|----------|------------|---------|
| Test Accuracy | 100.00 ± 0.00% | 99.94 ± 0.05% | 0.0038 (**) |
| Macro-F1 | 1.0000 ± 0.0000 | 0.9994 ± 0.0005 | 0.0038 (**) |
| BRS (mean) | 0.4251 ± 0.0000 | 0.4015 ± 0.0023 | 2.1×10⁻¹⁰ (***) |

Background randomization significantly reduces background reliance (BRS) while maintaining near-perfect classification accuracy.

---

## Citation

If you use this code or methodology, please cite:

```
Gerges, M. (2026). Quantifying Background Dependence in Static ASL Alphabet Classification.
Research Paper, CSCI 6620, Middle Tennessee State University.
```

---

## License

This code is provided for academic and educational purposes.
