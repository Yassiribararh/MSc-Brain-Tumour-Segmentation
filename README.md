# Uncertainty-Aware and Explainable 3D U-Net for Brain Tumour Segmentation

**MSc Artificial Intelligence Dissertation — University of Essex (2025–2026)**  
**Author:** Yassir Ibararh

---

## Overview

This repository contains the full implementation of a 3D U-Net segmentation model trained on the BraTS 2020 dataset, developed as part of an MSc AI dissertation. The project integrates three complementary interpretability techniques to go beyond standard segmentation performance and provide clinically meaningful transparency:

- **Monte Carlo Dropout** — voxel-level uncertainty quantification
- **Modality Ablation** — contribution analysis of individual MRI sequences
- **3D Grad-CAM** — spatial attribution and attention visualisation

The model achieves Dice scores of **0.881 (WT)**, **0.731 (TC)**, and **0.737 (ET)** on the BraTS 2020 validation set, trained under constrained hardware conditions (single NVIDIA T4 GPU, batch size 1).

---

## Repository Structure

```
├── 3DBrainTumourSegmentationModel.ipynb
├── README.md
```

The notebook is structured as follows:

| Section | Description |
|--------|-------------|
| 1 | Library installation and imports |
| 2 | Exploratory Data Analysis (EDA) |
| 3 | Data pre-processing pipeline |
| 4 | 3D U-Net model architecture |
| 5 | Model training and configuration |
| 6 | Performance evaluation |
| 7 | Monte Carlo Dropout uncertainty quantification |
| 8 | Modality ablation analysis |
| 9 | 3D Grad-CAM spatial explainability |

---

## Dataset

This project uses the **BraTS 2020** dataset, available on Kaggle:  
[https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation](https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation)

The dataset contains 494 multi-institutional MRI cases (369 training, 125 validation), each with four modalities:
- T1-weighted (T1)
- T1-weighted contrast-enhanced (T1ce)
- T2-weighted (T2)
- Fluid-Attenuated Inversion Recovery (FLAIR)

> **Note:** The dataset is not included in this repository. You will need a Kaggle account and API key to download it. The notebook handles this automatically via `kagglehub`.

---

## Requirements

The notebook was developed and tested on **Google Colab** with GPU acceleration (NVIDIA Tesla T4, High RAM).

Key dependencies:
```
tensorflow >= 2.x
nibabel
nilearn
numpy
pandas
matplotlib
scipy
tqdm
kagglehub
```

Install via:
```bash
pip install nibabel nilearn kagglehub tqdm
```

---

## How to Run

1. Open `3DBrainTumourSegmentationModel.ipynb` in Google Colab
2. Enable GPU: `Runtime > Change runtime type > T4 GPU` and set High RAM
3. Run all cells sequentially
4. The notebook will automatically download the BraTS 2020 dataset via Kaggle

> A Kaggle API key is required. Add it to Colab secrets or place `kaggle.json` in `/root/.kaggle/`.

---

## Model Architecture

The 3D U-Net uses an encoder-decoder structure with skip connections:

- **Input shape:** (144, 144, 144, 4) — centre-cropped from 240×240×155
- **Filter progression:** 16 → 32 → 64 → 128 → 256 (bottleneck)
- **Dropout rates:** 0.10 / 0.20 / 0.30 (progressive with depth)
- **Loss function:** Hybrid (0.2 × Cross-Entropy + 0.8 × Soft Dice)
- **Optimiser:** Adam (lr=2e-4) with ReduceLROnPlateau
- **Total parameters:** 5,652,148 (21.56 MB)

---

## Results

### Segmentation Performance

| Model | WT | TC | ET |
|-------|----|----|-----|
| **Proposed Model** | **0.881** | **0.731** | **0.737** |
| Self-ensembled 3D U-Net | 0.886 | 0.843 | 0.785 |
| Attention U-Net | 0.888 | 0.760 | 0.772 |
| Residual 3D-UNet-multiscale| 0.830 | 0.770 | 0.720 |

### Key Explainability Findings

- Uncertainty was consistently highest at **tumour boundaries** and in **small enhancing regions**
- **T1ce** was identified as the most critical modality — its removal caused the largest confidence drop (5.34%) and uncertainty increase (15.81%)
- **Grad-CAM** activations aligned spatially with ground truth tumour regions across evaluated cases

---

## Dissertation

The full dissertation associated with this implementation is submitted separately as part of the MSc Computing Project (July 2025) at the University of Essex.

---

## License

This project is for academic purposes only. The BraTS 2020 dataset is subject to its own licensing terms available on Kaggle.
