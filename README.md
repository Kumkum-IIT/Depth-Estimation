# Depth Estimation Challenge – Week 11

## Overview

This project implements a monocular depth estimation pipeline using **Depth Anything V2 Large** and PyTorch for the DLP Week 11 Depth Estimation Challenge.

The solution combines:

* Depth Anything V2 Large pretrained backbone
* Custom residual refinement head
* EMA (Exponential Moving Average) model averaging
* Mixed precision training (AMP)
* Multi-scale depth-aware loss functions
* Test-Time Augmentation (TTA)
* Image restoration preprocessing

The final output is a CSV submission file containing predicted depth values for the competition test set.

---

## Model Architecture

### Backbone

* Model: `depth-anything/Depth-Anything-V2-Large-hf`
* Loaded using Hugging Face Transformers
* Produces dense depth predictions from a single RGB image

### Refinement Head

A lightweight residual refinement module improves local depth details:

```python
Conv2d(1 → 32) + GELU
Conv2d(32 → 32) + GELU
Conv2d(32 → 1)
```

Final prediction:

```python
depth = normalized_depth + 0.1 * tanh(refinement)
```

---

## Image Restoration Pipeline

Before training and inference, every image passes through a restoration pipeline:

### 1. Adaptive Denoising

* Non-local means denoising for noisy images
* Bilateral filtering for cleaner images

### 2. CLAHE Contrast Enhancement

Applied in LAB color space to improve illumination and contrast.

### 3. Unsharp Masking

Restores edge sharpness lost during denoising.

---

## Data Augmentation

Training augmentations:

* Random Resized Crop
* Horizontal Flip
* Random Rotation
* Color Jitter
* Gaussian / ISO Noise
* Motion Blur
* Gaussian Blur

Validation and inference use deterministic resizing and normalization.

Image size:

```python
448 × 448
```

---

## Loss Function

The training objective is a weighted combination of three losses:

### 1. SILog Loss

Scale-invariant logarithmic loss for depth estimation.

### 2. Gradient Loss

Encourages matching depth gradients and edge structures.

### 3. Smoothness Loss

Promotes spatial consistency while preserving image boundaries.

Combined loss:

```python
Loss =
1.0 × SILog
+ 0.5 × Gradient
+ 0.1 × Smoothness
```

---

## Training Configuration

| Parameter             | Value                   |
| --------------------- | ----------------------- |
| Backbone              | Depth Anything V2 Large |
| Image Size            | 448                     |
| Batch Size            | 2                       |
| Gradient Accumulation | 8                       |
| Effective Batch Size  | 16                      |
| Epochs                | 5                       |
| Backbone LR           | 2e-6                    |
| Refinement LR         | 2e-5                    |
| Weight Decay          | 1e-2                    |
| EMA Decay             | 0.9998                  |
| AMP                   | Enabled                 |

### Learning Rate Schedule

* Linear warmup
* Cosine annealing decay

### Gradient Stabilization

* Gradient clipping
* Maximum norm = 1.0

---

## Exponential Moving Average (EMA)

An EMA copy of the model is maintained during training:

```python
EMA_DECAY = 0.9998
```

Validation and inference use EMA weights, which typically provide more stable predictions.

---

## Checkpointing

### Latest Training State

```text
checkpoint_latest_large.pth
```

Contains:

* Model weights
* EMA weights
* Optimizer state
* Scheduler state
* Gradient scaler state
* Current epoch

### Best Model

```text
best_model.pth
```

Saved whenever validation RMSE improves.

---

## Validation Metric

Root Mean Squared Error (RMSE):

```python
RMSE = sqrt(mean((prediction - target)^2))
```

Used for model selection and checkpoint saving.

---

## Inference Pipeline

1. Load EMA weights.
2. Restore image quality.
3. Resize image to 448×448.
4. Predict depth map.
5. Apply horizontal-flip TTA.
6. Resize prediction back to original resolution.
7. Normalize to [0, 255].
8. Apply calibration offset:

```python
OFFSET = -0.0332
```

9. Save as PNG depth image.

---

## Submission Generation

Predicted depth maps are converted into the competition format using the provided:

```text
imgs2csv.py
```

Output:

```text
submission.csv
```

Format:

| id        | Expected |
| --------- | -------- |
| 00000.jpg | value    |
| 00001.jpg | value    |

---

## Directory Structure

```text
project/
│
├── train/
│   ├── images/
│   └── depth/
│
├── val/
│   ├── images/
│   └── depth/
│
├── test/
│   └── images/
│
├── predictions/
│
├── best_model.pth
├── checkpoint_latest_large.pth
├── submission.csv
└── notebook.ipynb
```

---

## Running the Pipeline

### Train

```python
train()
```

### Run Inference

```python
run_inference()
```

### Generate Submission

```python
generate_submission()
```

---

## Results

Example submission statistics:

```text
Submission Size : 1000 samples
Prediction Range: 27.70 – 217.47
Prediction Mean : 133.13
```

The model leverages large-scale pretrained depth representations, extensive image restoration, multi-loss optimization, EMA stabilization, and TTA to produce robust depth predictions for monocular depth estimation tasks.

---

## Dependencies

```bash
pip install transformers==4.40.0
pip install timm
pip install albumentations
pip install accelerate
```

Core libraries:

* PyTorch
* Transformers
* OpenCV
* Albumentations
* NumPy
* Pandas
* tqdm

---

## Author

**Kumkum Kwatra**
Depth Estimation Challenge
