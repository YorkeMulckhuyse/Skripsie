# Elbow X-ray Abnormality Classification

A deep-learning research project for **binary classification of elbow X-ray images** as either **positive (abnormal)** or **negative (normal)**.

The project uses a pretrained **ResNet-18** as a baseline convolutional neural network (CNN), then extends it with a **reinforcement-learning-inspired spatial masking mechanism**. The RL model learns a spatial mask over the final ResNet feature map and uses **REINFORCE** to encourage the network to focus on informative regions while penalising unnecessarily large masks and border-focused attention.

The main notebook is:

```text
CNN(Elbow).ipynb
```

It is designed primarily to run in **Google Colab** with the dataset stored in Google Drive.

---

## Project Overview

The notebook implements the following pipeline:

1. Mount Google Drive and configure the dataset path.
2. Load elbow X-ray images from `train` and `valid` folders.
3. Apply custom preprocessing and data augmentation.
4. Train a pretrained ResNet-18 baseline model.
5. Evaluate the baseline using AUC, accuracy and F1/Dice.
6. Find an operating threshold using a threshold sweep.
7. Export validation predictions.
8. Generate ROC, precision-recall and confusion-matrix visualisations.
9. Produce Grad-CAM visualisations for the baseline CNN.
10. Build a ResNet-18 model with a learnable spatial policy mask.
11. Train the policy using REINFORCE with sparsity and border penalties.
12. Export and evaluate the RL-CNN predictions.
13. Visualise the learned RL spatial masks.
14. Compare the baseline CNN and RL-CNN.

---

## Model Architecture

### Baseline CNN

The baseline model uses **ResNet-18 pretrained on ImageNet**.

The original classification layer is replaced with a single-output linear layer:

```text
Input X-ray
    ↓
ResNet-18
    ↓
Global Average Pooling
    ↓
Linear Layer
    ↓
Binary Logit
    ↓
Probability of Positive / Abnormal
```

The output is converted to a probability using the sigmoid function.

### RL-CNN Spatial Mask Model

The second model keeps the ResNet-18 feature extractor and adds a policy branch to the final feature map.

```text
Input X-ray
    ↓
ResNet-18 Feature Extractor
    ↓
Final Feature Map
    ├──────────────→ Policy Head
    │                    ↓
    │              Spatial Mask
    │                    ↓
    └──── Feature Map × Mask
                         ↓
               Global Average Pooling
                         ↓
                    Linear Layer
                         ↓
                Probability of Abnormality
```

The policy head contains two `1 × 1` convolutional layers and produces a spatial probability mask.

During RL training, the mask can be sampled from a Bernoulli distribution and optimised using **REINFORCE**.

---

## Reinforcement Learning Objective

The policy reward is based on classification performance while discouraging the model from selecting too much of the image or focusing excessively on image borders.

Conceptually:

```text
Reward =
    - Classification Loss
    - Sparsity Penalty
    - Border Penalty
```

The notebook currently uses:

```python
lambda_sparse = 0.10
lambda_border = 0.20
```

An exponential moving-average baseline is used to reduce variance in the REINFORCE update.

---

## Dataset Structure

The notebook expects the dataset to be stored in Google Drive under:

```text
/content/drive/MyDrive/mura_custom
```

The directory must follow the `torchvision.datasets.ImageFolder` format:

```text
mura_custom/
│
├── train/
│   ├── negative/
│   │   ├── image_001.png
│   │   ├── image_002.png
│   │   └── ...
│   │
│   └── positive/
│       ├── image_001.png
│       ├── image_002.png
│       └── ...
│
├── valid/
│   ├── negative/
│   │   ├── image_001.png
│   │   └── ...
│   │
│   └── positive/
│       ├── image_001.png
│       └── ...
│
└── figures/
```

If your dataset is stored somewhere else, change:

```python
DATA_ROOT = "/content/drive/MyDrive/mura_custom"
```

---

## Image Preprocessing

Images are resized to **224 × 224** for ResNet-18.

The notebook includes several custom preprocessing steps.

### AutoCropLargestBright

Attempts to identify and crop the largest bright X-ray region while retaining a small margin.

### BorderMarkerSuppress

Attempts to suppress dark markers or artefacts near the borders of X-ray images.

This is intended to reduce the chance that the network learns shortcuts from labels, markers or acquisition artefacts instead of anatomical information.

### LetterboxToSquare

Resizes the image while preserving its aspect ratio and pads it to produce a square `224 × 224` image.

### Grayscale Conversion

X-rays are converted to grayscale and then represented using three channels so that they remain compatible with ImageNet-pretrained ResNet-18 weights.

---

## Training Augmentation

The training pipeline includes:

- Random horizontal flipping
- Small random rotations
- Small translations
- Small scale changes
- Corner cutout
- ImageNet normalisation

The validation pipeline does not use random augmentation.

---

## Class Imbalance Handling

The notebook includes two mechanisms for handling class imbalance.

### Weighted Sampling

A `WeightedRandomSampler` gives samples from less common classes a greater chance of being selected during training.

### Weighted Binary Cross-Entropy

The baseline model uses:

```python
BCEWithLogitsLoss(pos_weight=...)
```

where the positive-class weight is calculated from the training-set class counts.

---

## Baseline Training Strategy

The baseline model is fine-tuned in two stages.

### Stage 1

Only the final ResNet block and classifier are trained:

```text
layer4
fc
```

Configuration:

```text
Maximum epochs: 10
Learning rate: 1e-4
Early-stopping patience: 5
```

### Stage 2

`layer3` is unfrozen as well:

```text
layer3
layer4
fc
```

Configuration:

```text
Maximum epochs: 50
Learning rate: 3e-5
Early-stopping patience: 7
```

The optimiser is **Adam** with weight decay, and the learning-rate scheduler is **CosineAnnealingLR**.

The best checkpoint is selected according to validation **ROC AUC**.

---

## RL-CNN Training

The RL-CNN is initialised using compatible weights from the trained baseline model.

Earlier ResNet layers are frozen for stability:

```text
conv1
bn1
layer1
layer2
```

The classifier and policy are then trained separately.

Current notebook settings:

```text
RL epochs:              12
Classifier learning rate: 1e-4
Policy learning rate:     1e-3
Sparsity penalty:         0.10
Border penalty:           0.20
Temperature:              1.0
EMA alpha:                0.9
```

The best RL checkpoint is also selected using validation ROC AUC.

---

## Evaluation Metrics

The notebook evaluates the models using:

- ROC AUC
- Precision-Recall AUC in the final comparison
- Accuracy
- F1 score
- Dice score terminology for the binary F1 score
- Confusion matrix

### Threshold Selection

Instead of relying only on the default classification threshold of `0.5`, the notebook searches thresholds from:

```text
0.05 to 0.95
```

in increments of `0.05`.

The threshold producing the highest validation F1/Dice score is stored as the operating point.

> Because the threshold is selected on the validation data, a separate held-out test set should be used for an unbiased final performance estimate.

---

## Explainability

### Grad-CAM

The baseline CNN includes a Grad-CAM implementation using the final convolution in `layer4`.

This can be used to inspect which areas of the X-ray contribute most strongly to a prediction.

### RL Mask Visualisation

The RL-CNN can overlay its learned spatial mask on validation images.

This helps show where the policy is assigning attention before the masked feature map is passed to the classifier.

---

## Generated Files

The notebook saves several outputs inside `DATA_ROOT`.

### Model Checkpoints

```text
best_resnet18_custom_elbow.pt
best_resnet18_custom_elbow_rl.pt
```

### Baseline Outputs

```text
val_predictions.csv
operating_point.json
```

`val_predictions.csv` contains:

```text
filepath
y_true
p_positive
```

### RL Outputs

```text
val_predictions_rl.csv
val_predictions_rl_metrics.json
val_predictions_rl_roc.png
val_predictions_rl_pr.png
val_predictions_rl_cm_best.png
val_predictions_rl_cm_default.png
```

### Preprocessing and Architecture Figures

The notebook also creates visualisation files in:

```text
mura_custom/figures/
```

Examples include:

```text
rl_arch.png
rl_arch.pdf
pre_before.png
pre_after_letterbox.png
suppress_before.png
suppress_after.png
corner_cutout_demo.png
random_erasing_demo.png
panel_pre_letterbox.png
panel_border_suppress.png
panel_train_augs.png
```

---

## Requirements

The notebook uses the following main Python packages:

```text
torch
torchvision
numpy
pandas
Pillow
opencv-python-headless
matplotlib
scikit-learn
tqdm
```

Google Colab also provides the Google Drive integration used by the notebook.

A typical local installation would be:

```bash
pip install torch torchvision numpy pandas pillow opencv-python-headless matplotlib scikit-learn tqdm
```

Exact package versions are not pinned in the current notebook.

---

## Running in Google Colab

### 1. Open the notebook

Open `CNN(Elbow).ipynb` in Google Colab.

### 2. Enable a GPU

In Colab:

```text
Runtime
→ Change runtime type
→ Hardware accelerator
→ GPU
```

The notebook will fall back to CPU when CUDA is unavailable, but training will be slower.

### 3. Prepare Google Drive

Place the dataset in:

```text
MyDrive/mura_custom/
```

using the directory structure shown above.

### 4. Check `DATA_ROOT`

Confirm this line points to your dataset:

```python
DATA_ROOT = "/content/drive/MyDrive/mura_custom"
```

### 5. Run the notebook from the top

Run the cells in order so that preprocessing classes, datasets, loaders, models and output paths are defined before later stages are executed.

---

## Single-Image Prediction

After the baseline model has been trained and the operating threshold has been saved, the notebook defines:

```python
predict_image(path)
```

Example:

```python
label, probability = predict_image("/content/drive/MyDrive/example_xray.png")

print("Predicted class:", label)
print("Positive probability:", probability)
```

The returned class is:

```text
0 = negative
1 = positive
```

---

## Baseline vs RL-CNN Comparison

The final report reads both prediction CSV files and compares:

- ROC AUC
- Precision-Recall AUC
- Best F1 threshold
- F1 at the best threshold
- Accuracy at the best threshold
- Confusion matrix at the best threshold
- Accuracy at `0.5`
- Confusion matrix at `0.5`

This provides a direct comparison between the normal ResNet-18 classifier and the RL spatial-mask approach.

---

## Reproducibility

The notebook sets the random seed to:

```python
SEED = 42
```

for Python, NumPy and PyTorch.

For stronger reproducibility, future versions could additionally pin package versions and explicitly configure deterministic CUDA behaviour where required.

---

## Important Notes

- This repository is a **research prototype**.
- It is not intended to be used as a standalone clinical diagnostic system.
- Model performance depends strongly on the quality, size and independence of the training, validation and test data.
- The current notebook chooses an operating threshold using validation predictions. A separate test set is recommended before reporting final generalisation performance.
- Saved notebook outputs may contain results from earlier executions. For a clean experiment, restart the runtime and run the notebook from the beginning.

---

## Future Improvements

Possible next steps include:

- Add a completely independent test set.
- Pin dependencies in `requirements.txt`.
- Add patient-level splitting to prevent data leakage between image sets.
- Save training history for loss and metric plots.
- Add confidence intervals for AUC and other metrics.
- Compare the RL mask against Grad-CAM or other explainability methods quantitatively.
- Add automated experiment configuration and logging.
- Move reusable preprocessing, training and inference code from the notebook into Python modules.
- Add unit tests for preprocessing and inference.
- Add a command-line or web-based inference interface.

---

## Repository

Notebook:

```text
CNN(Elbow).ipynb
```

Google Colab link used by the notebook:

https://colab.research.google.com/github/YorkeMulckhuyse/Skripsie/blob/main/CNN(Elbow).ipynb

---

## Disclaimer

This project is intended for academic and research purposes. Predictions produced by the model should not be interpreted as medical diagnoses or used to make clinical decisions without appropriate validation, regulatory review and qualified medical oversight.
