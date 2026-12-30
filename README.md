# Skin Cancer Detection with EfficientNetB0 and Grad-CAM

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Hugging%20Face%20Spaces-blue)](https://huggingface.co/spaces/abhinay1289/AI-Skin-Cancer-Detection)

## Overview

A solo, end-to-end deep learning project that classifies dermoscopic skin images as **cancerous** or **non-cancerous**. It combines EfficientNetB0 transfer learning, lesion-grouped data splits, validation-only threshold tuning, Grad-CAM explainability, and a deployed Streamlit app.

**Test results at the validation-selected threshold:** **0.707 PR-AUC**, **0.804 ROC-AUC**, **72.8% accuracy**, and **72.8% cancer recall** on 1,068 held-out images.

**Skills demonstrated:** transfer learning and fine-tuning, leakage-safe evaluation, threshold optimization, explainable AI, Python, TensorFlow/Keras, and Streamlit deployment.

> **Disclaimer:** This project is for educational and portfolio purposes only. It is not a medical device or a substitute for clinical diagnosis.

## Highlights

- **Leakage-safe splits:** grouped by `lesion_id` so images from the same lesion never appear in more than one split.
- **Two-stage training:** EfficientNetB0 feature extraction followed by fine-tuning of the last 60 layers.
- **Validation-only threshold tuning:** the threshold is chosen on validation data only, then frozen and applied to test predictions and app predictions.
- **Explainable predictions:** Grad-CAM uses gradients of the final sigmoid cancer probability through the trained classifier head.
- **Live demo:** Streamlit app on Hugging Face Spaces supporting image upload and image-URL inference.

## Results at a Glance

| Metric | Test result |
|---|---:|
| PR-AUC (average precision) | 0.707 |
| ROC-AUC | 0.804 |
| Accuracy | 72.8% |
| Cancer precision | 60.6% |
| Cancer recall | 72.8% |
| Cancer F1-score | 0.661 |
| Selected threshold | 0.3738047480583191 |
| Test images | 1,068 |

Metrics are evaluated at the threshold selected on validation data only.

## Live Demo

**Live app:** [AI Skin Cancer Detection on Hugging Face Spaces](https://huggingface.co/spaces/abhinay1289/AI-Skin-Cancer-Detection)

![Streamlit interface](ui.png)

The app accepts a local image upload or an image URL and returns:

- Cancer or normal prediction
- Raw cancer probability
- Grad-CAM heatmap overlay on the original image

The app classifies an image as cancer when `cancer_probability >= 0.3738047480583191`, using the same validation-selected threshold as the notebook evaluation.

## Dataset and Splits

### Data preparation

- Source: [HAM10000 skin cancer dataset on Kaggle](https://www.kaggle.com/datasets/farjanakabirsamanta/skin-cancer-dataset)
- Started with **10,015** HAM10000 metadata rows.
- Kept only `dx_type == "histo"`, leaving **5,340** histologically confirmed images.
- Binary mapping:
  - **Cancerous (1):** `mel` (melanoma), `bcc` (basal cell carcinoma), `akiec` (actinic keratoses / Bowen's disease)
  - **Non-cancerous (0):** `nv`, `bkl`, `df`, `vasc`
- Class balance after filtering: **3,386 non-cancerous (63.4%)** and **1,954 cancerous (36.6%)**.

<details>
<summary>Histology-confirmed diagnosis breakdown</summary>

| Diagnosis | Images | Binary label |
|---|---:|---|
| `nv` | 2,498 | Non-cancerous |
| `mel` | 1,113 | Cancerous |
| `bkl` | 766 | Non-cancerous |
| `bcc` | 514 | Cancerous |
| `akiec` | 327 | Cancerous |
| `vasc` | 67 | Non-cancerous |
| `df` | 55 | Non-cancerous |

</details>

### Leakage-safe split strategy

Splits used `StratifiedGroupKFold` grouped by `lesion_id`. A first 5-fold grouped split created the test set (20%); a second grouped split divided the remaining data into training and validation sets.

| Split | Total | Non-cancerous | Cancerous | Share of data |
|---|---:|---:|---:|---:|
| Train | 3,417 | 2,166 | 1,251 | 64.0% |
| Validation | 855 | 542 | 313 | 16.0% |
| Test | 1,068 | 678 | 390 | 20.0% |
| **Total** | **5,340** | **3,386** | **1,954** | **100%** |

## Image Pipeline

- Input size: **224 x 224 x 3 RGB**
- Batch size: **32**
- All generators use EfficientNet `preprocess_input`.
- Training augmentation only:
  - Rotation range: `12`
  - Zoom range: `0.05`
  - Horizontal flip
  - Vertical flip
- Validation and test images are not augmented.
- Validation and test generators use `shuffle=False`; the training generator uses `shuffle=True`.
- Training ran with `tf.distribute.MirroredStrategy` on two GPU replicas under a `float32` global policy.

Class weights (`{0: 0.79, 1: 1.37}`) are calculated in the notebook for reference, but the current `model.fit` calls do not pass `class_weight`.

## Model Architecture

```text
Input (224 x 224 x 3)
    -> EfficientNetB0 (ImageNet weights, include_top=False)
    -> GlobalAveragePooling2D
    -> BatchNormalization
    -> Dense(256, ReLU)
    -> Dropout(0.4)
    -> Dense(1, Sigmoid)
```

### Two-stage training

Both stages use binary cross-entropy loss and track ROC-AUC and PR-AUC.

| Stage | Backbone | Optimizer | Epochs |
|---|---|---|---:|
| Phase 1: feature extraction | Frozen EfficientNetB0 | Adam, `1e-4` | 10 |
| Phase 2: fine-tuning | Last 60 layers unfrozen; BatchNormalization layers kept frozen | Adam, `1e-5` | Up to 20 |

Phase 2 used early stopping on `val_pr_auc` with `patience=5` and `restore_best_weights=True`. Training ran through epoch 20 and restored the best weights from epoch 16.

## Validation-Only Threshold Tuning

The default classification threshold is `0.5`. The notebook tunes the threshold using validation data only:

1. Predict validation probabilities with the trained model: `y_pred_val`.
2. Compute `precision_recall_curve(y_val, y_pred_val)` using validation labels only.
3. Choose the threshold that maximizes validation cancer F1: **`0.3738047480583191`** (best index 488).
4. Freeze that threshold.
5. Apply the frozen threshold to validation predictions, test predictions, and Streamlit app predictions.

**The test labels are not used to choose or adjust the threshold.** The same threshold selected on validation data is applied to the test set and to app predictions.

### Threshold comparison

| Split | Threshold | Cancer precision | Cancer recall | Cancer F1 | Accuracy |
|---|---:|---:|---:|---:|---:|
| Validation (855) | 0.5000 | 0.663 | 0.617 | 0.639 | 0.745 |
| Validation (855) | 0.3738 | 0.635 | 0.744 | 0.685 | 0.750 |
| Test (1,068) | 0.5000 | 0.65 | 0.66 | 0.66 | 0.75 |
| Test (1,068) | 0.3738 | 0.606 | 0.728 | 0.661 | 0.728 |

Test values at `0.5` are shown as printed in the notebook classification report (two decimals). Tuned test values are computed from the confusion matrix. On validation, lowering the threshold raises cancer recall from 0.617 to 0.744 and F1 from 0.639 to 0.685. On test, recall rises from about 0.66 to 0.728, while precision falls from about 0.65 to 0.606, so test F1 is effectively unchanged at 0.661.

## Final Test Results

Evaluated on 1,068 held-out test images at the validation-selected threshold `0.3738047480583191`:

| Metric | Value |
|---|---:|
| PR-AUC | 0.707 |
| ROC-AUC | 0.804 |
| Accuracy | 0.728 |
| Cancer precision | 0.606 |
| Cancer recall | 0.728 |
| Cancer F1-score | 0.661 |

### Classification report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| 0 (Non-cancerous) | 0.82 | 0.73 | 0.77 | 678 |
| 1 (Cancerous) | 0.61 | 0.73 | 0.66 | 390 |
| Macro average | 0.71 | 0.73 | 0.72 | 1,068 |
| Weighted average | 0.74 | 0.73 | 0.73 | 1,068 |
| Accuracy | | | 0.73 | 1,068 |

### Confusion matrix

Rows are true labels; columns are predicted labels.

```text
[[493, 185],
 [106, 284]]
```

- True non-cancerous: 493 correct predictions, 185 false alarms.
- True cancerous: 284 correctly detected, 106 missed.
- Validation at the selected threshold: PR-AUC 0.707, ROC-AUC 0.809, accuracy 0.750.

## Grad-CAM Interpretability

The Grad-CAM implementation explains the final cancer probability, not an intermediate backbone score:

1. Preprocess the image and pass it through EfficientNetB0 to obtain the final `7 x 7 x 1280` feature map.
2. Pass that feature map through the original trained classification head to obtain the final sigmoid cancer probability.
3. Use `tf.GradientTape` to compute gradients of the cancer probability with respect to the feature map.
4. Average gradients over spatial positions, weight the feature-map channels, apply ReLU, and normalize to `0-1`.
5. Resize the heatmap and blend it with the original image.

The same Grad-CAM approach is used in the notebook and `app.py`. The heatmap is a coarse `7 x 7` visualization of regions that influenced the cancer score. It is not a lesion segmentation or clinical proof.

![Example Streamlit prediction with Grad-CAM](result.png)

## Tech Stack

- **Deep learning:** TensorFlow / Keras, EfficientNetB0
- **Data and metrics:** pandas, NumPy, scikit-learn
- **Visualization:** Matplotlib, Seaborn, OpenCV
- **Explainability:** Grad-CAM with `tf.GradientTape`
- **App and hosting:** Streamlit, Hugging Face Spaces

## Project Structure

```text
Skin_Cancer_Detection_using_EfficientNetB0/
├── Skin_Disease.ipynb            # Data prep, training, threshold tuning, evaluation, Grad-CAM
├── app.py                        # Streamlit inference and Grad-CAM app
├── skin_cancer_detector.keras    # Saved trained model
├── requirements.txt              # App dependencies
├── HAM10000_metadata.csv         # Metadata used by the notebook
├── Skin Cancer/                  # Local image directory (ignored by Git)
├── README.md
├── ui.png
└── result.png
```

The notebook was run in a Kaggle environment using Kaggle input paths. For local inference, `app.py` expects `skin_cancer_detector.keras` in the project root.

## Run Locally

Ensure `skin_cancer_detector.keras` is in the project directory, then run:

```bash
git clone https://github.com/abhinay12890/Skin_Cancer_Detection_using_EfficientNetB0
cd Skin_Cancer_Detection_using_EfficientNetB0
pip install -r requirements.txt
streamlit run app.py
```

If the model file is not present in the clone, download it from the Hugging Face Space and place it in this directory.

## Limitations

- Educational project only; not validated for clinical use.
- Results come from one lesion-grouped train/validation/test split, not repeated cross-validation or external validation.
- Binary labels group three malignant diagnoses together, so the model does not identify cancer subtype.
- The validation-selected threshold improves cancer recall but increases false positives; test precision is 0.606 and test accuracy is 0.728, compared with about 0.65 precision and 0.75 accuracy at the default `0.5` threshold.
- Grad-CAM maps are coarse and qualitative, not a substitute for expert review.

**Evaluation note:** Validation and test generators use `shuffle=False`, so their predictions align with labels. The notebook's training-set report is not used for evaluation because the training generator shuffles, which misaligns predictions with `y_train` during `model.predict`.

## Author

**Kalavakuri Abhinay**
