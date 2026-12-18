# Fruits & Vegetables Classification on Real Phone Photos (CSCI1409 Final Project)

**Option A:** *Does transfer learning work on real phone photos?*  
**Research question:** How much better is a fine-tuned pretrained CNN than a small CNN trained from scratch when evaluated on real smartphone photos taken by hand?

## 1. Task & Classes

This is a 5-class image classification task evaluated primarily by **macro-F1** on a self-collected smartphone test set (150 images total, 30 per class).

| Class ID | Label |
| :--- | :--- | 
| 0 | Cabbage | 
| 1 | Capsicum | 
| 2 | Cucumber | 
| 3 | Potato |
| 4 | Tomato |

## 2. Repository Structure (Planned & Initial)

```text
.
├── data/
│   ├── test/                  # Frozen own phone test set (5 folders × 30 images)
│   ├── train/                  
│   ├── val/                  
├── src/                       # Training, evaluation & inference scripts
├── logs/                      # Experiment log CSV, plots and history of metrics in JSON 
├── README.md
└── requirements.txt           
```


## 3. Data Sources & Licensing

| Split | Source | Size | License / Terms |
| :--- | :--- | :--- | :--- |
| `train` / `val` | [Kaggle Dataset Name — Author] (`[https://www.kaggle.com/datasets/misrakahmed/vegetable-image-dataset]`) | ~1,000 images/class (~5,000 total) | `CC BY-SA 4.0` |
| `test` | Self-collected smartphone photos | 150 images (30/class) | Original work by author |

No standard benchmarks (CIFAR, MNIST, Fashion-MNIST, ImageNet subsets) are used, and the test set contains zero synthetic images and zero images from Kaggle.

## 4. Test Set Protocol & Privacy

* **Freeze rule:** All 150 test photos in `data/test/` will **not** be added, deleted, renamed, re-saved, or relabeled after training begins.
* **Privacy:** All photos were inspected to ensure no recognizable faces, names, phone numbers, receipts, order numbers, or addresses appear. GPS metadata was stripped from the repository copies (while untouched originals remain local).

## 5. Labeling Rules

These rules were written before collecting the test set.

### General Rules
* **Target scope:** Only recognizable fruits/vegetables belonging to the 5 target classes. No sliced/cooked/processed dishes or juice/packaging illustrations.
* **Dominant-object rule (multiple items in frame):** When several objects appear together (e.g., in a store crate), the label is assigned to the **single dominant item** closest to the center of the frame, occupying the largest share of the image among target objects, and not occluded by more than ~30–40%.
* **Rejection criteria (excluded during collection):** focus locked on the background instead of the fruit, extreme darkness where object shape/class is ambiguous even to a human, or frames with two different target classes of nearly equal size and prominence.

### Handling Unclear / Edge Cases
* **Transparent plastic produce bags:** Allowed if the item's shape and surface remain clearly visible despite reflections/creases.
* **Fruit held in a hand or on scales:** Allowed if at least ~40% of the item is visible.
* **Mixed-color varieties:** Color variations within one species belong to the same class (e.g., green, red, and yellow apples are all `capsicum`).
* **Post-freeze labeling mistakes:** If a label error is discovered after training starts, the file in `data/test/` will **not** be altered; it will be documented honestly under the `label error` category in the final report.

## 6. Data Split & Leakage Prevention

* **Validation split:** Created strictly from the Kaggle source dataset (never from `data/test/`), e.g., train and val sets are given splited in different directories.
* **Physical instance separation:** Every physical object photographed for `data/test/` is independent of `train` and `val`.
* **Duplicate check:** Exact duplicates within Kaggle data and between `train`/`val` and `data/test/` was checked programmatically (SHA-256 hash) before training.
* **Tuning discipline:** All architecture, hyperparameter, and regularization decisions are made using `val` only. The `test` set is evaluated **once** at the end for final metrics.

## 7. Planned Experiments

1. **Baseline:** Small CNN trained from scratch.
2. **Pretrained frozen:** Pretrained CNN `ResNet18` as a frozen feature extractor.
3. **Main comparison:** Fine-tuned pretrained CNN vs. from-scratch baseline.
4. **Regularization ablation:** Data augmentation and dropout, with vs. without.
5. **Evaluation & error analysis:** Accuracy, macro-F1 (mean ± std across 3 seeds), confusion matrix, loss curves, at least 10 test errors grouped by cause (`light`, `angle`, `background`, `look-alike class`, `label error`), and one honest negative result.

## 8. Final Results (Own Phone Test Set, n = 150)

Main comparison between the pretrained `ResNet18` (fine-tuned) and `SimpleCNN` trained from scratch across 3 random seeds on the frozen smartphone test set (5 classes × 30 images):

| Model | Macro-F1 (mean ± std) | Accuracy (mean ± std) |
| :--- | :---: | :---: |
| **ResNet18** (pretrained, fine-tuned) | **0.6438 ± 0.0503** | **0.6444 ± 0.0491** |
| **SimpleCNN** (from scratch) | 0.2701 ± 0.0341 | 0.3133 ± 0.0163 |
| **Difference (ResNet18 − SimpleCNN)** | **+0.3737** (+37.4 pp) | **+0.3311** (+33.1 pp) |

### Key Findings
* **Transfer learning strongly outperforms training from scratch on real phone photos:** `ResNet18` achieves **~2.38× higher** mean macro-F1 than `SimpleCNN` (`0.6438` vs. `0.2701`) and **+33.1 percentage points** higher mean accuracy (`0.6444` vs. `0.3133`).
* **Strong domain shift from Kaggle to smartphone photos:** Both models nearly saturated the clean Kaggle validation split (`SimpleCNN` reached `0.9810` val accuracy / `0.9810` val macro-F1 by epoch 4; `ResNet18` reached `0.99` frozen and `1.00` fine-tuned in epoch 1), yet dropped substantially on real handheld photos. `SimpleCNN` ends up only modestly above random guessing (`0.20` for 5 balanced classes), showing that a small from-scratch CNN relies heavily on Kaggle-specific cues rather than generalizable object features.
* **Variance across seeds:** Both models show moderate variance across the 3 runs (`std` = `0.0503` for `ResNet18` macro-F1, `0.0341` for `SimpleCNN` macro-F1), with the performance gap far exceeding the run-to-run spread.

## 9. Experiments, Predictions & Error Analysis

* **Full experiment log:** `logs/experiments.csv` — records every run (3-seed baseline `SimpleCNN`, 3-seed fine-tuned `ResNet18`, frozen `ResNet18` feature extractor, regularization ablation, and any negative/failed runs) together with hyperparameters, seeds, best validation metrics, training time, device, PyTorch version, and rerun commands.
* **Training histories:** `logs/*.json/` — per-epoch train/validation loss and metrics curves used for the report figures.
* **Saved test-set predictions:** `logs/predictions/` — row-level CSV files (`true_label`, `pred_label`, `confidence`, and per-class probabilities) backing every reported metric so numbers can be recomputed without rerunning inference.
* **Error analysis:** At least 10 misclassified test photos are categorized by primary failure cause (`light`, `angle`, `background`, `look-alike class`, `label error`) and visualized in `logs/collect_errors`.

## 10. Reproducibility & How to Run

### Setup
```bash
git clone https://github.com/Yernar111/DL_course_final_project.git
cd <repo-name>
pip install -r requirements.txt
```
Exact pinned library versions are recorded in `requirements.txt`. Hardware (`device`), `torch` version, random seeds, and exact run parameters for each experiment are logged in `logs/experiments.csv`.

### Scripts
* **Training:** `python src/train.py` (invoke `train(...)` with the corresponding seed and hyperparameters from `logs/experiments.csv` to reproduce individual runs).
* **Test-set evaluation (single final run):** `python src/predict1.py` — evaluates saved checkpoints on the frozen `data/test/` set and writes predictions to `logs/predictions/`.
* **Single-image inference demo:** `python src/inference.py`.
* **Weights:** Pretrained/fine-tuned checkpoints (`.pth`) are placed locally (not in repository)
