# 🚗⚡ Vehicle Energy Efficiency Classifier

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2%2B-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Accuracy](https://img.shields.io/badge/Accuracy-89.9%25-brightgreen?style=for-the-badge)
![AUC](https://img.shields.io/badge/ROC--AUC-0.97-green?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=for-the-badge)

> A modular deep learning project built from scratch in PyTorch that classifies vehicles as **energy efficient** or **energy inefficient** based on engine and structural characteristics — no pretrained models, no shortcuts.

---

## 📊 Results at a Glance

| Metric | Value |
|--------|-------|
| Best Test Accuracy | **89.9%** |
| ROC AUC | **0.97** |
| Final Train Loss | ~0.15 |
| Test Loss | 0.2039 |
| Training stability (3 seeds) | 86.1% – 89.9% |

### Confusion Matrix & ROC Curve

<p float="left">
  <img src="results/confusion_matrix.png" width="340"/>
  <img src="results/roc_curve.png" width="340"/>
</p>

---

## 🗂️ Project Structure

```text
DeepLearningEnergyPrediction/
│
├── config.py                   ← All hyperparameters in one place
├── main.py                     ← Entry point & execution flow
│
├── models/
│   └── model.py                ← Neural network architecture (PyTorch)
│
├── utils/
│   └── helpers.py              ← Preprocessing, training, evaluation, plots
│
├── results/                    ← Auto-generated on every run
│   ├── 1_data_distribution.txt
│   ├── 2_loss_training_100epochs.txt
│   ├── 2_loss_training_200epochs.txt
│   ├── 3_evaluate_model.txt
│   ├── 4_new_predictions.txt
│   ├── 5_seed_comparison.csv
│   ├── 5_seed_comparison.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── loss_graph_FIRST_RUNNING_100epochs.png
│   ├── loss_graph_SECOND_RUNNING_200epochs.png
│   └── model.pth
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🧠 Model Architecture

```
Input Layer     →   7 features
                    (cylinders, displacement, horsepower,
                     weight, acceleration, model_year, origin)
      ↓
Hidden Layer 1  →   16 neurons  +  ReLU  +  Dropout(0.3)
      ↓
Hidden Layer 2  →   12 neurons  +  ReLU  +  Dropout(0.3)
      ↓
Output Layer    →   2 classes
                    [ Energy Inefficient | Energy Efficient ]
```

**Loss function:** CrossEntropyLoss  
**Optimizer:** Adam (`lr = 0.01`)  
**Regularization:** Dropout `p=0.3` — auto-disabled during evaluation via `model.eval()`  
**Early stopping:** patience = 20 epochs, min_delta = 0.001

---

## 🔧 Dataset & Feature Engineering

**Source:** [Auto MPG Dataset](https://raw.githubusercontent.com/YBI-Foundation/Dataset/main/MPG.csv) — 398 vehicles, originally from the UCI Machine Learning Repository.

**The problem:** mpg (miles per gallon) is a continuous value. To frame this as a classification task, the following engineering was applied:

| Step | What was done | Why |
|------|--------------|-----|
| Drop `name` | Removed text column | Irrelevant for prediction |
| Drop nulls | 6 missing `horsepower` rows removed | Clean input data |
| Label encode `origin` | `usa→0`, `europe→1`, `japan→2` | Neural nets need numbers |
| Create binary target | `mpg ≥ 22.75 → 1 (Efficient)`, else `0` | Balanced classification |
| StandardScaler | Normalize all features to mean=0, std=1 | Faster convergence, fairer weights |

**Result:** 392 clean samples, perfectly balanced — **196 Efficient / 196 Inefficient**.

---

## ⚙️ Key Engineering Decisions

**`config.py` as single source of truth** — every hyperparameter (epochs, lr, h1, h2, dropout, seeds) lives in one file. Change it once, the entire project adapts.

**StandardScaler fitted on train only** — the scaler never sees test data during fitting, preventing data leakage. The same fitted scaler is passed to `predict_new()` so unseen samples are normalized consistently.

**Dropout placed after hidden layers only** — not after the output layer, which is standard practice. PyTorch's `model.train()` / `model.eval()` toggle it automatically.

**Early stopping with `min_delta`** — avoids stopping too early on minor fluctuations. In practice, the 200-epoch run stopped between epoch 28–35, meaning the model converged well before the limit.

**Two-phase training** — 100 epochs first, then 200 more as a continuation (weights are not reset between runs). This mimics a warm-start strategy and helps fine-tune an already partially converged model.

---

## 📈 Training Behavior

```
Phase 1 — 100 epochs (seed=41):
  Epoch   0  |  loss: 0.7187
  Epoch  10  |  loss: 0.4400
  Epoch  30  |  loss: 0.2404
  Epoch  60  |  loss: 0.1949
  Epoch  90  |  loss: 0.2046   ← mild overfitting begins

Phase 2 — 200 epochs continuation:
  Epoch   0  |  loss: 0.1759
  Epoch  20  |  loss: 0.1913
  [Early stopping] at epoch 28  ← stopped automatically, best loss: 0.1469
```

---

## 🧪 Reproducibility & Stability

The model was evaluated across 3 different random seeds to verify it generalizes — not just gets lucky with one train/test split:

| Seed | Accuracy | Precision (Inefficient) | Recall (Efficient) | F1 |
|------|----------|------------------------|--------------------|----|
| 41   | 86.1%    | 0.94                   | 0.95               | 0.86 |
| 99   | 89.9%    | 0.87                   | 0.88               | 0.89 |
| 123  | 89.9%    | 0.93                   | 0.92               | 0.90 |
| **Mean** | **88.6%** | | | |
| **Std** | **±2.2%** | | | |

A standard deviation of ±2.2% across completely different data splits confirms the model is stable and not overfitted to any particular seed.

---

## 🚘 Custom Predictions on Unseen Data

Two entirely made-up vehicle profiles, never seen during training:

| Vehicle | Cyl | HP | Weight | Prediction | Confidence |
|---------|-----|----|--------|------------|------------|
| Toyota (mockup) | 4 | 95 | 2372 kg | ✅ Energy Efficient | 63–72% |
| Pontiac (mockup) | 8 | 225 | 4425 kg | ❌ Energy Inefficient | **100%** |

The Pontiac prediction at 100% confidence reflects that its specs are so far outside the efficient range that the model is certain — not a bug, a feature.

---

## 🚀 How to Run

```bash
# 1. Clone
git clone https://github.com/LeonardGeorgescuGL/deep-learning-vehicles-efficiency.git
cd deep-learning-vehicles-efficiency

# 2. Install
pip install -r requirements.txt

# 3. Run
python main.py
```

All outputs — graphs, logs, model weights — are saved automatically to `results/`.  
To change any setting (epochs, learning rate, seeds), edit `config.py` only.

---

## 🔬 Tech Stack

| Tool | Role |
|------|------|
| PyTorch | Neural network, training loop, tensors |
| scikit-learn | Train/test split, StandardScaler, metrics |
| pandas | Data loading and preprocessing |
| matplotlib | Loss curves, confusion matrix, ROC curve |

---

## 📄 License

MIT — free to use, modify, and build upon.
