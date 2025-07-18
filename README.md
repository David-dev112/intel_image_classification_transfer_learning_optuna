# 🧠 Intel Image Classification with Transfer Learning & Optuna

A powerful image classification pipeline using **PyTorch Lightning**, **Optuna** for hyperparameter tuning, and **Weights & Biases** for experiment tracking — trained on the Intel Image Classification dataset with transfer learning via ResNet and EfficientNet.

---

## 📌 Overview

This project applies **transfer learning** techniques on the **Intel Image Classification dataset**, classifying images into six classes: `buildings`, `forest`, `glacier`, `mountain`, `sea`, and `street`.

Key highlights:
- ⚡️ Transfer Learning with ResNet & EfficientNet
- 🎯 Optuna for hyperparameter optimization (learning rate & model backbone)
- 📈 Weights & Biases (W&B) for detailed logging & experiment tracking
- ⚙️ PyTorch Lightning for clean modular training & evaluation loops

---

## 🗂️ Dataset

The **Intel Image Classification** dataset is available on [Kaggle](https://www.kaggle.com/puneet6060/intel-image-classification).  
It contains 25,000+ images across 6 classes, divided into `train`, `test`, and `prediction` folders.

```
intel_dataset/
├── train/
│   ├── buildings/
│   ├── forest/
│   ├── glacier/
│   ├── mountain/
│   ├── sea/
│   └── street/
├── test/
└── prediction/
```

---

## 🚀 Features

- ✅ Transfer learning with pretrained CNNs
- 🎛️ Optuna for automatic hyperparameter search
- 🧪 Logging metrics (accuracy, loss, confusion matrix) with W&B
- 🧼 Clean model abstraction using `LightningModule`
- 📊 Validation and prediction pipelines
- 🔍 Evaluation via confusion matrix and per-class accuracy

---

## 🛠️ Tech Stack

- PyTorch Lightning  
- Optuna  
- Weights & Biases  
- Torchvision  
- Matplotlib  
- scikit-learn  
- Python 3.10+

---

## ⚙️ Installation

```bash
# Clone repo
git clone https://github.com/yourusername/intel-image-classification-optuna.git
cd intel-image-classification-optuna

# Install dependencies
pip install -r requirements.txt
```

---

## 🧪 Training

```bash
python train.py --dataset_path path/to/intel_dataset
```

Optuna will tune learning rate and model backbone (`resnet18`, `efficientnet_b0`, etc.) and log experiments to W&B.

---

## 📊 Results

After training, W&B will provide:
- Epoch-wise accuracy & loss
- Confusion matrix
- Predictions vs ground truth
- Hyperparameter importance chart (from Optuna)

---

## 🧠 Key Learnings

This project demonstrates how modern deep learning workflows can be:
- **Scalable** via PyTorch Lightning  
- **Optimized** with automated search using Optuna  
- **Trackable & Reproducible** using W&B  
- **Performant** with pretrained CNNs

---


## 🤝 Contribution

Pull requests and suggestions are welcome!

---

## 📄 License

MIT License. See `LICENSE` file for details.
