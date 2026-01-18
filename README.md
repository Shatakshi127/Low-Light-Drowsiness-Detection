# Low Light Driver Drowsiness Detection

A unified deep learning framework for **real-time driver drowsiness detection under low-light conditions**, integrating **low-light image enhancement**, **attention-driven feature extraction**, **temporal modeling**, and **explainable AI**.
The system is designed to operate robustly under **challenging illumination**, **facial occlusions (glasses, masks)**, and **real-world driving scenarios**.


## Key Features

* Low-light enhancement using **LLFormer** and classical baselines (CLAHE, RUAS, EnlightenGAN)
* Multi-dataset driver drowsiness detection with **CNNs, Transformers, and hybrid attention models**
* Spatial, channel, and **SCAM attention mechanisms**
* Temporal aggregation for video-based drowsiness analysis
* Real-time inference pipeline
* Model explainability using **Grad-CAM, Integrated Gradients, LRP, Occlusion, and LIME**
* Modular, reproducible, and research-oriented codebase


## Project Structure

```text
Driver-Drowsiness-LowLight/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── configs/
│   ├── low_light.yaml
│   ├── drowsiness.yaml
│   ├── attention.yaml
│   ├── training.yaml
│   └── paths.yaml
│
├── utils/
│   ├── logger.py
│   ├── metrics.py
│   ├── visualization.py
│   ├── seed.py
│   └── helpers.py
│
├── data/
│   ├── low_light/
│   │   ├── LOL/
│   │   ├── ExDark/
│   │   └── preprocess/
│   │
│   ├── drowsiness/
│   │   ├── YAWDD/
│   │   ├── DDD/
│   │   ├── NTHU_DDD2/
│   │   ├── MRL_Eye/
│   │   ├── Glasses/
│   │   ├── UTA_RLDD/
│   │   └── preprocess/
│
├── low_light_vision/
│   ├── datasets/
│   ├── baselines/
│   ├── train/
│   ├── inference/
│   └── checkpoints/
│
├── drowsiness_detection/
│   ├── datasets/
│   ├── baselines/
│   ├── proposed_model/
│   ├── train/
│   ├── inference/
│   └── checkpoints/
│
├── pipeline/
│   ├── low_light_pipeline.py
│   ├── feature_extraction_pipeline.py
│   ├── drowsiness_pipeline.py
│   └── end_to_end_pipeline.py
│
├── explainability/
│   ├── gradcam/
│   ├── integrated_gradients/
│   ├── lrp/
│   ├── occlusion/
│   ├── lime/
│   └── visualize_xai.py
│
├── evaluation/
│   ├── metrics.py
│   ├── fps_benchmark.py
│   ├── confusion_matrix.py
│   └── ablation.py
│
├── experiments/
│   ├── logs/
│   ├── results/
│   └── configs/
│
└── scripts/
    ├── download_datasets.sh
    ├── preprocess_all.sh
    └── run_all.sh
```


## Configuration Management (`configs/`)

All experiments are driven through YAML configuration files:

* `low_light.yaml` – low-light enhancement parameters
* `drowsiness.yaml` – dataset and model settings
* `attention.yaml` – spatial, channel, and SCAM attention configuration
* `training.yaml` – optimizer, scheduler, batch size, epochs
* `paths.yaml` – dataset and checkpoint paths


## Low-Light Vision Module (`low_light_vision/`)

Implements image enhancement before drowsiness analysis.

### Baselines

* CLAHE
* RUAS
* EnlightenGAN
* LLFormer (original and fine-tuned)

### Training

* Custom loss functions (L1, SSIM, perceptual loss)
* Dataset loaders for LOL and ExDark
* Validation and checkpointing

### Inference

* Batch and single-image enhancement scripts


## Drowsiness Detection Module (`drowsiness_detection/`)

Handles feature extraction, temporal modeling, and classification.

### Supported Datasets

* YAWDD
* DDD
* NTHU-DDD2
* MRL Eye
* Glasses
* UTA-RLDD

### Baseline Models

* VGG19, DenseNet
* MobileNetV3, ShuffleNetV2, GhostNet
* EfficientNet-Lite
* Swin Transformer, Vision Transformer
* YOLOv8-Face
* LSTM-based temporal head

### Proposed Architecture

* CNN feature extractors (ResNet50, InceptionV3)
* Spatial, Channel, and SCAM attention
* Temporal attention aggregation
* Unified model wrapper for training and inference


## End-to-End Pipeline (`pipeline/`)

Provides modular execution:

1. Low-light enhancement
2. Face detection and feature extraction
3. Temporal drowsiness prediction
4. Real-time alert inference

The `end_to_end_pipeline.py` script integrates all components into a single workflow.


## Explainability (`explainability/`)

Model interpretability and visual explanations:

* Grad-CAM
* Integrated Gradients
* Layer-wise Relevance Propagation (LRP)
* Occlusion sensitivity
* LIME
* Unified visualization interface


## Evaluation (`evaluation/`)

Performance and robustness analysis:

* Accuracy, precision, recall, F1-score
* FPS benchmarking for real-time suitability
* Confusion matrices
* Ablation studies for attention and enhancement modules


## Experiments (`experiments/`)

Stores:

* Training logs
* Quantitative results
* Experiment-specific configuration files


## Setup Instructions

```bash
git clone <repository-url>
pip install -r requirements.txt
```

## Dataset Preparation

```bash
bash scripts/download_datasets.sh
bash scripts/preprocess_all.sh
```


## Running the Full Pipeline

```bash
bash scripts/run_all.sh
```


