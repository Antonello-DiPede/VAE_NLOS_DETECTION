# AI/ML Methods for UE Positioning in 5G O-RAN Framework

Research and development project on AI/ML-based localization in 5G Open RAN (O-RAN) systems. The work focuses on User Equipment (UE) positioning using data-driven models that exploit Channel State Information (CSI) collected from 5G gNBs and processed by the Near Real-Time RIC.
The project implements a Variational Autoencoder (VAE)-based anomaly detection model for Non-Line-of-Sight (NLOS) mitigation in Ultra-Wideband (UWB) localization systems. The VAE learns LOS signal patterns and identifies NLOS anomalies. The approach achieves 97.7% NLOS detection accuracy, demonstrating robust generalization across real-world environments.

Developed within the GEO-5G Testbed at EURECOM, as part of the Digital Security & Wireless Communication research program.

## Table Of Contents

<!-- TOC -->

- [AI/ML Methods for UE Positioning in 5G O-RAN Framework](#aiml-methods-for-ue-positioning-in-5g-o-ran-framework)
    - [Table Of Contents](#table-of-contents)
    - [Paper](#paper)
    - [Dataset](#dataset)
    - [Prerequisetes](#prerequisetes)
    - [Setup](#setup)
    - [Referenceses](#referenceses)

<!-- /TOC -->

## Paper

The implementation of the beta-vae is inspired by the following paper: [Estimating TOA Reliability With Variational Autoencoders](https://ieeexplore.ieee.org/document/9503384)

## Dataset

Measurements recorded from 1 Radio Unit (RU) with 4 antennas: 2 in Line-of-Sight (LoS) and 2 in Non-Line-of-Sight (NLoS) conditions.


**Dataset Download:**

Download the `data/` folder from [Google Drive](https://drive.google.com/file/d/1c4NL21VvlzhVM_8BW5miCz2dNo7pjqGG/view?usp=sharing) and place it in the project root directory.
```
beta-vae-python/
├── data/              # ← Download and place here
├── notebooks/
├── scripts/
└── outputs/
```

The LOS dataset is composed of **76,992 CIR samples** obtained from three raw files:

* `srsT_los1_ru3_181224.raw` → **25,136** CIRs
* `srsT_los2_ru3_181224.raw` → **24,000** CIRs
* `srsT_los3_ru3_181224.raw` → **27,856** CIRs

The NLOS test set consists of **189,840 CIR samples**.

Each sample here contains 4096 samples.

## Prerequisetes

- Python 3.13.1 because scikit-image doesn't work on Python 3.14 version.

## Setup

1.  **Clone the repository:**

2.  **Navigate to the project directory:**

3.  **Create a virtual environment (recommended):**

    ```bash
    python3 -m venv venv
    source venv/bin/activate  # On Linux/macOS
    venv\Scripts\activate  # On Windows
    ```

4.  **Install dependencies:**

    ```bash
    pip install -r requirements.txt
    ```
### Model Conversion to TorchScript

Before deploying the xApp, the trained PyTorch model must be converted to TorchScript format (`.pt`) for C++ inference compatibility.

1.  **Navigate to the notebooks directory:**
```bash
    cd notebooks
```

2.  **Run the conversion script:**
```bash
    python convert_to_torchscript.py
```
    
    The script automatically loads `../outputs/best_model.pth` and generates `vae_nlos_model.pt` in the `outputs/` directory.

3.  **Verify the conversion:**
    The converted model `outputs/vae_nlos_model.pt` will be available, ready to be loaded by the PyTorch C++ API (LibTorch).

### Dataset Format Conversion (RAW to HDF5)

To use the dataset with C++ applications and FlexRIC, convert `.raw` files to EURECOM-compatible HDF5 format using the conversion script in the `scripts/` directory.

See [`scripts/README.md`](scripts/README.md) for detailed usage instructions.

### [xApp Deployment with FlexRIC](https://gitlab.eurecom.fr/ai-ml-ue-positioning-5g/flexric/-/blob/srs_sm_vae_rfsim/examples/xApp/c/positioning/README.md?ref_type=heads)

### [Integration with RFsim](https://gitlab.eurecom.fr/ai-ml-ue-positioning-5g/flexric/-/blob/srs_sm_vae_rfsim/examples/xApp/c/positioning/README.md?ref_type=heads)


## Referenceses
- https://lilianweng.github.io/posts/2018-08-12-vae/
- https://www.codecademy.com/article/variational-autoencoder-tutorial-vaes-explained
- https://pyimagesearch.com/2023/10/02/a-deep-dive-into-variational-autoencoders-with-pytorch/
- https://www.codecademy.com/article/variational-autoencoder-tutorial-vaes-explained