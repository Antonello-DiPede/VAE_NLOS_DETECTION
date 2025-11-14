# AI/ML Methods for UE Positioning in 5G O-RAN Framework

Research and development project on AI/ML-based localization in 5G Open RAN (O-RAN) systems. The work focuses on User Equipment (UE) positioning using data-driven models that exploit Channel State Information (CSI) collected from 5G gNBs and processed by the Near Real-Time RIC.
The project implements a Variational Autoencoder (VAE)-based anomaly detection model for Non-Line-of-Sight (NLOS) mitigation in Ultra-Wideband (UWB) localization systems. The VAE learns LOS signal patterns and identifies NLOS anomalies, which are then integrated into a Time-of-Flight Extended Kalman Filter (TOF-EKF) for adaptive bias correction and variance estimation.
The approach achieves 85% NLOS detection accuracy and improves tracking precision by ~25%, demonstrating robust generalization across real-world environments.

Developed within the GEO-5G Testbed at EURECOM, as part of the Digital Security & Wireless Communication research program.

## Table Of Contents

<!-- TOC -->

- [AI/ML Methods for UE Positioning in 5G O-RAN Framework](#aiml-methods-for-ue-positioning-in-5g-o-ran-framework)
    - [Table Of Contents](#table-of-contents)
    - [Paper](#paper)
    - [Prerequisetes](#prerequisetes)
    - [Setup](#setup)
    - [Referenceses](#referenceses)

<!-- /TOC -->

## Paper

The implementation of the beta-vae is inspired by the following paper: [Estimating TOA Reliability With Variational Autoencoders](https://ieeexplore.ieee.org/document/9503384)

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

## Referenceses
- https://lilianweng.github.io/posts/2018-08-12-vae/
- https://www.codecademy.com/article/variational-autoencoder-tutorial-vaes-explained
- https://pyimagesearch.com/2023/10/02/a-deep-dive-into-variational-autoencoders-with-pytorch/
- https://www.codecademy.com/article/variational-autoencoder-tutorial-vaes-explained