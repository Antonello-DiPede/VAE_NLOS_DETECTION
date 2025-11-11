# AI/ML Methods for UE Positioning in 5G O-RAN Framework

Research and development project on AI/ML-based localization in 5G Open RAN (O-RAN) systems. The work focuses on User Equipment (UE) positioning using data-driven models that exploit Channel State Information (CSI) collected from 5G gNBs and processed by the Near Real-Time RIC.
The project implements a Variational Autoencoder (VAE)-based anomaly detection model for Non-Line-of-Sight (NLOS) mitigation in Ultra-Wideband (UWB) localization systems. The VAE learns LOS signal patterns and identifies NLOS anomalies, which are then integrated into a Time-of-Flight Extended Kalman Filter (TOF-EKF) for adaptive bias correction and variance estimation.
The approach achieves 85% NLOS detection accuracy and improves tracking precision by ~25%, demonstrating robust generalization across real-world environments.

Developed within the GEO-5G Testbed at EURECOM, as part of the Digital Security & Wireless Communication research program.

## Prerequisetes

- Python 3.13.1 because scikit-image doesn't work on Python 3.14 version.

## Dataset

## Install dependencies 

- pip install requirements.txt
- pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu