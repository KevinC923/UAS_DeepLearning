# Deep Learning Final Project

This repository contains three deep learning assignments covering **time-series forecasting**, **image dimensionality reduction**, and **conditional image generation**. Each task is provided as a Jupyter Notebook.

## Project Overview

| No. | Notebook | Topic | Main Approach |
|---|---|---|---|
| 1 | `Nomor_1_LSTM_Prediksi_Saham.ipynb` | Stock Price Prediction | LSTM models to predict the next trading day's closing price for Alphabet (GOOGL) and Intel (INTC). |
| 2 | `Nomor_2_Autoencoder_Dimension_Reduction.ipynb` | Image Dimensionality Reduction | Dense and Convolutional Autoencoders to reduce 28×28 images (784 pixels) into 128-dimensional representations. |
| 3 | `Nomor_3_Conditional_GAN_Image_Generation.ipynb` | Conditional Image Generation | A baseline Conditional GAN and an improved model using WGAN-GP and other training modifications to generate images conditioned on class labels. |

## Tasks and Methods

### 1. Stock Price Prediction with LSTM

- **Dataset:** Historical stock data for Alphabet (`GOOGL`) and Intel (`INTC`).
- **Input features:** `Date` and `Close`.
- **Prediction target:** Closing price for the next trading day.
- **Sequence window:** 5 previous trading days.
- **Workflow:** Data preparation, missing-value and duplicate checks, exploratory time-series analysis, detrending, chronological train/validation/test splitting, scaling, LSTM model development, model tuning, and evaluation.
- **Evaluation metrics:** RMSE, MAE, and MAPE.

### 2. Image Dimensionality Reduction with Autoencoders

- **Dataset:** Overhead-MNIST version 2.
- **Classes:** Stadium and Oil Gas Field.
- **Original image size:** 28 × 28 pixels (784 dimensions).
- **Latent representation:** 128 features.
- **Models:** Baseline Dense Autoencoder and Convolutional Autoencoder, followed by hyperparameter tuning.
- **Workflow:** IDX data loading, class selection, image visualization, scaling, data splitting, model training, and reconstruction evaluation.
- **Evaluation:** Reconstruction error and Structural Similarity Index Measure (SSIM).

### 3. Image Generation with Conditional GAN

- **Dataset:** Overhead-MNIST (Noever & Miller Noever, 2021).
- **Classes:** Stadium and Oil Gas Field.
- **Image format:** Grayscale, 28 × 28 pixels.
- **Models:** Baseline Conditional GAN and an improved Conditional GAN.
- **Improvement methods:** Spectral Normalization, larger label embeddings and latent noise dimensions, additional generator capacity, WGAN-GP loss, and multiple discriminator updates (`n_critic`).
- **Evaluation:** Fréchet Inception Distance (FID), where a lower score indicates a closer match between generated and real image distributions.

## Repository Structure

Arrange the files as follows so that the relative paths used in the notebooks work:

```text
.
├── README.md
├── data/
│   ├── GOOGL.csv
│   ├── INTC.csv
│   └── overhead_mnist/
│       ├── train-images-idx3-ubyte
│       ├── train-labels-idx1-ubyte
│       ├── t10k-images-idx3-ubyte
│       └── t10k-labels-idx1-ubyte
├── version2/
│   ├── train/
│   │   ├── stadium/
│   │   └── oil_gas_field/
│   └── test/
│       ├── stadium/
│       └── oil_gas_field/
├── Nomor_1_LSTM_Prediksi_Saham.ipynb
├── Nomor_2_Autoencoder_Dimension_Reduction.ipynb
└── Nomor_3_Conditional_GAN_Image_Generation.ipynb
```

**Dataset notes:**
- The stock CSV files included in the provided project archive are named `GOOGL (1).csv` and `INTC (1).csv`. Rename them to `GOOGL.csv` and `INTC.csv`, then place them in the `data/` directory. The LSTM notebook expects those exact filenames.
- The Autoencoder notebook expects the four MNIST IDX files under `data/overhead_mnist/`.
- The Conditional GAN notebook expects image files (`.jpg` or `.png`) under `version2/train/` and `version2/test/`, separated into the `stadium/` and `oil_gas_field/` folders.
- The Overhead-MNIST image folders and IDX files are not included in the supplied ZIP archive. Obtain and place the required dataset files before running Tasks 2 and 3.

## Requirements

The notebooks use Python and the following main libraries:

- **Common:** `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`
- **Task 1 — LSTM:** `tensorflow`, `statsmodels`, `scipy`
- **Task 2 — Autoencoder:** `tensorflow`, `scikit-image`
- **Task 3 — Conditional GAN:** `torch`, `torchvision`, `scipy`, `tqdm`, `matplotlib`

Install the libraries with:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow statsmodels scipy scikit-image torch torchvision tqdm
```

For PyTorch, choose the installation command suitable for your operating system and CUDA setup from the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

## How to Run

1. Clone or download this repository.
2. Prepare the datasets and folder structure described above.
3. Install the required dependencies.
4. Open the desired notebook in Jupyter Notebook, JupyterLab, or Google Colab.
5. Run the notebook cells in order.

> **Note:** Model training time depends on the hardware, dataset, and training configuration. A GPU is recommended for the Conditional GAN training.

## Explanation Videos

- **Task 1 — LSTM Stock Price Prediction:** [Watch video](https://drive.google.com/file/d/16H8lhnzB2ciitQ-Omvy5uQc-xHOuEb5_/view?usp=sharing)
- **Task 2 — Autoencoder Dimensionality Reduction:** [Watch video](https://drive.google.com/file/d/1LGdwfhCtZ3ywlb3gY5QN5RoQjcwP-t_f/view?usp=sharing)
- **Task 3 — Conditional GAN Image Generation:** [Watch video](https://drive.google.com/file/d/1zLUfltoJrfqwmjrVYy2ZQxagx8yepEeJ/view?usp=sharing)

## References

- Noever, D., & Miller Noever, S. (2021). *Overhead-MNIST*. [Research paper](https://arxiv.org/pdf/2102.04266).
- Goodfellow, I., et al. (2014). *Generative Adversarial Nets*. The foundational GAN paper.

---

This repository was developed as part of a Deep Learning final semester project.
