# DSAI 490 - Assignment 1

## Representation Learning with Autoencoders (AE & VAE)

This repository contains the implementation for **DSAI 490 - Assignment 1**, focused on representation learning using:
- Autoencoder (AE)
- Variational Autoencoder (VAE)

The core implementation is aligned with the final notebook workflow and organized into reusable Python modules for cleaner experimentation and GitHub submission.

## Assignment Overview

This assignment implements AE and VAE models on the Medical MNIST image dataset using TensorFlow/Keras.

Main requirements covered:
- Medical MNIST data loading from Google Drive (no `.npz`/`.csv` pipeline)
- TensorFlow/Keras implementation for AE and VAE
- `tf.data` preprocessing and batching pipeline
- Per-region/class experiments
- Reconstruction visualization
- Latent space visualization
- Sample generation from VAE decoder
- Denoising experiment
- Training/validation loss curves

## Dataset Information

- Dataset: **Medical MNIST**
- Source: Kaggle
- Storage for Colab runtime: Google Drive
- Expected path in Colab:

```text
/content/drive/MyDrive/medical-mnist
```

The dataset is intentionally not committed to GitHub because of size constraints.

## Project Structure

```text
DSAI490_Assignment1_AE_VAE/
|
|-- data/
|   |-- raw/
|   |   `-- README.md
|   `-- processed/
|       `-- README.md
|
|-- models/
|   `-- README.md
|
|-- notebooks/
|   `-- medical_mnist_ae_vae_final.ipynb
|
|-- src/
|   |-- __init__.py
|   |-- data_processing.py
|   |-- model.py
|   |-- train.py
|   `-- visualization.py
|
|-- tests/
|   |-- test_data_processing.py
|   `-- test_model.py
|
|-- report/
|   |-- technical_report.pdf
|   `-- README.md
|
|-- .gitignore
|-- README.md
`-- requirements.txt
```

## Run on Google Colab

1. Open the notebook:
   - `notebooks/medical_mnist_ae_vae_final.ipynb`

2. Mount Google Drive:

```python
from google.colab import drive
drive.mount('/content/drive')
```

3. Set dataset path:

```python
DATA_ROOT = "/content/drive/MyDrive/medical-mnist"
```

4. Install requirements (if needed):

```bash
pip install -r requirements.txt
```

5. Run the AE/VAE training and visualization cells.

## How tf.data Is Used

The data pipeline in `src/data_processing.py` uses `tf.keras.utils.image_dataset_from_directory` and `tf.data` transformations to:
- read images directly from directory structure
- resize to `64x64`
- normalize pixel values to `[0, 1]`
- shuffle and batch data
- prefetch data for efficient GPU/TPU utilization
- create train/validation/test splits from finite datasets

## Autoencoder (AE)

The AE is implemented as a convolutional encoder-decoder network:
- Encoder: strided convolution blocks reduce spatial dimensions and produce a latent vector
- Decoder: transposed convolution blocks reconstruct image tensors
- Output shape matches input shape `(64, 64, 3)`

## Variational Autoencoder (VAE)

The VAE includes:
- encoder outputs: `z_mean`, `z_log_var`
- `Sampling` layer implementing the reparameterization trick
- decoder mapping latent vectors back to image space
- custom training loop loss:
  - reconstruction loss
  - KL divergence loss

## Experiments Included

The codebase supports the required experiments:
- original vs reconstructed image comparison
- latent space visualization
- generated samples from VAE decoder
- denoising visualization
- loss curve plotting

Visualization helpers are in `src/visualization.py`.

## Run Tests

From the project root:

```bash
pytest -q
```

Tests include:
- data loading image-shape check (`64x64x3`)
- AE/VAE build checks and output shape validation

## GitHub Notes

- Do not upload Medical MNIST raw files to GitHub.
- Do not upload large trained model artifacts unless absolutely required.
- `.gitignore` is configured to keep `data/raw/README.md` and `data/processed/README.md` tracked while ignoring raw/processed files.

## Submission Notes

For final submission, ensure:
- notebook runs end-to-end in Colab
- report is present as `report/technical_report.pdf`
- repository is pushed with clean project structure
