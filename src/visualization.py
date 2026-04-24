"""Visualization helpers for AE/VAE experiments."""

from __future__ import annotations

from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
import tensorflow as tf


def _split_images_and_labels(batch):
    if isinstance(batch, tuple):
        return batch[0], batch[1]
    return batch, None


def plot_original_vs_reconstructed(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
    num_images: int = 8,
    figsize: Tuple[int, int] = (16, 4),
) -> None:
    """Plot original images against model reconstructions."""
    batch = next(iter(dataset))
    images, _ = _split_images_and_labels(batch)
    images = images[:num_images]
    reconstructed = model.predict(images, verbose=0)

    fig, axes = plt.subplots(2, num_images, figsize=figsize)
    for i in range(num_images):
        axes[0, i].imshow(np.clip(images[i], 0.0, 1.0))
        axes[0, i].set_title("Original")
        axes[0, i].axis("off")

        axes[1, i].imshow(np.clip(reconstructed[i], 0.0, 1.0))
        axes[1, i].set_title("Reconstructed")
        axes[1, i].axis("off")

    plt.tight_layout()
    plt.show()


def collect_latent_embeddings(
    encoder: tf.keras.Model,
    dataset: tf.data.Dataset,
    max_points: int = 2000,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Collect latent vectors (and labels when available) from a dataset."""
    embeddings: list[np.ndarray] = []
    labels_accumulator: list[np.ndarray] = []
    total = 0

    for batch in dataset:
        images, labels = _split_images_and_labels(batch)
        encoded = encoder(images, training=False)

        if isinstance(encoded, (list, tuple)):
            # For VAE encoders, use z_mean for cleaner latent space plotting.
            latent = encoded[0]
        else:
            latent = encoded

        latent_np = latent.numpy()
        if latent_np.ndim > 2:
            latent_np = latent_np.reshape(latent_np.shape[0], -1)

        embeddings.append(latent_np)
        if labels is not None:
            labels_accumulator.append(labels.numpy())

        total += latent_np.shape[0]
        if total >= max_points:
            break

    if not embeddings:
        raise ValueError("Dataset is empty; cannot collect latent embeddings.")

    X = np.concatenate(embeddings, axis=0)[:max_points]
    y = None
    if labels_accumulator:
        y = np.concatenate(labels_accumulator, axis=0)[:max_points]
    return X, y


def plot_latent_space(
    encoder: tf.keras.Model,
    dataset: tf.data.Dataset,
    max_points: int = 2000,
    method: str = "pca",
    figsize: Tuple[int, int] = (8, 6),
) -> None:
    """Project latent vectors to 2D and plot them."""
    X, y = collect_latent_embeddings(encoder=encoder, dataset=dataset, max_points=max_points)

    if X.shape[1] > 2:
        if method.lower() == "pca":
            X_2d = PCA(n_components=2, random_state=42).fit_transform(X)
        else:
            raise ValueError("Unsupported method. Use 'pca' for deterministic plotting.")
    else:
        X_2d = X

    plt.figure(figsize=figsize)
    if y is None:
        plt.scatter(X_2d[:, 0], X_2d[:, 1], s=8, alpha=0.7)
    else:
        scatter = plt.scatter(X_2d[:, 0], X_2d[:, 1], c=y, s=8, alpha=0.75, cmap="tab20")
        plt.colorbar(scatter, label="Class")

    plt.title("Latent Space Projection")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.tight_layout()
    plt.show()


def plot_generated_samples(
    decoder: tf.keras.Model,
    latent_dim: int,
    num_samples: int = 10,
    scale: float = 1.0,
    figsize: Tuple[int, int] = (15, 2),
) -> None:
    """Sample latent vectors and generate new images with a trained VAE decoder."""
    latent_points = np.random.normal(size=(num_samples, latent_dim)) * scale
    generated = decoder.predict(latent_points, verbose=0)

    fig, axes = plt.subplots(1, num_samples, figsize=figsize)
    for i in range(num_samples):
        image = np.clip(generated[i], 0.0, 1.0)
        if image.shape[-1] == 1:
            axes[i].imshow(image.squeeze(), cmap="gray")
        else:
            axes[i].imshow(image)
        axes[i].axis("off")
        axes[i].set_title(f"{i + 1}")

    plt.tight_layout()
    plt.show()


def plot_denoising_results(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
    noise_stddev: float = 0.2,
    num_images: int = 6,
    figsize: Tuple[int, int] = (14, 6),
) -> None:
    """Visualize original, noisy, and denoised outputs for denoising experiments."""
    batch = next(iter(dataset))
    images, _ = _split_images_and_labels(batch)
    images = images[:num_images]

    noisy_images = images + tf.random.normal(tf.shape(images), stddev=noise_stddev)
    noisy_images = tf.clip_by_value(noisy_images, 0.0, 1.0)
    denoised_images = model.predict(noisy_images, verbose=0)

    fig, axes = plt.subplots(3, num_images, figsize=figsize)
    for i in range(num_images):
        axes[0, i].imshow(np.clip(images[i], 0.0, 1.0))
        axes[0, i].set_title("Original")
        axes[0, i].axis("off")

        axes[1, i].imshow(np.clip(noisy_images[i], 0.0, 1.0))
        axes[1, i].set_title("Noisy")
        axes[1, i].axis("off")

        axes[2, i].imshow(np.clip(denoised_images[i], 0.0, 1.0))
        axes[2, i].set_title("Denoised")
        axes[2, i].axis("off")

    plt.tight_layout()
    plt.show()


def plot_loss_curves(history, title: str = "Training and Validation Loss") -> None:
    """Plot loss curves from a Keras History object or a history dictionary."""
    history_dict = history.history if hasattr(history, "history") else history
    if not isinstance(history_dict, dict):
        raise TypeError("history must be a Keras History object or a dict.")

    if not history_dict:
        raise ValueError("History is empty.")

    plt.figure(figsize=(10, 5))
    for metric_name, metric_values in history_dict.items():
        plt.plot(metric_values, label=metric_name)

    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.legend()
    plt.tight_layout()
    plt.show()
