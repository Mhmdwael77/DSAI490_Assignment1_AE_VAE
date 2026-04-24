"""Training utilities for AE and VAE experiments."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import tensorflow as tf

from .data_processing import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_DRIVE_DATA_DIR,
    DEFAULT_IMAGE_SIZE,
    list_regions,
    load_region_dataset,
    split_dataset_by_batches,
    to_autoencoder_dataset,
)
from .model import build_autoencoder, build_vae, compile_autoencoder, compile_vae


def create_early_stopping(
    monitor: str,
    mode: str = "min",
    patience: int = 8,
    restore_best_weights: bool = True,
) -> tf.keras.callbacks.EarlyStopping:
    """Create a standard EarlyStopping callback."""
    return tf.keras.callbacks.EarlyStopping(
        monitor=monitor,
        mode=mode,
        patience=patience,
        restore_best_weights=restore_best_weights,
    )


def prepare_region_datasets(
    region_name: str,
    dataset_root: str = DEFAULT_DRIVE_DATA_DIR,
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """Load and split one region dataset for reconstruction tasks."""
    region_dataset = load_region_dataset(
        region_name=region_name,
        dataset_root=dataset_root,
        image_size=image_size,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
    )

    train_images, val_images, test_images = split_dataset_by_batches(
        region_dataset,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
    )

    train_ds = to_autoencoder_dataset(train_images)
    val_ds = to_autoencoder_dataset(val_images)
    test_ds = to_autoencoder_dataset(test_images)

    return train_ds, val_ds, test_ds


def train_autoencoder(
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    test_ds: tf.data.Dataset,
    input_shape: tuple[int, int, int] = (64, 64, 3),
    latent_dim: int = 128,
    learning_rate: float = 1e-3,
    epochs: int = 30,
    patience: int = 8,
    verbose: int = 1,
) -> Dict[str, Any]:
    """Build, compile, and train an Autoencoder."""
    autoencoder, encoder, decoder = build_autoencoder(
        input_shape=input_shape,
        latent_dim=latent_dim,
    )
    compile_autoencoder(autoencoder, learning_rate=learning_rate)

    callbacks = [create_early_stopping(monitor="val_loss", mode="min", patience=patience)]
    history = autoencoder.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=verbose,
    )

    test_metrics = autoencoder.evaluate(test_ds, verbose=0, return_dict=True)
    return {
        "model": autoencoder,
        "encoder": encoder,
        "decoder": decoder,
        "history": history,
        "test_metrics": test_metrics,
    }


def train_vae(
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    test_ds: tf.data.Dataset,
    input_shape: tuple[int, int, int] = (64, 64, 3),
    latent_dim: int = 64,
    learning_rate: float = 1e-3,
    epochs: int = 30,
    patience: int = 8,
    verbose: int = 1,
) -> Dict[str, Any]:
    """Build, compile, and train a Variational Autoencoder."""
    vae, encoder, decoder = build_vae(input_shape=input_shape, latent_dim=latent_dim)
    compile_vae(vae, learning_rate=learning_rate)

    callbacks = [
        create_early_stopping(
            monitor="val_total_loss",
            mode="min",  # Required for val_total_loss monitoring.
            patience=patience,
        )
    ]
    history = vae.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=verbose,
    )

    test_metrics = vae.evaluate(test_ds, verbose=0, return_dict=True)
    return {
        "model": vae,
        "encoder": encoder,
        "decoder": decoder,
        "history": history,
        "test_metrics": test_metrics,
    }


def run_region_experiment(
    region_name: str,
    dataset_root: str = DEFAULT_DRIVE_DATA_DIR,
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    ae_latent_dim: int = 128,
    vae_latent_dim: int = 64,
    learning_rate: float = 1e-3,
    epochs: int = 30,
    patience: int = 8,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
    run_ae: bool = True,
    run_vae: bool = True,
    verbose: int = 1,
) -> Dict[str, Any]:
    """
    Run AE and/or VAE training for a single anatomical region.

    This function is intended as the first experiment entry point before scaling
    to all regions.
    """
    train_ds, val_ds, test_ds = prepare_region_datasets(
        region_name=region_name,
        dataset_root=dataset_root,
        image_size=image_size,
        batch_size=batch_size,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )

    input_shape = (image_size[0], image_size[1], 3)
    results: Dict[str, Any] = {"region": region_name}

    if run_ae:
        results["ae"] = train_autoencoder(
            train_ds=train_ds,
            val_ds=val_ds,
            test_ds=test_ds,
            input_shape=input_shape,
            latent_dim=ae_latent_dim,
            learning_rate=learning_rate,
            epochs=epochs,
            patience=patience,
            verbose=verbose,
        )

    if run_vae:
        results["vae"] = train_vae(
            train_ds=train_ds,
            val_ds=val_ds,
            test_ds=test_ds,
            input_shape=input_shape,
            latent_dim=vae_latent_dim,
            learning_rate=learning_rate,
            epochs=epochs,
            patience=patience,
            verbose=verbose,
        )

    return results


def run_all_region_experiments(
    dataset_root: str = DEFAULT_DRIVE_DATA_DIR,
    region_names: Optional[Sequence[str]] = None,
    limit_regions: Optional[int] = None,
    **region_kwargs: Any,
) -> Dict[str, Dict[str, Any]]:
    """Run experiments for all regions (or a provided subset)."""
    selected_regions = list(region_names) if region_names is not None else list_regions(dataset_root)
    if limit_regions is not None:
        selected_regions = selected_regions[:limit_regions]

    outputs: Dict[str, Dict[str, Any]] = {}
    for region_name in selected_regions:
        outputs[region_name] = run_region_experiment(
            region_name=region_name,
            dataset_root=dataset_root,
            **region_kwargs,
        )
    return outputs
