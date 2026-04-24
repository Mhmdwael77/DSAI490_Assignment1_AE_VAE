"""Data loading and preprocessing helpers for Medical MNIST."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import tensorflow as tf

AUTOTUNE = tf.data.AUTOTUNE
DEFAULT_IMAGE_SIZE = (64, 64)
DEFAULT_BATCH_SIZE = 32
DEFAULT_DRIVE_DATA_DIR = "/content/drive/MyDrive/medical-mnist"


def resolve_data_dir(dataset_root: Optional[str] = None) -> Path:
    """Resolve and validate the dataset root path (typically from Google Drive)."""
    data_dir = Path(dataset_root or DEFAULT_DRIVE_DATA_DIR).expanduser()
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Dataset path not found: {data_dir}. "
            "In Colab, mount Google Drive and verify the folder path."
        )
    return data_dir


def list_regions(dataset_root: Optional[str] = None) -> list[str]:
    """Return available anatomical regions/classes as folder names."""
    data_dir = resolve_data_dir(dataset_root)
    return sorted([path.name for path in data_dir.iterdir() if path.is_dir()])


def _normalize_images(images: tf.Tensor) -> tf.Tensor:
    return tf.cast(images, tf.float32) / 255.0


def _normalize_images_and_labels(
    images: tf.Tensor, labels: tf.Tensor
) -> Tuple[tf.Tensor, tf.Tensor]:
    return tf.cast(images, tf.float32) / 255.0, labels


def load_medical_mnist_dataset(
    dataset_root: Optional[str] = None,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    shuffle: bool = True,
    seed: int = 42,
    label_mode: Optional[str] = "int",
) -> Tuple[tf.data.Dataset, list[str]]:
    """
    Load Medical MNIST images from a directory tree using Keras directory loader.

    Expected structure:
      dataset_root/
        class_1/
          image1.png
          ...
        class_2/
          image2.png
          ...
    """
    data_dir = resolve_data_dir(dataset_root)

    labels = "inferred" if label_mode is not None else None
    dataset = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels=labels,
        label_mode=label_mode,
        image_size=image_size,
        batch_size=batch_size,
        shuffle=shuffle,
        seed=seed,
    )

    class_names = list(getattr(dataset, "class_names", []))
    if label_mode is None:
        dataset = dataset.map(_normalize_images, num_parallel_calls=AUTOTUNE)
    else:
        dataset = dataset.map(_normalize_images_and_labels, num_parallel_calls=AUTOTUNE)

    return dataset.prefetch(AUTOTUNE), class_names


def load_region_dataset(
    region_name: str,
    dataset_root: Optional[str] = None,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    shuffle: bool = True,
    seed: int = 42,
) -> tf.data.Dataset:
    """Load a single anatomical region folder with unlabeled images."""
    data_dir = resolve_data_dir(dataset_root)
    region_dir = data_dir / region_name
    if not region_dir.exists():
        raise FileNotFoundError(f"Region directory not found: {region_dir}")

    dataset = tf.keras.utils.image_dataset_from_directory(
        region_dir,
        labels=None,
        label_mode=None,
        image_size=image_size,
        batch_size=batch_size,
        shuffle=shuffle,
        seed=seed,
    )
    dataset = dataset.map(_normalize_images, num_parallel_calls=AUTOTUNE)
    return dataset.prefetch(AUTOTUNE)


def split_dataset_by_batches(
    dataset: tf.data.Dataset,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """
    Split one dataset into train/validation/test splits by batch count.

    This is practical for directory datasets that do not ship with fixed splits.
    """
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1.")
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1.")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be less than 1.")

    cardinality = tf.data.experimental.cardinality(dataset).numpy()
    if cardinality < 0:
        raise ValueError(
            "Dataset cardinality is unknown. Use a finite, materialized dataset for splitting."
        )
    if cardinality < 3:
        raise ValueError("Need at least 3 batches to create train/val/test splits.")

    train_batches = max(1, int(cardinality * train_ratio))
    val_batches = max(1, int(cardinality * val_ratio))
    test_batches = cardinality - train_batches - val_batches

    # Keep at least one batch in each split.
    while test_batches < 1:
        if train_batches > val_batches and train_batches > 1:
            train_batches -= 1
        elif val_batches > 1:
            val_batches -= 1
        else:
            raise ValueError("Unable to create a non-empty test split with current ratios.")
        test_batches = cardinality - train_batches - val_batches

    train_ds = dataset.take(train_batches)
    remaining = dataset.skip(train_batches)
    val_ds = remaining.take(val_batches)
    test_ds = remaining.skip(val_batches)

    return (
        train_ds.prefetch(AUTOTUNE),
        val_ds.prefetch(AUTOTUNE),
        test_ds.prefetch(AUTOTUNE),
    )


def load_train_val_test_from_directory(
    dataset_root: Optional[str] = None,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
    label_mode: Optional[str] = "int",
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, list[str]]:
    """Load full dataset and split into train/validation/test datasets."""
    dataset, class_names = load_medical_mnist_dataset(
        dataset_root=dataset_root,
        image_size=image_size,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
        label_mode=label_mode,
    )
    train_ds, val_ds, test_ds = split_dataset_by_batches(
        dataset,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
    )
    return train_ds, val_ds, test_ds, class_names


def _add_noise(images: tf.Tensor, noise_stddev: float) -> tf.Tensor:
    noisy_images = images + tf.random.normal(tf.shape(images), stddev=noise_stddev)
    return tf.clip_by_value(noisy_images, 0.0, 1.0)


def to_autoencoder_dataset(
    dataset: tf.data.Dataset,
    add_noise: bool = False,
    noise_stddev: float = 0.1,
) -> tf.data.Dataset:
    """
    Convert a dataset to (input, target) pairs for AE/VAE training.

    If add_noise=True, input is noisy and target is clean for denoising experiments.
    """
    element_spec = dataset.element_spec
    has_labels = isinstance(element_spec, tuple)

    if has_labels and add_noise:
        mapper = lambda images, _labels: (_add_noise(images, noise_stddev), images)
    elif has_labels:
        mapper = lambda images, _labels: (images, images)
    elif add_noise:
        mapper = lambda images: (_add_noise(images, noise_stddev), images)
    else:
        mapper = lambda images: (images, images)

    return dataset.map(mapper, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
