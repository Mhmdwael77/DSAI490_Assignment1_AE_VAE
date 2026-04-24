"""Basic tests for Medical MNIST data loading utilities."""

import numpy as np
import tensorflow as tf

from src.data_processing import load_medical_mnist_dataset


def test_load_dataset_image_shape_and_range(tmp_path):
    class_dir = tmp_path / "AbdomenCT"
    class_dir.mkdir(parents=True, exist_ok=True)

    image = np.random.randint(0, 256, size=(80, 80, 3), dtype=np.uint8)
    tf.keras.utils.save_img(class_dir / "sample.png", image)

    dataset, class_names = load_medical_mnist_dataset(
        dataset_root=str(tmp_path),
        image_size=(64, 64),
        batch_size=1,
        shuffle=False,
        label_mode="int",
    )

    batch_images, _batch_labels = next(iter(dataset))

    assert batch_images.shape[1:] == (64, 64, 3)
    assert float(tf.reduce_min(batch_images).numpy()) >= 0.0
    assert float(tf.reduce_max(batch_images).numpy()) <= 1.0
    assert class_names == ["AbdomenCT"]
