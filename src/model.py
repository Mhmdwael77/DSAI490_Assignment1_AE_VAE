"""Model definitions for Autoencoder (AE) and Variational Autoencoder (VAE)."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras import Model, layers


def _conv_encoder_backbone(inputs: tf.Tensor) -> tf.Tensor:
    """Shared convolutional feature extractor used by AE and VAE encoders."""
    x = layers.Conv2D(32, kernel_size=3, strides=2, padding="same", activation="relu")(inputs)
    x = layers.Conv2D(64, kernel_size=3, strides=2, padding="same", activation="relu")(x)
    x = layers.Conv2D(128, kernel_size=3, strides=2, padding="same", activation="relu")(x)
    return x


def build_autoencoder(
    input_shape: Tuple[int, int, int] = (64, 64, 3),
    latent_dim: int = 128,
) -> Tuple[Model, Model, Model]:
    """Build a convolutional Autoencoder and return (autoencoder, encoder, decoder)."""
    encoder_inputs = layers.Input(shape=input_shape, name="ae_encoder_input")
    x = _conv_encoder_backbone(encoder_inputs)
    shape_before_flatten = tf.keras.backend.int_shape(x)[1:]

    x = layers.Flatten()(x)
    latent_vector = layers.Dense(latent_dim, name="ae_latent_vector")(x)
    encoder = Model(encoder_inputs, latent_vector, name="ae_encoder")

    decoder_inputs = layers.Input(shape=(latent_dim,), name="ae_decoder_input")
    x = layers.Dense(np.prod(shape_before_flatten), activation="relu")(decoder_inputs)
    x = layers.Reshape(shape_before_flatten)(x)
    x = layers.Conv2DTranspose(128, kernel_size=3, strides=2, padding="same", activation="relu")(x)
    x = layers.Conv2DTranspose(64, kernel_size=3, strides=2, padding="same", activation="relu")(x)
    x = layers.Conv2DTranspose(32, kernel_size=3, strides=2, padding="same", activation="relu")(x)
    decoder_outputs = layers.Conv2D(
        input_shape[-1], kernel_size=3, padding="same", activation="sigmoid", name="ae_reconstruction"
    )(x)
    decoder = Model(decoder_inputs, decoder_outputs, name="ae_decoder")

    autoencoder_outputs = decoder(encoder(encoder_inputs))
    autoencoder = Model(encoder_inputs, autoencoder_outputs, name="autoencoder")
    return autoencoder, encoder, decoder


class Sampling(layers.Layer):
    """Sampling layer that applies the reparameterization trick."""

    def call(self, inputs: Tuple[tf.Tensor, tf.Tensor]) -> tf.Tensor:
        z_mean, z_log_var = inputs
        epsilon = tf.random.normal(shape=tf.shape(z_mean))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


def build_vae_encoder(
    input_shape: Tuple[int, int, int] = (64, 64, 3),
    latent_dim: int = 64,
) -> Model:
    """Build the VAE encoder that outputs z_mean, z_log_var, and sampled z."""
    encoder_inputs = layers.Input(shape=input_shape, name="vae_encoder_input")
    x = _conv_encoder_backbone(encoder_inputs)
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)

    z_mean = layers.Dense(latent_dim, name="z_mean")(x)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
    # Reparameterization keeps training differentiable.
    z = Sampling(name="z")([z_mean, z_log_var])

    return Model(encoder_inputs, [z_mean, z_log_var, z], name="vae_encoder")


def build_vae_decoder(
    latent_dim: int = 64,
    output_shape: Tuple[int, int, int] = (64, 64, 3),
) -> Model:
    """Build the VAE decoder that maps latent vectors back to images."""
    decoder_inputs = layers.Input(shape=(latent_dim,), name="vae_decoder_input")
    x = layers.Dense(8 * 8 * 128, activation="relu")(decoder_inputs)
    x = layers.Reshape((8, 8, 128))(x)
    x = layers.Conv2DTranspose(128, kernel_size=3, strides=2, padding="same", activation="relu")(x)
    x = layers.Conv2DTranspose(64, kernel_size=3, strides=2, padding="same", activation="relu")(x)
    x = layers.Conv2DTranspose(32, kernel_size=3, strides=2, padding="same", activation="relu")(x)
    decoder_outputs = layers.Conv2D(
        output_shape[-1], kernel_size=3, padding="same", activation="sigmoid", name="vae_reconstruction"
    )(x)

    return Model(decoder_inputs, decoder_outputs, name="vae_decoder")


class VAE(Model):
    """Custom Keras model with explicit reconstruction + KL divergence losses."""

    def __init__(self, encoder: Model, decoder: Model, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder

        self.total_loss_tracker = tf.keras.metrics.Mean(name="total_loss")
        self.reconstruction_loss_tracker = tf.keras.metrics.Mean(name="reconstruction_loss")
        self.kl_loss_tracker = tf.keras.metrics.Mean(name="kl_loss")

    @property
    def metrics(self):
        return [
            self.total_loss_tracker,
            self.reconstruction_loss_tracker,
            self.kl_loss_tracker,
        ]

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        z_mean, _z_log_var, z = self.encoder(inputs, training=training)
        if training:
            return self.decoder(z, training=training)
        # For stable inference and visualization, decode z_mean directly.
        return self.decoder(z_mean, training=training)

    @staticmethod
    def _compute_losses(
        inputs: tf.Tensor,
        reconstruction: tf.Tensor,
        z_mean: tf.Tensor,
        z_log_var: tf.Tensor,
    ) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        reconstruction_error = tf.keras.losses.binary_crossentropy(inputs, reconstruction)
        reconstruction_loss = tf.reduce_mean(tf.reduce_sum(reconstruction_error, axis=(1, 2)))

        kl_term = 1.0 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var)
        kl_loss = -0.5 * tf.reduce_mean(tf.reduce_sum(kl_term, axis=1))

        total_loss = reconstruction_loss + kl_loss
        return total_loss, reconstruction_loss, kl_loss

    def train_step(self, data):
        inputs = data[0] if isinstance(data, tuple) else data

        with tf.GradientTape() as tape:
            z_mean, z_log_var, z = self.encoder(inputs, training=True)
            reconstruction = self.decoder(z, training=True)
            total_loss, reconstruction_loss, kl_loss = self._compute_losses(
                inputs, reconstruction, z_mean, z_log_var
            )

        gradients = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_weights))

        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)

        return {
            "total_loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.reconstruction_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }

    def test_step(self, data):
        inputs = data[0] if isinstance(data, tuple) else data

        z_mean, z_log_var, z = self.encoder(inputs, training=False)
        reconstruction = self.decoder(z, training=False)
        total_loss, reconstruction_loss, kl_loss = self._compute_losses(
            inputs, reconstruction, z_mean, z_log_var
        )

        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)

        return {
            "total_loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.reconstruction_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }


def build_vae(
    input_shape: Tuple[int, int, int] = (64, 64, 3),
    latent_dim: int = 64,
) -> Tuple[VAE, Model, Model]:
    """Build VAE model and return (vae, encoder, decoder)."""
    encoder = build_vae_encoder(input_shape=input_shape, latent_dim=latent_dim)
    decoder = build_vae_decoder(latent_dim=latent_dim, output_shape=input_shape)
    vae = VAE(encoder=encoder, decoder=decoder, name="vae")
    return vae, encoder, decoder


def compile_autoencoder(autoencoder: Model, learning_rate: float = 1e-3) -> None:
    """Compile AE with optimizer and reconstruction loss."""
    autoencoder.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.MeanSquaredError(name="mse")],
    )


def compile_vae(vae: VAE, learning_rate: float = 1e-3) -> None:
    """Compile VAE with optimizer; losses are computed in train_step/test_step."""
    vae.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate))
