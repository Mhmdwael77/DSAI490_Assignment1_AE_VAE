"""Basic model construction tests for AE and VAE."""

import tensorflow as tf

from src.model import build_autoencoder, build_vae, compile_vae


def test_autoencoder_output_shape_matches_input():
    autoencoder, encoder, _decoder = build_autoencoder(input_shape=(64, 64, 3), latent_dim=16)

    x = tf.random.uniform((2, 64, 64, 3))
    reconstructed = autoencoder(x)
    latent = encoder(x)

    assert reconstructed.shape == x.shape
    assert latent.shape == (2, 16)


def test_vae_output_shape_matches_input():
    vae, encoder, _decoder = build_vae(input_shape=(64, 64, 3), latent_dim=8)
    compile_vae(vae)

    x = tf.random.uniform((2, 64, 64, 3))
    reconstructed = vae(x, training=False)
    z_mean, z_log_var, z = encoder(x, training=False)

    assert reconstructed.shape == x.shape
    assert z_mean.shape == (2, 8)
    assert z_log_var.shape == (2, 8)
    assert z.shape == (2, 8)
