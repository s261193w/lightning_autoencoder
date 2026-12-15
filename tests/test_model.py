import torch
from torch import nn

from lightning_autoencoder.model import LitAutoEncoder


def test_encoder_output_dimension() -> None:
    encoder = nn.Sequential(nn.Linear(28 * 28, 64), nn.ReLU(), nn.Linear(64, 3))
    decoder = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 28 * 28))
    model = LitAutoEncoder(encoder, decoder)
    dummy_input = torch.randn(4, 28 * 28)

    output = model.encoder(dummy_input)

    assert output.shape == (4, 3)


def test_decoder_output_dimension() -> None:
    encoder = nn.Sequential(nn.Linear(28 * 28, 64), nn.ReLU(), nn.Linear(64, 3))
    decoder = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 28 * 28))
    model = LitAutoEncoder(encoder, decoder)
    dummy_latent = torch.randn(4, 3)

    output = model.decoder(dummy_latent)

    assert output.shape == (4, 28 * 28)