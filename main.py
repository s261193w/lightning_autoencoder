import os

import lightning as L
import torch
from torch import nn, utils
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor

from lightning_autoencoder.model import LitAutoEncoder

if __name__ == "__main__":

    encoder = nn.Sequential(nn.Linear(28 * 28, 64), nn.ReLU(), nn.Linear(64, 3))
    decoder = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 28 * 28))

    autoencoder = LitAutoEncoder(encoder, decoder)

    dataset = MNIST(os.getcwd(), download=True, transform=ToTensor())
    train_loader = utils.data.DataLoader(dataset)


    trainer = L.Trainer(limit_train_batches=100, max_epochs=1)
    trainer.fit(model=autoencoder, train_dataloaders=train_loader)

    checkpoint = "./lightning_logs/version_0/checkpoints/epoch=0-step=100.ckpt"
    if os.path.exists(checkpoint):
        autoencoder = LitAutoEncoder.load_from_checkpoint(
            checkpoint, encoder=encoder, decoder=decoder
        )
        print(f"Loaded checkpoint from {checkpoint}")
    else:
        print("No checkpoint found, using trained model directly")


    trained_encoder = autoencoder.encoder
    trained_encoder.eval()

    fake_image_batch = torch.rand(4, 28 * 28, device=autoencoder.device)
    embeddings = trained_encoder(fake_image_batch)
    print("⚡" * 20, "\nPredictions (4 image embeddings):\n", embeddings, "\n", "⚡" * 20)