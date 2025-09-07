import argparse
import os
from pathlib import Path

import torch
from torch import optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils
from tqdm import tqdm

from models import DDPM


def get_dataloaders(batch_size: int):
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    train_ds = datasets.MNIST(root="./data", train=True, download=True, transform=tfm)
    test_ds = datasets.MNIST(root="./data", train=False, download=True, transform=tfm)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2, drop_last=False),
    )


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = DDPM(timesteps=args.timesteps, beta_schedule=args.beta_schedule).to(device)
    opt = optim.AdamW(model.parameters(), lr=args.lr)

    train_loader, _ = get_dataloaders(args.batch_size)

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    model.train()
    for epoch in range(1, args.epochs + 1):
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for x, _ in pbar:
            x = x.to(device)
            t = torch.randint(0, model.timesteps, (x.size(0),), device=device, dtype=torch.long)
            loss = model.p_losses(x, t)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        torch.save(model.state_dict(), out_dir / "ddpm_mnist.pt")
        with torch.no_grad():
            model.eval()
            samples = model.sample(64, device=device)
            grid = utils.make_grid((samples + 1) / 2, nrow=8)
            utils.save_image(grid, out_dir / f"samples_epoch{epoch}.png")
            model.train()


@torch.no_grad()
def sample(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = DDPM(timesteps=args.timesteps, beta_schedule=args.beta_schedule).to(device)
    state = torch.load(Path(args.out_dir) / "ddpm_mnist.pt", map_location=device)
    model.load_state_dict(state); model.eval()
    imgs = model.sample(args.num_samples, device=device)
    grid = utils.make_grid((imgs + 1) / 2, nrow=int(args.num_samples ** 0.5))
    utils.save_image(grid, Path(args.out_dir) / "samples.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "sample"], required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--beta_schedule", type=str, default="linear", choices=["linear", "cosine"])
    parser.add_argument("--num_samples", type=int, default=64)
    parser.add_argument("--out_dir", type=str, default="./runs/ddpm_mnist")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    if args.mode == "train": train(args)
    else: sample(args)


if __name__ == "__main__":
    main()

