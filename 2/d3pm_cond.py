# d3pm_cond.py
import os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
from models import ConditionalD3PM
from scheduler import MaskSchedulerD3PM
from utils import seed_everything, compute_fid

NUM_LEVELS = 256
MASK_TOKEN = 256

def int_from_tensor(x_float):
    return (x_float.clamp(0,1) * 255.0).round().long()

def tensor_from_int(x_int):
    x_int = x_int.long()
    mask = (x_int == MASK_TOKEN)
    out = x_int.float() / 255.0
    out[mask] = 1.0
    return out.unsqueeze(1).float()

def train(model, train_loader, test_loader, run_name, learning_rate, epochs, batch_size, device,
          num_steps=200, schedule="cosine", report_every=200):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=learning_rate)
    sched = MaskSchedulerD3PM(num_timesteps=num_steps, mask_type=schedule)
    mask_probs = sched.mask_probs.to(device)
    loss_fn = torch.nn.CrossEntropyLoss(reduction='none')

    for epoch in range(epochs):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        running_loss = 0.0
        it = 0
        for imgs, labels in pbar:
            imgs = imgs.to(device)
            labels = labels.to(device)
            B = imgs.size(0)
            x0 = int_from_tensor(imgs).squeeze(1).to(device)
            t = torch.randint(0, num_steps, (B,), device=device, dtype=torch.long)

            x_t = torch.empty_like(x0, device=device)
            mask_list = []
            for i in range(B):
                p = float(mask_probs[t[i]].item())
                mask = (torch.rand_like(x0[i].float(), device=device) < p).long()
                masked = mask * MASK_TOKEN + (1 - mask) * x0[i]
                x_t[i] = masked
                mask_list.append(mask)
            mask_mat = torch.stack(mask_list, dim=0).to(device)

            x_t_in = tensor_from_int(x_t).to(device)
            logits = model(x_t_in, t, labels)   # (B,256,28,28)

            Bc, C, H, W = logits.shape
            logits_flat = logits.permute(0,2,3,1).reshape(-1, C)
            target_flat = x0.view(-1)
            loss_map = loss_fn(logits_flat, target_flat).view(B, H, W)
            denom = mask_mat.float().sum()
            if denom.item() == 0:
                continue
            loss = (loss_map * mask_mat.float()).sum() / denom

            opt.zero_grad()
            loss.backward()
            opt.step()

            running_loss += loss.item()
            it += 1
            if it % 10 == 0:
                pbar.set_postfix({'loss': running_loss / max(1, it)})

        torch.save(model.state_dict(), os.path.join(run_name, f"model_epoch{epoch+1}.pth"))
        print(f"Epoch {epoch+1} avg loss: {running_loss / max(1, it):.6f}")

        # quick FID
        try:
            model.eval()
            gen = sample(model, class_label=None, device=device, num_samples=256, num_steps=num_steps, schedule=schedule)
            real_list = []
            for imgs, _ in test_loader:
                real_list.append(imgs)
                if sum([x.size(0) for x in real_list]) >= 256:
                    break
            real = torch.cat(real_list, dim=0)[:256]
            fid = compute_fid(real, gen)
            print(f"Epoch {epoch+1} FID: {fid}")
            with open(os.path.join(run_name, "fid_log.txt"), "a") as f:
                f.write(f"{epoch+1},{float(fid):.6f}\n")
        except Exception as e:
            print("Skipping FID:", e)

def sample(model, class_label, device, num_samples=16, num_steps=200, schedule="cosine"):
    model.to(device)
    model.eval()
    with torch.no_grad():
        xt = torch.full((num_samples, 28, 28), MASK_TOKEN, dtype=torch.long, device=device)
        for t in reversed(range(num_steps)):
            t_batch = torch.full((num_samples,), t, dtype=torch.long, device=device)
            xt_in = tensor_from_int(xt).to(device)
            if class_label is None:
                labels = torch.randint(0, model.n_classes, (num_samples,), device=device)
            else:
                labels = torch.full((num_samples,), int(class_label), dtype=torch.long, device=device)
            logits = model(xt_in, t_batch, labels)
            probs = F.softmax(logits, dim=1)
            N, C, H, W = probs.shape
            probs_flat = probs.permute(0,2,3,1).reshape(-1, C)
            sampled = torch.multinomial(probs_flat, num_samples=1).squeeze(-1).view(N, H, W)
            xt = sampled
        imgs = (xt.float() / 255.0).unsqueeze(1).clamp(0.0,1.0)
        return imgs.cpu()

def parse_args():
    parser = argparse.ArgumentParser(description="D3PM Conditional Model Template")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--num_steps", type=int, default=1000, help="Number of diffusion steps")
    parser.add_argument("--num_samples", type=int, default=16, help="Number of samples to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "sample"], help="Mode: train or sample")
    # Add any other arguments you want here
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    ### Data Preprocessing Start ### (Do not edit this)
    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    ### Data Preprocessing End ### (Do not edit this)

    model = ConditionalD3PM(num_classes=10)
    model.to(device)

    run_name = f"exps_conditional_d3pm/{args.epochs}ep_{args.batch_size}bs_{args.learning_rate}lr" # Change run name based on your experiments
    os.makedirs(run_name, exist_ok=True)

    if args.mode == "train":
        model.train()
        train(model, train_loader, test_loader, run_name, args.learning_rate, args.epochs, args.batch_size, device)
    elif args.mode == "sample":
        model.load_state_dict(torch.load(f"{run_name}/model.pth"))
        model.eval()
        for class_num in range(10):
            samples = sample(model, class_num, device, args.num_samples, args.num_steps)
            torch.save(samples, f"{run_name}/{class_num}class_{args.num_samples}samples_{args.num_steps}steps.pt")
