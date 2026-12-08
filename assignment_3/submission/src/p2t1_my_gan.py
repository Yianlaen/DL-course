import argparse
import csv
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST


ROOT = Path(__file__).resolve().parents[1]


class Generator(nn.Module):
    def __init__(self, latent_dim=100):
        super().__init__()
        self.latent_dim = latent_dim
        layers = [nn.Linear(latent_dim, 128), nn.LeakyReLU(0.2)]
        for inputs, outputs in [(128, 256), (256, 512), (512, 1024)]:
            layers.extend([nn.Linear(inputs, outputs), nn.BatchNorm1d(outputs), nn.LeakyReLU(0.2)])
        layers.extend([nn.Linear(1024, 28 * 28), nn.Tanh()])
        self.layers = nn.Sequential(*layers)

    def forward(self, z):
        return self.layers(z).reshape(-1, 1, 28, 28)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(), nn.Linear(28 * 28, 512), nn.LeakyReLU(0.2),
            nn.Linear(512, 256), nn.LeakyReLU(0.2), nn.Linear(256, 1),
        )

    def forward(self, img):
        return self.layers(img).flatten()


def save_generator(generator, folder, stage, step):
    torch.save({"step": step, "latent_dim": generator.latent_dim, "weights": generator.state_dict()},
               folder / f"generator_{stage}.pt")


def load_generator(run_name, model_class, stage):
    path = ROOT / "checkpoints" / run_name / f"generator_{stage}.pt"
    snapshot = torch.load(path, map_location="cpu", weights_only=True)
    model = model_class(snapshot["latent_dim"])
    model.load_state_dict(snapshot["weights"])
    return model.eval(), snapshot["step"]


def train(dataloader, discriminator, generator, optimizer_G, optimizer_D, *, n_epochs=200,
          checkpoint_dir=ROOT / "checkpoints" / "p2t1_gan", save_epochs=(), resume_state=None):
    device = next(generator.parameters()).device
    bce = nn.BCEWithLogitsLoss()
    total_steps = n_epochs * len(dataloader)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    history = []
    start_epoch = step = 0
    if resume_state is None:
        save_generator(generator, checkpoint_dir, "start", 0)
    else:
        start_epoch, step = resume_state["epoch"], resume_state["step"]
        if n_epochs <= start_epoch or step != start_epoch * len(dataloader):
            raise ValueError("Resume with the original batch schedule and a later target epoch.")
        generator.load_state_dict(resume_state["generator"])
        discriminator.load_state_dict(resume_state["discriminator"])
        optimizer_G.load_state_dict(resume_state["optimizer_G"])
        optimizer_D.load_state_dict(resume_state["optimizer_D"])
        torch.set_rng_state(resume_state["cpu_rng"])
        if device.type == "cuda" and resume_state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(resume_state["cuda_rng"], device)
    for epoch in range(start_epoch + 1, n_epochs + 1):
        totals = torch.zeros(2, device=device)
        seen = 0
        for real in dataloader:
            real = real.to(device, dtype=torch.float32).div_(127.5).sub_(1)
            z = torch.randn(len(real), generator.latent_dim, device=device)
            fake = generator(z)

            optimizer_D.zero_grad(set_to_none=True)
            real_logits = discriminator(real)
            fake_logits = discriminator(fake.detach())
            loss_D = (bce(real_logits, torch.ones_like(real_logits))
                      + bce(fake_logits, torch.zeros_like(fake_logits))) / 2
            loss_D.backward()
            optimizer_D.step()

            discriminator.requires_grad_(False)
            optimizer_G.zero_grad(set_to_none=True)
            fake_logits = discriminator(fake)
            loss_G = bce(fake_logits, torch.ones_like(fake_logits))
            loss_G.backward()
            optimizer_G.step()
            discriminator.requires_grad_(True)

            totals += torch.stack((loss_D.detach(), loss_G.detach())) * len(real)
            seen += len(real)
            step += 1
            if step == total_steps // 2:
                save_generator(generator, checkpoint_dir, "half", step)
        d_loss, g_loss = (totals / seen).tolist()
        history.append((epoch, d_loss, g_loss))
        if epoch in save_epochs:
            save_generator(generator, checkpoint_dir, f"epoch{epoch}", step)
        print(f"Epoch {epoch:3d}/{n_epochs}  D loss {d_loss:.4f}  G loss {g_loss:.4f}", flush=True)
    save_generator(generator, checkpoint_dir, "final", step)
    torch.save({"epoch": n_epochs, "step": step, "generator": generator.state_dict(),
                "discriminator": discriminator.state_dict(), "optimizer_G": optimizer_G.state_dict(),
                "optimizer_D": optimizer_D.state_dict(), "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None},
               checkpoint_dir / "training_final.pt")
    return history


def main(generator_class=Generator, run_name="p2t1_gan", discriminator_class=Discriminator):
    parser = argparse.ArgumentParser(description="Train a GAN on MNIST.")
    parser.add_argument("--n_epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--latent_dim", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_dir", type=Path, default=ROOT / "data" / "mnist")
    parser.add_argument("--run_name", default=run_name, help="Name for checkpoints and loss history")
    parser.add_argument("--resume_run", help="Continue from this run's final checkpoint to --n_epochs")
    parser.add_argument("--save_epochs", type=int, nargs="*", default=[], help="Additional generator snapshots")
    args = parser.parse_args()
    if args.n_epochs < 1 or args.batch_size < 2 or args.latent_dim < 1:
        parser.error("Epochs and latent dimension must be positive and batch size must be at least 2.")
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = MNIST(args.data_dir, train=True, download=True)
    images = dataset.data.unsqueeze(1)
    loader = DataLoader(images, batch_size=args.batch_size, shuffle=True,
                        drop_last=len(images) % args.batch_size == 1)
    generator = Generator(args.latent_dim).to(device)
    discriminator = Discriminator().to(device)
    if generator_class is not Generator or discriminator_class is not Discriminator:
        # Initialize the CNNs without changing the baseline's minibatch shuffle.
        with torch.random.fork_rng(devices=[]):
            if generator_class is not Generator:
                generator = generator_class(args.latent_dim).to(device, memory_format=torch.channels_last)
            if discriminator_class is not Discriminator:
                discriminator = discriminator_class().to(device, memory_format=torch.channels_last)
    optimizer_G = torch.optim.Adam(generator.parameters(), lr=args.lr)
    optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=args.lr)
    state, history = None, []
    if args.resume_run:
        state = torch.load(ROOT / "checkpoints" / args.resume_run / "training_final.pt",
                           map_location="cpu", weights_only=True)
        with (ROOT / "assets" / f"{args.resume_run}_losses.csv").open(newline="") as source:
            rows = csv.DictReader(source)
            history = [(int(r["epoch"]), float(r["discriminator_loss"]), float(r["generator_loss"])) for r in rows]
        if [row[0] for row in history] != list(range(1, state["epoch"] + 1)):
            parser.error("The source loss history does not match the checkpoint epoch.")
    history.extend(train(loader, discriminator, generator, optimizer_G, optimizer_D, n_epochs=args.n_epochs,
                         checkpoint_dir=ROOT / "checkpoints" / args.run_name, save_epochs=args.save_epochs,
                         resume_state=state))
    path = ROOT / "assets" / f"{args.run_name}_losses.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["epoch", "discriminator_loss", "generator_loss"])
        writer.writerows(history)


if __name__ == "__main__":
    main()
