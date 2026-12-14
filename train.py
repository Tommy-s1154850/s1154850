"""
DCGAN 訓練（蕭竣 s1154850）
改寫自 PyTorch 官方範例 pytorch/examples/dcgan/main.py（BSD-3-Clause）。
差別：影像改成 32x32（少一層，CPU 也跑得動）、支援 MNIST / Fashion-MNIST、把訓練過程存下來。

用法：python train.py --dataset mnist      （或 fashion）
"""
import argparse, csv, os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.datasets as dset
import torchvision.utils as vutils

NZ, BATCH, LR = 100, 128, 0.0002     # z 的維度、batch size、學習率（和論文相同）


# ---------- 資料：28x28 放大到 32x32，像素轉到 [-1, 1]（對應 G 最後的 Tanh） ----------
def load_images(name):
    ds = (dset.MNIST if name == "mnist" else dset.FashionMNIST)("./data", train=True, download=True)
    x = ds.data.float().div(255).unsqueeze(1)
    x = F.interpolate(x, size=32, mode="bilinear", antialias=True).clamp(0, 1)
    return x.sub(0.5).div(0.5)


# ---------- 模型 ----------
class Generator(nn.Module):
    # z (100x1x1) -> 4x4 -> 8x8 -> 16x16 -> 32x32，每層尺寸加倍、通道減半
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(
            nn.ConvTranspose2d(NZ, 256, 4, 1, 0, bias=False), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.ConvTranspose2d(64, 1, 4, 2, 1, bias=False), nn.Tanh())

    def forward(self, z):
        return self.main(z)


class Discriminator(nn.Module):
    # 32x32 -> 16x16 -> 8x8 -> 4x4 -> 1 個機率（是真圖的機率）
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1, bias=False), nn.LeakyReLU(0.2, True),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False), nn.BatchNorm2d(128), nn.LeakyReLU(0.2, True),
            nn.Conv2d(128, 256, 4, 2, 1, bias=False), nn.BatchNorm2d(256), nn.LeakyReLU(0.2, True),
            nn.Conv2d(256, 1, 4, 1, 0, bias=False), nn.Sigmoid())

    def forward(self, x):
        return self.main(x).view(-1)


def weights_init(m):  # 論文設定：權重 ~ N(0, 0.02)
    if "Conv" in m.__class__.__name__:
        nn.init.normal_(m.weight, 0.0, 0.02)
    elif "BatchNorm" in m.__class__.__name__:
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["mnist", "fashion"])
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--accel", action="store_true", help="有 GPU 時加上")
    opt = p.parse_args()
    out = f"results/{opt.dataset}"
    os.makedirs(f"{out}/samples", exist_ok=True)
    device = torch.accelerator.current_accelerator() if opt.accel and torch.accelerator.is_available() else "cpu"
    torch.set_num_threads(1)  # 固定用 1 個 CPU 執行緒，結果才能完全重現
    torch.manual_seed(1)      # 固定隨機種子

    images = load_images(opt.dataset)
    G, D = Generator().to(device), Discriminator().to(device)
    G.apply(weights_init)
    D.apply(weights_init)
    bce = nn.BCELoss()
    optG = torch.optim.Adam(G.parameters(), lr=LR, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=LR, betas=(0.5, 0.999))
    fixed_z = torch.randn(64, NZ, 1, 1, device=device)  # 固定的 z，用來看同一個 z 在訓練中怎麼變化
    shuffle = torch.Generator().manual_seed(1)

    log = csv.writer(open(f"{out}/loss.csv", "w", newline=""))
    log.writerow(["epoch", "step", "loss_D", "loss_G", "D_x", "D_G_z"])
    step = 0
    for epoch in range(1, opt.epochs + 1):
        order = torch.randperm(len(images), generator=shuffle)
        for i in range(0, len(images), BATCH):
            real = images[order[i:i + BATCH]].to(device)
            b = len(real)
            ones, zeros = torch.ones(b, device=device), torch.zeros(b, device=device)

            # (1) 更新 D：真圖要判成 1，假圖要判成 0
            D.zero_grad()
            out_real = D(real)
            loss_real = bce(out_real, ones)
            loss_real.backward()
            fake = G(torch.randn(b, NZ, 1, 1, device=device))
            out_fake = D(fake.detach())          # detach：這一步只更新 D，不更新 G
            loss_fake = bce(out_fake, zeros)
            loss_fake.backward()
            loss_D = loss_real + loss_fake
            optD.step()

            # (2) 更新 G：希望 D 把假圖判成 1
            G.zero_grad()
            loss_G = bce(D(fake), ones)
            loss_G.backward()
            optG.step()

            step += 1
            log.writerow([epoch, step, f"{loss_D.item():.4f}", f"{loss_G.item():.4f}",
                          f"{out_real.mean().item():.4f}", f"{out_fake.mean().item():.4f}"])
            if step % 100 == 0:
                print(f"epoch {epoch} step {step}  loss_D {loss_D.item():.3f}  loss_G {loss_G.item():.3f}  "
                      f"D(x) {out_real.mean().item():.3f}  D(G(z)) {out_fake.mean().item():.3f}", flush=True)

        # 每個 epoch 存一張固定 z 的生成圖
        G.eval()
        with torch.no_grad():
            vutils.save_image(G(fixed_z), f"{out}/samples/epoch_{epoch:02d}.png", normalize=True, value_range=(-1, 1))
        G.train()

    torch.save(G.state_dict(), f"{out}/generator.pth")
    print("done ->", out)
