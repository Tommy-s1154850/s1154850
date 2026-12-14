"""
評估 DCGAN 的生成結果（蕭竣 s1154850）

GAN 沒有「準確率」，所以先用真實資料訓練一個小 CNN 分類器當裁判，再用它來看生成圖：
1. Inception Score (IS)：圖越清楚、種類越平均，分數越高（最高 10）。
2. 類別分布：生成圖被判成每一類的比例，用來檢查有沒有 mode collapse（只會畫某幾類）。
另外畫出 loss 曲線、訓練過程、latent vector 內插。

用法：python evaluate.py --dataset mnist      （先跑過 train.py）
"""
import argparse, csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.datasets as dset
import torchvision.utils as vutils
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("--dataset", required=True, choices=["mnist", "fashion"])
opt = p.parse_args()

from train import Generator, NZ, load_images  # 用和訓練時一樣的模型與資料處理

torch.manual_seed(0)
out = f"results/{opt.dataset}"
NAMES = [str(i) for i in range(10)] if opt.dataset == "mnist" else \
    ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]


# ---------- 1. 訓練裁判分類器 ----------
def labels_and_test(name):
    cls = dset.MNIST if name == "mnist" else dset.FashionMNIST
    train_y = cls("./data", train=True, download=True).targets
    test = cls("./data", train=False, download=True)
    x = F.interpolate(test.data.float().div(255).unsqueeze(1), size=32, mode="bilinear", antialias=True)
    return train_y, x.clamp(0, 1).sub(0.5).div(0.5), test.targets


clf = nn.Sequential(
    nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(128 * 16, 128), nn.ReLU(), nn.Linear(128, 10))

x_train = load_images(opt.dataset)
y_train, x_test, y_test = labels_and_test(opt.dataset)
optim = torch.optim.Adam(clf.parameters(), 1e-3)
for epoch in range(3):
    for idx in torch.randperm(len(x_train)).split(128):
        loss = F.cross_entropy(clf(x_train[idx]), y_train[idx])
        optim.zero_grad()
        loss.backward()
        optim.step()
clf.eval()


@torch.no_grad()
def predict(x):
    return torch.cat([F.softmax(clf(b), 1) for b in x.split(1000)])


acc = (predict(x_test).argmax(1) == y_test).float().mean().item()
print(f"classifier test accuracy: {acc:.4f}")


# ---------- 2. Inception Score 與類別分布 ----------
def inception_score(probs):
    py = probs.mean(0, keepdim=True)
    kl = (probs * (torch.log(probs + 1e-12) - torch.log(py + 1e-12))).sum(1)
    return kl.mean().exp().item()


G = Generator()
G.load_state_dict(torch.load(f"{out}/generator.pth", map_location="cpu"))
G.eval()
with torch.no_grad():
    fake = torch.cat([G(torch.randn(1000, NZ, 1, 1)) for _ in range(10)])  # 生成 10000 張

p_fake, p_real = predict(fake), predict(x_test)
is_fake, is_real = inception_score(p_fake), inception_score(p_real)
frac = torch.bincount(p_fake.argmax(1), minlength=10).float() / len(fake)
print(f"IS  generated: {is_fake:.2f}   real test set: {is_real:.2f}")

with open(f"{out}/score.txt", "w") as f:
    f.write(f"classifier_test_accuracy {acc:.4f}\nIS_generated {is_fake:.2f}\nIS_real {is_real:.2f}\n")
    for n, v in zip(NAMES, frac):
        f.write(f"class_{n} {v:.3f}\n")

plt.figure(figsize=(7, 3))
plt.bar(NAMES, frac.numpy(), color="#d9480f")
plt.axhline(0.1, color="k", ls="--", lw=0.8)
plt.ylabel("fraction")
plt.title(f"{opt.dataset}: class of 10,000 generated images (dashed = ideal 10%)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(f"{out}/class_distribution.png", dpi=120)


# ---------- 3. loss 曲線 ----------
rows = list(csv.DictReader(open(f"{out}/loss.csv")))
steps_per_epoch = sum(r["epoch"] == "1" for r in rows)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
for key, a in [("loss_D", ax[0]), ("loss_G", ax[0]), ("D_x", ax[1]), ("D_G_z", ax[1])]:
    y = torch.tensor([float(r[key]) for r in rows])
    y = F.avg_pool1d(y.view(1, 1, -1), 50, 1).view(-1)  # 50 步移動平均，曲線比較好讀
    a.plot((torch.arange(len(y)) + 50) / steps_per_epoch, y, label=key)
ax[0].set_title("loss")
ax[1].set_title("D output (ideal = 0.5)")
ax[1].axhline(0.5, color="k", ls=":")
for a in ax:
    a.set_xlabel("epoch")
    a.legend()
fig.tight_layout()
fig.savefig(f"{out}/loss_curve.png", dpi=120)


# ---------- 4. 訓練過程：第 1、2、3、5、10 個 epoch ----------
crops = [Image.open(f"{out}/samples/epoch_{e:02d}.png").crop((0, 0, 138, 138)) for e in [1, 2, 3, 5, 10]]
strip = Image.new("RGB", (len(crops) * 148, 138), "white")
for i, c in enumerate(crops):
    strip.paste(c, (i * 148, 0))
strip.resize((strip.width * 2, strip.height * 2), Image.NEAREST).save(f"{out}/progress.png")


# ---------- 5. latent vector 內插：在兩個 z 之間慢慢移動 ----------
z0, z1 = torch.randn(6, NZ), torch.randn(6, NZ)
t = torch.linspace(0, 1, 10).view(1, 10, 1)
z = ((1 - t) * z0.unsqueeze(1) + t * z1.unsqueeze(1)).reshape(-1, NZ, 1, 1)
with torch.no_grad():
    vutils.save_image(F.interpolate(G(z), scale_factor=2), f"{out}/interpolation.png",
                      nrow=10, normalize=True, value_range=(-1, 1), pad_value=1)
print("saved to", out)
