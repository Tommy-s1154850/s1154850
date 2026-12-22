# DCGAN Image Generation: MNIST vs Fashion-MNIST

**EEB532 Pattern Recognition — Final Project | Topic 3: Image Generation**
Hsiao Chun (蕭竣, s1154850) | Yuan Ze University

Using the official PyTorch DCGAN example ([pytorch/examples/dcgan](https://github.com/pytorch/examples/tree/main/dcgan)),
I trained **MNIST (handwritten digits)** and **Fashion-MNIST (clothing)** with the same settings and compared how hard each one is to generate.

Demonstration video: https://youtu.be/zMZM2nzZOfE

Slides: https://github.com/Tommy-s1154850/s1154850/tree/main/slides

Full report: https://tommy-s1154850.github.io/s1154850/

![Training progress](results/mnist/progress.png)
![Training progress](results/fashion/progress.png)
<sub>Images generated from the same random vectors z at epochs 1, 2, 3, 5 and 10</sub>

## Files

| File | Description |
|---|---|
| `main.py` | Original PyTorch example (unmodified) |
| `train.py` | My training script (adapted from `main.py`) |
| `evaluate.py` | Evaluates the generated images and draws the figures |
| `results/` | Experiment results |
| `slides/` | Presentation slides |
| `papers/` | Reference papers |

## 1. What is DCGAN?

A GAN has two networks that compete with each other:

- **Generator (G)**: takes a 100-dimensional random vector z (the latent vector) and outputs a fake image.
- **Discriminator (D)**: takes an image and decides whether it is real or a fake made by G.

D tries to tell real from fake, and G tries to fool D. Both improve together, until G can draw realistic images.
**DCGAN** builds both G and D from convolutional layers and adds design rules such as BatchNorm and LeakyReLU, which make GAN training more stable.

## 2. Code overview (train.py)

| Part | What it does |
|---|---|
| `load_images` | Loads the data, resizes images to 32×32 and scales pixels to -1 ~ 1 |
| `Generator` | z → 4×4 → 8×8 → 16×16 → 32×32; each layer doubles the image size |
| `Discriminator` | 32×32 → 16×16 → 8×8 → 4×4 → probability that the image is real |
| Training step (1) | Update D: real images should be 1, fake images should be 0 |
| Training step (2) | Update G: make D classify fake images as 1 |

## My modifications and improvements

Compared with the official `main.py`, I made the following changes:

**1. A lightweight 32×32 model**
I removed one layer from both G and D. One epoch on a CPU now takes about 7 minutes instead of about 20.
All DCGAN design rules are kept (transposed convolution, BatchNorm, ReLU / LeakyReLU, Tanh, weight initialization).

**2. A rewritten training script (`train.py`)**

| Item | Original `main.py` | My `train.py` |
|---|---|---|
| Datasets | No Fashion-MNIST | MNIST and Fashion-MNIST |
| Data loading | Images processed one by one in each batch | Whole dataset loaded into memory once, faster on CPU |
| Random seed | Random unless specified | Fixed, results can be reproduced |
| Training log | Printed on screen only | Loss, D(x) and D(G(z)) of every step saved to `loss.csv` |
| Sample images | The same file overwritten every 100 steps | One image per epoch, so the training progress can be seen |
| Code | About 280 lines | About 130 lines, with comments |

**3. A new evaluation script (`evaluate.py`)**
The original code can only be judged by looking at the images. I added quantitative evaluation:
- A CNN classifier trained on real data acts as a “judge”
- **Inception Score**: measures whether the generated images are clear and varied
- **Class distribution**: detects mode collapse
- **Loss curves**: show training instability
- **Latent vector interpolation**: checks that G learned a continuous space instead of memorizing training images

**4. Dataset comparison**
I trained MNIST and Fashion-MNIST with exactly the same settings to compare how hard it is to generate clothing versus digits.

## 3. Evaluation

A GAN has no “accuracy”, so I first trained a small classifier on real data to act as a “judge”, and then used it to evaluate 10,000 generated images:

- **Inception Score (IS)**: higher when the images are clearer and the classes are more balanced (maximum 10).
- **Class distribution**: the share of generated images assigned to each class; ideally 10% per class.

## 4. Results

| Dataset | IS (generated) | IS (real) | Share reached |
|---|---|---|---|
| MNIST | **7.54** | 9.66 | 78% |
| Fashion-MNIST | **5.71** | 7.74 | 74% |

**Class distribution**

![](results/mnist/class_distribution.png)
![](results/fashion/class_distribution.png)

**Loss and D output (MNIST)**

![](results/mnist/loss_curve.png)

**Latent vector interpolation**: moving slowly between two z vectors makes the generated image change smoothly.

| MNIST | Fashion-MNIST |
|---|---|
| ![](results/mnist/interpolation.png) | ![](results/fashion/interpolation.png) |

## 5. Conclusion

1. **Both datasets trained successfully.** The images take shape by about epoch 3; later epochs mainly improve the details.
2. **Fashion-MNIST is harder.** It reaches a lower share of the real score; clothing prints and thin sandal straps blur more easily.
3. **Uneven classes (mild mode collapse).** Digit 4 is only 5.7% of MNIST samples and sandals only 4.9% of Fashion-MNIST samples, so G draws harder classes less often.
4. **Training is unstable.** D’s output never reaches the ideal 0.5 and keeps oscillating in later epochs. Loss_G rises at the end, but the images do not get worse, so **a GAN should be judged by its images, not by its loss**.
5. **The latent space is continuous.** During interpolation the images change gradually (for example, 3 slowly turns into 4, and 9 passes through 4 to become 6), which shows that G did not just memorize images.

## 6. How to run

```bash
pip install -r requirements.txt

python train.py --dataset mnist        # training (about 70 min on CPU; add --accel for GPU)
python train.py --dataset fashion
python evaluate.py --dataset mnist     # evaluation and figures (about 5 min)
python evaluate.py --dataset fashion
```

The datasets download automatically. Trained models are included in `results/`, so `evaluate.py` can be run directly.

## 7. References

1. Radford et al. *Unsupervised Representation Learning with Deep Convolutional GANs.* ICLR 2016. [arXiv:1511.06434](https://arxiv.org/abs/1511.06434)
2. Goodfellow et al. *Generative Adversarial Nets.* NeurIPS 2014. [arXiv:1406.2661](https://arxiv.org/abs/1406.2661)
3. Salimans et al. *Improved Techniques for Training GANs.* NeurIPS 2016. (Inception Score)
4. Code adapted from [pytorch/examples](https://github.com/pytorch/examples) (BSD-3-Clause). AI tools (Claude) were used to help write the code and documents.
