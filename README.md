# DCGAN 影像生成：MNIST vs Fashion-MNIST

**EEB532 Pattern Recognition — Final Project｜Topic 3: Image Generation**
蕭竣（s1154850）｜元智大學

使用 PyTorch 官方的 DCGAN 範例（[pytorch/examples/dcgan](https://github.com/pytorch/examples/tree/main/dcgan)），
用相同設定分別訓練 **MNIST（手寫數字）** 和 **Fashion-MNIST（衣服）**，比較兩者生成圖片的難度。

Demonstration video: https://youtu.be/zMZM2nzZOfE

![訓練過程](results/mnist/progress.png)
![訓練過程](results/fashion/progress.png)
<sub>同一組隨機向量 z 在第 1、2、3、5、10 個 epoch 生成的圖</sub>

## 檔案

| 檔案 | 說明 |
|---|---|
| `main.py` | PyTorch 官方原始程式（未修改） |
| `train.py` | 我的訓練程式（改寫自 `main.py`） |
| `evaluate.py` | 評估生成結果、畫圖 |
| `results/` | 實驗結果 |
| `papers/` | 參考論文 |

## 1. DCGAN 是什麼

GAN 有兩個網路互相競爭：

- **Generator (G)**：輸入一個 100 維的隨機向量 z（latent vector），輸出一張假圖。
- **Discriminator (D)**：輸入一張圖，判斷它是真圖還是 G 畫的假圖。

D 想分辨真假，G 想騙過 D，兩者一起進步，最後 G 就能畫出像真的圖。
**DCGAN** 把 G 和 D 都改成卷積網路，並加上 BatchNorm、LeakyReLU 等設計，讓 GAN 比較穩定、容易訓練。

## 2. 程式說明（train.py）

| 部分 | 做什麼 |
|---|---|
| `load_images` | 讀入資料，把圖放大成 32×32，像素轉到 -1 ~ 1 |
| `Generator` | z → 4×4 → 8×8 → 16×16 → 32×32，每層把圖放大一倍 |
| `Discriminator` | 32×32 → 16×16 → 8×8 → 4×4 → 輸出「是真圖」的機率 |
| 訓練步驟 (1) | 更新 D：真圖要判成 1、假圖要判成 0 |
| 訓練步驟 (2) | 更新 G：希望 D 把假圖判成 1 |

## 我的修改與改進

和官方的 `main.py` 相比，我做了以下修改：

**1. 模型改成 32×32 輕量版**
G 和 D 各拿掉一層，CPU 上一個 epoch 從約 20 分鐘縮短到約 7 分鐘。
DCGAN 的設計原則（transposed conv、BatchNorm、ReLU / LeakyReLU、Tanh、權重初始化）都保留。

**2. 改寫訓練流程（`train.py`）**

| 項目 | 原版 `main.py` | 我的 `train.py` |
|---|---|---|
| 資料集 | 沒有 Fashion-MNIST | 支援 MNIST 和 Fashion-MNIST |
| 資料載入 | 每個 batch 逐張處理 | 一次讀進記憶體，CPU 上更快 |
| 隨機種子 | 不指定就隨機 | 固定，結果可重現 |
| 訓練紀錄 | 只印在螢幕上 | 每一步的 loss、D(x)、D(G(z)) 存成 `loss.csv` |
| 生成圖 | 每 100 步覆蓋同一張 | 每個 epoch 各存一張，看得到訓練過程 |
| 程式 | 約 280 行 | 約 130 行，附中文註解 |

**3. 新增評估程式（`evaluate.py`）**
原版只能用眼睛看圖，我加入了量化評估：
- 用真實資料訓練 CNN 分類器當「裁判」
- **Inception Score**：判斷生成圖清不清楚、種類夠不夠多
- **類別分布**：偵測 mode collapse
- **Loss 曲線**：分析訓練不穩定
- **Latent vector 內插**：驗證 G 學到的是連續空間，而不是背下訓練圖片

**4. 資料集比較實驗**
用完全相同的設定訓練 MNIST 和 Fashion-MNIST，比較生成衣服和生成數字的難度差異。

## 3. 怎麼評估

GAN 沒有「準確率」可以看，所以我先用真實資料訓練一個小的分類器當「裁判」，再用它評估生成的 10,000 張圖：

- **Inception Score (IS)**：圖越清楚、種類越平均，分數越高（最高 10）。
- **類別分布**：生成圖被判成每一類的比例，理想上每類 10%。

## 4. 結果

| 資料集 | 生成圖的 IS | 真實圖的 IS | 達成比例 |
|---|---|---|---|
| MNIST | **7.54** | 9.66 | 78% |
| Fashion-MNIST | **5.71** | 7.74 | 74% |

**類別分布**

![](results/mnist/class_distribution.png)
![](results/fashion/class_distribution.png)

**Loss 與 D 的輸出（MNIST）**

![](results/mnist/loss_curve.png)

**Latent vector 內插**：在兩個 z 之間慢慢移動，生成圖也平滑地改變。

| MNIST | Fashion-MNIST |
|---|---|
| ![](results/mnist/interpolation.png) | ![](results/fashion/interpolation.png) |

## 5. 結論

1. **兩個資料集都訓練成功**，大約第 3 個 epoch 圖就已經成形，之後主要在修細節。
2. **Fashion-MNIST 比較難**：IS 達成比例較低，衣服的花紋、涼鞋的細帶比較容易糊掉。
3. **類別不平均（輕微 mode collapse）**：MNIST 的「4」只有 5.7%，Fashion-MNIST 的涼鞋只有 4.9%，代表 G 比較少畫比較難的類別。
4. **訓練不穩定**：D 的輸出一直沒有到理想的 0.5，而且後期一直來回震盪；Loss_G 後期反而上升，但圖並沒有變差，所以 **GAN 不能只看 loss，要直接看生成的圖**。
5. **latent space 是連續的**：內插時圖會慢慢變化（例如 3 慢慢變成 4、9 經過 4 變成 6），表示 G 學到的不是死背的圖片。

## 6. 如何執行

```bash
pip install -r requirements.txt

python train.py --dataset mnist        # 訓練（CPU 約 70 分鐘，有 GPU 可加 --accel）
python train.py --dataset fashion
python evaluate.py --dataset mnist     # 評估與畫圖（約 5 分鐘）
python evaluate.py --dataset fashion
```

資料集會自動下載。`results/` 已經附上訓練好的模型，可以直接執行 `evaluate.py`。

## 7. 參考資料

1. Radford et al. *Unsupervised Representation Learning with Deep Convolutional GANs.* ICLR 2016. [arXiv:1511.06434](https://arxiv.org/abs/1511.06434)
2. Goodfellow et al. *Generative Adversarial Nets.* NeurIPS 2014. [arXiv:1406.2661](https://arxiv.org/abs/1406.2661)
3. Salimans et al. *Improved Techniques for Training GANs.* NeurIPS 2016.（Inception Score）
4. 程式改寫自 [pytorch/examples](https://github.com/pytorch/examples)（BSD-3-Clause）。本專題使用 AI 工具（Claude）協助撰寫程式與文件。
