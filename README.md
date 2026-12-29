# URRN: Unified Restoration-Recognition Network for Vehicle Re-Identification

PyTorch code for the core components of URRN. A Diffusion Transformer (DiT) block
restores a low-resolution vehicle image, and a Swin-Base backbone extracts identity
features from the restored image. Both parts are trained jointly.

This repository contains the method, the loss functions and the re-ranking code.
Training scripts, trained weights and experimental results are not included.

## Datasets

The implementation supports both datasets:

- **VeRi-776**
- **VeRi-Wild**

The same model, losses and re-ranking code apply to either one. Only `num_classes`
changes: set it to the number of vehicle identities in your training split (576 for the
standard VeRi-776 split). The datasets are not distributed here; please request them
from their original authors.

## Contents

| File | Description |
|---|---|
| `urrn/model.py` | DiT restoration, structural skip connection, Swin-Base backbone, GeM pooling, BNNeck, global branch and three stripe branches |
| `urrn/losses.py` | ArcMargin head, label-smoothed cross-entropy, triplet loss, restoration MSE and the total loss |
| `urrn/re_ranking.py` | Flip test-time augmentation and k-reciprocal re-ranking |

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Inputs are 64×64 low-resolution images and 224×224 high-resolution targets,
normalized the same way.

**Training step**

```python
from urrn import URRN, URRNLoss

num_classes = 576  # identities in the training split
model = URRN(num_classes).train()
criterion = URRNLoss(num_classes)

outputs = model(lr_images, labels)            # lr_images: (B, 3, 64, 64)
loss = criterion(outputs, hr_images, labels)  # hr_images: (B, 3, 224, 224)
loss.backward()
```

Each batch needs several images per identity for the triplet loss, for example
8 identities × 4 images.

**Inference and re-ranking**

```python
from urrn import extract_tta_features, re_ranking

query_feats = extract_tta_features(model, query_images)
gallery_feats = extract_tta_features(model, gallery_images)
dist = re_ranking(query_feats, gallery_feats, k1=20, k2=6, lambda_value=0.3)
ranking = dist.argsort(axis=1)  # best match first
```

Re-ranking holds a full (query + gallery)² distance matrix in memory.

## Loss

```
L = L_arc(global + local) + 1.5 · L_triplet(global + local) + 0.1 · L_mse
```

ArcMargin uses `s = 30` and `m = 0.35`, the triplet margin is `0.3`, and label
smoothing is `0.1`.

## Acknowledgements

The backbone comes from [timm](https://github.com/huggingface/pytorch-image-models).
Re-ranking follows Zhong et al., *Re-ranking Person Re-identification with k-reciprocal
Encoding*, CVPR 2017.
