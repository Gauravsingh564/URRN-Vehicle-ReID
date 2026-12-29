"""Unified Restoration-Recognition Network (URRN).

LR image -> DiT residual restoration + structural skip -> Swin-Base
         -> global branch and horizontal stripe branches (GeM + BNNeck).
"""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import Mlp
from timm.models.vision_transformer import Attention
from torchvision import transforms

from .losses import ArcMarginProduct


class GeM(nn.Module):
    """Generalized mean pooling with a learnable exponent."""

    def __init__(self, p=3, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        pooled = F.avg_pool2d(x.clamp(min=self.eps).pow(self.p), (x.size(-2), x.size(-1)))
        return pooled.pow(1.0 / self.p)


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    """Transformer block conditioned through adaptive layer norm (adaLN)."""

    def __init__(self, hidden_size, num_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(in_features=hidden_size, hidden_features=hidden_size * 4, act_layer=nn.GELU)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size))
        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=1)
        )
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class DiTRestoration(nn.Module):
    """Predicts the residual between the upsampled LR image and the HR image."""

    def __init__(self, img_size=224, patch_size=4, hidden_size=256, depth=4, num_heads=8):
        super().__init__()
        self.patch_size = patch_size
        self.grid = img_size // patch_size
        self.patch_embed = nn.Conv2d(3, hidden_size, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.grid * self.grid, hidden_size))
        self.condition_encoder = nn.Sequential(
            nn.Conv2d(3, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.LeakyReLU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(128, hidden_size),
        )
        self.blocks = nn.ModuleList([DiTBlock(hidden_size, num_heads) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.final_linear = nn.Linear(hidden_size, patch_size * patch_size * 3)
        nn.init.constant_(self.final_linear.weight, 0)
        nn.init.constant_(self.final_linear.bias, 0)

    def unpatchify(self, x):
        p, g = self.patch_size, self.grid
        x = x.reshape(x.shape[0], g, g, p, p, 3)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(x.shape[0], 3, g * p, g * p)

    def forward(self, x, lr_img):
        x = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        c = self.condition_encoder(lr_img)
        for block in self.blocks:
            x = block(x, c)
        return self.unpatchify(self.final_linear(self.final_norm(x)))


class URRN(nn.Module):
    """
    Args:
        num_classes: number of vehicle identities in the training split.

    Returns:
        training: restored image, global logits, list of stripe logits,
                  global feature, list of stripe features
        eval:     concatenated BNNeck features (global + stripes), restored image
    """

    def __init__(self, num_classes, img_size=224, num_stripes=3, skip_scale=0.1,
                 dit_hidden_size=256, dit_depth=4, dit_heads=8,
                 backbone="swin_base_patch4_window7_224", pretrained=True):
        super().__init__()
        self.img_size = img_size
        self.num_stripes = num_stripes
        self.skip_scale = skip_scale

        self.restoration_model = DiTRestoration(
            img_size, hidden_size=dit_hidden_size, depth=dit_depth, num_heads=dit_heads)
        self.skip_conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.Conv2d(16, 3, kernel_size=3, padding=1), nn.BatchNorm2d(3),
        )

        self.backbone = timm.create_model(
            backbone, pretrained=pretrained, num_classes=0, global_pool="", img_size=img_size)
        self.num_features = self.backbone.num_features

        self.gem_global = GeM()
        self.bn_global = nn.BatchNorm1d(self.num_features)
        self.bn_global.bias.requires_grad_(False)
        self.classifier_global = ArcMarginProduct(self.num_features, num_classes)

        self.gem_local = GeM()
        self.bn_local = nn.ModuleList(
            [nn.BatchNorm1d(self.num_features) for _ in range(num_stripes)])
        self.classifier_local = nn.ModuleList(
            [ArcMarginProduct(self.num_features, num_classes) for _ in range(num_stripes)])
        for bn in self.bn_local:
            bn.bias.requires_grad_(False)

        self.random_erasing = transforms.RandomErasing(p=0.5, value="random")

    def forward(self, lr_img, labels=None):
        # Restoration: bilinear base + DiT residual + scaled structural skip
        base = F.interpolate(lr_img, size=(self.img_size, self.img_size),
                             mode="bilinear", align_corners=False)
        restored = base + self.restoration_model(base, lr_img)
        fused = restored + self.skip_scale * self.skip_conv(base)

        feat_map = self.backbone(self.random_erasing(fused) if self.training else fused)
        if feat_map.dim() == 3:  # (B, L, C), older timm versions
            b, _, c = feat_map.shape
            side = self.img_size // 32
            feat_map = feat_map.transpose(1, 2).reshape(b, c, side, side)
        elif feat_map.shape[-1] == self.num_features:  # (B, H, W, C)
            feat_map = feat_map.permute(0, 3, 1, 2)

        global_feat = self.gem_global(feat_map).flatten(1)
        global_bn = self.bn_global(global_feat)

        # Horizontal stripes; the last one takes any remaining rows
        stripe_h = feat_map.size(2) // self.num_stripes
        local_feats, local_bns = [], []
        for i in range(self.num_stripes):
            end = (i + 1) * stripe_h if i != self.num_stripes - 1 else feat_map.size(2)
            feat = self.gem_local(feat_map[:, :, i * stripe_h:end, :]).flatten(1)
            local_feats.append(feat)
            local_bns.append(self.bn_local[i](feat))

        if self.training:
            global_score = self.classifier_global(global_bn, labels)
            local_scores = [clf(f, labels) for clf, f in zip(self.classifier_local, local_bns)]
            return restored, global_score, local_scores, global_feat, local_feats

        return torch.cat([global_bn] + local_bns, dim=1), restored
