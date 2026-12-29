"""ArcMargin, label-smoothed cross-entropy, triplet, and the total URRN loss."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcMarginProduct(nn.Module):
    """ArcFace classification head with scale ``s`` and angular margin ``m``."""

    def __init__(self, in_features, out_features, s=30.0, m=0.35):
        super().__init__()
        self.s = s
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, features, label=None):
        cosine = F.linear(F.normalize(features), F.normalize(self.weight))
        if label is None:
            return cosine * self.s
        sine = torch.sqrt((1.0 - torch.pow(cosine, 2)).clamp(0, 1))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)
        one_hot = torch.zeros_like(cosine).scatter_(1, label.view(-1, 1).long(), 1)
        return (one_hot * phi + (1.0 - one_hot) * cosine) * self.s


class CrossEntropyLabelSmooth(nn.Module):
    def __init__(self, num_classes, epsilon=0.1):
        super().__init__()
        self.num_classes = num_classes
        self.epsilon = epsilon

    def forward(self, inputs, targets):
        log_probs = F.log_softmax(inputs, dim=1)
        one_hot = torch.zeros_like(log_probs).scatter_(1, targets.view(-1, 1), 1)
        smoothed = (1 - self.epsilon) * one_hot + self.epsilon / self.num_classes
        return (-smoothed * log_probs).mean(0).sum()


def triplet_loss(feats, targets, margin=0.3):
    """Triplet loss with batch-hard mining on Euclidean distance."""
    dist = torch.cdist(feats, feats)
    n = feats.size(0)
    mask = targets.expand(n, n).eq(targets.expand(n, n).t()).float()
    dist_ap = (dist * mask).max(dim=1)[0]
    dist_an = (dist * (1 - mask) + 1e6 * mask).min(dim=1)[0]
    return F.margin_ranking_loss(dist_an, dist_ap, torch.ones_like(dist_an), margin=margin)


class URRNLoss(nn.Module):
    """L = L_arc(global + local) + 1.5 * L_tri(global + local) + 0.1 * L_mse"""

    def __init__(self, num_classes, lambda_tri=1.5, lambda_mse=0.1, margin=0.3, epsilon=0.1):
        super().__init__()
        self.id_loss = CrossEntropyLabelSmooth(num_classes, epsilon)
        self.lambda_tri = lambda_tri
        self.lambda_mse = lambda_mse
        self.margin = margin

    def forward(self, outputs, hr_img, labels):
        restored, global_score, local_scores, global_feat, local_feats = outputs
        loss_id = self.id_loss(global_score, labels) + sum(
            self.id_loss(s, labels) for s in local_scores)
        loss_tri = triplet_loss(global_feat, labels, self.margin) + sum(
            triplet_loss(f, labels, self.margin) for f in local_feats)
        loss_mse = F.mse_loss(restored, hr_img)
        return loss_id + self.lambda_tri * loss_tri + self.lambda_mse * loss_mse
