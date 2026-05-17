import torch
import torch.nn as nn
import torch.nn.functional as F

ce_loss_fn = nn.CrossEntropyLoss()


def compute_kl_loss(logits, y, num_classes=5):
    y_t = F.one_hot(y, num_classes).float().t()
    row_has_samples = y_t.sum(-1) > 0
    num_active = row_has_samples.sum().clamp(min=1)
    y_t_soft = (y_t * 10.0).softmax(dim=-1)
    y_t_soft[~row_has_samples] = 0
    log_probs = F.log_softmax(logits.t(), dim=-1)
    return F.kl_div(log_probs, y_t_soft, reduction="sum") / num_active


def compute_rank_loss(logits, y, num_classes=5, tau=1.0):
    m = logits.shape[0]
    total_loss = torch.tensor(0.0, device=logits.device)
    for i in range(m):
        label = y[i].item()
        l_right = torch.tensor(0.0, device=logits.device)
        l_left = torch.tensor(0.0, device=logits.device)
        for j_prime in range(label, num_classes - 1):
            pair = torch.stack([logits[i, j_prime], logits[i, j_prime + 1]]) / tau
            l_right = l_right - F.log_softmax(pair, dim=0)[0]
        for j_prime in range(label, 0, -1):
            pair = torch.stack([logits[i, j_prime], logits[i, j_prime - 1]]) / tau
            l_left = l_left - F.log_softmax(pair, dim=0)[0]
        total_loss = total_loss + l_right + l_left
    return total_loss / m


def clipdr_total_loss(logits, y, num_classes, lambda_ce, lambda_kl, lambda_rank):
    loss_ce = ce_loss_fn(logits, y)
    loss_kl = compute_kl_loss(logits, y, num_classes=num_classes)
    loss_rank = compute_rank_loss(logits, y, num_classes=num_classes)
    total = lambda_ce * loss_ce + lambda_kl * loss_kl + lambda_rank * loss_rank
    return total, {"ce": loss_ce.item(), "kl": loss_kl.item(), "rank": loss_rank.item()}

