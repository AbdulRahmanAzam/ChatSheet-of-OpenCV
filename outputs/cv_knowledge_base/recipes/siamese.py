"""Siamese network with contrastive loss (one-shot learning) in PyTorch

Asks: siamese network contrastive loss pytorch; one shot learning siamese; similarity learning twin network
Run: python siamese.py          (pip install torch)

How it works (Lab 09 one-shot learning): two inputs go through the SAME network (shared weights) to two
embeddings; contrastive loss pulls pairs of the same class together and pushes different classes at least
`margin` apart:  L = y * d^2 + (1 - y) * max(0, margin - d)^2,  d = ||f(x1) - f(x2)||, y = 1 for "same".
One-shot use: keep ONE example per class, embed it, and give a new image the class of the nearest embedding.
The demo trains on random 2D "classes" so it runs in seconds; replace the data with image pairs.
"""
import sys

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    print('pip install torch')
    sys.exit(2)


class SiameseNetwork(nn.Module):
    def __init__(self, in_dim=2, emb=8):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(in_dim, 32), nn.ReLU(), nn.Linear(32, emb))

    def forward_one(self, x):
        return self.fc(x)

    def forward(self, x1, x2):
        return self.forward_one(x1), self.forward_one(x2)


def contrastive_loss(out1, out2, label, margin=1.0):
    d = F.pairwise_distance(out1, out2)
    return torch.mean(label * d.pow(2) + (1 - label) * torch.clamp(margin - d, min=0).pow(2))


torch.manual_seed(0)
centres = torch.tensor([[0., 0.], [3., 3.], [0., 4.]])                 # 3 toy classes


def pairs(n=256):
    c1 = torch.randint(0, 3, (n,))
    same = torch.rand(n) < 0.5
    c2 = torch.where(same, c1, (c1 + torch.randint(1, 3, (n,))) % 3)
    noise = lambda: 0.5 * torch.randn(n, 2)
    return centres[c1] + noise(), centres[c2] + noise(), same.float()


model = SiameseNetwork()
opt = torch.optim.Adam(model.parameters(), lr=0.01)
for step in range(300):
    x1, x2, y = pairs()
    loss = contrastive_loss(*model(x1, x2), y)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0:
        print(f'step {step}: loss {loss.item():.4f}')
# one-shot classification: one support example per class
support = model.forward_one(centres)
queries = centres[torch.tensor([0, 1, 2, 1])] + 0.5 * torch.randn(4, 2)
pred = torch.cdist(model.forward_one(queries), support).argmin(1)
print('true classes [0, 1, 2, 1] -> predicted', pred.tolist())
