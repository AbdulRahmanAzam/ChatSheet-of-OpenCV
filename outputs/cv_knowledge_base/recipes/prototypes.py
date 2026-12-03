"""Few-shot classification with class prototypes (prototypical networks idea)

Asks: few shot learning with class prototypes; prototypical network classify query; compute prototype per class
Run: python prototypes.py       (pip install torch)

How it works (Lab 09 few-shot learning): with K labelled examples per class (the "support set"), the
prototype of a class is the mean of its feature vectors; a query is assigned to the class whose prototype
is nearest (Euclidean, or highest cosine similarity). Features normally come from a pre-trained CNN
(e.g. torchvision resnet18 without its last layer); here random features show the computation.
"""
import sys

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    print('pip install torch')
    sys.exit(2)


def compute_prototypes(features, labels):
    classes = torch.unique(labels)
    return classes, torch.stack([features[labels == c].mean(0) for c in classes])


def classify_query(query_feat, prototypes):
    dists = torch.cdist(query_feat, prototypes)            # (queries, classes)
    return dists.argmin(1), F.softmax(-dists, dim=1)


torch.manual_seed(0)
n_way, k_shot, dim = 3, 5, 16
means = torch.randn(n_way, dim) * 3
support = torch.cat([means[c] + torch.randn(k_shot, dim) for c in range(n_way)])
labels = torch.arange(n_way).repeat_interleave(k_shot)
classes, protos = compute_prototypes(support, labels)
queries = torch.stack([means[c] + torch.randn(dim) for c in (2, 0, 1, 2)])
pred, prob = classify_query(queries, protos)
print(f'{n_way}-way {k_shot}-shot; true [2, 0, 1, 2] -> predicted {classes[pred].tolist()}')
print('probabilities:\n', prob.round(decimals=3))
