"""Independent implementation of the supervision referenced by DiffMap.

Equations/defaults checked against HDMapNet loss.py and train.py:
https://github.com/Tsinghua-MARS-Lab/HDMapNet
The source-way masks and overlapping six-layer BCE are OSM task adaptations.
These are not claimed to be the unpublished DiffMap hyperparameters.
"""
import torch
from torch.nn import functional as F


def masked_mse(prediction, target, valid):
    weight = valid.expand_as(prediction).to(prediction)
    return ((prediction-target).square()*weight).sum()/weight.sum().clamp_min(1)


def semantic_loss(logits, target, support, positive_weight=2.13):
    """Six independent classes; exclude camera-unsupported/padded pixels."""
    weight = support.expand_as(logits).to(logits)
    loss = F.binary_cross_entropy_with_logits(
        logits, target.to(logits), reduction='none',
        pos_weight=logits.new_tensor(positive_weight))
    return (loss*weight).sum()/weight.sum().clamp_min(1)


def instance_loss(embedding, instance_ids, valid, delta_v=.5, delta_d=3.):
    """HDMapNet-code margins; -1 unknown and 0 background never form instances.

    Mean per instance, then per image. Pair separation counts unordered pairs
    with the same factor as the reference implementation (ordered mean / 2).
    IDs must refer to source entities, not connected components of predictions.
    """
    if instance_ids.ndim != 3 or valid.shape != instance_ids.shape:
        raise ValueError('instance_ids/valid must be N,H,W')
    intra = embedding.sum()*0
    inter = embedding.sum()*0
    for feature, ids, observed in zip(embedding, instance_ids, valid):
        ids = torch.where(observed.bool(), ids, torch.zeros_like(ids))
        labels = torch.unique(ids[ids > 0])
        if not len(labels):
            continue
        centers = []
        for entity in labels:
            pixels = feature[:, ids == entity].T
            center = pixels.mean(0)
            centers.append(center)
            intra = intra + F.relu(torch.linalg.vector_norm(pixels-center, dim=1)
                                   - delta_v).square().mean()/len(labels)
        if len(centers) > 1:
            distances = torch.pdist(torch.stack(centers), p=2)
            inter = inter + .5*F.relu(delta_d-distances).square().mean()
    return intra/len(embedding), inter/len(embedding)


def direction_loss(logits, forward, backward, valid):
    """36 bidirectional tangent bins + background; HDMapNet softmax-BCE.

    OSM labels are geometric source-road tangents, not lane travel directions.
    Ambiguous intersections, unsupported pixels and unlabeled regions are
    excluded. The two valid direction bins receive half the probability each.
    """
    n, bins, h, w = logits.shape
    if forward.shape != (n,h,w) or backward.shape != forward.shape:
        raise ValueError('Direction indices must align to output pixels')
    mask = valid.bool() & (forward > 0) & (backward > 0)
    if ((forward[mask] >= bins) | (backward[mask] >= bins)).any():
        raise ValueError('Direction index outside configured bins')
    target = torch.zeros_like(logits)
    first = torch.where(mask, forward, torch.zeros_like(forward)).long()
    second = torch.where(mask, backward, torch.zeros_like(backward)).long()
    target.scatter_add_(1, first[:,None], torch.full_like(logits[:, :1], .5))
    target.scatter_add_(1, second[:,None], torch.full_like(logits[:, :1], .5))
    loss = F.binary_cross_entropy(logits.softmax(1), target, reduction='none')
    weight = mask[:,None].expand_as(loss)
    return (loss*weight).sum()/weight.sum().clamp_min(1)


def map_supervision(prediction, target, support, labels):
    """Retain semantic, true-source instance, and tangent supervision.

    Distinct class-specific entity masks may overlap in raster space; evaluate
    road/building separately so no single arbitrary global ID wins an overlap.
    """
    terms = {'semantic': semantic_loss(prediction['semantic'], target, support)}
    variances, separations = [], []
    for kind in ('road', 'building'):
        v, d = instance_loss(prediction['instance'], labels[kind+'_instance'],
                             labels[kind+'_instance_valid'])
        variances.append(v)
        separations.append(d)
    terms['instance_variance'] = sum(variances)/len(variances)
    terms['instance_distance'] = sum(separations)/len(separations)
    terms['direction'] = direction_loss(prediction['direction'],
        labels['road_direction_fwd'], labels['road_direction_bwd'], labels['direction_valid'])
    total = terms['semantic']+terms['instance_variance']+terms['instance_distance']+.2*terms['direction']
    return total, terms
