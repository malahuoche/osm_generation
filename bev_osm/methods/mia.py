"""Full pretrained MIA segmentation head and author training loss.

The shared MIAVision executes the author visual encoder/projection. The only
loss-mask adaptation is replacing the unavailable MIA flood-fill annotation
with the prepared dataset's explicit valid-label mask and geometric support.
"""
import torch
from torch import nn
from torch.nn import functional as F


class MIAMethod(nn.Module):
    stages = ('map',)

    def __init__(self, config, decoder):
        super().__init__()
        self.decoder = decoder
        self.config = dict(config or {})
        from ..mia_runtime import model_config
        from mapper.models.loss import EnhancedLoss
        loss_config = model_config().loss
        loss_config.requires_flood_mask = False
        loss_config.requires_frustrum = True
        self.loss_fn = EnhancedLoss(loss_config)
        self.set_stage('map')

    def set_stage(self, stage):
        if stage not in self.stages:
            raise ValueError(f'MIA has only the map stage, received {stage}')
        self.stage = stage
        self.decoder.requires_grad_(True)

    def forward(self, bev):
        return self.decoder(bev)

    def loss(self, batch, condition, stage='map'):
        if stage != 'map':
            raise ValueError('MIA training stage must be map')
        logits = self(condition['bev'])
        support = condition['support']
        if 'support' in batch:
            support = support * batch['support'].to(support)
        pred = {'logits': logits, 'output': logits.sigmoid(),
                'valid_bev': F.pad(support[:, 0], (0, 1))}
        losses = self.loss_fn(pred, {'seg_masks': batch['target'].to(logits).permute(0, 2, 3, 1)})
        return {'loss': losses['total'], **{k: v for k, v in losses.items() if k != 'total'}}

    @torch.no_grad()
    def predict(self, batch, condition, steps=None, generator=None):
        logits = self(condition['bev'])
        return {'prob': logits.sigmoid() * condition['support']}
