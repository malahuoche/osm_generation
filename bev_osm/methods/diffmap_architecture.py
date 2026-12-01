"""Full LDM operators with the two decoder branches described by DiffMap.

DiffMap does not publish its exact widths/codebook dimensions. Defaults here
use the full CompVis VQ-f8/LDM parameter family, not a compact experimental
codec. These are declared reference choices, NOT verified author parameters.
"""
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F
from .diffmap_vendor import load_operators


def pad(x, multiple=64, value=0.):
    h, w = x.shape[-2:]
    return F.pad(x, (0, (-w) % multiple, 0, (-h) % multiple), value=value)


def weighted_mean(value, weight):
    weight = weight.to(value).expand_as(value)
    return (value * weight).sum() / weight.sum().clamp_min(1)


class FullVQCodec(nn.Module):
    """VQ-f8: ch128, residual/attention encoder+decoder, 16,384 four-D codes.

    The semantic decoder emits 128 features then six independent logits.
    Quant/post-quant 1x1 convolutions preserve the LDM codec interfaces.
    No skip crosses the bottleneck. Continuous generation uses the LDM
    VQModelInterface convention: encode prequant, decode nearest-code + STE.
    """
    def __init__(self, repo=None, classes=6, codebook_size=16384, latent_channels=4):
        super().__init__()
        ops = load_operators(repo)
        self.classes, self.latent_channels = classes, latent_channels
        # Published in DiffMap IV-A3: f8. All channel counts/codebook dimensions
        # are instead explicit CompVis cin-ldm-vq-f8 reference choices; neither
        # DiffMap v1 nor v2 source archive reports them. out_ch128/in_channels6
        # are OSM feature/head adaptations, not the LDM reference's RGB output.
        config = dict(ch=128, out_ch=128, ch_mult=(1, 2, 2, 4),
            num_res_blocks=2, attn_resolutions=(32,), dropout=0.,
            resamp_with_conv=True, in_channels=classes, resolution=256,
            z_channels=latent_channels, double_z=False)
        self.encoder = ops.Encoder(**config)
        self.decoder = ops.Decoder(**config)
        self.quant_conv = nn.Conv2d(latent_channels, latent_channels, 1)
        self.post_quant_conv = nn.Conv2d(latent_channels, latent_channels, 1)
        self.embedding = nn.Embedding(codebook_size, latent_channels)
        nn.init.uniform_(self.embedding.weight, -1 / codebook_size, 1 / codebook_size)
        self.semantic = nn.Conv2d(128, classes, 1)
        self.commitment = .25  # LDM/VQ reference default; DiffMap Eq.7 leaves beta unspecified.

    def encode(self, target, support):
        x = pad(target * support)
        return self.quant_conv(self.encoder(x))

    def quantize(self, z):
        # Chunk only the nearest-code search, not the model architecture.
        vectors = z.permute(0, 2, 3, 1).reshape(-1, self.latent_channels)
        code = self.embedding.weight
        ids = []
        for part in vectors.detach().split(1024):
            distances = part.square().sum(1, keepdim=True) + code.detach().square().sum(1)[None]
            distances = distances - 2 * part @ code.detach().T
            ids.append(distances.argmin(1))
        indices = torch.cat(ids)
        chosen = self.embedding(indices).reshape(z.shape[0], z.shape[2], z.shape[3], -1)
        chosen = chosen.permute(0, 3, 1, 2).contiguous()
        losses = (chosen - z.detach()).square() + self.commitment * (chosen.detach() - z).square()
        return z + (chosen - z).detach(), losses, indices

    def decode_features(self, z, *, quantize=True):
        if quantize:
            z, _, _ = self.quantize(z)
        return self.decoder(self.post_quant_conv(z))

    def forward(self, target, support):
        z = self.encode(target, support)
        q, vq_loss, indices = self.quantize(z)
        features = self.decode_features(q, quantize=False)
        h, w = target.shape[-2:]
        return self.semantic(features)[..., :h, :w], vq_loss, indices


class FullDualUNet(nn.Module):
    """Full width256 LDM U-Net, shared encoder and two independent decoders.

    Four levels give the paper's 8x U-Net downsampling. Every resolution has
    a spatial transformer: latent queries attend to BEV keys/values. Spatial
    BEV concatenation at the input is separate from this cross-attention.
    """
    def __init__(self, repo=None, bev_channels=128, latent_channels=4):
        super().__init__()
        ops = load_operators(repo)
        self.timestep_embedding = ops.timestep_embedding
        # DiffMap text III-B2 says cross-attention in each U-Net layer; Fig.3's
        # caption emphasizes the two decoders. We follow the text at all scales
        # (encoder/middle included); exact placement is not an author config.
        # The cited CompVis class-conditioned f8 config has only 3 U-Net levels;
        # its width256 is retained and a fourth level added for DiffMap's f8.
        self.backbone = ops.LDMUNet(image_size=32,
            in_channels=latent_channels + bev_channels, out_channels=latent_channels,
            model_channels=256, num_res_blocks=2, attention_resolutions=(1, 2, 4, 8),
            channel_mult=(1, 2, 4, 4), num_head_channels=32,
            use_spatial_transformer=True, transformer_depth=1, context_dim=bev_channels,
            use_checkpoint=True)
        self.noise_output_blocks = deepcopy(self.backbone.output_blocks)
        self.noise_out = deepcopy(self.backbone.out)

    def forward(self, z, t, bev):
        core = self.backbone
        spatial = F.interpolate(pad(bev), size=z.shape[-2:], mode="bilinear", align_corners=False)
        # This pinned LDM SpatialTransformer accepts BCHW context and flattens
        # internally (unlike CompVis variants accepting already-tokenized BNC).
        context = spatial
        x = torch.cat((z, spatial), 1)
        emb = core.time_embed(self.timestep_embedding(t * 1000, core.model_channels))
        hs = []
        h = x.to(core.dtype)
        for block in core.input_blocks:
            h = block(h, emb, context)
            hs.append(h)
        h = core.middle_block(h, emb, context)
        outputs = []
        for blocks, out in ((core.output_blocks, core.out), (self.noise_output_blocks, self.noise_out)):
            branch = h
            for block, skip in zip(blocks, reversed(hs)):
                branch = block(torch.cat((branch, skip), 1), emb, context)
            outputs.append(out(branch.to(x.dtype)))
        return {"clean": outputs[0], "epsilon": outputs[1]}


class MapHeads(nn.Module):
    def __init__(self, semantic_head):
        super().__init__()
        # III-B3 specifies MLP heads, but no widths/depth. Semantic is a pixelwise
        # linear MLP; instance/direction each use a two-layer pixelwise MLP.
        # 16 and37 come from HDMapNet train.py, not an explicit DiffMap config.
        # Same semantic head trained by the map autoencoder.
        self.semantic = deepcopy(semantic_head)
        self.instance = nn.Sequential(nn.Conv2d(128, 128, 1), nn.ReLU(), nn.Conv2d(128, 16, 1))
        self.direction = nn.Sequential(nn.Conv2d(128, 128, 1), nn.ReLU(), nn.Conv2d(128, 37, 1))

    def forward(self, features, size):
        h, w = size
        return {key: head(features)[..., :h, :w] for key, head in (
            ("semantic", self.semantic), ("instance", self.instance), ("direction", self.direction))}
