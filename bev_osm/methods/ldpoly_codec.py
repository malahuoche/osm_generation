"""Full pretrained KL-f8 codec used by the pinned LDPoly implementation."""
from collections.abc import Mapping
from pathlib import Path
from copy import deepcopy
import hashlib
import torch
from torch import nn
from .diffmap_architecture import pad
from .diffmap_vendor import load_operators


class _LegacyMetadataKey:
    """Inert checkpoint dictionary key; does not import or execute callbacks."""


_LegacyMetadataKey.__module__ = "pytorch_lightning.callbacks.model_checkpoint"
_LegacyMetadataKey.__name__ = "ModelCheckpoint"
_LegacyMetadataKey.__qualname__ = "ModelCheckpoint"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FullKLCodec(nn.Module):
    """Unmodified RGB channel dimensions and full ch128 KL-f8 residual body."""
    def __init__(self, checkpoint, repo=None, expected_sha256=None):
        super().__init__()
        checkpoint = Path(checkpoint).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"LDPoly requires pretrained KL-f8: {checkpoint}; no random-codec fallback")
        digest = sha256(checkpoint)
        if expected_sha256 and digest != expected_sha256:
            raise ValueError("KL-f8 checkpoint SHA-256 differs from configuration")
        ops = load_operators(repo)
        config = dict(ch=128, out_ch=3, ch_mult=(1, 2, 4, 4), num_res_blocks=2,
            attn_resolutions=(), dropout=0., resamp_with_conv=True,
            in_channels=3, resolution=256, z_channels=4, double_z=True)
        self.encoder, self.decoder = ops.Encoder(**config), ops.Decoder(**config)
        self.quant_conv = nn.Conv2d(8, 8, 1)
        self.post_quant_conv = nn.Conv2d(4, 4, 1)
        with torch.serialization.safe_globals([_LegacyMetadataKey]):
            source = torch.load(checkpoint, map_location="cpu", weights_only=True)
        source = source.get("state_dict", source)
        if not isinstance(source, Mapping):
            raise ValueError("KL-f8 checkpoint must contain a state_dict")
        needed = self.state_dict()
        prefixes = ("", "first_stage_model.", "model.first_stage_model.", "module.")
        matching = [p for p in prefixes if all(p + k in source for k in needed)]
        if len(matching) != 1:
            raise ValueError("KL-f8 checkpoint lacks a unique complete encoder/decoder/quant interface")
        prefix = matching[0]
        state = {k: source[prefix + k] for k in needed}
        self.load_state_dict(state, strict=True)
        self.checkpoint_sha256 = digest
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    def encode_scalar(self, x, support):
        # Existing metre grid is padded, never resized. 0/1 -> -1/+1 exactly.
        rgb = pad(2 * x * support - 1, 128, value=-1.).repeat(1, 3, 1, 1)
        mean, logvar = self.quant_conv(self.encoder(rgb)).chunk(2, 1)
        return mean, logvar.clamp(-30., 20.)

    def sample_scalar(self, x, support):
        mean, logvar = self.encode_scalar(x, support)
        return mean + torch.exp(.5 * logvar) * torch.randn_like(mean)

    def decode_scalar(self, z, size):
        rgb = self.decoder(self.post_quant_conv(z))
        h, w = size
        return ((rgb.mean(1, keepdim=True)[..., :h, :w] + 1) / 2).clamp(0, 1)


class FullBEVCondition(nn.Module):
    """Author full KL-f8 condition encoder adapted from RGB to metric BEV.

    All encoder tensors are initialized from KL-f8 except the required
    129-channel BEV+support input convolution. The 8->4 condition projection
    is trainable, matching AEEncoderEmbedder. This adaptation is explicit.
    """
    def __init__(self, codec):
        super().__init__()
        self.encoder = deepcopy(codec.encoder)
        self.encoder.conv_in = nn.Conv2d(129, 128, 3, padding=1)
        for module in self.encoder.modules():
            if isinstance(module, nn.Dropout):
                module.p = .2
        self.out = nn.Conv2d(8, 4, 1)
        self.requires_grad_(True)

    def forward(self, bev, support):
        return self.out(self.encoder(pad(torch.cat((bev * support, support), 1), 128)))
