"""Load the pinned full LDM/LDPoly operators without Lightning or old runners.

Author files remain unmodified under third_party/LDPoly (CC BY-NC-SA 4.0).
This shared import boundary has no user-specific paths or downloaded weights.
"""
from pathlib import Path
from types import SimpleNamespace
import sys


VENDOR = Path(__file__).resolve().parents[2] / "third_party" / "LDPoly"
# The package lives at root/bev_osm/methods: parents[2] is the repository root.
def load_operators(repo=None):
    vendor = Path(repo or VENDOR).expanduser().resolve()
    if not (vendor / "ldm/modules/diffusionmodules/model.py").is_file():
        raise ImportError(f"Pinned LDPoly operators missing: {vendor}. Run source setup first.")
    loaded = sys.modules.get("ldm")
    if loaded is not None:
        location = Path(loaded.__file__).resolve()
        if not location.is_relative_to(vendor):
            raise ImportError(f"Another ldm package is loaded from {location}; use a fresh process.")
    sys.path.insert(0, str(vendor))
    from ldm.modules.diffusionmodules.model import Encoder, Decoder
    from ldm.modules.diffusionmodules.openaimodel_original import UNetModel as LDMUNet
    from ldm.modules.diffusionmodules.openaimodel_PreConvConat_ChannelEmbed import UNetModel as CEFMUNet
    from ldm.modules.diffusionmodules.util import (
        timestep_embedding, make_beta_schedule, make_ddim_timesteps,
        make_ddim_sampling_parameters,
    )
    return SimpleNamespace(Encoder=Encoder, Decoder=Decoder, LDMUNet=LDMUNet,
        CEFMUNet=CEFMUNet, timestep_embedding=timestep_embedding,
        make_beta_schedule=make_beta_schedule, make_ddim_timesteps=make_ddim_timesteps,
        make_ddim_sampling_parameters=make_ddim_sampling_parameters, root=vendor)
