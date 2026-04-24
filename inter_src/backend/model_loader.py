from __future__ import annotations

from pathlib import Path

import torch

from inter_src.models.rife_ifnet import IFNet

def checkpoint_path() -> Path:
    return Path(__file__).resolve().parents[1] / "flownet.pkl"


def load_state_dict() -> dict[str, torch.Tensor]:
    path = checkpoint_path()
    if not path.is_file():
        raise FileNotFoundError(f"RIFE weight file not found: {path}")
    state = torch.load(path, map_location="cpu")
    return {
        key.replace("module.", "", 1) if key.startswith("module.") else key: value
        for key, value in state.items()
    }


def load_model() -> IFNet:
    state_dict = load_state_dict()
    model = IFNet()
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model
