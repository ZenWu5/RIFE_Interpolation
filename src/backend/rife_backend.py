from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from src.backend.model_loader import load_model
from src.utils.types import FrameArray


_DEFAULT_SCALE = 1.0


@dataclass(slots=True, frozen=True)
class RIFEBackendConfig:
    device: str | None = None
    precision: str = "fp32"


class _RIFEModelWrapper:
    def __init__(self, flownet: torch.nn.Module) -> None:
        self.flownet = flownet

    def inference(self, img0: torch.Tensor, img1: torch.Tensor, timestep: float | torch.Tensor = 0.5, scale: float = 1.0) -> torch.Tensor:
        imgs = torch.cat((img0, img1), 1)
        scale_list = [16 / scale, 8 / scale, 4 / scale, 2 / scale, 1 / scale]
        _, _, merged = self.flownet(imgs, timestep, scale_list)
        return merged[-1]


class RIFEBackend:
    def __init__(self, config: RIFEBackendConfig) -> None:
        self.config = config
        self._device = self._resolve_device(config.device)
        self._model: _RIFEModelWrapper | None = None
        self._dtype, self._resolved_precision = self._resolve_precision(config.precision)

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def resolved_precision(self) -> str:
        return self._resolved_precision

    def infer_segment(self, left_frame: FrameArray, right_frame: FrameArray, num_frames: int) -> list[FrameArray]:
        if num_frames <= 0:
            return []
        if left_frame.shape != right_frame.shape:
            raise ValueError(f"Input frame shape mismatch: {left_frame.shape} != {right_frame.shape}")
        model = self._ensure_model()
        img0, img1, original_height, original_width = self._prepare_tensors(left_frame, right_frame)
        with torch.inference_mode():
            if num_frames == 1:
                middle = model.inference(img0, img1, timestep=0.5, scale=_DEFAULT_SCALE)
            else:
                timestep = self._build_timestep_tensor(num_frames)
                batched_img0 = img0.expand(num_frames, -1, -1, -1).contiguous()
                batched_img1 = img1.expand(num_frames, -1, -1, -1).contiguous()
                middle = model.inference(batched_img0, batched_img1, timestep=timestep, scale=_DEFAULT_SCALE)
            middle = middle[:, :, :original_height, :original_width]
            return self._tensor_to_frames(middle)

    def _ensure_model(self) -> _RIFEModelWrapper:
        if self._model is not None:
            return self._model
        model = load_model()
        model = model.to(self._device)
        if self._dtype != torch.float32:
            model = model.to(dtype=self._dtype)
        self._model = _RIFEModelWrapper(model)
        return self._model

    def _prepare_tensors(self, frame1: FrameArray, frame2: FrameArray) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        original_height, original_width = frame1.shape[:2]
        tensor0 = self._frame_to_tensor(frame1)
        tensor1 = self._frame_to_tensor(frame2)
        tmp = max(128, int(128 / _DEFAULT_SCALE))
        padded_height = ((original_height - 1) // tmp + 1) * tmp
        padded_width = ((original_width - 1) // tmp + 1) * tmp
        pad_bottom = padded_height - original_height
        pad_right = padded_width - original_width
        if pad_bottom > 0 or pad_right > 0:
            tensor0 = F.pad(tensor0, (0, pad_right, 0, pad_bottom))
            tensor1 = F.pad(tensor1, (0, pad_right, 0, pad_bottom))
        return tensor0, tensor1, original_height, original_width

    def _frame_to_tensor(self, frame: FrameArray) -> torch.Tensor:
        tensor = torch.from_numpy(np.transpose(frame, (2, 0, 1))).float().div(255.0).unsqueeze(0)
        tensor = tensor.to(self._device, non_blocking=self._device.type == "cuda")
        if self._dtype != torch.float32:
            tensor = tensor.to(dtype=self._dtype)
        return tensor

    def _build_timestep_tensor(self, num_frames: int) -> torch.Tensor:
        timestep = torch.linspace(
            1.0 / (num_frames + 1),
            num_frames / (num_frames + 1),
            steps=num_frames,
            device=self._device,
            dtype=self._dtype,
        )
        return timestep.view(num_frames, 1, 1, 1)

    @staticmethod
    def _tensor_to_frames(tensor: torch.Tensor) -> list[FrameArray]:
        array = tensor.detach().float().clamp(0.0, 1.0).cpu().numpy()
        array = np.transpose(array, (0, 2, 3, 1))
        return [np.ascontiguousarray((frame * 255.0).round().astype(np.uint8)) for frame in array]

    @staticmethod
    def _resolve_device(device: str | None) -> torch.device:
        if device:
            return torch.device(device)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _resolve_precision(self, precision: str) -> tuple[torch.dtype, str]:
        normalized = precision.lower()
        if self._device.type != "cuda":
            return torch.float32, "fp32"
        if normalized == "fp16":
            return torch.float16, "fp16"
        if normalized == "bf16":
            if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
                return torch.bfloat16, "bf16"
            return torch.float16, "fp16"
        return torch.float32, "fp32"
