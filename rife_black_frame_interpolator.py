from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


FrameArray = np.ndarray
RIFEInferenceFn = Callable[[FrameArray, FrameArray, int], Sequence[FrameArray]]
PROJECT_ROOT = Path(__file__).resolve().parents[1]
_BACKWARP_GRID_CACHE: dict[tuple[str, str], torch.Tensor] = {}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Repair short black-frame video segments with a RIFE interpolation model.",
    )
    parser.add_argument("--input", "-i", required=True, help="Path to the source video.")
    parser.add_argument("--output", "-o", required=True, help="Path to the repaired output video.")
    parser.add_argument(
        "--black-threshold",
        type=float,
        default=10.0,
        help="Mean grayscale threshold used for automatic black-frame detection.",
    )
    parser.add_argument(
        "--max-interp-frames",
        type=int,
        default=10,
        help="Maximum number of consecutive black frames allowed for interpolation.",
    )
    parser.add_argument(
        "--codec",
        default="mp4v",
        help="FourCC codec for output video, e.g. mp4v, avc1, XVID, MJPG.",
    )
    parser.add_argument(
        "--rife-model-dir",
        "-m",
        default=None,
        help="Path to the RIFE weight directory containing flownet.pkl. Defaults to models/RIFE.",
    )
    parser.add_argument(
        "--device",
        "-d",
        default=None,
        help="Torch device for RIFE inference, e.g. cpu, cuda, cuda:0.",
    )
    parser.add_argument(
        "--rife-scale",
        type=float,
        default=1.0,
        help="RIFE inference scale. Official values are typically 1.0 or 0.5 for large frames.",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Enable fp16 inference when running on CUDA.",
    )
    parser.add_argument(
        "--ratio-threshold",
        type=float,
        default=0.02,
        help="Acceptable bisection ratio error when approximating evenly spaced timestamps.",
    )
    parser.add_argument(
        "--ratio-max-cycles",
        type=int,
        default=8,
        help="Maximum midpoint search cycles for each generated frame.",
    )
    return parser


def _resolve_torch_device(device: str | None) -> torch.device:
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _conv(
    in_planes: int,
    out_planes: int,
    kernel_size: int = 3,
    stride: int = 1,
    padding: int = 1,
    dilation: int = 1,
) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=True,
        ),
        nn.PReLU(out_planes),
    )


def _deconv(
    in_planes: int,
    out_planes: int,
    kernel_size: int = 4,
    stride: int = 2,
    padding: int = 1,
) -> nn.Sequential:
    return nn.Sequential(
        nn.ConvTranspose2d(
            in_channels=in_planes,
            out_channels=out_planes,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=True,
        ),
        nn.PReLU(out_planes),
    )


def _warp(ten_input: torch.Tensor, ten_flow: torch.Tensor) -> torch.Tensor:
    key = (str(ten_flow.device), str(tuple(ten_flow.size())))
    if key not in _BACKWARP_GRID_CACHE:
        ten_horizontal = torch.linspace(-1.0, 1.0, ten_flow.shape[3], device=ten_flow.device).view(
            1, 1, 1, ten_flow.shape[3]
        ).expand(ten_flow.shape[0], -1, ten_flow.shape[2], -1)
        ten_vertical = torch.linspace(-1.0, 1.0, ten_flow.shape[2], device=ten_flow.device).view(
            1, 1, ten_flow.shape[2], 1
        ).expand(ten_flow.shape[0], -1, -1, ten_flow.shape[3])
        _BACKWARP_GRID_CACHE[key] = torch.cat([ten_horizontal, ten_vertical], 1)

    ten_flow = torch.cat(
        [
            ten_flow[:, 0:1, :, :] / ((ten_input.shape[3] - 1.0) / 2.0),
            ten_flow[:, 1:2, :, :] / ((ten_input.shape[2] - 1.0) / 2.0),
        ],
        1,
    )
    grid = (_BACKWARP_GRID_CACHE[key] + ten_flow).permute(0, 2, 3, 1)
    return F.grid_sample(
        input=ten_input,
        grid=grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )


class _Conv2(nn.Module):
    def __init__(self, in_planes: int, out_planes: int, stride: int = 2) -> None:
        super().__init__()
        self.conv1 = _conv(in_planes, out_planes, 3, stride, 1)
        self.conv2 = _conv(out_planes, out_planes, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        return self.conv2(x)


class _ContextNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        c = 16
        self.conv1 = _Conv2(3, c)
        self.conv2 = _Conv2(c, 2 * c)
        self.conv3 = _Conv2(2 * c, 4 * c)
        self.conv4 = _Conv2(4 * c, 8 * c)

    def forward(self, x: torch.Tensor, flow: torch.Tensor) -> list[torch.Tensor]:
        x = self.conv1(x)
        flow = F.interpolate(flow, scale_factor=0.5, mode="bilinear", align_corners=False) * 0.5
        f1 = _warp(x, flow)
        x = self.conv2(x)
        flow = F.interpolate(flow, scale_factor=0.5, mode="bilinear", align_corners=False) * 0.5
        f2 = _warp(x, flow)
        x = self.conv3(x)
        flow = F.interpolate(flow, scale_factor=0.5, mode="bilinear", align_corners=False) * 0.5
        f3 = _warp(x, flow)
        x = self.conv4(x)
        flow = F.interpolate(flow, scale_factor=0.5, mode="bilinear", align_corners=False) * 0.5
        f4 = _warp(x, flow)
        return [f1, f2, f3, f4]


class _Unet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        c = 16
        self.down0 = _Conv2(17, 2 * c)
        self.down1 = _Conv2(4 * c, 4 * c)
        self.down2 = _Conv2(8 * c, 8 * c)
        self.down3 = _Conv2(16 * c, 16 * c)
        self.up0 = _deconv(32 * c, 8 * c)
        self.up1 = _deconv(16 * c, 4 * c)
        self.up2 = _deconv(8 * c, 2 * c)
        self.up3 = _deconv(4 * c, c)
        self.conv = nn.Conv2d(c, 3, 3, 1, 1)

    def forward(
        self,
        img0: torch.Tensor,
        img1: torch.Tensor,
        warped_img0: torch.Tensor,
        warped_img1: torch.Tensor,
        mask: torch.Tensor,
        flow: torch.Tensor,
        c0: list[torch.Tensor],
        c1: list[torch.Tensor],
    ) -> torch.Tensor:
        s0 = self.down0(torch.cat((img0, img1, warped_img0, warped_img1, mask, flow), 1))
        s1 = self.down1(torch.cat((s0, c0[0], c1[0]), 1))
        s2 = self.down2(torch.cat((s1, c0[1], c1[1]), 1))
        s3 = self.down3(torch.cat((s2, c0[2], c1[2]), 1))
        x = self.up0(torch.cat((s3, c0[3], c1[3]), 1))
        x = self.up1(torch.cat((x, s2), 1))
        x = self.up2(torch.cat((x, s1), 1))
        x = self.up3(torch.cat((x, s0), 1))
        return torch.sigmoid(self.conv(x))


class _IFBlock(nn.Module):
    def __init__(self, in_planes: int, c: int = 64) -> None:
        super().__init__()
        self.conv0 = nn.Sequential(
            _conv(in_planes, c // 2, 3, 2, 1),
            _conv(c // 2, c, 3, 2, 1),
        )
        self.convblock = nn.Sequential(
            _conv(c, c),
            _conv(c, c),
            _conv(c, c),
            _conv(c, c),
            _conv(c, c),
            _conv(c, c),
            _conv(c, c),
            _conv(c, c),
        )
        self.lastconv = nn.ConvTranspose2d(c, 5, 4, 2, 1)

    def forward(self, x: torch.Tensor, flow: torch.Tensor | None, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
        if scale != 1:
            x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
        if flow is not None:
            flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False) * (1.0 / scale)
            x = torch.cat((x, flow), 1)
        x = self.conv0(x)
        x = self.convblock(x) + x
        tmp = self.lastconv(x)
        tmp = F.interpolate(tmp, scale_factor=scale * 2, mode="bilinear", align_corners=False)
        flow_out = tmp[:, :4] * scale * 2
        mask_out = tmp[:, 4:5]
        return flow_out, mask_out


class _IFNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block0 = _IFBlock(6, c=240)
        self.block1 = _IFBlock(17, c=150)
        self.block2 = _IFBlock(17, c=90)
        self.block_tea = _IFBlock(20, c=90)
        self.contextnet = _ContextNet()
        self.unet = _Unet()

    def forward(
        self,
        x: torch.Tensor,
        scale: Sequence[float] = (4, 2, 1),
        timestep: float = 0.5,
    ) -> tuple[list[torch.Tensor], torch.Tensor, list[torch.Tensor], torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
        del timestep
        img0 = x[:, :3]
        img1 = x[:, 3:6]
        gt = x[:, 6:]
        flow_list: list[torch.Tensor] = []
        merged: list[torch.Tensor | tuple[torch.Tensor, torch.Tensor]] = []
        mask_list: list[torch.Tensor] = []
        warped_img0 = img0
        warped_img1 = img1
        flow: torch.Tensor | None = None
        loss_distill = torch.tensor(0.0, device=x.device, dtype=x.dtype)
        students = [self.block0, self.block1, self.block2]

        for stage, block in enumerate(students):
            if flow is not None:
                flow_delta, mask_delta = block(
                    torch.cat((img0, img1, warped_img0, warped_img1, mask), 1),
                    flow,
                    scale=scale[stage],
                )
                flow = flow + flow_delta
                mask = mask + mask_delta
            else:
                flow, mask = block(torch.cat((img0, img1), 1), None, scale=scale[stage])
            mask_list.append(torch.sigmoid(mask))
            flow_list.append(flow)
            warped_img0 = _warp(img0, flow[:, :2])
            warped_img1 = _warp(img1, flow[:, 2:4])
            merged.append((warped_img0, warped_img1))

        if gt.shape[1] == 3:
            flow_delta, mask_delta = self.block_tea(
                torch.cat((img0, img1, warped_img0, warped_img1, mask, gt), 1),
                flow,
                scale=1,
            )
            flow_teacher = flow + flow_delta
            warped_img0_teacher = _warp(img0, flow_teacher[:, :2])
            warped_img1_teacher = _warp(img1, flow_teacher[:, 2:4])
            mask_teacher = torch.sigmoid(mask + mask_delta)
            merged_teacher = warped_img0_teacher * mask_teacher + warped_img1_teacher * (1 - mask_teacher)
        else:
            flow_teacher = None
            merged_teacher = None

        merged_output: list[torch.Tensor] = []
        for stage, stage_pair in enumerate(merged):
            merged_stage = stage_pair[0] * mask_list[stage] + stage_pair[1] * (1 - mask_list[stage])
            merged_output.append(merged_stage)
            if gt.shape[1] == 3 and merged_teacher is not None and flow_teacher is not None:
                loss_mask = (
                    (merged_stage - gt).abs().mean(1, True) > (merged_teacher - gt).abs().mean(1, True) + 0.01
                ).float().detach()
                loss_distill = loss_distill + (((flow_teacher.detach() - flow_list[stage]) ** 2).mean(1, True) ** 0.5 * loss_mask).mean()

        c0 = self.contextnet(img0, flow[:, :2])
        c1 = self.contextnet(img1, flow[:, 2:4])
        tmp = self.unet(img0, img1, warped_img0, warped_img1, mask, flow, c0, c1)
        residual = tmp[:, :3] * 2 - 1
        merged_output[2] = torch.clamp(merged_output[2] + residual, 0, 1)
        return flow_list, mask_list[2], merged_output, flow_teacher, merged_teacher, loss_distill


class _IFNetM(nn.Module):
    """RIFE IFNet_m variant that uses an explicit timestep channel."""

    def __init__(self) -> None:
        super().__init__()
        self.block0 = _IFBlock(7, c=240)
        self.block1 = _IFBlock(18, c=150)
        self.block2 = _IFBlock(18, c=90)
        self.block_tea = _IFBlock(21, c=90)
        self.contextnet = _ContextNet()
        self.unet = _Unet()

    def forward(
        self,
        x: torch.Tensor,
        scale: Sequence[float] = (4, 2, 1),
        timestep: float = 0.5,
    ) -> tuple[list[torch.Tensor], torch.Tensor, list[torch.Tensor], torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
        timestep_map = (x[:, :1].clone() * 0 + 1) * timestep
        img0 = x[:, :3]
        img1 = x[:, 3:6]
        gt = x[:, 6:]
        flow_list: list[torch.Tensor] = []
        merged: list[torch.Tensor | tuple[torch.Tensor, torch.Tensor]] = []
        mask_list: list[torch.Tensor] = []
        warped_img0 = img0
        warped_img1 = img1
        flow: torch.Tensor | None = None
        loss_distill = torch.tensor(0.0, device=x.device, dtype=x.dtype)
        students = [self.block0, self.block1, self.block2]

        for stage, block in enumerate(students):
            if flow is not None:
                flow_delta, mask_delta = block(
                    torch.cat((img0, img1, timestep_map, warped_img0, warped_img1, mask), 1),
                    flow,
                    scale=scale[stage],
                )
                flow = flow + flow_delta
                mask = mask + mask_delta
            else:
                flow, mask = block(torch.cat((img0, img1, timestep_map), 1), None, scale=scale[stage])
            mask_list.append(torch.sigmoid(mask))
            flow_list.append(flow)
            warped_img0 = _warp(img0, flow[:, :2])
            warped_img1 = _warp(img1, flow[:, 2:4])
            merged.append((warped_img0, warped_img1))

        if gt.shape[1] == 3:
            flow_delta, mask_delta = self.block_tea(
                torch.cat((img0, img1, timestep_map, warped_img0, warped_img1, mask, gt), 1),
                flow,
                scale=1,
            )
            flow_teacher = flow + flow_delta
            warped_img0_teacher = _warp(img0, flow_teacher[:, :2])
            warped_img1_teacher = _warp(img1, flow_teacher[:, 2:4])
            mask_teacher = torch.sigmoid(mask + mask_delta)
            merged_teacher = warped_img0_teacher * mask_teacher + warped_img1_teacher * (1 - mask_teacher)
        else:
            flow_teacher = None
            merged_teacher = None

        merged_output: list[torch.Tensor] = []
        for stage, stage_pair in enumerate(merged):
            merged_stage = stage_pair[0] * mask_list[stage] + stage_pair[1] * (1 - mask_list[stage])
            merged_output.append(merged_stage)
            if gt.shape[1] == 3 and merged_teacher is not None and flow_teacher is not None:
                loss_mask = (
                    (merged_stage - gt).abs().mean(1, True) > (merged_teacher - gt).abs().mean(1, True) + 0.01
                ).float().detach()
                loss_distill = loss_distill + (((flow_teacher.detach() - flow_list[stage]) ** 2).mean(1, True) ** 0.5 * loss_mask).mean()

        c0 = self.contextnet(img0, flow[:, :2])
        c1 = self.contextnet(img1, flow[:, 2:4])
        tmp = self.unet(img0, img1, warped_img0, warped_img1, mask, flow, c0, c1)
        residual = tmp[:, :3] * 2 - 1
        merged_output[2] = torch.clamp(merged_output[2] + residual, 0, 1)
        return flow_list, mask_list[2], merged_output, flow_teacher, merged_teacher, loss_distill


class _RIFEInferenceModel:
    """Extracted inference-only subset from the official ECCV2022-RIFE implementation."""

    def __init__(self, device: torch.device, use_fp16: bool = False) -> None:
        self._device = device
        self._use_fp16 = bool(use_fp16 and device.type == "cuda")
        self.flownet: nn.Module | None = None

    def eval(self) -> None:
        if self.flownet is None:
            raise RuntimeError("RIFE model has not been loaded yet.")
        self.flownet.eval()

    def load_model(self, path: str | Path) -> None:
        model_path = Path(path) / "flownet.pkl"
        if not model_path.is_file():
            raise FileNotFoundError(f"RIFE weight file not found: {model_path}")
        state = torch.load(model_path, map_location="cpu")
        converted_state = {
            key.replace("module.", "", 1) if key.startswith("module.") else key: value
            for key, value in state.items()
        }
        block0_weight_key = "block0.conv0.0.0.weight"
        if block0_weight_key not in converted_state:
            raise KeyError(
                f"Checkpoint is missing required key '{block0_weight_key}' and cannot be auto-matched."
            )
        block0_in_channels = int(converted_state[block0_weight_key].shape[1])
        if block0_in_channels == 6:
            flownet: nn.Module = _IFNet()
        elif block0_in_channels == 7:
            flownet = _IFNetM()
        else:
            raise ValueError(
                "Unsupported RIFE checkpoint architecture: "
                f"block0 input channels={block0_in_channels} (expected 6 for IFNet or 7 for IFNet_m)."
            )

        flownet = flownet.to(self._device)
        if self._use_fp16:
            flownet = flownet.half()
        flownet.load_state_dict(converted_state, strict=True)
        self.flownet = flownet
        self.flownet.to(self._device)
        if self._use_fp16:
            self.flownet.half()

    def inference(self, img0: torch.Tensor, img1: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        if self.flownet is None:
            raise RuntimeError("RIFE model has not been loaded yet.")
        scale_list = [4.0 / scale, 2.0 / scale, 1.0 / scale]
        imgs = torch.cat((img0, img1), 1)
        _, _, merged, _, _, _ = self.flownet(imgs, scale=scale_list, timestep=0.5)
        return merged[2]


@dataclass(slots=True, frozen=True)
class RIFEBackendConfig:
    """Self-contained RIFE inference backend configuration."""

    model_dir: Path
    device: str | None = None
    scale: float = 1.0
    fp16: bool = False
    ratio_threshold: float = 0.02
    ratio_max_cycles: int = 8


class OfficialRIFEBackend:
    """Self-contained RIFE backend using only embedded inference components and a weight directory."""

    def __init__(self, config: RIFEBackendConfig) -> None:
        self.config = config
        self._model: _RIFEInferenceModel | None = None
        self._device = _resolve_torch_device(config.device)
        self._use_fp16 = bool(config.fp16 and self._device.type == "cuda")
        if self.config.scale <= 0:
            raise ValueError("RIFE scale must be positive.")
        if self.config.ratio_max_cycles <= 0:
            raise ValueError("RIFE ratio_max_cycles must be a positive integer.")
        if self.config.ratio_threshold <= 0:
            raise ValueError("RIFE ratio_threshold must be positive.")

    def infer(self, frame1: FrameArray, frame2: FrameArray, num_frames: int) -> list[FrameArray]:
        if num_frames <= 0:
            return []
        if frame1.shape != frame2.shape:
            raise ValueError(f"Input frame shape mismatch: {frame1.shape} != {frame2.shape}.")
        if frame1.dtype != np.uint8 or frame2.dtype != np.uint8:
            raise ValueError("RIFE backend expects uint8 BGR frames from OpenCV.")

        model = self._ensure_model_loaded()
        img0, img1, original_height, original_width = self._prepare_tensors(frame1, frame2)

        output_frames: list[FrameArray] = []
        for index in range(1, num_frames + 1):
            target_ratio = index / (num_frames + 1)
            middle = self._infer_at_ratio(model, img0, img1, target_ratio)
            middle = middle[:, :, :original_height, :original_width]
            output_frames.append(self._tensor_to_frame(middle))
        return output_frames

    def _ensure_model_loaded(self) -> _RIFEInferenceModel:
        if self._model is not None:
            return self._model

        model_dir = Path(self.config.model_dir).resolve()
        if not model_dir.exists():
            raise FileNotFoundError(f"RIFE model directory not found: {model_dir}")

        torch.set_grad_enabled(False)
        if torch.cuda.is_available():
            torch.backends.cudnn.enabled = True
            torch.backends.cudnn.benchmark = True

        model = _RIFEInferenceModel(device=self._device, use_fp16=self._use_fp16)
        model.load_model(model_dir)
        model.eval()
        self._model = model
        print(f"Loaded RIFE weights from {model_dir} on {self._device}.")
        return model

    def _prepare_tensors(
        self,
        frame1: FrameArray,
        frame2: FrameArray,
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        original_height, original_width = frame1.shape[:2]
        tensor0 = self._frame_to_tensor(frame1)
        tensor1 = self._frame_to_tensor(frame2)

        padded_height = ((original_height - 1) // 32 + 1) * 32
        padded_width = ((original_width - 1) // 32 + 1) * 32
        pad_bottom = padded_height - original_height
        pad_right = padded_width - original_width
        if pad_bottom > 0 or pad_right > 0:
            tensor0 = F.pad(tensor0, (0, pad_right, 0, pad_bottom))
            tensor1 = F.pad(tensor1, (0, pad_right, 0, pad_bottom))
        return tensor0, tensor1, original_height, original_width

    def _frame_to_tensor(self, frame: FrameArray) -> torch.Tensor:
        tensor = torch.from_numpy(np.transpose(frame, (2, 0, 1))).float().div(255.0).unsqueeze(0)
        tensor = tensor.to(self._device, non_blocking=self._device.type == "cuda")
        if self._use_fp16:
            tensor = tensor.half()
        return tensor

    def _infer_at_ratio(
        self,
        model: _RIFEInferenceModel,
        img0: torch.Tensor,
        img1: torch.Tensor,
        target_ratio: float,
    ) -> torch.Tensor:
        if target_ratio <= 0.0:
            return img0
        if target_ratio >= 1.0:
            return img1

        left_img = img0
        right_img = img1
        left_ratio = 0.0
        right_ratio = 1.0
        middle: torch.Tensor | None = None

        for _ in range(self.config.ratio_max_cycles):
            middle = self._call_model_inference(model, left_img, right_img)
            middle_ratio = (left_ratio + right_ratio) / 2.0
            if abs(target_ratio - middle_ratio) <= self.config.ratio_threshold:
                return middle
            if target_ratio < middle_ratio:
                right_img = middle
                right_ratio = middle_ratio
            else:
                left_img = middle
                left_ratio = middle_ratio

        if middle is None:
            middle = self._call_model_inference(model, img0, img1)
        return middle

    def _call_model_inference(
        self,
        model: _RIFEInferenceModel,
        img0: torch.Tensor,
        img1: torch.Tensor,
    ) -> torch.Tensor:
        with torch.inference_mode():
            return model.inference(img0, img1, self.config.scale)

    @staticmethod
    def _tensor_to_frame(tensor: torch.Tensor) -> FrameArray:
        array = tensor[0].detach().float().clamp(0.0, 1.0).cpu().numpy()
        array = np.transpose(array, (1, 2, 0))
        return np.ascontiguousarray((array * 255.0).round().astype(np.uint8))


_DEFAULT_RIFE_BACKEND: OfficialRIFEBackend | None = None


def configure_default_rife_backend(config: RIFEBackendConfig) -> OfficialRIFEBackend:
    global _DEFAULT_RIFE_BACKEND
    _DEFAULT_RIFE_BACKEND = OfficialRIFEBackend(config)
    return _DEFAULT_RIFE_BACKEND


def rife_inference(frame1: FrameArray, frame2: FrameArray, num_frames: int) -> Sequence[FrameArray]:
    if _DEFAULT_RIFE_BACKEND is None:
        raise RuntimeError(
            "RIFE backend is not configured. Please call configure_default_rife_backend(...) "
            "or pass an explicit inference_fn to RIFEFrameInterpolator."
        )
    return _DEFAULT_RIFE_BACKEND.infer(frame1, frame2, num_frames)


@dataclass(slots=True, frozen=True)
class BlackFrameSegment:
    """连续黑帧区间，左右边界都包含在内。"""

    start_idx: int
    end_idx: int

    @property
    def length(self) -> int:
        return self.end_idx - self.start_idx + 1


@dataclass(slots=True)
class SegmentProcessResult:
    """单个黑帧区间处理后的输出结果。"""

    output_frames: list[FrameArray]
    consumed_input_frames: int
    next_valid_frame: FrameArray | None
    repaired: bool
    reason: str


class RIFEFrameInterpolator:
    """仅修复短黑屏片段的视频补帧工具。"""

    def __init__(
        self,
        max_interp_frames: int = 10,
        inference_fn: RIFEInferenceFn = rife_inference,
    ) -> None:
        if max_interp_frames <= 0:
            raise ValueError("max_interp_frames must be a positive integer.")
        self.max_interp_frames = int(max_interp_frames)
        self.inference_fn = inference_fn

    def process_video(
        self,
        video_path: str | Path,
        output_path: str | Path,
        black_threshold: float,
        codec: str = "mp4v",
    ) -> None:
        input_path = Path(video_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        capture = cv2.VideoCapture(str(input_path))
        if not capture.isOpened():
            raise FileNotFoundError(f"Unable to open input video: {input_path}")

        fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if width <= 0 or height <= 0:
            capture.release()
            raise RuntimeError(f"Failed to determine video resolution: {input_path}")

        writer = self._create_writer(output_path, fps, width, height, codec)

        print(f"Input video: {input_path}")
        print(f"Output video: {output_path}")
        print(
            "Processing mode: single-pass buffered black-frame repair "
            f"(max_interp_frames={self.max_interp_frames})"
        )

        frame_index = 0
        previous_valid_frame: FrameArray | None = None
        black_frame_buffer: list[FrameArray] = []
        black_segment_start: int | None = None
        repaired_segments = 0
        skipped_segments = 0

        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    if black_frame_buffer:
                        for buffered_frame in black_frame_buffer:
                            writer.write(buffered_frame)
                        segment_end = (black_segment_start or frame_index) + len(black_frame_buffer) - 1
                        skipped_segments += 1
                        print(
                            f"Segment {(black_segment_start or frame_index)}-{segment_end} "
                            "(kept original): no trailing end anchor frame"
                        )
                    break

                if self._is_black_frame(frame, black_threshold):
                    if not black_frame_buffer:
                        black_segment_start = frame_index
                    black_frame_buffer.append(frame.copy())
                    frame_index += 1
                    continue

                if black_frame_buffer:
                    black_count = len(black_frame_buffer)
                    segment_start = black_segment_start if black_segment_start is not None else frame_index - black_count
                    segment_end = segment_start + black_count - 1

                    if previous_valid_frame is None:
                        for buffered_frame in black_frame_buffer:
                            writer.write(buffered_frame)
                        skipped_segments += 1
                        print(
                            f"Segment {segment_start}-{segment_end} "
                            "(kept original): no valid start anchor frame"
                        )
                    elif black_count > self.max_interp_frames:
                        for buffered_frame in black_frame_buffer:
                            writer.write(buffered_frame)
                        skipped_segments += 1
                        print(
                            f"Segment {segment_start}-{segment_end} "
                            f"(kept original): length {black_count} exceeds max_interp_frames"
                        )
                    else:
                        try:
                            inferred_frames = self.inference_fn(previous_valid_frame, frame, black_count)
                            repaired_frames = self._normalize_inference_result(
                                inferred_frames=inferred_frames,
                                expected_count=black_count,
                                reference_shape=black_frame_buffer[0].shape,
                                reference_dtype=black_frame_buffer[0].dtype,
                            )
                            for repaired_frame in repaired_frames:
                                writer.write(repaired_frame)
                            repaired_segments += 1
                            print(
                                f"Segment {segment_start}-{segment_end} "
                                f"(repaired): generated {len(repaired_frames)} intermediate frames"
                            )
                        except Exception as exc:
                            for buffered_frame in black_frame_buffer:
                                writer.write(buffered_frame)
                            skipped_segments += 1
                            print(
                                f"Segment {segment_start}-{segment_end} "
                                f"(kept original): inference failed: {exc}"
                            )

                    black_frame_buffer.clear()
                    black_segment_start = None

                writer.write(frame)
                previous_valid_frame = frame.copy()
                frame_index += 1
        finally:
            capture.release()
            writer.release()

        print(f"Finished. Repaired segments: {repaired_segments}, kept-original short segments: {skipped_segments}")

    @staticmethod
    def detect_black_frames(video_path: str | Path, black_threshold: float) -> tuple[list[int], int]:
        if black_threshold < 0:
            raise ValueError("black_threshold must be non-negative.")

        input_path = Path(video_path)
        capture = cv2.VideoCapture(str(input_path))
        if not capture.isOpened():
            raise FileNotFoundError(f"Unable to open input video for black-frame detection: {input_path}")

        black_indices: list[int] = []
        frame_index = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if RIFEFrameInterpolator._is_black_frame(frame, black_threshold):
                    black_indices.append(frame_index)
                frame_index += 1
        finally:
            capture.release()

        print(
            f"Black-frame detection finished: threshold={black_threshold:.2f}, "
            f"detected={len(black_indices)}, total_frames={frame_index}"
        )
        return black_indices, frame_index

    @staticmethod
    def _is_black_frame(frame: FrameArray, black_threshold: float) -> bool:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(gray.mean()) <= float(black_threshold)

    @staticmethod
    def group_black_frame_indices(black_frame_indices: Sequence[int]) -> list[BlackFrameSegment]:
        if not black_frame_indices:
            return []

        sorted_indices = sorted(set(int(index) for index in black_frame_indices))
        segments: list[BlackFrameSegment] = []
        start = sorted_indices[0]
        end = sorted_indices[0]

        for index in sorted_indices[1:]:
            if index == end + 1:
                end = index
                continue
            segments.append(BlackFrameSegment(start_idx=start, end_idx=end))
            start = index
            end = index

        segments.append(BlackFrameSegment(start_idx=start, end_idx=end))
        return segments

    @staticmethod
    def _normalize_black_frame_indices(black_frame_indices: Sequence[int]) -> list[int]:
        return sorted(set(int(index) for index in black_frame_indices if int(index) >= 0))

    def _build_repairable_segment_map(
        self,
        segments: Sequence[BlackFrameSegment],
        total_frames: int,
    ) -> dict[int, BlackFrameSegment]:
        repairable: dict[int, BlackFrameSegment] = {}
        for segment in segments:
            if segment.length > self.max_interp_frames:
                continue
            if segment.start_idx <= 0:
                continue
            if total_frames > 0 and segment.end_idx >= total_frames - 1:
                continue
            repairable[segment.start_idx] = segment
        return repairable

    def _process_repairable_segment(
        self,
        capture: cv2.VideoCapture,
        first_black_frame: FrameArray,
        segment: BlackFrameSegment,
        previous_valid_frame: FrameArray,
    ) -> SegmentProcessResult:
        original_black_frames = [first_black_frame]

        for _ in range(segment.length - 1):
            ok, frame = capture.read()
            if not ok:
                return SegmentProcessResult(
                    output_frames=original_black_frames,
                    consumed_input_frames=len(original_black_frames),
                    next_valid_frame=None,
                    repaired=False,
                    reason="video ended before the black segment finished",
                )
            original_black_frames.append(frame)

        ok, end_frame = capture.read()
        if not ok:
            return SegmentProcessResult(
                output_frames=original_black_frames,
                consumed_input_frames=len(original_black_frames),
                next_valid_frame=None,
                repaired=False,
                reason="video ended before the end anchor frame was available",
            )

        try:
            inferred_frames = self.inference_fn(previous_valid_frame, end_frame, segment.length)
            repaired_frames = self._normalize_inference_result(
                inferred_frames=inferred_frames,
                expected_count=segment.length,
                reference_shape=first_black_frame.shape,
                reference_dtype=first_black_frame.dtype,
            )
        except Exception as exc:
            return SegmentProcessResult(
                output_frames=[*original_black_frames, end_frame],
                consumed_input_frames=segment.length + 1,
                next_valid_frame=end_frame.copy(),
                repaired=False,
                reason=f"inference failed: {exc}",
            )

        return SegmentProcessResult(
            output_frames=[*repaired_frames, end_frame],
            consumed_input_frames=segment.length + 1,
            next_valid_frame=end_frame.copy(),
            repaired=True,
            reason=f"generated {len(repaired_frames)} intermediate frames",
        )

    @staticmethod
    def _normalize_inference_result(
        inferred_frames: Sequence[FrameArray],
        expected_count: int,
        reference_shape: tuple[int, ...],
        reference_dtype: np.dtype,
    ) -> list[FrameArray]:
        frames = list(inferred_frames)
        if len(frames) != expected_count:
            raise ValueError(
                f"RIFE returned {len(frames)} frames, but {expected_count} were expected."
            )

        normalized: list[FrameArray] = []
        for index, frame in enumerate(frames):
            if not isinstance(frame, np.ndarray):
                raise TypeError(f"Generated frame {index} is not a numpy.ndarray.")
            if frame.shape != reference_shape:
                raise ValueError(
                    f"Generated frame {index} shape mismatch: {frame.shape} != {reference_shape}."
                )
            if frame.dtype != reference_dtype:
                frame = frame.astype(reference_dtype, copy=False)
            normalized.append(np.ascontiguousarray(frame))
        return normalized

    @staticmethod
    def _create_writer(
        output_path: Path,
        fps: float,
        width: int,
        height: int,
        codec: str,
    ) -> cv2.VideoWriter:
        normalized_codec = (codec.upper() + "    ")[:4]
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*normalized_codec),
            max(1.0, fps),
            (int(width), int(height)),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Unable to create output video: {output_path} (codec={normalized_codec})")
        return writer


def discover_rife_model_dir(explicit_model_dir: str | None) -> Path:
    candidates: list[Path] = []
    if explicit_model_dir:
        candidates.append(Path(explicit_model_dir))
    candidates.extend(
        [
            PROJECT_ROOT / "models" / "RIFE",
            PROJECT_ROOT / "third_party" / "ECCV2022-RIFE" / "train_log",
            PROJECT_ROOT / "ECCV2022-RIFE" / "train_log",
        ]
    )
    for candidate in candidates:
        if (candidate / "flownet.pkl").is_file():
            return candidate
    raise FileNotFoundError(
        "Unable to locate a valid RIFE weight directory containing flownet.pkl. "
        "Pass --rife-model-dir explicitly."
    )


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    model_dir = discover_rife_model_dir(args.rife_model_dir)
    backend = configure_default_rife_backend(
        RIFEBackendConfig(
            model_dir=model_dir,
            device=args.device,
            scale=args.rife_scale,
            fp16=args.fp16,
            ratio_threshold=args.ratio_threshold,
            ratio_max_cycles=args.ratio_max_cycles,
        )
    )
    interpolator = RIFEFrameInterpolator(
        max_interp_frames=args.max_interp_frames,
        inference_fn=backend.infer,
    )
    interpolator.process_video(
        video_path=args.input,
        output_path=args.output,
        black_threshold=args.black_threshold,
        codec=args.codec,
    )


if __name__ == "__main__":
    main()

