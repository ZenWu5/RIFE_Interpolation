from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


_BACKWARP_GRID_CACHE: dict[tuple[str, str], torch.Tensor] = {}


def warp(ten_input: torch.Tensor, ten_flow: torch.Tensor) -> torch.Tensor:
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


def conv(in_planes: int, out_planes: int, kernel_size: int = 3, stride: int = 1, padding: int = 1, dilation: int = 1) -> nn.Sequential:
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
        nn.LeakyReLU(0.2, True),
    )


class Head(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1)
        self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn3 = nn.ConvTranspose2d(16, 4, 4, 2, 1)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x: torch.Tensor, feat: bool = False) -> torch.Tensor | list[torch.Tensor]:
        x0 = self.cnn0(x)
        x = self.relu(x0)
        x1 = self.cnn1(x)
        x = self.relu(x1)
        x2 = self.cnn2(x)
        x = self.relu(x2)
        x3 = self.cnn3(x)
        if feat:
            return [x0, x1, x2, x3]
        return x3


class ResConv(nn.Module):
    def __init__(self, channels: int, dilation: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, 1, dilation, dilation=dilation, groups=1)
        self.beta = nn.Parameter(torch.ones((1, channels, 1, 1)), requires_grad=True)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.conv(x) * self.beta + x)


class IFBlock(nn.Module):
    def __init__(self, in_planes: int, channels: int = 64) -> None:
        super().__init__()
        self.conv0 = nn.Sequential(
            conv(in_planes, channels // 2, 3, 2, 1),
            conv(channels // 2, channels, 3, 2, 1),
        )
        self.convblock = nn.Sequential(
            ResConv(channels),
            ResConv(channels),
            ResConv(channels),
            ResConv(channels),
            ResConv(channels),
            ResConv(channels),
            ResConv(channels),
            ResConv(channels),
        )
        self.lastconv = nn.Sequential(
            nn.ConvTranspose2d(channels, 4 * 13, 4, 2, 1),
            nn.PixelShuffle(2),
        )

    def forward(self, x: torch.Tensor, flow: torch.Tensor | None = None, scale: float = 1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
        if flow is not None:
            flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False) * (1.0 / scale)
            x = torch.cat((x, flow), 1)
        feat = self.conv0(x)
        feat = self.convblock(feat)
        tmp = self.lastconv(feat)
        tmp = F.interpolate(tmp, scale_factor=scale, mode="bilinear", align_corners=False)
        flow_out = tmp[:, :4] * scale
        mask_out = tmp[:, 4:5]
        feat_out = tmp[:, 5:]
        return flow_out, mask_out, feat_out


class IFNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block0 = IFBlock(7 + 8, channels=192)
        self.block1 = IFBlock(8 + 4 + 8 + 8, channels=128)
        self.block2 = IFBlock(8 + 4 + 8 + 8, channels=96)
        self.block3 = IFBlock(8 + 4 + 8 + 8, channels=64)
        self.block4 = IFBlock(8 + 4 + 8 + 8, channels=32)
        self.encode = Head()

    def forward(
        self,
        x: torch.Tensor,
        timestep: float | torch.Tensor = 0.5,
        scale_list: list[float] | None = None,
        training: bool = False,
        fastmode: bool = True,
        ensemble: bool = False,
    ) -> tuple[list[torch.Tensor], torch.Tensor, list[torch.Tensor]]:
        del fastmode, ensemble
        if scale_list is None:
            scale_list = [8, 4, 2, 1]
        if not training:
            channel = x.shape[1] // 2
            img0 = x[:, :channel]
            img1 = x[:, channel:]
        else:
            img0 = x[:, :3]
            img1 = x[:, 3:6]
        if not torch.is_tensor(timestep):
            timestep = (x[:, :1].clone() * 0 + 1) * timestep
        else:
            timestep = timestep.repeat(1, 1, img0.shape[2], img0.shape[3])
        f0 = self.encode(img0[:, :3])
        f1 = self.encode(img1[:, :3])
        flow_list: list[torch.Tensor] = []
        merged: list[torch.Tensor] = []
        mask_list: list[torch.Tensor] = []
        warped_img0 = img0
        warped_img1 = img1
        flow: torch.Tensor | None = None
        mask: torch.Tensor | None = None
        feat: torch.Tensor | None = None
        blocks = [self.block0, self.block1, self.block2, self.block3, self.block4]
        for index, block in enumerate(blocks):
            if flow is None:
                flow, mask, feat = block(
                    torch.cat((img0[:, :3], img1[:, :3], f0, f1, timestep), 1),
                    None,
                    scale=scale_list[index],
                )
            else:
                wf0 = warp(f0, flow[:, :2])
                wf1 = warp(f1, flow[:, 2:4])
                flow_delta, mask, feat = block(
                    torch.cat((warped_img0[:, :3], warped_img1[:, :3], wf0, wf1, timestep, mask, feat), 1),
                    flow,
                    scale=scale_list[index],
                )
                flow = flow + flow_delta
            mask_list.append(mask)
            flow_list.append(flow)
            warped_img0 = warp(img0, flow[:, :2])
            warped_img1 = warp(img1, flow[:, 2:4])
            merged.append(warped_img0 * torch.sigmoid(mask) + warped_img1 * (1 - torch.sigmoid(mask)))
        return flow_list, mask_list[-1], merged

