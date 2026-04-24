## RIFE Black Frame Interpolation

基于 RIFE 的视频黑帧修复工具。它会先检测视频中的纯黑帧片段，再对满足条件的短片段做插帧修复，尽量恢复连续画面。

当前实现是流式两阶段流程：

1. 使用 FFmpeg 检测黑帧掩码。
2. 逐帧解码并写出，遇到可修复黑帧片段时调用 RIFE 推理。

---

## 功能特性

- 自动检测纯黑帧（灰度均值和方差都为 0）。
- 只修复短黑帧片段（长度可配置）。
- 片段需同时具备左/右锚帧才会修复（视频开头/结尾黑段会跳过）。
- 支持 `cpu` / `cuda` 设备推理。
- 支持 `fp32` / `fp16` / `bf16` 精度偏好（非 CUDA 会自动退回 `fp32`）。
- 支持 FFmpeg 解码路径：`cpu` 或 `nvdec`。
- 支持 GPU 片段调度模式：`auto` / `serial` / `parallel`。

---

## 环境要求

- Python >= 3.10
- 已安装 FFmpeg，并保证 `ffmpeg` 在系统 PATH 中可直接调用
- 建议使用 `uv` 管理依赖

项目依赖（见 `pyproject.toml`）：

- torch
- torchvision
- av
- opencv-python
- tqdm
- pyside6

---

## 安装

```bash
uv sync
```

如果你已经在本地创建并激活虚拟环境，也可以继续使用当前环境执行 `uv run ...`。

---

## 模型权重

程序默认从下面位置读取 RIFE 权重文件：

`src/flownet.pkl`

如果文件不存在，程序会报错：`RIFE weight file not found`。

请将可用的 `flownet.pkl` 放到该路径。

---

## 快速开始

### 1) 基本用法

```bash
uv run main.py -i input.avi -o output.avi
```

### 2) CUDA + FP16（示例）

```bash
uv run main.py -i .\test\usb2_sync_to_cam4.avi -o .\test\usb2_sync_to_cam4_out.avi -d cuda -w 4 -p fp16
```

### 3) 使用 NVDEC 解码

```bash
uv run main.py -i input.avi -o output.avi --decode-accel nvdec -d cuda
```

---

## 命令行参数

```text
-i, --input               输入视频路径（必填）
-o, --output              输出视频路径（必填）
--max-interp-frames       可插帧修复的最大连续黑帧数，默认 10
-d, --device              推理设备，如 cpu/cuda/cuda:0（默认自动）
-p, --precision           推理精度：fp32/fp16/bf16，默认 fp32
--decode-accel            解码路径：cpu/nvdec，默认 cpu
--gpu-parallel-mode       GPU 调度模式：auto/serial/parallel，默认 parallel
-w, --workers             最大并发片段 worker 数（默认自动）
```

查看完整帮助：

```bash
uv run main.py --help
```

---

## 修复规则说明

黑帧片段会在以下条件全部满足时才进行插值修复：

- 片段长度 `<= max-interp-frames`
- 片段前后都有有效非黑帧（左右锚帧）

不满足条件时，原黑帧会保留写出。

---

## 输出说明

- 输出视频通过 FFmpeg 写出。
- 当前写出参数为无损优先（`libx264rgb`, `rgb24`, `-crf 0`, `ultrafast`），文件体积可能较大。

---

## 性能与调优建议

- NVIDIA GPU 场景优先尝试：`-d cuda -p fp16 --decode-accel nvdec`。
- 如果显存紧张或稳定性优先，可切换：`--gpu-parallel-mode serial`。
- 可通过 `-w` 控制并发片段数，通常需结合显存与视频分辨率调参。

---

## 性能分析脚本

项目提供了 profiling 脚本：

```bash
uv run tests/profile_pipeline.py -i input.avi -d cuda -p fp16
```

它会输出检测、二次读取、推理、写出等阶段耗时统计。

---

## 常见问题

### 1) 报错找不到 `ffmpeg`

确认 FFmpeg 已安装，并且终端中可直接执行：

```bash
ffmpeg -version
```

### 2) 报错 `RIFE weight file not found`

确认 `src/flownet.pkl` 已放置且路径正确。

### 3) 没有黑帧被修复

可能原因：

- 黑帧段长度超过 `--max-interp-frames`
- 黑帧位于视频开头或结尾，缺少左右锚帧
- 原视频黑帧并非“纯黑帧”（非全 0）

---

## 目录概览

```text
main.py
src/
	cli.py
	interpolator.py
	backend/
		model_loader.py
		rife_backend.py
	io/
		ffmpeg_io.py
	models/
		rife_ifnet.py
tests/
	profile_pipeline.py
```
