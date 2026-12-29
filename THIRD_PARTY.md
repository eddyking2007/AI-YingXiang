# AI映像使用的开源代码和模型

本项目的自有客户端代码按 [GNU AGPL 3.0](LICENSE) 提供。软件包含不同许可的组件。Git 源码树不包含预训练模型、语音引擎可执行文件、音色和虚拟驱动。本版本的安装包内置下表所列 VCClient 服务、Real-ESRGAN、YuNet 和 Face Mesh 组件。

| 组件 | 本项目的用法 | 许可与出处 |
| --- | --- | --- |
| Deep-Live-Cam | studio/swap.py 改写了人脸软蒙版及局部合成函数 | [上游版本 09fea18](https://github.com/hacksider/Deep-Live-Cam/tree/09fea18cb58980e9c60f2916ded0cb5ec7396619)，AGPL-3.0 |
| InsightFace | SCRFD 检测、ArcFace 特征、INSwapper 128 FP16 换脸 | [模型授权](https://github.com/deepinsight/insightface#license) 限非商业研究。代码 MIT 与预训练权重权限分开。模型来源为 [Deep-Live-Cam 文件库](https://huggingface.co/hacksider/deep-live-cam/tree/main)，文件与校验值见 studio/models.py |
| YuNet | 内置辅助人脸检测模型，用于侧脸检测 | [OpenCV Zoo 固定版本](https://github.com/opencv/opencv_zoo/tree/f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet) · [MIT 许可原文](assets/YuNet.LICENSE.md) |
| MediaPipe Face Mesh V2 | 在本机定位 478 个面部关键点，辅助判断眼睛和嘴部的开合 | [Google 模型说明](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf) · [Nardo Creations 的 ONNX 转换版](https://huggingface.co/NardoCreations/mediapipe-face-onnx) · [Apache 2.0 许可原文](assets/FaceMesh.LICENSE.txt) |
| Real-ESRGAN General x4v3 | 安装包内置通用图像超分辨率模型，处理已合成的人脸区域 | [上游项目及模型](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0) · [ONNX 文件](https://huggingface.co/tamnvcc/Real-ESRGAN-General-x4v3_float/blob/5d54986bf904e8d88e3b0a26957ff40e3af7463c/onnx/model.onnx) · 上游项目许可见下文 |
| VCClient | Windows 与 Mac 安装包内置官方 v3.0.5 本地服务，通过其音频接口运行 RVC v2 | [官方版本](https://github.com/w-okada/voice-changer/releases/tag/v.3.0.5)，MIT。随附原始 LICENSE.txt 和 THIRD-PARTY-LICENSES.txt，Windows 位于应用目录的 `assets/vcclient/`，Mac 位于应用包内 `Contents/Resources/assets/vcclient/` |
| 共享音频模型 | VCClient 官方下载的 HuBERT 与 AstraF0 | [说明](https://github.com/w-okada/voice-changer/blob/v.3/README_zh.md)。音色模型由用户另选，未随软件分发，下载窗口可查看各自条款 |
| ONNX Runtime、ONNX | 原生推理及权重读取 | [ONNX Runtime](https://github.com/microsoft/onnxruntime) MIT，[ONNX](https://github.com/onnx/onnx) Apache-2.0 |
| OpenCV、NumPy | 摄像头采集、图像和数值运算 | [OpenCV](https://github.com/opencv/opencv) Apache-2.0，[NumPy](https://github.com/numpy/numpy) BSD |
| PySide6、Qt | 桌面控件、事件及线程 | [Qt for Python](https://doc.qt.io/qtforpython-6/licenses.html)，动态加载，详见发行包的许可文件 |
| pyvirtualcam、cv2-enumerate-cameras | 设备输出和识别 | [pyvirtualcam](https://github.com/letmaik/pyvirtualcam)、[cv2-enumerate-cameras](https://github.com/lukehugh/cv2_enumerate_cameras)，pyvirtualcam 标注 GPL-2.0，组合分发前需核对版本兼容性与相关条款。其他组件详见各发行包许可 |
| CPython | Windows 与 Mac 运行环境 | [CPython](https://www.python.org/psf/license/) 和 [Astral 独立运行时](https://github.com/astral-sh/python-build-standalone) |

[OBS](https://obsproject.com/download)、[BlackHole](https://github.com/ExistentialAudio/BlackHole) 与 [VB-CABLE](https://vb-audio.com/Cable/) 可由组件向导从官方源下载并校验，再由用户通过官方界面安装。AI映像不分发微信，不修改微信程序，也不读取聊天记录。

安装向导中可选的示例音色「つくよみちゃん」来自 VCClient 的音色库。作者为夢前黎，使用前请阅读[模型条款](https://huggingface.co/wok000/vcclient_model/resolve/c46962577db8cf3fba2b3fc3526af98eb6611840/v2.1/sample/tsukuyomi/terms_of_use.txt)及[语料库说明](https://tyc.rei-yumesaki.net/material/corpus/)。该音色只能在 VCClient 中使用，不随本仓库分发。

## VCClient

首次准备变声时，安装版会校验并展开当前系统对应的服务与两份许可文件到个人数据目录下的 `runtime/voice/平台名称/`。已有引擎通过校验会直接复用。源码版按需从上游下载。服务、许可文件和上游发布包的 SHA-256 见 `studio/vcclient.py`。共享语音模型、音色和用户配置均不随包分发。

## YuNet

Windows 安装包和便携包将模型与许可放在 `assets/`，Mac 版放在应用包内的 `Contents/Resources/assets/`。构建时获取固定版本的 `face_detection_yunet_2023mar.onnx` 并校验 232,589 字节及 SHA-256 `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`。源码用户可运行 `python -m studio.profile_model` 准备该模型。客户端启动时只读取本地文件，缺失或损坏时继续使用主检测器。

## MediaPipe Face Mesh V2

模型作者为 Google 的 Geng Yan 和 Ivan Grishchenko。Nardo Creations 将 Google MediaPipe Face Landmarker 的模型从 TFLite 转为 ONNX。本项目从[固定版本的下载包](https://huggingface.co/NardoCreations/mediapipe-face-onnx/blob/253c4f079ea8ec964c914ba6de237b7c62762197/mediapipe-face.pack)原样提取 `mesh`，保存为 `face_mesh_v2.onnx`，不分发同一下载包中的另一个检测器。

Windows 安装包和便携包在 `assets/` 中提供模型和 `FaceMesh.LICENSE.txt`，Mac 版放在 `Contents/Resources/assets/`。源码用户可运行 `python -m studio.mesh_model` 准备模型。客户端运行时只读取本机已通过校验的模型。文件缺失或损坏时跳过这项辅助检测。

| 文件 | 字节数 | SHA-256 |
| --- | ---: | --- |
| `mediapipe-face.pack` | 5,339,551 | `69f881ea5961e8b8fecc5076ae5c5559e284f7bc22c1859ed19900b9069e3b98` |
| `face_mesh_v2.onnx` | 4,921,008 | `336896759881634ebf1121fe161e95abf1eaae697779d02a9eab04f53b1f0784` |

## Real-ESRGAN

源码不含此模型。如需在源码版启用，可在项目目录运行 `python -m studio.superres`。安装包构建时复用已校验文件或从上述固定版本获取，客户端运行时不会自动下载。SHA-256 为 `83adcbbe5f96dc323c839abef6ca540e719bbdbd4c1bc91ffc7526f83073bedf`。

[Real-ESRGAN 上游项目许可](https://github.com/xinntao/Real-ESRGAN/blob/v0.3.0/LICENSE)为 BSD-3-Clause。[ONNX 转换仓库](https://huggingface.co/tamnvcc/Real-ESRGAN-General-x4v3_float)未单列权重许可，公开再分发前需确认相关授权。

```text
BSD 3-Clause License

Copyright (c) 2021, Xintao Wang
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
