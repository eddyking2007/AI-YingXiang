# AI映像使用的开源代码和模型

本项目的自有客户端代码按 [GNU AGPL 3.0](LICENSE) 提供。软件包含不同许可的组件。本仓库只发布客户端源码，不包含预训练模型、语音引擎可执行文件、音色和虚拟驱动。

| 组件 | 本项目的用法 | 许可与出处 |
| --- | --- | --- |
| Deep-Live-Cam | studio/swap.py 改写了人脸软蒙版及局部合成函数 | [上游版本 09fea18](https://github.com/hacksider/Deep-Live-Cam/tree/09fea18cb58980e9c60f2916ded0cb5ec7396619)，AGPL-3.0 |
| InsightFace | SCRFD 检测、ArcFace 特征、INSwapper 128 FP16 换脸 | [模型授权](https://github.com/deepinsight/insightface#license) 限非商业研究。代码 MIT 与预训练权重权限分开。模型来源为 [Deep-Live-Cam 文件库](https://huggingface.co/hacksider/deep-live-cam/tree/main)，文件与校验值见 studio/models.py |
| VCClient | 调用官方 v3.0.5 本地服务，通过其音频接口运行 RVC v2 | [官方版本](https://github.com/w-okada/voice-changer/releases/tag/v.3.0.5)，MIT，另见 runtime/voice 平台目录中的 LICENSE.txt 和 THIRD-PARTY-LICENSES.txt |
| 共享音频模型 | VCClient 官方下载的 HuBERT 与 AstraF0 | [说明](https://github.com/w-okada/voice-changer/blob/v.3/README_zh.md)。音色模型由用户另选，未随软件分发，下载窗口可查看各自条款 |
| ONNX Runtime、ONNX | 原生推理及权重读取 | [ONNX Runtime](https://github.com/microsoft/onnxruntime) MIT，[ONNX](https://github.com/onnx/onnx) Apache-2.0 |
| OpenCV、NumPy | 摄像头采集、图像和数值运算 | [OpenCV](https://github.com/opencv/opencv) Apache-2.0，[NumPy](https://github.com/numpy/numpy) BSD |
| PySide6、Qt | 桌面控件、事件及线程 | [Qt for Python](https://doc.qt.io/qtforpython-6/licenses.html)，动态加载，详见发行包的许可文件 |
| pyvirtualcam、cv2-enumerate-cameras | 设备输出和识别 | [pyvirtualcam](https://github.com/letmaik/pyvirtualcam)、[cv2-enumerate-cameras](https://github.com/lukehugh/cv2_enumerate_cameras)，pyvirtualcam 标注 GPL-2.0，组合分发前需核对版本兼容性与相关条款。其他组件详见各发行包许可 |
| CPython | Windows 与 Mac 运行环境 | [CPython](https://www.python.org/psf/license/) 和 [Astral 独立运行时](https://github.com/astral-sh/python-build-standalone) |

[OBS](https://obsproject.com/download)、[BlackHole](https://github.com/ExistentialAudio/BlackHole) 与 [VB-CABLE](https://vb-audio.com/Cable/) 可由组件向导从官方源下载并校验，再由用户通过官方界面安装。AI映像不分发微信，不修改微信程序，也不读取聊天记录。

安装向导中可选的示例音色「つくよみちゃん」来自 VCClient 的音色库。作者为夢前黎，使用前请阅读[模型条款](https://huggingface.co/wok000/vcclient_model/resolve/c46962577db8cf3fba2b3fc3526af98eb6611840/v2.1/sample/tsukuyomi/terms_of_use.txt)及[语料库说明](https://tyc.rei-yumesaki.net/material/corpus/)。该音色只能在 VCClient 中使用，不随本仓库分发。
