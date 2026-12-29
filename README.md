# AI映像

本地运行的桌面音视频工具。可单独预览单人换脸、单独使用 AI 变声，或同时将两路效果送到虚拟设备，供电脑版微信等通话软件选用。

**开发预览版 · 0.2.0**　面向 Windows 11 x64 和 macOS 14 以上的 Apple 芯片 Mac。已在 Mac 验证界面和合成素材处理。Windows 真机、虚拟驱动与微信对端通话仍待验证。使用前请确认素材和模型的使用权限，并告知对方使用了 AI 效果。

![AI映像桌面客户端，模拟无摄像头环境](assets/preview.png)

## 先试用，不用填配置

[下载源码 ZIP](https://github.com/eddyking2007/AI-YingXiang/archive/refs/heads/main.zip) 并完整解压到可写目录。首次准备需要联网，启动脚本在项目内准备 Python 3.11 和依赖，不修改系统默认 Python。

| 电脑 | 启动方法 |
| --- | --- |
| Windows 11 x64 | 双击 `Windows启动.bat`，等待窗口出现。使用时保留启动窗口。 |
| Apple 芯片 Mac | 双击 `Mac启动.command`。若解压后没有执行权限，在项目目录运行 `bash Mac启动.command`。 |

打开「画面」并点 **试用测试卡**。无需照片、音色、模型、摄像头或虚拟驱动即可检查本机预览。不会自动接听微信，也不会修改微信设置。

## 只开启需要的功能

- **只用画面**　选择一张获准使用的单人正脸照和实体摄像头，点「开始预览」。首次使用会显示人脸模型条款，确认适用后按需下载约 469 MB。建议从流畅模式开始。
- **只用声音**　打开「声音」，等待语音引擎和共享组件准备完成。核对所选音色条款后下载，或导入可信的 RVC v2 `.pth`。输入选实体麦克风，输出选耳机试听，或选下表的虚拟声卡，再点「开启变声」。
- **两路一起用**　选好音色与虚拟声卡，回到「画面」，勾选「开启虚拟摄像头时同时变声」，点「开启双路输出」。等待变声运行时，虚拟摄像头显示遮挡卡。结束通话后点「全部停止」。

## 接入电脑版微信

只为需要的通路安装驱动。视频安装 [OBS Studio](https://obsproject.com/download)，Mac 使用 OBS 30 或更新版并按提示批准[摄像头扩展](https://obsproject.com/kb/virtual-camera-troubleshooting)。首次启用后停止 OBS 的虚拟摄像头并退出 OBS，让 AI映像使用发送端。音频按系统安装下表所列驱动。程序内也有「微信接入指南」。

| 系统 | 音频驱动 | AI映像的变声输出 | 微信的麦克风 |
| --- | --- | --- | --- |
| Windows | [VB-CABLE](https://vb-audio.com/Cable/) | CABLE Input | CABLE Output |
| Mac | [BlackHole 2ch](https://existential.audio/blackhole/) | BlackHole 2ch | BlackHole 2ch |

微信摄像头选 **OBS Virtual Camera**，扬声器选耳机。首次测试先遮住实体镜头、将实体麦克风硬件静音，用测试卡和知情朋友确认设备。微信可能先开默认设备，每次通话请复核。单路模式下，另一路需在微信内自行关闭。

## 数据和限制

- 图像与声音在本机处理。程序不录制通话。下载依赖、引擎和模型需要联网。语音服务只监听本机回环地址，使用临时访问令牌。照片路径默认不保存。
- 客户端保留画面中的 AI 标识。未检测到单人脸时尝试显示遮挡卡。变声失败时，联动模式请求停止对外视频输出。跟踪误差、硬件断开和微信自行切换设备都可能暴露原始画面或声音。请勿依赖本工具匿名。
- 仓库不含人脸权重、声音模型、第三方引擎二进制或虚拟驱动。现用 [InsightFace 预训练模型](https://github.com/deepinsight/insightface#license) 限非商业研究。应用源代码采用 [AGPL-3.0](LICENSE)，各依赖及音色另有[使用条款](THIRD_PARTY.md)。

## 开发与验证

Python 3.11 和 PySide6 负责同一套界面与会话逻辑。图像用 OpenCV 和 ONNX Runtime，Mac 优先 Core ML，Windows 优先 DirectML。语音使用 VCClient 的本地服务。无需云端账号、数据库或 API 密钥。

| 目录 | 内容 |
| --- | --- |
| `studio/window.py`、`studio/sound.py` | 窗口、设备建议、联动启停 |
| `studio/video.py`、`studio/swap.py`、`studio/models.py` | 摄像头、推理、合成、模型校验与输出 |
| `studio/voice.py`、`studio/vcclient.py` | 音色、变声服务及音频设备 |
| `tests/`、`tools/` | 自动化测试、合成素材自检和打包 |

已准备好 Python 环境时，在项目目录运行以下命令。测试使用模拟设备。没有本地模型时会跳过相应集成用例。

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python main.py --check-ui
```

详见[贡献指南](CONTRIBUTING.md)和[版本记录](CHANGELOG.md)。提交问题时请去除人脸、声音、账号信息和私人路径。
