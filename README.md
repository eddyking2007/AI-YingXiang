# AI映像

本地运行的桌面音视频工具。可单独预览单人换脸、单独使用 AI 变声，或同时将两路效果送到虚拟设备，供电脑版微信等通话软件选用。

**内测版 · 0.4.0**　面向 Windows 11 x64 和 macOS 14 以上的 Apple 芯片 Mac。已在 Mac 验证界面和合成素材处理。Windows 真机、虚拟驱动与微信对端通话仍待验证。使用前请确认素材和模型的使用权限，并告知对方使用了 AI 效果。

![AI映像 0.4 主界面，使用模拟摄像头列表](assets/preview.png)

## 安装和首次使用

| 平台 | 安装文件 | 安装后打开 |
| --- | --- | --- |
| Apple 芯片 Mac，macOS 14+ | `AI映像-0.4.0-macOS-arm64.pkg` | 个人「应用程序」中的 AI映像 |
| Windows 11 x64 | `AI映像-0.4.0-Windows-x64-Setup.exe` | 开始菜单中的 AI映像 |

安装版包含 Python 与应用依赖。测试构建尚未使用发行商证书签名，Mac 版未经 Apple 公证。系统可能拦截下载的程序。当前仓库提供源码与构建脚本，安装文件在本地构建输出中，GitHub 的 Download ZIP 是源码。

1. **选用途**。在「微信通话想用什么效果？」中选「换脸＋变声」「只换脸」或「只变声」。想离线看预览可先点「试用测试卡」，不会采集声音和画面。
2. **点「开始准备」**。阅读并确认适用的模型条款。只下载缺失、已选择的项目。建议预留 2 GB，网速会影响耗时。模型及音色需要从官方来源获取。下载失败可以单独重试，已有的文件会复用。
3. **完成设备安装**。按主按钮提示打开需要的官方安装包，按系统要求安装、授权或重启。重新打开程序，通过「安装与检测」复检。检测到设备只说明本机可以列出它。
4. **开启效果**。按下表准备后，点右下角按钮。第一次在微信内确认摄像头和麦克风。AI映像不会修改微信、代接通话或更改默认设备。

| 想要的效果 | 准备内容 | 开始和停止 |
| --- | --- | --- |
| 换脸＋变声 | 单人正脸照、实体摄像头、音色、麦克风和两种虚拟设备 | 点「开启换脸和变声」。声音启动前对外显示遮挡卡。结束点「全部停止」 |
| 只换脸 | 照片、摄像头和 OBS 虚拟摄像头 | 点「开启微信换脸」。原声仍可能通过微信传出 |
| 只变声 | 音色、麦克风和虚拟声卡 | 点「开启微信变声」，再点停止。需要本机试听时，先选耳机并确认 |

**下次使用**　程序记住通话模式。仅主动勾选「下次记住这张照片的路径」才会保留路径。照片、音色、设备可用且授权已完成时，可直接点击启动。上次指定的设备或音色失效时请手动重新选择。程序不会自动发起通话，也无法判断对方收到的内容。

**从源码运行**　[下载并完整解压源码](https://github.com/eddyking2007/AI-YingXiang/archive/refs/heads/main.zip)，双击 `Windows启动.bat` 或 `Mac启动.command`，首次联网准备环境。构建安装包见[贡献指南](CONTRIBUTING.md)。已验证的范围和仍待完成的实机检查见[通话验收清单](docs/acceptance.md)。

## 接入电脑版微信

只为需要的通路安装驱动。视频安装 [OBS Studio](https://obsproject.com/download)，Mac 使用 OBS 30 或更新版并按提示批准[摄像头扩展](https://obsproject.com/kb/virtual-camera-troubleshooting)。Mac 安装 OBS 时将应用拖入「应用程序」。首次启用后停止 OBS 的虚拟摄像头并退出 OBS，让 AI映像使用发送端。音频按系统安装下表所列驱动。点「微信怎么选」可查看当前模式所需的设备名。

| 系统 | 音频驱动 | AI映像的变声输出 | 微信的麦克风 |
| --- | --- | --- | --- |
| Windows | [VB-CABLE](https://vb-audio.com/Cable/) | CABLE Input | CABLE Output |
| Mac | [VB-Cable](https://vb-audio.com/Cable/) 或 [BlackHole 2ch](https://existential.audio/blackhole/) | 选择已安装的虚拟声卡 | 与 AI映像的输出同名 |

微信摄像头选 **OBS Virtual Camera**，扬声器选耳机。首次测试先遮住实体镜头、将实体麦克风硬件静音，用测试卡和知情朋友确认设备。微信可能先开默认设备，每次通话请复核。单路模式下，另一路需在微信内自行关闭。

## 数据和限制

- 图像与声音在本机处理。程序不录制通话。下载依赖、引擎和模型需要联网。语音服务只监听本机回环地址，使用临时访问令牌。照片路径默认不保存。
- 客户端保留画面中的 AI 标识。未检测到单人脸时尝试显示遮挡卡。变声失败时，联动模式请求停止对外视频输出。跟踪误差、硬件断开和微信自行切换设备都可能暴露原始画面或声音。请勿依赖本工具匿名。
- 仓库不含人脸权重、声音模型、第三方引擎二进制或虚拟驱动。现用 [InsightFace 预训练模型](https://github.com/deepinsight/insightface#license) 限非商业研究。应用源代码采用 [AGPL-3.0](LICENSE)，各依赖及音色另有[使用条款](THIRD_PARTY.md)。

## 开发与验证

Python 3.11 和 PySide6 负责同一套界面与会话逻辑。图像用 OpenCV 和 ONNX Runtime，Mac 优先 Core ML，Windows 优先 DirectML。语音使用 VCClient 的本地服务。无需云端账号、数据库或 API 密钥。

| 目录 | 内容 |
| --- | --- |
| `studio/modes.py`、`studio/setup.py`、`studio/drivers.py` | 准备组件、检查设备、校验官方安装包 |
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
