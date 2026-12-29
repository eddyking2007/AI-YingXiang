# 参与 AI映像

建议先从模拟设备测试开始，在独立分支中完成一个小改动。提交合并请求时说明用户看到的变化、测试系统、复现步骤及验证结果。跨平台功能只注明实际测试过的环境。

## 开发环境

使用 Python 3.11 创建虚拟环境，安装 `requirements.txt`。也可使用根目录启动脚本，带 `--prepare-only` 仅准备环境。Mac 的解释器是 `.venv/bin/python`，Windows 是 `runtime\win-x64\python\python.exe`。

- 基础测试运行 `python -m unittest discover -s tests -v`。无界面环境先设置 `QT_QPA_PLATFORM=offscreen`。
- 界面检查运行 `python main.py --check-ui`，自动预览测试卡后退出。已有经校验的研究模型时可追加 `--check-models`。0.5.11 起，模型自检会额外测试合成人像平移、歪头、离场遮挡及第二次有效检测后恢复。追加 `--cpu` 只对这次模型自检指定 CPU，不修改用户的加速选项。
- 虚拟摄像头发送时序可运行 `python -m unittest tests.test_output_cadence tests.test_video_timing tests.test_video_stalls tests.test_video_recovery`。模拟时钟覆盖快慢帧交替、慢写、停止、遮挡与重新确认。真实驱动和通话接收仍需单独验证。
- 有本地模型时可运行 `python -m tools.check_motion`。对同一组模拟帧开关防抖，扣除已知位移、平面旋转和缩放后，比较相邻有效帧的亮度差、失检数、开闭嘴切换和离场恢复。缺帧要单独记录。降低亮度差不能证明侧脸与参考照片一致。
- 真转头回归可用 [Intel 公开的头部姿态样片](https://github.com/intel-iot-devkit/sample-videos) 中的 `head-pose-face-detection-female.mp4` 和 `head-pose-face-detection-male.mp4`。按原顺序分别评测女片帧区间 [55,105)、[480,576)、[1340,1431)、[1470,1576)，男片 [220,275)、[1320,1421)、[1462,1561)。固定同一张授权照片，记录模型出图数、连续遮挡段和回正后恢复。还要检查眼睛、牙齿、下颌、偏航角和光线变化。重复发送旧帧不算新出图。
- 变更联动逻辑时覆盖启动、取消、音频超时、摄像头异常及重复停止。测试不得依赖真实通话、摄像头或私人素材。

### 复测同一段转头视频

先按软件提示准备研究模型。在源码目录运行以下命令。视频文件放在个人目录，不要提交。默认用程序绘制的头像作参考，也可加 `--source` 指定授权照片。

```sh
python -m studio.profile_model
python -m tools.check_turns /path/to/head-pose-face-detection-female.mp4 --start 1354 --count 66
python -m tools.check_turns /path/to/head-pose-face-detection-female.mp4 --start 1354 --count 66 --primary-only
```

第二条使用完整链路，第三条仅关闭侧脸复核，仍使用同版本的防抖和合成。加 `--mirror` 可复查镜像，加 `--fps 8` 以每秒 8 帧的时钟模拟遮挡逻辑。模拟时钟与模型实际速度分开。程序不连接摄像头、不写入画面。输出的 `+` 为新画面，`=` 为停留，`?` 为重新确认，`-` 为遮挡。检测结果和人眼观感需分别验收。

### 复测移动中的侧脸

取原片的一帧，生成 29 个已知位置。用平移、平面旋转和缩放检查同一张脸经过不同检测位置时会不会突然丢失。可加 `--source` 指定同一张测试照片。

```sh
python -m tools.check_turns head-pose-face-detection-female.mp4 --start 1371 --motion-cycle
python -m tools.check_turns head-pose-face-detection-female.mp4 --start 1371 --motion-cycle --mirror
```

此项固定使用一帧原片，请省略 `--count` 和 `--fps`。任一位置未生成会打印序号和原因并返回非零退出码。程序逆向补偿已知移动，计算中心 108×136 区域相邻有效帧的灰度平均绝对差。缺帧两侧不配对。0.5.16 起同时输出每组的 P90、最大值及首次达到最大值的两个运动位置。位置从 0 到 28，和原片帧号分开计数。逐组使用同一张授权照片和相同画质，分别检查平均变化与最差帧，避免平均改善掩盖局部跳变。结果包含插值误差，仍须用真实转头、眨眼和说话的视频复测。参考[0.5.16 测试记录](docs/turn-0.5.16.md)。

检查侧脸下唇是否和唇缝连成暗块，可以执行 `python -m tools.check_turns clip.mp4 --source photo.png --start 0 --count 60 --measure-profile-lip`。选择闭嘴转头片段。仅用原片判断取景与样本资格，输出列出亮度差偏低的原片帧号，以及扣除原片变化后，相邻可测帧的平均和最大亮度差变化。跳过失检、遮挡和不可测帧之间的间隔。换用镜像时另加 `--mirror`。深色唇妆、露齿和阴影会影响读数，请连同可测帧数一起记录。[查看复测方法](docs/turn-0.5.15.md)。

### 复测重新入镜

在指定的原片帧之前插入半秒空画面，检查检测失败后是否清掉上一次定位，是否切换到遮挡卡，以及恢复时是否等待第二次有效检测。可以一次插入多处。下面的例子分别测左侧脸和镜像快速转头。

```sh
python -m tools.check_turns head-pose-face-detection-female.mp4 --start 1354 --count 62 --return-at 1360 --return-at 1370 --return-at 1398 --return-at 1410
python -m tools.check_turns head-pose-face-detection-female.mp4 --start 506 --count 33 --mirror --return-at 509 --return-at 516 --return-at 524 --return-at 531
```

帧号从 0 开始，与原片一致。首次离场前没有新画面，或任一段没有恢复，命令返回非零退出码。插入的空画面不计入原片帧数和处理耗时。此处按原片顺序逐帧推理，不能推算真实摄像头或微信通话的等待时间。

### 从画面四边移出和返回

选取原片中连续 35 帧都能检测到单人的位置。此命令固定按每秒 12 帧模拟四个方向，逐帧平移画面及其原始关键点，中间留出半秒空画面。结果列出原片关键点平移后已经出界、引擎仍生成换脸的帧号。原片检测也是估计值，请对照实际画面判断。

```sh
python -m tools.check_turns head-pose-face-detection-female.mp4 --start 55 --sweep-edges
python -m tools.check_turns head-pose-face-detection-male.mp4 --start 220 --sweep-edges
```

加号是新画面，等号是短暂保留，减号是遮挡，问号是等待确认。关键点出界仍生成、未完成遮挡或未确认就显示、结尾未稳定恢复时返回非零退出码。更多参数和结果见[四边移动复测](docs/turn-0.5.9.md)。

### 复测眨眼和嘴型

两端安装包都包含约 4.9 MB 的 Face Mesh V2。源码版可提前运行 `python -m studio.mesh_model` 缓存。运行前按上一节准备模型，以下命令不打开摄像头，不保存人脸或视频。

```sh
python -m tools.check_turns /path/to/head-pose-face-detection-female.mp4 --start 811 --count 9 --measure-expression --without-expression
python -m tools.check_turns /path/to/head-pose-face-detection-female.mp4 --start 811 --count 9 --measure-expression
```

两次使用同一张参考照。第一条关闭校正，第二条开启。程序在最终输出上重测眼睛和嘴部的开合比例，报告可测帧数、平均绝对误差和闭眼命中。`mean absolute change error` 比较相邻帧的开合变化是否跟上原片，跳过停留、遮挡、等待确认和定位失败，不跨缺帧比较。复用运行时模型会有测量偏差。该命令适合快速排查，不能直接复现使用另一套裁剪、全画面测量和参考照的[对照报告](docs/expression-0.5.3.md)。另请人工逐帧检查眼尾、牙齿和嘴角。

### 复测侧脸暗斑和停顿

用同一张获准单人照替换下方的 `portrait.png`。这段包含两次侧脸闭眼。去掉 `--cpu` 可用自动加速另测一轮。

```sh
python -m tools.check_turns head-pose-face-detection-female.mp4 --start 1527 --count 20 --source portrait.png --cpu --measure-profile-eye --without-expression
python -m tools.check_turns head-pose-face-detection-female.mp4 --start 1527 --count 20 --source portrait.png --cpu --measure-profile-eye
```

检查原片和成片在同一侧可见眼的开度。开度不超过 0.12 算闭眼，至少 0.22 算明显睁眼。输出含原片帧号、未测帧、闭眼命中和误闭。零配对返回非零退出码。这个命令复用了产品的定位模型，需要结合[人工逐帧检查](docs/turn-0.5.5.md)，不要只看命中率。模拟帧时钟不能用来衡量真实处理速度。

先运行下列模拟测试。额外使用真实模型时，按[局部对照记录](docs/profile-0.5.4.md)复查女片 1494–1515 帧的可见嘴角、男片 1475–1477 帧的远侧睫毛和 1483–1493 帧的远侧眉梢。两版固定相同原片、参考照、分辨率、模型和播放顺序。记录不能定位的帧以及相邻帧的变化，不能只挑出图成功的截图。

```sh
python -m unittest discover -s tests -p "test_profile_and_occlusion.py"
python -m unittest discover -s tests -p "test_video_recovery.py"
python -m unittest discover -s tests -p "test_glints.py"
```

## 构建与反馈

在 Apple 芯片 Mac 上，使用 Python 3.11 安装项目依赖和 PyInstaller 6.22.3 后运行 `python tools/build_macos.py`，生成本地签名的应用和用户级 PKG，未经过 Apple 公证。可用 `installer -dominfo -pkg dist/*-macOS-arm64.pkg` 确认安装范围为当前用户。

Windows 11 x64 构建需要 Python 3.11、`packaging`、NSIS 3.10 或更高的 3.x 版。将 `makensis` 加入 PATH。安装 7-Zip 后在项目根目录运行以下命令，可完成环境准备、构建和解包核验。只构建时可省略 `--verify`。

```powershell
python tools/build_windows_installer.py --verify
```

在干净的测试账号中验证安装、离线启动、覆盖安装和卸载。确认个人模型目录不会被升级和卸载删除。详见 [Windows 构建工作流](.github/workflows/windows.yml)。构建安装包时会校验并包含 Real-ESRGAN General x4v3，缺少时会从固定版本下载约 4.9 MB。可提前运行 `python -m studio.superres` 缓存。构建还会校验并打包约 233 KB 的 YuNet 模型和许可。构建会校验并打包对应平台的 VCClient 3.0.5 服务二进制及两份许可文件，排除人脸和音色权重。发布二进制前请核对每项依赖的许可和通知。

请勿提交运行目录、模型、密钥、个人截图、日志或录音。引入新组件时，更新 THIRD_PARTY.md 并说明来源。问题报告请列出系统、微信和驱动版本、设备选择、本机及对端分别观察到的现象。涉及敏感信息时请勿在公开 Issue 贴出详情。

## 发布与自动更新

1. 在 `studio/__init__.py` 提升三段版本号，同步版本说明，按上文构建两端并验证。将两个带版本号的安装包放到同一个 `dist/` 下。
2. 执行 `python tools/prepare_release.py`。只上传 `dist/版本号/` 中的 `AI-YingXiang-Windows-x64-Setup.exe`、`AI-YingXiang-macOS-arm64.pkg` 和 `SHA256SUMS.txt`。文件名固定，版本由标签区分。
3. 在对应提交创建 GitHub Release，标签使用 `v主版本.次版本.补丁号`。检查附件完整后再发布并设为 Latest。草稿、Pre-release、只推代码或单独创建标签均不会触发客户端更新。不要替换已公开的同版本文件。
4. 逐一验证首页下载链接和 SHA-256。运行 `python main.py --check-updates` 检查当前版本连接。使用上一版本安装版验证发现、取消、再次下载、安装重启和个人数据保留。Windows 需用安装器创建的快捷方式，Mac 在个人「应用程序」中启动。

安装包摘要来自 GitHub Release API，能发现文件损坏和下载内容不符。它无法替代发行商签名。发布者应保护仓库写入权限。
