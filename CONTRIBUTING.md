# 参与 AI映像

建议先从模拟设备测试开始，在独立分支中完成一个小改动。提交合并请求时说明用户看到的变化、测试系统、复现步骤及验证结果。跨平台功能只注明实际测试过的环境。

## 开发环境

使用 Python 3.11 创建虚拟环境，安装 `requirements.txt`。也可使用根目录启动脚本，带 `--prepare-only` 仅准备环境。Mac 的解释器是 `.venv/bin/python`，Windows 是 `runtime\win-x64\python\python.exe`。

- 基础测试运行 `python -m unittest discover -s tests -v`。无界面环境先设置 `QT_QPA_PLATFORM=offscreen`。
- 界面检查运行 `python main.py --check-ui`，自动预览测试卡后退出。已有经校验的研究模型时可追加 `--check-models`。
- 变更联动逻辑时覆盖启动、取消、音频超时、摄像头异常及重复停止。测试不得依赖真实通话、摄像头或私人素材。

## 构建与反馈

Mac 可在环境安装 PyInstaller 6.22.3 后运行 `python tools/build_macos.py`。本地签名的应用未经过 Apple 公证。Windows 可在 PowerShell 中使用 `.\tools\windows.ps1 -PackageDirectory .\dist\AIYingXiang` 构建便携目录。公开构建默认排除模型，发布二进制前请核对每项依赖的许可和通知。

请勿提交运行目录、模型、密钥、个人截图、日志或录音。引入新组件时，更新 THIRD_PARTY.md 并说明来源。问题报告请列出系统、微信和驱动版本、设备选择、本机及对端分别观察到的现象。涉及敏感信息时请勿在公开 Issue 贴出详情。
