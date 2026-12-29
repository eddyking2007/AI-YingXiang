; Unicode NSIS bootstrapper for a private, per-user x64 Python runtime.
Unicode true
RequestExecutionLevel user
ManifestDPIAware true
!include "MUI2.nsh"
!include "x64.nsh"
!include "LogicLib.nsh"
!define PRODUCT "AI映像"
!define HOME "$LOCALAPPDATA\Programs\AIYingXiang"
!define KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\AIYingXiang"
Name "${PRODUCT}"
OutFile "AIYingXiang.exe"
InstallDir "${HOME}"
BrandingText "${PRODUCT}  ${VERSION}"
VIProductVersion "${VERSION}.0"
VIAddVersionKey /LANG=2052 "ProductName" "${PRODUCT}"
VIAddVersionKey /LANG=2052 "FileDescription" "${PRODUCT} Windows x64 安装程序"
VIAddVersionKey /LANG=2052 "FileVersion" "${VERSION}"
VIAddVersionKey /LANG=2052 "ProductVersion" "${VERSION}"
VIAddVersionKey /LANG=2052 "LegalCopyright" "AIYingXiang contributors"
SetCompressor zlib
ShowInstDetails nevershow
ShowUninstDetails nevershow
AutoCloseWindow true
!define MUI_ICON "app\AIYingXiang.ico"
!define MUI_UNICON "app\AIYingXiang.ico"
!define MUI_WELCOMEPAGE_TITLE "安装 ${PRODUCT}"
!define MUI_WELCOMEPAGE_TEXT "将在桌面和开始菜单创建快捷方式。更新前请先退出 ${PRODUCT}，你的设置和模型将保留。$\r$\n$\r$\n安装完成后自动打开应用，不会开启摄像头或麦克风。首次接入微信时，按提示准备模型并安装虚拟设备。"
InstallButtonText "安装并打开"
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "SimpChinese"

Var Stage
Var Old
Var Failure

Function .onInit
    SetShellVarContext current
    SetRegView 64
    StrCpy $INSTDIR "${HOME}"
    ${Unless} ${IsNativeAMD64}
        MessageBox MB_OK|MB_ICONSTOP "此版本需要 Intel 或 AMD 的 64 位 Windows。" /SD IDOK
        Abort
    ${EndUnless}
FunctionEnd

Function .onInstSuccess
    IfSilent done
    SetOutPath "$INSTDIR\app"
    ClearErrors
    Exec '"$INSTDIR\app\python\pythonw.exe" -E -s -B -X utf8 "$INSTDIR\app\main.py"'
    IfErrors 0 done
    MessageBox MB_OK|MB_ICONEXCLAMATION "安装已完成。无法自动打开应用，请从桌面或开始菜单打开 AI映像。"
done:
FunctionEnd

Section
    StrCpy $Old ""
    IfFileExists "$INSTDIR\*.*" 0 ready
    ReadRegStr $0 HKCU "${KEY}" "InstallLocation"
    StrCmp $0 $INSTDIR 0 conflict
    IfFileExists "$INSTDIR\app\.installed" 0 conflict
    IfFileExists "$INSTDIR\app\runtime\*.*" conflict
    IfFileExists "$INSTDIR\previous\*.*" conflict
    StrCpy $Old "$INSTDIR\previous"
    Goto ready
conflict:
    MessageBox MB_OK|MB_ICONSTOP "已有同名文件夹，无法安全覆盖。请检查 $INSTDIR。" /SD IDOK
    Abort
ready:
    StrCpy $Failure "请关闭正在运行的 AI映像，检查磁盘空间和安装目录的写入权限后重试。"
    CreateDirectory "$INSTDIR"
    ClearErrors
    GetTempFileName $Stage "$INSTDIR"
    IfErrors failed
    Delete "$Stage"
    CreateDirectory "$Stage"
    IfErrors failed
    SetOutPath "$Stage"
    DetailPrint "正在安装 AI映像和音视频组件…"
    File /r "app\*.*"
    SetOutPath "$Stage"
    DetailPrint "正在检查启动环境…"
    StrCpy $Failure "音视频组件无法加载。请检查 Microsoft Visual C++ x64 运行库。若使用 Windows N，请先在系统可选功能中安装媒体功能包并重启。"
    nsExec::ExecToLog /TIMEOUT=90000 '"$Stage\python\python.exe" -IB -c "import os, sys; sys.path.insert(0, os.getcwd()); import main, cv2, numpy, onnx, onnxruntime, pyvirtualcam, cv2_enumerate_cameras"'
    Pop $0
    StrCmp $0 "0" 0 cleanup
    StrCpy $Failure "无法更新应用。请退出正在运行的 AI映像，检查安装目录的写入权限后重试。"
    SetOutPath "$INSTDIR"
    ClearErrors
    WriteUninstaller "$Stage\Uninstall.exe"
    IfErrors cleanup
    ClearErrors
    StrCmp $Old "" publish
    Rename "$INSTDIR\app" "$Old"
    IfErrors cleanup
publish:
    ClearErrors
    Rename "$Stage" "$INSTDIR\app"
    IfErrors rollback
    SetOutPath "$INSTDIR\app"
    CreateShortcut "$DESKTOP\${PRODUCT}.lnk" "$INSTDIR\app\python\pythonw.exe" '-E -s -B -X utf8 "$INSTDIR\app\main.py"' "$INSTDIR\app\AIYingXiang.ico"
    CreateShortcut "$SMPROGRAMS\${PRODUCT}.lnk" "$INSTDIR\app\python\pythonw.exe" '-E -s -B -X utf8 "$INSTDIR\app\main.py"' "$INSTDIR\app\AIYingXiang.ico"
    WriteRegStr HKCU "${KEY}" "DisplayName" "${PRODUCT}"
    WriteRegStr HKCU "${KEY}" "DisplayVersion" "${VERSION}"
    WriteRegStr HKCU "${KEY}" "InstallLocation" "$INSTDIR"
    WriteRegStr HKCU "${KEY}" "DisplayIcon" "$INSTDIR\app\AIYingXiang.ico"
    WriteRegStr HKCU "${KEY}" "UninstallString" '"$INSTDIR\app\Uninstall.exe"'
    WriteRegStr HKCU "${KEY}" "QuietUninstallString" '"$INSTDIR\app\Uninstall.exe" /S'
    WriteRegDWORD HKCU "${KEY}" "NoModify" 1
    WriteRegDWORD HKCU "${KEY}" "NoRepair" 1
    StrCmp $Old "" done
    RMDir /r "$Old"
    Goto done
rollback:
    StrCmp $Old "" cleanup
    Rename "$Old" "$INSTDIR\app"
cleanup:
    SetOutPath "$TEMP"
    RMDir /r "$Stage"
    RMDir "$INSTDIR"
failed:
    MessageBox MB_OK|MB_ICONSTOP "安装未完成。$Failure" /SD IDOK
    SetErrorLevel 1
    Abort
done:
SectionEnd

Function un.onInit
    SetShellVarContext current
    SetRegView 64
    StrCmp $INSTDIR "${HOME}\app" 0 refuse
    StrCpy $INSTDIR "${HOME}"
    ReadRegStr $0 HKCU "${KEY}" "InstallLocation"
    StrCmp $0 $INSTDIR 0 refuse
    IfFileExists "$INSTDIR\app\runtime\*.*" refuse
    IfFileExists "$INSTDIR\app\.installed" verified
refuse:
    MessageBox MB_OK|MB_ICONSTOP "找不到本用户的安装标记，已停止卸载。" /SD IDOK
    Abort
verified:
FunctionEnd

Section "Uninstall"
    SetOutPath "$TEMP"
    ClearErrors
    Delete "$INSTDIR\app\python\pythonw.exe"
    IfErrors busy
    RMDir /r "$INSTDIR\app"
    Delete "$DESKTOP\${PRODUCT}.lnk"
    Delete "$SMPROGRAMS\${PRODUCT}.lnk"
    DeleteRegKey HKCU "${KEY}"
    RMDir "$INSTDIR"
    Goto done
busy:
    MessageBox MB_OK|MB_ICONSTOP "请先退出 AI映像，再卸载。" /SD IDOK
    SetErrorLevel 1
    Abort
done:
SectionEnd
