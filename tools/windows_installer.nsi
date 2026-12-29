; Unicode NSIS bootstrapper for a private, per-user x64 Python runtime.
Unicode true
RequestExecutionLevel user
ManifestDPIAware true
!include "MUI2.nsh"
!include "x64.nsh"
!include "LogicLib.nsh"
!include "FileFunc.nsh"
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
VIAddVersionKey /LANG=2052 "Comments" "AIYingXiang UpdatePID/v1 ${VERSION}"
SetCompressor zlib
ShowInstDetails nevershow
ShowUninstDetails nevershow
AutoCloseWindow true
!define MUI_ICON "app\AIYingXiang.ico"
!define MUI_UNICON "app\AIYingXiang.ico"
!define MUI_WELCOMEPAGE_TITLE "安装 ${PRODUCT}"
!define MUI_WELCOMEPAGE_TEXT "将在桌面和开始菜单创建快捷方式。更新前请先退出 ${PRODUCT}，你的设置和模型将保留。$\r$\n$\r$\n安装完成后自动打开应用，不会开启摄像头或麦克风。首次接入微信时，按提示准备模型并安装虚拟设备。"
InstallButtonText "安装并打开"
!define MUI_PAGE_CUSTOMFUNCTION_PRE SkipWelcomeOnUpdate
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "SimpChinese"

Var Stage
Var Old
Var Failure
Var UpdatePID

Function SkipWelcomeOnUpdate
    StrCmp $UpdatePID "" +2
    Abort
FunctionEnd

Function .onInit
    SetShellVarContext current
    SetRegView 64
    StrCpy $INSTDIR "${HOME}"
    ; Plain /S remains unattended (including CI) and never starts the app.
    ; An in-app update skips the welcome page but shows progress and errors.
    IfSilent 0 regular
    ${GetParameters} $0
    ${GetOptions} $0 "/UPDATEPID=" $UpdatePID
    IfErrors regular
    SetSilent normal
    IntFmt $1 "%u" $UpdatePID
    StrCmp $1 $UpdatePID 0 invalid
    StrCmp $1 "0" invalid regular
invalid:
    MessageBox MB_OK|MB_ICONSTOP "更新参数无效，请从 AI映像 中重新检查更新。"
    SetErrorLevel 1
    Abort
regular:
    ${Unless} ${IsNativeAMD64}
        MessageBox MB_OK|MB_ICONSTOP "此版本需要 Intel 或 AMD 的 64 位 Windows。" /SD IDOK
        Abort
    ${EndUnless}
FunctionEnd

Function WaitForClient
    ; SYNCHRONIZE only. The installer must never terminate a client.
    DetailPrint "正在等待 AI映像 退出…"
    StrCpy $0 $UpdatePID
    System::Call 'kernel32::OpenProcess(i 0x00100000, i 0, i r0) p .r1 ?e'
    Pop $2
    StrCmp $1 0 0 wait
    ; ERROR_INVALID_PARAMETER: client exited before we could open the PID.
    StrCmp $2 87 done failed
wait:
    System::Call 'kernel32::WaitForSingleObject(p r1, i 30000) i .r2'
    System::Call 'kernel32::CloseHandle(p r1)'
    StrCmp $2 0 done
failed:
    MessageBox MB_OK|MB_ICONSTOP "未能确认 AI映像 已退出，更新已取消。请关闭 AI映像 后重新打开并重试。"
    SetErrorLevel 1
    Abort
done:
FunctionEnd

Function .onInstSuccess
    IfSilent done
    SetOutPath "$INSTDIR\app"
    StrCmp $UpdatePID "" launch
    System::Call 'kernel32::SetEnvironmentVariableW(w "AIYINGXIANG_UPDATED", w "${VERSION}") i'
launch:
    ClearErrors
    Exec '"$INSTDIR\app\python\pythonw.exe" -E -s -B -X utf8 "$INSTDIR\app\main.py"'
    IfErrors 0 done
    MessageBox MB_OK|MB_ICONEXCLAMATION "安装已完成。无法自动打开应用，请从桌面或开始菜单打开 AI映像。"
done:
FunctionEnd

Section
    StrCpy $Old ""
    IfFileExists "$INSTDIR\*.*" existing
    StrCmp $UpdatePID "" ready conflict
existing:
    ReadRegStr $0 HKCU "${KEY}" "InstallLocation"
    StrCmp $0 $INSTDIR 0 conflict
    IfFileExists "$INSTDIR\app\.installed" 0 conflict
    IfFileExists "$INSTDIR\app\runtime\*.*" conflict
    IfFileExists "$INSTDIR\previous\*.*" conflict
    StrCpy $Old "$INSTDIR\previous"
    StrCmp $UpdatePID "" ready
    Call WaitForClient
    Goto ready
conflict:
    MessageBox MB_OK|MB_ICONSTOP "无法确认原安装目录，已停止安装。请检查 $INSTDIR。" /SD IDOK
    SetErrorLevel 1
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
    IfErrors cleanup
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
    ClearErrors
    Rename "$Old" "$INSTDIR\app"
    IfErrors 0 cleanup
    StrCpy $Failure "无法自动恢复，原程序仍在 $Old。请将 previous 文件夹改回 app。"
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
