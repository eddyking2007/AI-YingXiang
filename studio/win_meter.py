"""One-second Windows default microphone check, called only on an explicit user action."""

import ctypes as ct
import sys
import time

WORD, DWORD, HANDLE = ct.c_uint16, ct.c_uint32, ct.c_void_p
WAVE_MAPPER = 0xFFFFFFFF
DRVM_MAPPER_PREFERRED_GET = 0x2000 + 21
WAVERR_BADFORMAT, WAVERR_STILLPLAYING = 32, 33
WHDR_DONE = 1


class _Format(ct.Structure):
    _pack_ = 1
    _fields_ = [
        ("tag", WORD), ("channels", WORD), ("rate", DWORD), ("bytes_per_second", DWORD),
        ("block_align", WORD), ("bits", WORD), ("extra", WORD),
    ]


class _Header(ct.Structure):
    _fields_ = [
        ("data", HANDLE), ("size", DWORD), ("recorded", DWORD), ("user", ct.c_size_t),
        ("flags", DWORD), ("loops", DWORD), ("next", HANDLE), ("reserved", ct.c_size_t),
    ]


class _Caps(ct.Structure):
    _fields_ = [
        ("mid", WORD), ("pid", WORD), ("version", DWORD), ("name", ct.c_wchar * 32),
        ("formats", DWORD), ("channels", WORD), ("reserved", WORD),
    ]


def _load():
    if sys.platform != "win32":
        raise RuntimeError("这项麦克风检测仅适用于 Windows。")
    try:
        api = ct.WinDLL("winmm")
        header = [HANDLE, ct.POINTER(_Header), DWORD]
        for name, args in {
            "waveInMessage": [HANDLE, DWORD, ct.POINTER(DWORD), ct.POINTER(DWORD)],
            "waveInGetDevCapsW": [ct.c_size_t, ct.POINTER(_Caps), DWORD],
            "waveInOpen": [ct.POINTER(HANDLE), DWORD, ct.POINTER(_Format), ct.c_size_t, ct.c_size_t, DWORD],
            "waveInPrepareHeader": header,
            "waveInAddBuffer": header,
            "waveInStart": [HANDLE],
            "waveInReset": [HANDLE],
            "waveInUnprepareHeader": header,
            "waveInClose": [HANDLE],
        }.items():
            fn = getattr(api, name)
            fn.argtypes, fn.restype = args, DWORD
        return api
    except (AttributeError, OSError) as exc:
        raise RuntimeError("无法加载 Windows 音频组件，请检查系统音频服务。") from exc


def _check(code, step):
    if code:
        reason = {
            2: "默认输入设备已断开，请重新选择麦克风。",
            3: "麦克风未启用，请在系统声音设置中启用它。",
            4: "麦克风被其他程序占用，请关闭占用程序后重试。",
            6: "未找到可用的麦克风驱动，请检查系统声音设置。",
            7: "系统可用内存不足，请关闭其他应用后重试。",
            WAVERR_BADFORMAT: "麦克风不支持常用录音格式，请在系统声音设置中更换格式。",
        }.get(code, "请检查 Windows 麦克风权限、默认输入设备和音频服务。")
        raise RuntimeError(f"{step}失败。{reason}（WinMM {code}）")


def _default_input(api):
    # Pin the actual default ID. WAVE_MAPPER alone can silently fall back to
    # another available microphone when opening a non-default audio format.
    device, flags = DWORD(WAVE_MAPPER), DWORD()
    _check(api.waveInMessage(WAVE_MAPPER, DRVM_MAPPER_PREFERRED_GET,
                             ct.byref(device), ct.byref(flags)), "查找默认麦克风")
    if device.value == WAVE_MAPPER:
        raise RuntimeError("未设置默认麦克风，请在 Windows 声音设置中选择输入设备。")
    caps = _Caps()
    _check(api.waveInGetDevCapsW(device.value, ct.byref(caps), ct.sizeof(caps)), "读取麦克风信息")
    if any(tag in caps.name.casefold() for tag in ("cable output", "vb-audio", "voicemeeter", "virtual cable")):
        raise RuntimeError("系统默认输入是虚拟声卡，请先在 Windows 声音设置中选择实体麦克风。")
    return device.value


def _release(api, handle, header, prepared):
    # Reset returns outstanding buffers before their Python storage can expire.
    for attempt in range(3):
        reset = api.waveInReset(handle)
        unprepare = api.waveInUnprepareHeader(handle, ct.byref(header), ct.sizeof(header)) if prepared else 0
        if not unprepare:
            prepared = False
        close = api.waveInClose(handle)
        if close != WAVERR_STILLPLAYING or attempt == 2:
            _check(close or unprepare or reset, "释放麦克风")
            return
        time.sleep(0.02)


def probe_microphone() -> tuple[int, float]:
    """Return PCM frame count and absolute peak in [0, 1]. Run on a worker thread."""
    api = _load()
    device = _default_input(api)
    handle, header = HANDLE(), _Header()
    for rate, channels in ((48000, 1), (44100, 1), (16000, 1), (48000, 2), (44100, 2)):
        fmt = _Format(1, channels, rate, rate * channels * 2, channels * 2, 16, 0)
        code = api.waveInOpen(ct.byref(handle), device, ct.byref(fmt), 0, 0, 0)
        if code != WAVERR_BADFORMAT:
            _check(code, "打开麦克风")
            break
    else:
        _check(WAVERR_BADFORMAT, "打开麦克风")

    samples = None
    prepared = False
    try:
        samples = (ct.c_int16 * (rate * channels))()
        header.data, header.size = ct.addressof(samples), ct.sizeof(samples)
        args = (handle, ct.byref(header), ct.sizeof(header))
        _check(api.waveInPrepareHeader(*args), "准备麦克风")
        prepared = True
        _check(api.waveInAddBuffer(*args), "提交麦克风缓冲区")
        _check(api.waveInStart(handle), "启动麦克风")
        deadline = time.monotonic() + 3
        while not header.flags & WHDR_DONE:
            if time.monotonic() >= deadline:
                raise RuntimeError("麦克风检测超时，请检查输入设备连接并重试。")
            time.sleep(0.02)
        count = header.recorded
        if not 0 < count <= header.size or count % fmt.block_align:
            raise RuntimeError("麦克风没有返回有效的声音数据，请重新连接输入设备。")
        pcm = memoryview(samples).cast("B")[:count].cast("h")
        return count // fmt.block_align, max(abs(min(pcm)), max(pcm)) / 32768.0
    finally:
        try:
            _release(api, handle, header, prepared)
        finally:
            if samples is not None:
                ct.memset(ct.addressof(samples), 0, ct.sizeof(samples))
