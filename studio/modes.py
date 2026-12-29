"""Shared selection for onboarding, the desktop and subsequent launches."""

BOTH, FACE, VOICE = range(3)
MODES = ("换脸＋变声", "只换脸", "只变声")
MODE_KEY = "call_mode"


def mode_index(prefs):
    # Preserve an explicit choice from versions that offered a voice checkbox.
    if not prefs.contains(MODE_KEY):
        if prefs.contains("join"):
            return BOTH if prefs.value("join", False, type=bool) else FACE
        return BOTH
    try:
        value = int(prefs.value(MODE_KEY))
    except (TypeError, ValueError):
        return BOTH
    return value if 0 <= value < len(MODES) else BOTH
