"""Simulate WinMM. The real WinDLL is never loaded and no devices are accessed."""

import ctypes as ct
from unittest import TestCase
from unittest.mock import Mock, patch

from studio import win_meter as meter


class WinMeterTests(TestCase):
    def setUp(self):
        self.api = Mock()
        self.enterContext(patch.object(meter, "_load", return_value=self.api))
        self.enterContext(patch.object(meter.time, "sleep"))
        self.device = 42
        self.name = "USB Microphone"
        self.samples = [60, -32768, 0, 1]
        self.open_formats = []
        self.finish = True
        self.size = None
        self.api.waveInMessage.side_effect = self.device_id
        self.api.waveInGetDevCapsW.side_effect = self.caps
        self.api.waveInOpen.side_effect = self.open
        self.api.waveInAddBuffer.side_effect = self.add
        for name in ("waveInPrepareHeader", "waveInStart", "waveInReset",
                     "waveInUnprepareHeader", "waveInClose"):
            getattr(self.api, name).return_value = 0

    def device_id(self, mapper, query, device, flags):
        self.assertEqual((mapper, query), (0xFFFFFFFF, 0x2015))
        device._obj.value = self.device
        return 0

    def caps(self, device, caps, size):
        self.assertEqual(device, self.device)
        caps._obj.name = self.name
        return 0

    def open(self, handle, device, fmt, *args):
        self.assertEqual(device, self.device)
        self.assertEqual(args, (0, 0, 0))
        self.assertEqual(ct.sizeof(fmt._obj), 18)
        self.open_formats.append((fmt._obj.rate, fmt._obj.channels))
        handle._obj.value = 2**35 + 17
        return 0

    def add(self, handle, header, size):
        self.assertEqual(ct.sizeof(header._obj), size)
        self.assertEqual(size, 48)
        self.assertEqual(handle.value, 2**35 + 17)
        h = header._obj
        pcm = (ct.c_int16 * len(self.samples)).from_address(h.data)
        pcm[:] = self.samples
        h.recorded = self.size if self.size is not None else ct.sizeof(pcm)
        if self.finish:
            h.flags = 1
        return 0

    def test_negative_peak_and_release_order(self):
        self.assertEqual(meter.probe_microphone(), (4, 1.0))
        self.assertEqual([c[0] for c in self.api.mock_calls[-3:]],
                         ["waveInReset", "waveInUnprepareHeader", "waveInClose"])

    def test_stereo_fallback_is_same_device_and_counts_frames(self):
        def stereo_only(handle, device, fmt, *rest):
            self.open(handle, device, fmt, *rest)
            return 32 if fmt._obj.channels == 1 else 0
        self.api.waveInOpen.side_effect = stereo_only
        self.samples = [1, 2, 16384, -1]
        self.assertEqual(meter.probe_microphone(), (2, 0.5))
        self.assertEqual(self.open_formats[-1], (48000, 2))

    def test_silence_and_partial_buffer(self):
        self.samples = [0, 0, 28000, -128]
        self.size = 4
        self.assertEqual(meter.probe_microphone(), (2, 0.0))

    def test_no_default_or_virtual_input_never_starts_capture(self):
        self.name = "CABLE Output (VB-Audio)"
        with self.assertRaisesRegex(RuntimeError, "虚拟声卡"):
            meter.probe_microphone()
        self.device = 0xFFFFFFFF
        with self.assertRaisesRegex(RuntimeError, "未设置默认"):
            meter.probe_microphone()
        self.api.waveInOpen.assert_not_called()

    def test_busy_device_does_not_switch_to_other_inputs(self):
        self.api.waveInOpen.side_effect = None
        self.api.waveInOpen.return_value = 4
        with self.assertRaisesRegex(RuntimeError, "占用"):
            meter.probe_microphone()
        self.api.waveInOpen.assert_called_once()
        self.api.waveInClose.assert_not_called()

    def test_prepare_failure_closes_without_unpreparing(self):
        self.api.waveInPrepareHeader.return_value = 7
        with self.assertRaisesRegex(RuntimeError, "内存"):
            meter.probe_microphone()
        self.api.waveInUnprepareHeader.assert_not_called()
        self.api.waveInClose.assert_called_once()

    def test_start_failure_releases_buffer(self):
        self.api.waveInStart.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "权限"):
            meter.probe_microphone()
        self.api.waveInUnprepareHeader.assert_called_once()
        self.api.waveInClose.assert_called_once()

    def test_timeout_and_close_retry(self):
        self.finish = False
        self.api.waveInUnprepareHeader.side_effect = [33, 0]
        self.api.waveInClose.side_effect = [33, 0]
        with patch.object(meter.time, "monotonic", side_effect=[1, 5]), self.assertRaisesRegex(
            RuntimeError, "超时"
        ):
            meter.probe_microphone()
        self.assertEqual(self.api.waveInReset.call_count, 2)
        self.assertEqual(self.api.waveInClose.call_count, 2)

    def test_invalid_buffer_rejected(self):
        for size in (0, 3, 1000000):
            with self.subTest(size=size), self.assertRaisesRegex(RuntimeError, "有效"):
                self.size = size
                meter.probe_microphone()
        self.assertEqual(self.api.waveInClose.call_count, 3)
