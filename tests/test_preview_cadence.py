# SPDX-License-Identifier: AGPL-3.0-only
"""Replay camera, inference and OBS timings without opening any devices."""

from unittest import TestCase

from studio import video
from tests.test_output_cadence import renders, replay


class ReturningPreviewTests(TestCase):
    def test_blocking_duplicate_cannot_displace_first_confirmed_frame(self):
        # 30 Hz camera, 100 ms render. Reject two frames (16, 17).
        # 18 is confirmation only; 19 must be the first visible return.
        for latency in (.040, .055, .075, .095, .120, .160):
            for phase in (1, 7, 15, 24, 34, 40):
                with self.subTest(latency=latency, phase=phase):
                    jobs = renders((100,), phase, 13)
                    for i in (6, 7):
                        jobs[i] = (*jobs[i][:2], 0)
                    writes = replay(jobs, latency=lambda _: latency, stop=1.50)
                    lost = sum(jobs[6][:2])
                    confirmed = sum(jobs[9][:2])
                    after = [(t, key) for t, key in writes if t >= lost]
                    self.assertEqual([key for _, key in after[:2]], [0, 19])
                    self.assertAlmostEqual(after[1][0], confirmed)

    def test_fresh_rejection_clears_confirmation_and_covers_again_after_return(self):
        jobs = renders((100,), 1, 7)
        jobs[6] = (*jobs[6][:2], 0)
        jobs.extend([
            (.88, .060, 20), (.95, .060, 0), (1.02, .070, 21), (1.105, .050, 22),
            (1.435, .060, 0), (1.545, .050, 23), (1.645, .050, 24),
        ])
        for latency in (.040, .090, .170):
            writes = replay(jobs, latency=lambda _: latency, stop=2.2)
            after = [(t, key) for t, key in writes if t >= sum(jobs[6][:2])]
            self.assertEqual([key for _, key in after], [0, 22, 0, 24])
            self.assertAlmostEqual(after[1][0], 1.155)
            self.assertAlmostEqual(after[2][0], 1.495)
            self.assertAlmostEqual(after[3][0], 1.695)

    def test_card_retries_on_outage_but_yields_to_pending_confirmation(self):
        for latency in (.04, .07, .11, .15):
            with self.subTest(latency=latency):
                jobs = renders((100,), 1, 6) + [(.61, .083, 0)]
                writes = replay(jobs, latency=lambda _: latency, stop=3.75)
                outage = [(t, key) for t, key in writes if t >= .693]
                self.assertEqual([key for _, key in outage], [0, 0, 0])
                retry = outage[0][0] + latency + video._RENDER_GAP
                self.assertAlmostEqual(outage[1][0], retry)

                # The first face completes exactly when a repeat is due.
                # Keep the existing cover and wait for the second result.
                jobs.extend([(retry - .060, .060, 20), (retry + .01, .040, 21)])
                writes = replay(jobs, latency=lambda _: latency, stop=retry + .25)
                after = [(t, key) for t, key in writes if t >= .693]
                self.assertEqual([key for _, key in after[:2]], [0, 21])
                self.assertAlmostEqual(after[1][0], retry + .05)

    def test_normal_writer_keeps_sending_cards_on_an_empty_scene(self):
        jobs = renders((100,), 1, 5)
        jobs[4] = (*jobs[4][:2], 0)
        writes = replay(jobs, latency=lambda _: .005, stop=1.0)
        after = [(t, key) for t, key in writes if t >= .501]
        self.assertGreater(len(after), 10)
        for i, (t, key) in enumerate(after):
            self.assertEqual(key, 0)
            self.assertAlmostEqual(t, .501 + i * video._FRAME_PERIOD)
