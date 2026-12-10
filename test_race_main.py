"""比赛入口的状态切换与发送约束；无需摄像头/串口。"""
import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from race_main import RaceController, Vision, load_config
from install_autostart import build_service


class RaceTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config('race_config.json')
        self.link = Mock()
        self.link.condition = threading.Condition()
        self.link.status = dict(request=3, state=3, flags=1, pi_online=True, emergency=False)
        self.link.status_time = time.monotonic()
        self.link.bc_ready.return_value = False
        self.vision = Mock()
        self.vision.tray.return_value = ([3, 1, 2], (400, 200), 91)
        self.controller = RaceController(self.link, self.vision, self.config)
        self.frame = np.zeros((720, 1280, 3), np.uint8)

    def process(self):
        self.controller.process(self.frame, time.monotonic())

    def test_zone_before_docked_never_sends_map_target(self):
        self.config['zones']['2']['stop_window'] = [0, 0, 1, 1]
        self.process()
        self.process()
        self.link.zone.assert_called_once_with(2, True)
        self.link.map.assert_not_called()
        self.link.target.assert_not_called()

    def test_docked_map_and_whole_tray_target(self):
        self.link.bc_ready.return_value = True
        self.process()
        self.assertEqual(self.link.map.call_args.args, (1, [3, 1, 2]))
        self.assertEqual(self.link.target.call_args.args, (1, -3750, -4444, 91))
        self.link.zone.assert_not_called()

    def test_lost_target_sends_zero_confidence_without_map(self):
        self.link.bc_ready.return_value = True
        self.vision.tray.return_value = ([], None, 0)
        self.process()
        self.link.map.assert_not_called()
        self.assertEqual(self.link.target.call_args.args, (1, 0, 0, 0))

    def test_paused_or_stale_status_does_not_run_recognition(self):
        self.link.status['request'] = 0
        self.process()
        self.vision.tray.assert_not_called()
        self.link.status['request'] = 3
        self.link.status_time -= 1
        self.process()
        self.vision.tray.assert_not_called()

    def test_changed_request_during_recognition_discards_result(self):
        def recognize(*_):
            self.link.status['request'] = 0
            return [1, 2, 3], (400, 200), 100
        self.vision.tray.side_effect = recognize
        self.link.bc_ready.return_value = True
        self.process()
        self.link.map.assert_not_called()
        self.link.target.assert_not_called()

    def test_obstacle_disappears_no_replay(self):
        self.link.status['request'] = 2
        self.vision.obstacle.side_effect = [(1, True, 240, 100), None]
        self.process()
        self.controller.next_due.clear()
        self.process()
        self.link.obstacle.assert_called_once_with(1, True, 240, 100)

    def test_restart_existing_task_skips_start(self):
        self.link.status['request'] = 1
        self.controller.qr = Mock()
        self.process()
        self.link.start.assert_not_called()
        self.controller.qr.detectAndDecodeMulti.assert_not_called()

    def test_default_service_runs_race_and_accepts_fixed_device(self):
        unit = build_service('/home/pi/vision', '/usr/bin/python3', 'pi',
                             camera='/dev/v4l/by-id/camera')
        self.assertIn('/race_main.py', unit)
        self.assertIn('/dev/v4l/by-id/camera', unit)
        self.assertIn('RestartSec=2', unit)
        self.assertNotIn('network-online', unit)

    def test_real_material_order_and_center(self):
        vision = Vision(self.config)
        from color_recognition_demo import create_test_image
        image = create_test_image()
        values, center, confidence = vision.tray(image, 1)
        self.assertEqual(values, [2, 3, 1])
        self.assertLess(np.linalg.norm(np.subtract(center, (475, 380))), 3)
        self.assertEqual(confidence, 100)

    def test_duplicate_material_or_ring_is_rejected(self):
        vision = Vision(self.config)
        contour = np.array([[[0, 0]], [[20, 0]], [[20, 40]], [[0, 40]]])
        vision.colors.detect = Mock(return_value={
            'A': {'contours': [contour, contour + 100]},
            'B': {'contours': [contour + 200]}, 'C': {'contours': []}})
        self.assertEqual(vision.tray(self.frame, 1), ([], None, 0))
        vision.digits = Mock()
        vision.digits.detect_all.return_value = [
            dict(center=(x, 100), radius=30, number=n, confidence=.9)
            for x, n in [(100, 1), (300, 1), (500, 3)]]
        self.assertEqual(vision.tray(self.frame, 2), ([], None, 0))

    def test_concentric_rings_count_as_three_targets(self):
        vision = Vision(self.config)
        vision.digits = Mock()
        vision.digits.detect_all.return_value = [
            dict(center=(x, 100), radius=r, number=n, confidence=.9)
            for x, n in [(100, 3), (300, 2), (500, 1)] for r in (25, 37, 47)]
        self.assertEqual(vision.tray(self.frame, 2)[0], [3, 2, 1])

    def test_real_three_rings_left_to_right(self):
        import cv2
        vision = Vision(self.config)
        image = np.full((360, 960, 3), 235, np.uint8)
        for x, number in [(160, 1), (480, 2), (800, 3)]:
            cv2.circle(image, (x, 180), 60, (20, 20, 20), 3, cv2.LINE_AA)
            cv2.putText(image, str(number), (x-25, 200), cv2.FONT_HERSHEY_SIMPLEX,
                        1.5, (20, 20, 20), 3, cv2.LINE_AA)
        values, center, confidence = vision.tray(image, 2)
        self.assertEqual(values, [1, 2, 3])
        self.assertLess(np.linalg.norm(np.subtract(center, (480, 180))), 3)
        self.assertGreater(confidence, 60)

    def test_lab_obstacle_reuses_segmentation_and_distance_functions(self):
        import cv2
        import lab_diagnostic_main as lab
        self.config['obstacle']['camera_to_front_mm'] = 30
        self.assertEqual(self.config['obstacle']['color_space'], 'LAB')
        vision = Vision(self.config)
        # 真实图像分割：分别检测红/黄，核对LAB测距结果换算到车头毫米距离。
        for name, pixel, color_id in [('Red', (160, 190, 170), 1),
                                      ('Yellow', (180, 125, 200), 2)]:
            with self.subTest(color=name):
                image = np.zeros((720, 1280, 3), np.uint8)
                patch_lab = np.full((100, 100, 3), pixel, np.uint8)
                image[300:400, 800:900] = cv2.cvtColor(patch_lab, cv2.COLOR_LAB2BGR)
                with patch('race_main.lab_obstacle.get_lab_masks', wraps=lab.get_lab_masks) as masks, \
                     patch('race_main.lab_obstacle.measure', wraps=lab.measure) as measure:
                    result = vision.obstacle(image)
                    masks.assert_called_once()
                    measure.assert_called_once()
                    self.assertIsNotNone(result)
                    self.assertEqual(result[0], color_id)
                    self.assertGreater(result[2], 0)
                    self.assertGreater(result[3], 0)
        self.assertIsNone(vision.obstacle(np.zeros((720, 1280, 3), np.uint8)))


if __name__ == '__main__':
    unittest.main()
