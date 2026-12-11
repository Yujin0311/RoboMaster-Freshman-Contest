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

    def test_lab_partial_rectangles_reach_obstacle_sender(self):
        import cv2
        self.config['obstacle']['x_max'] = None   # 本项测边缘裁切，左右边缘的块会被 x_max 过滤，单独关掉
        vision = Vision(self.config)
        # 左、右、上、下边缘的裁切矩形，以及画面内部的非正方形。
        rectangles = [(0, 300, 45, 400), (1235, 300, 1280, 400),
                      (600, 0, 700, 45), (600, 675, 700, 720),
                      (600, 300, 645, 400)]
        for pixel, color_id in [((160, 190, 170), 1), ((180, 125, 200), 2)]:
            for x1, y1, x2, y2 in rectangles:
                with self.subTest(color=color_id, rect=(x1, y1, x2, y2)):
                    image = np.zeros_like(self.frame)
                    image[y1:y2, x1:x2] = cv2.cvtColor(
                        np.full((y2-y1, x2-x1, 3), pixel, np.uint8), cv2.COLOR_LAB2BGR)
                    result = vision.obstacle(image.copy())
                    self.assertIsNotNone(result)
                    self.assertEqual(result[0], color_id)
                    self.assertGreater(result[2], 0)
                    self.link.obstacle.reset_mock()
                    self.link.status['request'] = 2
                    controller = RaceController(self.link, vision, self.config)
                    now = time.monotonic()
                    self.link.status_time = now
                    with patch('race_main.time.monotonic', return_value=now):
                        controller.process(image, now)
                    self.link.obstacle.assert_called_once_with(*result)

    def test_front_camera_obstacle_other_aspect_does_not_crash(self):
        import cv2
        vision = Vision(self.config)
        image = np.zeros((480, 640, 3), np.uint8)           # 前置 640x480，和朝下标定 16:9 不同
        image[200:300, 270:370] = cv2.cvtColor(
            np.full((100, 100, 3), (160, 190, 170), np.uint8), cv2.COLOR_LAB2BGR)
        result = vision.obstacle(image, focal_px=500.0)
        self.assertIsNotNone(result)
        self.assertEqual(result[0], 1)
        self.assertIsNotNone(vision.obstacle(image))         # 没配焦距：按宽度缩放估算，不抛异常

    def test_lab_obstacle_reuses_segmentation_and_distance_functions(self):
        import cv2
        import lab_diagnostic_main as lab
        self.config['obstacle']['camera_to_front_mm'] = 30
        self.config['obstacle']['x_max'] = None   # 方块在画面右侧 33%，这里只测测距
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

    def test_obstacle_beside_track_is_ignored(self):
        import cv2
        self.config['obstacle']['camera_to_front_mm'] = 30
        vision = Vision(self.config)
        image = np.zeros((720, 1280, 3), np.uint8)
        patch_lab = np.full((100, 100, 3), (160, 190, 170), np.uint8)
        image[300:400, 800:900] = cv2.cvtColor(patch_lab, cv2.COLOR_LAB2BGR)   # x 偏 +33%
        self.assertIsNone(vision.obstacle(image))
        image[:] = 0
        image[300:400, 600:700] = cv2.cvtColor(patch_lab, cv2.COLOR_LAB2BGR)   # 正前方
        self.assertIsNotNone(vision.obstacle(image))

    # ---- 12-11 电控追加：抓放前单目标对准（STATUS flags bit5） ----
    def test_align_one_sends_nearest_single_target(self):
        self.link.bc_ready.return_value = True
        self.link.status['flags'] = 1 | 0x20
        self.vision.single.return_value = (800, 360, 100)
        self.process()
        self.vision.tray.assert_not_called()
        self.link.map.assert_not_called()
        self.assertEqual(self.link.target.call_args.args, (1, 2500, 0, 100))
        self.assertEqual(self.link.target.call_args.kwargs['target_id'], 0)

    def test_align_one_nothing_seen_sends_zero_confidence(self):
        self.link.bc_ready.return_value = True
        self.link.status['flags'] = 1 | 0x20
        self.vision.single.return_value = None
        self.process()
        self.assertEqual(self.link.target.call_args.args, (1, 0, 0, 0))
        self.assertEqual(self.link.target.call_args.kwargs['target_id'], 0)

    def test_single_material_picks_nearest_to_center(self):
        vision = Vision(self.config)
        contour = np.array([[[0, 0]], [[20, 0]], [[20, 40]], [[0, 40]]])
        vision.colors.detect = Mock(return_value={
            'A': {'contours': [contour + [100, 300]]},
            'B': {'contours': [contour + [630, 330]]}, 'C': {'contours': [contour + [1100, 300]]}})
        self.assertEqual(vision.single(self.frame, 1), (640.5, 350.5, 100))

    def test_single_ring_falls_back_to_geometry_when_digit_hidden(self):
        vision = Vision(self.config)
        vision.digits = Mock()
        vision.digits.detect_all.return_value = []
        vision.digits.ring_geometries.return_value = [dict(center=(700, 300), radius=40),
                                                      dict(center=(200, 300), radius=40)]
        self.assertEqual(vision.single(self.frame, 2), (700, 300, 70))

    def test_single_ring_real_geometry(self):
        import cv2
        vision = Vision(self.config)
        image = np.full((720, 1280, 3), 255, np.uint8)
        for r, c in ((95, (255, 0, 0)), (75, (0, 255, 0)), (53, (0, 0, 255))):
            cv2.circle(image, (700, 380), r, c, 4)
        cv2.circle(image, (700, 380), 25, (200, 120, 0), -1)     # 夹着的物料挡住数字
        found = vision.single(image, 2)
        self.assertIsNotNone(found)
        self.assertLess(np.hypot(found[0] - 700, found[1] - 380), 6)
        self.assertGreaterEqual(found[2], 60)

    # ---- AprilTag 停车 ----
    def tag_ready(self, stop_y=0.6):
        self.config['apriltag']['zones']['2']['stop_y'] = stop_y
        self.vision.tags = Mock(available=True)

    def test_apriltag_zone_triggers_at_calibrated_row(self):
        self.tag_ready()
        self.vision.zone_tags.return_value = {0: (640, 0.50 * 720, 60)}
        self.process()
        self.link.zone.assert_not_called()
        self.vision.tray.assert_not_called()          # 就位前不跑料盘识别，省时间
        self.vision.zone_tags.return_value = {0: (640, 0.59 * 720, 60)}
        self.process()
        self.link.zone.assert_called_once_with(2, True)

    def test_apriltag_other_zone_or_out_of_range_ignored(self):
        self.tag_ready()
        self.config['apriltag']['zones']['2']['x_range'] = [0.3, 0.7]
        self.vision.zone_tags.return_value = {1: (640, 700, 60), 0: (100, 700, 60)}
        self.process()
        self.link.zone.assert_not_called()

    def test_uncalibrated_tag_falls_back_to_tray_window(self):
        self.vision.tags = Mock(available=True)
        self.config['zones']['2']['stop_window'] = [0, 0, 1, 1]
        self.process()
        self.link.zone.assert_called_once_with(2, True)

    def test_real_apriltag_detection(self):
        import cv2
        from apriltag_zone import TagDetector
        detector = TagDetector()
        if not detector.available:
            self.skipTest(detector.error)
        marker = cv2.aruco.generateImageMarker(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), 1, 160)
        image = np.full((720, 1280), 255, np.uint8)
        image[400:560, 300:460] = marker
        tags = detector.detect(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
        self.assertIn(1, tags)
        self.assertLess(np.hypot(tags[1][0] - 380, tags[1][1] - 480), 2)

    # ---- 前置摄像头（STATUS.flags bit6） ----
    def test_front_camera_follows_flag_bit6(self):
        self.assertFalse(self.controller.use_front())          # 没配前置：永远用朝下的
        self.config['front_camera'] = 1
        self.assertFalse(self.controller.use_front())
        self.link.status['flags'] = 0x41
        self.assertTrue(self.controller.use_front())

    def test_frame_from_wrong_camera_is_dropped(self):
        self.config['front_camera'] = 1
        self.link.bc_ready.return_value = True
        self.link.status['flags'] = 0x41                         # 前视姿态
        self.controller.process(self.frame, time.monotonic(), front=False)
        self.vision.tray.assert_not_called()
        self.controller.process(self.frame, time.monotonic(), front=True)
        self.assertEqual(self.link.target.call_args.args, (1, -3750, -4444, 91))

    def test_camera_switch_during_recognition_discards_result(self):
        self.config['front_camera'] = 1
        self.link.bc_ready.return_value = True
        self.link.status['flags'] = 0x41
        def recognize(*_):
            self.link.status['flags'] = 0x01                     # 识别途中机械臂升起
            return [1, 2, 3], (400, 200), 100
        self.vision.tray.side_effect = recognize
        self.controller.process(self.frame, time.monotonic(), front=True)
        self.link.map.assert_not_called()
        self.link.target.assert_not_called()

    def test_qr_alternates_cameras(self):
        self.config['front_camera'] = 1
        self.link.status['request'] = 1
        picks = [self.controller.use_front() for _ in range(4)]
        self.assertEqual(picks, [True, False, True, False])

    def test_resolve_camera_by_path(self):
        from QRcode import resolve_camera
        self.assertEqual(resolve_camera('2'), 2)
        self.assertEqual(resolve_camera(1), 1)
        with patch('QRcode.os.path.realpath', return_value='/dev/video2'):
            self.assertEqual(resolve_camera('/dev/v4l/by-path/x-usb-0:1.3:1.0-video-index0'), 2)
        with patch('QRcode.os.path.realpath', return_value='/tmp/clip.mp4'):
            self.assertEqual(resolve_camera('/tmp/clip.mp4'), '/tmp/clip.mp4')

    # ---- 台架连续扫码 ----
    def test_bench_task_cleared_allows_rescan(self):
        self.link.status['request'] = 1
        self.controller.started = True
        self.controller.qr = Mock()
        self.link.status['flags'] = 0
        with patch('race_main.detect_qr_codes', return_value=(['321+123'], None)):
            self.controller.start_sent_at = time.monotonic()    # 刚发过 START：不复位
            self.process()
            self.link.start.assert_not_called()
            self.controller.start_sent_at -= 2
            self.process()
        self.link.start.assert_called_once_with('321+123')


if __name__ == '__main__':
    unittest.main()
