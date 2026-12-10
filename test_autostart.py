"""无树莓派硬件的无界面模式和开机服务配置测试。"""

import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from install_autostart import build_service, check_deployment, unit_quote
from pi_link import qr_camera


class QRHeadlessTests(unittest.TestCase):
    def run_camera(self, flags=0, failure=False, bad_frame=False, headless=True):
        class CVError(Exception):
            pass

        camera = Mock()
        camera.read.return_value = (not failure, object())
        cv = SimpleNamespace(error=CVError, CAP_PROP_FRAME_WIDTH=3, CAP_PROP_FRAME_HEIGHT=4,
                             FONT_HERSHEY_SIMPLEX=0, QRCodeDetector=Mock(), putText=Mock(),
                             imshow=Mock(), waitKey=Mock(return_value=ord('q')),
                             destroyAllWindows=Mock())
        decoder = Mock(return_value=(['123+321'], []))
        if bad_frame:
            decoder.side_effect = [UnicodeDecodeError('utf-8', b'\xff', 0, 1, 'bad QR'),
                                   (['123+321'], [])]
        preview = Mock()
        qr = SimpleNamespace(open_camera=Mock(return_value=camera),
                             detect_qr_codes=decoder, draw_preview=preview)
        undistorter = Mock(image_size=(1280, 720))
        undistorter.apply.side_effect = lambda frame: frame
        calibration = SimpleNamespace(FrameUndistorter=Mock(return_value=undistorter))
        link = Mock()
        link.wait_status.return_value = dict(flags=flags)
        link.check.side_effect = [None, None, KeyboardInterrupt()]
        with patch.dict('sys.modules', {'cv2': cv, 'QRcode': qr,
                                       'camera_calibration': calibration}), patch('pi_link.time.sleep'):
            if failure:
                with self.assertRaisesRegex(RuntimeError, '摄像头读取失败'):
                    qr_camera(link, 1, headless=headless)
            elif headless:
                with self.assertRaises(KeyboardInterrupt):
                    qr_camera(link, 1, headless=True)
            else:
                qr_camera(link, 1)
        camera.release.assert_called_once()
        return link, camera, cv, preview

    def test_headless_starts_once_keeps_heartbeat_and_never_uses_gui(self):
        link, camera, cv, preview = self.run_camera()
        link.start.assert_called_once_with('123+321')
        camera.read.assert_called_once()
        for operation in (cv.putText, cv.imshow, cv.waitKey, cv.destroyAllWindows, preview):
            operation.assert_not_called()
        self.assertEqual(link.check.call_count, 3)

    def test_restart_with_existing_task_does_not_send_start_again(self):
        link, _, _, _ = self.run_camera(flags=1)
        link.start.assert_not_called()
        self.assertTrue(any('跳过重复 START' in call.args[0] for call in link.log.call_args_list))

    def test_bad_qr_frame_is_skipped_instead_of_restarting_service(self):
        link, camera, _, _ = self.run_camera(bad_frame=True)
        self.assertEqual(camera.read.call_count, 2)
        link.start.assert_called_once()

    def test_camera_failure_releases_device_without_gui(self):
        _, _, cv, _ = self.run_camera(failure=True)
        cv.destroyAllWindows.assert_not_called()

    def test_desktop_preview_still_works(self):
        link, _, cv, preview = self.run_camera(headless=False)
        link.start.assert_called_once()
        preview.assert_called_once()
        cv.imshow.assert_called_once()
        cv.destroyAllWindows.assert_called_once()


class AutostartConfigTests(unittest.TestCase):
    def test_service_uses_headless_qr_and_exact_venv_interpreter(self):
        service = build_service('/home/pi/vision', '/home/pi/vision/.venv/bin/python', 'pi', mode='qr')
        self.assertIn('"/home/pi/vision/.venv/bin/python" "-u"', service)
        self.assertIn('"qr" "--port" "/dev/serial0" "--camera" "1" "--headless"', service)
        self.assertIn('User=pi\n', service)
        self.assertIn('SupplementaryGroups=dialout video\n', service)
        self.assertIn('Restart=on-failure\n', service)
        self.assertNotIn('network-online', service)
        self.assertNotIn('demo', service)

    def test_listen_mode_does_not_start_camera_or_send_task(self):
        service = build_service('/home/pi/vision', '/usr/bin/python3', 'pi', mode='listen')
        self.assertIn('"listen"', service)
        self.assertNotIn('"qr"', service)
        self.assertNotIn('--camera', service)

    def test_quoted_paths_and_systemd_expansion_are_escaped(self):
        service = build_service('/home/pi/视觉 path%$X', '/usr/bin/python3', 'pi', mode='qr')
        self.assertIn('WorkingDirectory=/home/pi/视觉 path%%$X\n', service)
        self.assertIn('"/home/pi/视觉 path%%$$X/pi_link.py"', service)
        self.assertEqual(unit_quote('a"b'), '"a\\"b"')
        with self.assertRaises(ValueError):
            unit_quote('bad\nExecStart=evil')

    def test_invalid_settings_rejected(self):
        for kwargs in (dict(user='root'), dict(user='pi\nroot'), dict(camera=-1),
                       dict(mode='demo'), dict(python='python3'), dict(project='relative')):
            args = dict(project='/home/pi/vision', python='/usr/bin/python3', user='pi')
            args.update(kwargs)
            with self.assertRaises(ValueError):
                build_service(**args)

    def test_missing_calibration_blocks_install_before_service_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            project = Path(temp)
            for file in ('pi_link.py', 'QRcode.py', 'camera_calibration.py'):
                (project / file).touch()
            with patch('install_autostart.subprocess.run') as run:
                with self.assertRaisesRegex(FileNotFoundError, 'calibration.npz'):
                    check_deployment(project, '/usr/bin/python3', 'qr')
                run.assert_not_called()

    def test_listen_dependencies_checked_using_selected_interpreter(self):
        with tempfile.TemporaryDirectory() as temp:
            project = Path(temp)
            (project / 'pi_link.py').touch()
            with patch('install_autostart.subprocess.run') as run:
                check_deployment(project, '/home/pi/.venv/bin/python', 'listen')
                run.assert_called_once_with(['/home/pi/.venv/bin/python', '-c', 'import serial'], check=True)


if __name__ == '__main__':
    unittest.main()
