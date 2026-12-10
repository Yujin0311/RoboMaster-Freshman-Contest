"""验证手动启停流程不会启用开机自启，无需实际操作systemd。"""
import subprocess
import unittest
from unittest.mock import call, patch

from install_autostart import install_service
from vision_control import control


class ManualStartTests(unittest.TestCase):
    @patch('install_autostart.subprocess.run')
    def test_install_disables_boot_and_stops_existing_service(self, run):
        install_service('/home/diode/vision/vision-uart.service')
        self.assertEqual(run.call_args_list, [
            call(['sudo', 'install', '-m', '644', '/home/diode/vision/vision-uart.service',
                  '/etc/systemd/system/vision-uart.service'], check=True),
            call(['sudo', 'systemctl', 'daemon-reload'], check=True),
            call(['sudo', 'systemctl', 'disable', '--now', 'vision-uart.service'], check=True)])

    @patch('vision_control.subprocess.run')
    def test_start_keeps_next_boot_disabled(self, run):
        control('start')
        self.assertEqual(run.call_args_list, [
            call(['sudo', 'systemctl', 'disable', 'vision-uart.service'], check=True),
            call(['sudo', 'systemctl', 'start', 'vision-uart.service'], check=True)])

    @patch('vision_control.subprocess.run')
    def test_no_start_after_failure_disabling_autostart(self, run):
        run.side_effect = subprocess.CalledProcessError(1, 'systemctl')
        with self.assertRaises(subprocess.CalledProcessError):
            control('start')
        self.assertEqual(run.call_count, 1)

    @patch('vision_control.subprocess.run')
    def test_stop_and_setup_both_disable_and_stop(self, run):
        for action in ('stop', 'setup'):
            run.reset_mock()
            control(action)
            run.assert_called_once_with(
                ['sudo', 'systemctl', 'disable', '--now', 'vision-uart.service'], check=True)

    @patch('vision_control.subprocess.run')
    def test_status_never_mutates_service(self, run):
        run.return_value.returncode = 3
        control('status')
        self.assertEqual(run.call_args_list, [
            call(['systemctl', 'is-enabled', 'vision-uart.service'], check=False),
            call(['systemctl', 'status', 'vision-uart.service', '--no-pager', '-l'], check=False)])


if __name__ == '__main__':
    unittest.main()
