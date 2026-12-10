"""安装视觉比赛服务，默认关闭开机自启，等待终端手动启动。文件名保留兼容旧部署。"""

import argparse
import getpass
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys


SERVICE_NAME = 'vision-uart.service'


def unit_quote(value, command=False):
    value = str(value)
    if any(ord(char) < 32 for char in value):
        raise ValueError('服务参数不能包含换行或控制字符')
    value = value.replace('\\', '\\\\').replace('"', '\\"').replace('%', '%%')
    if command:
        value = value.replace('$', '$$')
    return '"' + value + '"'


def build_service(project, python, user, camera=1, port='/dev/serial0', mode='race'):
    project, python = str(project), str(python)
    if not PurePosixPath(project).is_absolute() or not PurePosixPath(python).is_absolute():
        raise ValueError('项目目录和 Python 必须是 Linux 绝对路径')
    if not re.fullmatch(r'[a-z_][a-z0-9_-]*\$?', user) or user == 'root':
        raise ValueError('请使用树莓派的普通登录用户名')
    if mode not in ('race', 'qr', 'listen') or (isinstance(camera, int) and camera < 0):
        raise ValueError('模式只能为 race/qr/listen，摄像头编号必须非负')
    if isinstance(camera, str) and not (camera.isdecimal() or camera.startswith('/dev/')):
        raise ValueError('摄像头必须为非负编号或 /dev/ 设备路径')
    if mode == 'race':
        args = [python, '-u', str(PurePosixPath(project) / 'race_main.py'), '--port', port]
    else:
        args = [python, '-u', str(PurePosixPath(project) / 'pi_link.py'), mode, '--port', port]
    if mode in ('race', 'qr'):
        args.extend(['--camera', str(camera), '--headless'])
    command = ' '.join(unit_quote(arg, command=True) for arg in args)
    return f'''[Unit]
Description=Robot vision UART ({mode})
After=local-fs.target
StartLimitIntervalSec=0

[Service]
Type=simple
User={user}
SupplementaryGroups=dialout video
WorkingDirectory={project.replace('%', '%%')}
Environment=PYTHONUNBUFFERED=1
Environment=PYTHONIOENCODING=utf-8
ExecStart={command}
Restart=on-failure
RestartSec=2
KillSignal=SIGINT
TimeoutStopSec=5
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
'''


def check_deployment(project, python, mode):
    files = ['pi_link.py']
    if mode in ('qr', 'race'):
        files += ['QRcode.py', 'camera_calibration.py',
                  'calibration_20261201_1546/calibration.npz']
    for name in files:
        if not (project / name).is_file():
            raise FileNotFoundError(f'缺少运行文件：{project / name}')
    if mode == 'race':
        files += ['race_main.py', 'race_config.json', 'main.py', 'optical_config.py',
                  'circle_digit.py', 'color_recognition_demo.py', 'dual_lane_detection.py',
                  'lab_diagnostic_main.py', 'diagnostic_main.py']
        for name in files:
            if not (project / name).is_file():
                raise FileNotFoundError(f'缺少运行文件：{project / name}')
    imports = ('import serial, cv2, numpy, PIL' if mode == 'race' else
               'import serial, cv2, numpy' if mode == 'qr' else 'import serial')
    subprocess.run([str(python), '-c', imports], check=True)


def install_service(output):
    """安装后停止旧进程并禁用自启，安装本身不启动视觉/串口。"""
    subprocess.run(['sudo', 'install', '-m', '644', str(output),
                    '/etc/systemd/system/' + SERVICE_NAME], check=True)
    subprocess.run(['sudo', 'systemctl', 'daemon-reload'], check=True)
    subprocess.run(['sudo', 'systemctl', 'disable', '--now', SERVICE_NAME], check=True)


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='backslashreplace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', default=1)
    parser.add_argument('--port', default='/dev/serial0')
    parser.add_argument('--mode', choices=['race', 'qr', 'listen'], default='race')
    parser.add_argument('--python', default=sys.executable, help='使用当前 Python，或指定虚拟环境中的 Python 绝对路径')
    parser.add_argument('--install', action='store_true', help='通过sudo安装服务、停止旧进程并禁用开机自启；以后手动启动')
    args = parser.parse_args()
    if sys.platform != 'linux':
        parser.error('请把代码复制到树莓派后，在树莓派终端运行此脚本')
    project = Path(__file__).resolve().parent
    # 不 resolve Python：虚拟环境解释器可能是符号链接，解析后会丢失虚拟环境。
    python = Path(args.python).absolute()
    try:
        service = build_service(project, python, getpass.getuser(), args.camera, args.port, args.mode)
        if args.install:
            check_deployment(project, python, args.mode)
        output = project / SERVICE_NAME
        with output.open('w', encoding='utf-8', newline='\n') as file:
            file.write(service)
        print(f'已生成：{output}')
        if args.install:
            install_service(output)
            print('已安装服务、停止旧进程并禁用开机自启。通电后不会自动运行。')
            print('手动启动：sudo systemctl start ' + SERVICE_NAME)
        else:
            print('本次只生成文件，未改系统设置。安装命令：')
            print(shlex.join([str(python), str(project / 'install_autostart.py'),
                              '--install', '--camera', str(args.camera), '--port', args.port,
                              '--mode', args.mode]))
        print('运行日志：journalctl -u vision-uart.service -b -f')
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f'设置失败：{exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
