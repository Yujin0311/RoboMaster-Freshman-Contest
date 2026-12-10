"""树莓派视觉手动启停：python3 vision_control.py start / stop / status。"""
import argparse
import subprocess
import sys

SERVICE_NAME = 'vision-uart.service'


def control(action):
    if action == 'start':
        # 每次手动启动都确保下次通电不自动运行；不使用enable --now。
        subprocess.run(['sudo', 'systemctl', 'disable', SERVICE_NAME], check=True)
        subprocess.run(['sudo', 'systemctl', 'start', SERVICE_NAME], check=True)
        print('已提交启动请求；开机自启保持关闭。请用status或日志确认运行结果。')
    elif action in ('stop', 'setup'):
        subprocess.run(['sudo', 'systemctl', 'disable', '--now', SERVICE_NAME], check=True)
        print('已停止视觉服务并关闭开机自启。下次通电后等待手动启动。')
    elif action == 'status':
        # inactive/disabled属于正常查询结果；不因非零退出码误报操作失败。
        subprocess.run(['systemctl', 'is-enabled', SERVICE_NAME], check=False)
        subprocess.run(['systemctl', 'status', SERVICE_NAME, '--no-pager', '-l'], check=False)
    else:
        raise ValueError('未知操作')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['setup', 'start', 'stop', 'status'],
                        help='setup首次关闭自启；start手动启动；stop停止并关闭自启；status查询')
    args = parser.parse_args()
    if sys.platform != 'linux':
        parser.error('请在已安装vision-uart.service的树莓派上执行')
    try:
        control(args.action)
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f'操作失败：{exc}；请确认服务已安装且sudo权限可用。', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
