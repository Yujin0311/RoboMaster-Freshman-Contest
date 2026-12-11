"""B / C 区 AprilTag 停车点标定（在树莓派上运行，先停掉比赛服务）。

用法：
  1. 车摆在 B 区正确的停车点（车沿赛道、车头朝前进方向，机械臂在工作姿态、夹爪 100°）；
  2. python3 calib_zone.py --zone 2        （C 区用 --zone 3）
  3. 程序连续看 3 秒，取 tag 中心的中位数，写进 race_config.json 的 apriltag.zones.<zone>.stop_y，
     同时把 x_range 设为当前位置 ±0.15（防止看到别处同号 tag）。加 --dry-run 只打印不写。
"""
import argparse
import json
from pathlib import Path
import statistics
import time

import cv2

from QRcode import open_camera
from camera_calibration import FrameUndistorter
from apriltag_zone import TagDetector


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--zone', required=True, choices=['2', '3'])
    parser.add_argument('--config', default=str(Path(__file__).with_name('race_config.json')))
    parser.add_argument('--camera', help='直接指定摄像头（默认：配了 front_camera 用前置，否则用 camera）')
    parser.add_argument('--down', action='store_true', help='配了前置摄像头时仍用朝下摄像头标定')
    parser.add_argument('--seconds', type=float, default=3.0)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    path = Path(args.config)
    config = json.loads(path.read_text(encoding='utf-8-sig'))
    zone = config['apriltag']['zones'][args.zone]
    detector = TagDetector(config['apriltag'].get('family', 'tag36h11'))
    if not detector.available:
        raise SystemExit('AprilTag 不可用：%s' % detector.error)
    # 车开过来时机械臂在前视姿态，停车判定用前置摄像头；没配前置摄像头时用朝下的
    front = config.get('front_camera') is not None and not args.down
    camera_id = args.camera if args.camera is not None else (
        config['front_camera'] if front else config['camera'])
    if isinstance(camera_id, str) and camera_id.isdecimal():
        camera_id = int(camera_id)
    camera = open_camera(camera_id)
    width, height = config.get('front_frame_size', [640, 480]) if front else config['frame_size']
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    undistorter = None if front else FrameUndistorter()
    print('用%s摄像头 %s 标定' % ('前置' if front else '朝下', camera_id))
    xs, ys, sides, frames = [], [], [], 0
    end = time.monotonic() + args.seconds
    try:
        while time.monotonic() < end:
            ok, frame = camera.read()
            if not ok:
                continue
            if undistorter is not None:
                frame = undistorter.apply(frame)
            frames += 1
            tag = detector.detect(frame).get(zone['id'])
            if tag:
                xs.append(tag[0] / frame.shape[1])
                ys.append(tag[1] / frame.shape[0])
                sides.append(tag[2])
    finally:
        camera.release()
    print('读了 %d 帧，看到 tag%d %d 次' % (frames, zone['id'], len(ys)))
    if len(ys) < max(3, frames // 3):
        raise SystemExit('tag 看到的次数太少：检查 tag 是否在画面里、是否被夹爪挡住、光线是否太暗')
    x, y, side = statistics.median(xs), statistics.median(ys), statistics.median(sides)
    print('tag 中心 x=%.3f y=%.3f（归一化），边长 %.0f 像素，y 抖动 %.4f' % (x, y, side, max(ys) - min(ys)))
    if side < 25:
        print('警告：tag 在画面里太小（<25 像素），换大一点的 tag 或贴近一点')
    if y > 0.92:
        print('警告：tag 已经在画面最下面，车开过一点就看不到了；把 tag 往前挪一些再标定')
    zone['stop_y'] = round(y, 4)
    zone['x_range'] = [round(max(0.0, x - 0.15), 3), round(min(1.0, x + 0.15), 3)]
    if args.dry_run:
        print('dry-run：没有写文件；会写入', zone)
        return
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('已写入 %s：apriltag.zones.%s = %s' % (path, args.zone, zone))


if __name__ == '__main__':
    main()
