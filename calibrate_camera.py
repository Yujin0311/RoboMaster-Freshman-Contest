"""用标定图片目录的棋盘格照片标定并去畸变；行列数填写内角点数量。"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent


def read_image(path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def write_image(path, frame):
    ok, data = cv2.imencode(path.suffix, frame)
    if not ok:
        raise RuntimeError(f"图像编码失败：{path}")
    data.tofile(str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, default=ROOT / '标定图片')
    parser.add_argument('--pattern', default='WIN_20261201_*.jpg', help='只处理匹配的照片')
    parser.add_argument('--cols', type=int, default=11, help='横向内角点数，不是格子数')
    parser.add_argument('--rows', type=int, default=8, help='纵向内角点数')
    parser.add_argument('--square-size', type=float, default=0.02, help='格子边长（米）；当前标定板为 0.02 m')
    parser.add_argument('--output', type=Path, default=ROOT / 'calibration_20261201_1526')
    args = parser.parse_args()
    if args.cols < 3 or args.rows < 3 or (args.square_size is not None and
            (not np.isfinite(args.square_size) or args.square_size <= 0)):
        parser.error('内角点数量至少为 3，边长必须是有限正数')
    paths = sorted(args.images.glob(args.pattern))
    if not paths:
        parser.error('没有匹配的标定照片')
    for name in ('corners', 'undistorted', 'comparison'):
        (args.output / name).mkdir(parents=True, exist_ok=True)
    pattern = (args.cols, args.rows)
    board = np.zeros((args.cols * args.rows, 3), np.float32)
    board[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * (args.square_size or 1.0)
    objects, observations, used, rejected = [], [], [], []
    image_size = None
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, 0.0001)
    for path in paths:
        frame = read_image(path)
        if frame is None:
            rejected.append({'file': path.name, 'reason': '无法读取'})
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        size = (gray.shape[1], gray.shape[0])
        if image_size is not None and size != image_size:
            parser.error(f'照片分辨率不一致：{path.name}，{size} != {image_size}')
        image_size = size
        found, corners = cv2.findChessboardCornersSB(
            gray, pattern, cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE)
        if not found:
            found, corners = cv2.findChessboardCorners(
                gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
            if found:
                corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)
        if not found:
            rejected.append({'file': path.name, 'reason': '未检测到完整棋盘'})
            print(f'SKIP {path.name}', flush=True)
            continue
        objects.append(board.copy())
        observations.append(corners)
        used.append(path)
        cv2.drawChessboardCorners(frame, pattern, corners, True)
        write_image(args.output / 'corners' / path.name, frame)
        print(f'OK {path.name}', flush=True)
    if len(used) < 3:
        parser.error(f'仅 {len(used)} 张有效照片，至少需要 3 张')
    rms, matrix, distortion, rvecs, tvecs = cv2.calibrateCamera(
        objects, observations, image_size, None, None, criteria=criteria)
    errors = []
    for obj, corners, rvec, tvec in zip(objects, observations, rvecs, tvecs):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, matrix, distortion)
        residual = corners.reshape(-1, 2) - projected.reshape(-1, 2)
        errors.append(float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1)))))
    length_metadata = ({'square_size_m': args.square_size, 'tvecs_m': np.asarray(tvecs)}
                       if args.square_size is not None else
                       {'square_size_board_units': 1.0, 'tvecs_board_units': np.asarray(tvecs)})
    np.savez(args.output / 'calibration.npz', camera_matrix=matrix,
             dist_coeffs=distortion, image_size=np.array(image_size),
             board_inner_corners=np.array(pattern),
             rms_px=rms, per_image_rms_px=np.array(errors),
             image_files=np.array([p.name for p in used]),
             rvecs=np.asarray(rvecs), **length_metadata)
    report = dict(source_images_dir=str(args.images.resolve()), source_pattern=args.pattern,
                  length_unit='m' if args.square_size is not None else 'board_square',
                  image_size=list(image_size), board_squares=[args.cols + 1, args.rows + 1],
                  board_inner_corners=list(pattern), square_size_m=args.square_size,
                  total_images=len(paths), used_images=len(used), rejected_images=rejected,
                  rms_px=rms, fx=float(matrix[0, 0]), fy=float(matrix[1, 1]),
                  cx=float(matrix[0, 2]), cy=float(matrix[1, 2]),
                  camera_matrix=matrix.tolist(),
                  distortion=dict(zip(('k1', 'k2', 'p1', 'p2', 'k3'), distortion.ravel().tolist())),
                  per_image_rms_px=dict(zip([p.name for p in used], errors)),
                  undistortion='保留原 K 和原图尺寸，不裁剪；黑边属于正常映射边界')
    (args.output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    # 输出使用原内参 K，后续测距与像素坐标都对应同一矩阵。
    map_x, map_y = cv2.initUndistortRectifyMap(matrix, distortion, None, matrix, image_size, cv2.CV_32FC1)
    for path in paths:
        frame = read_image(path)
        if frame is None:
            continue
        corrected = cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR)
        write_image(args.output / 'undistorted' / path.name, corrected)
        comparison = np.hstack((frame, corrected))
        cv2.putText(comparison, 'Original', (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(comparison, 'Undistorted (same K)', (image_size[0] + 20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        write_image(args.output / 'comparison' / path.name, comparison)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
