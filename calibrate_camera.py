"""用棋盘格照片标定单目相机。棋盘格尺寸填写内角点数量。"""

import argparse
from pathlib import Path

import cv2
import numpy as np


def read_image(path):
    # imdecode 支持 Windows 中文路径。
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="标定照片文件夹")
    parser.add_argument("--cols", type=int, required=True, help="每行内角点数量")
    parser.add_argument("--rows", type=int, required=True, help="每列内角点数量")
    parser.add_argument("--square-size", type=float, default=0.02, help="格子边长，单位米，默认 0.02")
    parser.add_argument("--output", type=Path, default=Path("calibration_result"), help="结果文件夹")
    args = parser.parse_args()
    if args.cols < 3 or args.rows < 3 or args.square_size <= 0:
        parser.error("内角点行列数至少为 3，格子边长必须大于 0。")
    if not args.images.is_dir():
        parser.error(f"照片文件夹不存在：{args.images}")

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    paths = sorted(p for p in args.images.iterdir() if p.suffix.lower() in extensions)
    if not paths:
        parser.error("照片文件夹中没有支持的图片。")
    args.output.mkdir(parents=True, exist_ok=True)
    corner_dir = args.output / "corners"
    corner_dir.mkdir(exist_ok=True)

    pattern = (args.cols, args.rows)
    # 棋盘平面 Z=0；三维坐标单位为米。
    board = np.zeros((args.rows * args.cols, 3), np.float32)
    board[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2)
    board *= args.square_size
    object_points, image_points, used_paths = [], [], []
    image_size = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.001)

    for path in paths:
        frame = read_image(path)
        if frame is None:
            print(f"跳过无法读取的图片：{path.name}")
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        size = (gray.shape[1], gray.shape[0])
        if image_size is not None and size != image_size:
            parser.error(f"图片分辨率不一致：{path.name} 为 {size}，此前为 {image_size}。请使用同分辨率原图。")
        image_size = size
        found, corners = cv2.findChessboardCornersSB(
            gray, pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        if not found:
            found, corners = cv2.findChessboardCorners(
                gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
            )
            if found:
                corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        if not found:
            print(f"未找到完整棋盘：{path.name}")
            continue
        object_points.append(board.copy())
        image_points.append(corners)
        used_paths.append(path)
        cv2.drawChessboardCorners(frame, pattern, corners, True)
        preview = corner_dir / f"{len(used_paths):03d}_{path.stem}.jpg"
        ok, encoded = cv2.imencode(".jpg", frame)
        if ok:
            encoded.tofile(str(preview))
        print(f"检测成功：{path.name}")

    if len(used_paths) < 3:
        parser.error(f"仅 {len(used_paths)} 张图片检测成功，至少需要 3 张；建议拍摄 15–25 张不同姿态的照片。")
    if len(used_paths) < 10:
        print("提醒：有效照片少于 10 张，建议增加不同角度和位置的照片。")

    rms, matrix, distortion, rvecs, tvecs = cv2.calibrateCamera(
        object_points, image_points, image_size, None, None
    )
    errors = []
    for path, obj, observed, rotation, translation in zip(
        used_paths, object_points, image_points, rvecs, tvecs
    ):
        projected, _ = cv2.projectPoints(obj, rotation, translation, matrix, distortion)
        error = float(np.sqrt(np.mean(np.sum((observed - projected) ** 2, axis=2))))
        errors.append(error)
        print(f"重投影 RMS：{path.name}: {error:.4f} 像素")

    result = args.output / "calibration.npz"
    np.savez(
        result,
        camera_matrix=matrix,
        dist_coeffs=distortion,
        image_size=np.array(image_size),
        square_size_m=args.square_size,
        board_inner_corners=np.array(pattern),
        rms_px=rms,
        per_image_rms_px=np.array(errors),
        image_files=np.array([str(p) for p in used_paths]),
        rvecs=np.asarray(rvecs),
        tvecs_m=np.asarray(tvecs),
    )
    print(f"\n有效照片：{len(used_paths)} 张，图像尺寸（宽、高）：{image_size}")
    print(f"总体重投影 RMS：{rms:.4f} 像素")
    print("相机内参矩阵 K：\n", matrix)
    print("畸变系数 [k1, k2, p1, p2, k3]：\n", distortion.ravel())
    print(f"结果已保存：{result.resolve()}")
    print(f"角点检查图：{corner_dir.resolve()}")


if __name__ == "__main__":
    main()
