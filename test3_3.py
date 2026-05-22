"""
双目视觉 + YOLO 行人检测与测距系统
功能：
1. 使用 yolo26n.pt 模型检测视频中的 person
2. 使用 cv2.stereoRectify 做极线校正，确保左右视图行对齐
3. 通过 Q 矩阵 + SGBM稠密视差 转为相机坐标系下的 3D 坐标和距离
4. 每 5 帧输出一次检测结果到 Excel
5. 实时显示双目视图、视差图和检测结果
"""

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from openpyxl.utils import get_column_letter
import os
import sys

# 检查 opencv-contrib-python 是否已安装（cv2.ximgproc 需要）
try:
    _ = cv2.ximgproc.createRightMatcher
    _ = cv2.ximgproc.createDisparityWLSFilter
except AttributeError:
    print("错误: 需要安装 opencv-contrib-python 才能使用 cv2.ximgproc 模块。")
    print("请运行: pip install opencv-contrib-python")
    sys.exit(1)

# ===================== 全局可调参数 =====================
# ---- 文件路径 ----
MODEL_PATH = 'yolo26n.pt'           # YOLO 模型路径
VIDEO_PATH = 'video.mp4'            # 输入视频路径
OUTPUT_EXCEL = 'detection_results.xlsx'  # 输出 Excel 文件名

# ---- 检测参数 ----
DETECT_INTERVAL = 5                  # 检测输出间隔（每 N 帧输出一次）
YOLO_CONFIDENCE = 0.3                # YOLO 置信度阈值 (0~1)
YOLO_CLASSES = [0]                   # COCO 类别: 0=person

# ---- 视差与深度有效范围 ----
DISPARITY_MIN = 0.5                  # 最小有效视差 (px)
DISPARITY_MAX = 160.0                # 最大有效视差 (px)
DEPTH_MIN = 0.01                     # 最小有效深度 (m)
DEPTH_MAX = 200.0                    # 最大有效深度 (m)
DISTANCE_MAX = 200.0                 # 最大有效距离 (m)
MIN_VALID_POINTS = 10                # 检测框内最小有效点数（低于此值跳过）

# ---- IQR 离群过滤 ----
IQR_MULTIPLIER = 1.5                 # IQR 倍数（越大保留越多，越小过滤越严格）

# ---- SGBM 立体匹配参数 ----
SGBM_BLOCK_SIZE = 3                  # 匹配块大小 (奇数, 越小越精细)
SGBM_NUM_DISPARITIES = 16 * 10       # 视差搜索范围 (16的倍数)
SGBM_UNIQUENESS_RATIO = 10           # 唯一性约束 (越大越严格, 5~15)
SGBM_DISP12_MAX_DIFF = 12            # 左右一致性检查容差 (px)
SGBM_SPECKLE_WINDOW_SIZE = 50        # 散斑滤波窗口 (越大越平滑)
SGBM_SPECKLE_RANGE = 32              # 散斑滤波范围
SGBM_PRE_FILTER_CAP = 63             # 预处理滤波上限

# ---- WLS 滤波参数 ----
WLS_LAMBDA = 80000.0                 # 平滑强度 (越大越平滑, 8000~80000)
WLS_SIGMA_COLOR = 1.3                # 边缘敏感度 (越小越保护边缘, 0.8~2.0)

# ---- 立体校正参数 ----
STEREO_RECTIFY_ALPHA = -1            # -1=自动缩放, 0=裁剪有效区, 1=保留全部
STEREO_RECTIFY_FLAGS = cv2.CALIB_ZERO_DISPARITY  # 零视差模式
STEREO_INTERPOLATION = cv2.INTER_AREA    # 校正插值方式（INTER_AREA 更适合重采样，减少锯齿）

# ---- 可视化参数 ----
ENABLE_DISPLAY = True                # 是否显示实时可视化窗口
DISPLAY_SCALE = 1.0                  # 显示窗口缩放比例（暂未使用）

# ===================== 相机参数配置 =====================
baseline = 0.06  # 基线距离（米）

# 左相机内参矩阵
camera_matrix_left = np.array([
    [424.21728927, 0, 341.106753],
    [0, 424.46025962, 250.35323421],
    [0, 0, 1]
], dtype=np.float64)

# 右相机内参矩阵
camera_matrix_right = np.array([
    [438.51005689, 0, 341.88818478],
    [0, 437.93360347, 250.25391254],
    [0, 0, 1]
], dtype=np.float64)

# 畸变系数（左）
dist_coeffs_left = np.array(
    [-4.19347495e-01, 2.39745507e-01, 5.89055100e-04, 4.05382995e-04, -8.53491128e-02],
    dtype=np.float64
)

# 畸变系数（右）
dist_coeffs_right = np.array(
    [-4.41819117e-01, 2.55595592e-01, -3.29596734e-03, -2.62472691e-04, -9.90359318e-02],
    dtype=np.float64
)

# ===================== 加载 YOLO 模型 =====================
print(f"正在加载 YOLO 模型: {MODEL_PATH} ...")
model = YOLO(MODEL_PATH)
print("模型加载完成。")

# ===================== 打开视频 =====================
video_path = VIDEO_PATH
if not os.path.exists(video_path):
    print(f"错误: 找不到视频文件 '{video_path}'")
    sys.exit(1)

cap = cv2.VideoCapture(video_path)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print(f"视频信息: {width}x{height}, 共 {total_frames} 帧")

# ---- 判断双目视频格式 ----
if width >= height * 1.5:
    stereo_mode = 'side_by_side'
    img_w = width // 2
    img_h = height
    print(f"双目格式: 左右拼接 (Side-by-Side), 单视图 {img_w}x{img_h}")
else:
    stereo_mode = 'top_bottom'
    img_w = width
    img_h = height // 2
    print(f"双目格式: 上下拼接 (Top-Bottom), 单视图 {img_w}x{img_h}")

# ===================== 立体极线校正 (Stereo Rectification) =====================
# 假设双目相机近似平行：旋转矩阵 R ≈ I，平移 T ≈ [-baseline, 0, 0]
# 使用 cv2.stereoRectify 同时完成去畸变 + 极线对齐
R_stereo = np.eye(3, dtype=np.float64)
T_stereo = np.array([[-baseline], [0], [0]], dtype=np.float64)

print("\n正在进行立体极线校正...")
R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
    cameraMatrix1=camera_matrix_left,
    distCoeffs1=dist_coeffs_left,
    cameraMatrix2=camera_matrix_right,
    distCoeffs2=dist_coeffs_right,
    imageSize=(img_w, img_h),
    R=R_stereo,
    T=T_stereo,
    flags=STEREO_RECTIFY_FLAGS,
    alpha=STEREO_RECTIFY_ALPHA
)

print(f"立体校正完成。")
print(f"校正后焦距 fx = {P1[0, 0]:.3f}")
print(f"Q 矩阵:\n{Q}")

# ---- 计算左右视图的立体校正映射表 ----
map_left_x, map_left_y = cv2.initUndistortRectifyMap(
    camera_matrix_left, dist_coeffs_left, R1, P1,
    (img_w, img_h), cv2.CV_32FC1
)
map_right_x, map_right_y = cv2.initUndistortRectifyMap(
    camera_matrix_right, dist_coeffs_right, R2, P2,
    (img_w, img_h), cv2.CV_32FC1
)

# ---- 从 P1 矩阵提取校正后内参 ----
fx_rect = P1[0, 0]
fy_rect = P1[1, 1]
cx_rect = P1[0, 2]
cy_rect = P1[1, 2]
print(f"校正后光心: cx={cx_rect:.3f}, cy={cy_rect:.3f}")

# ===================== 打印运行参数 =====================
print(f"\n--- 运行参数 ---")
print(f"检测间隔: 每 {DETECT_INTERVAL} 帧")
print(f"YOLO 置信度: {YOLO_CONFIDENCE}")
print(f"视差范围: {DISPARITY_MIN}~{DISPARITY_MAX} px  |  深度范围: {DEPTH_MIN}~{DEPTH_MAX} m")
print(f"SGBM: block={SGBM_BLOCK_SIZE}  uniqueness={SGBM_UNIQUENESS_RATIO}  speckleWin={SGBM_SPECKLE_WINDOW_SIZE}")
print(f"WLS:  lambda={WLS_LAMBDA:.0f}  sigmaColor={WLS_SIGMA_COLOR}")
print(f"最小有效点数: {MIN_VALID_POINTS}  |  IQR倍数: {IQR_MULTIPLIER}")
print(f"----------------\n")

# ===================== 初始化 SGBM 立体匹配器 + WLS 滤波 =====================
# 参数参考: https://zhuanlan.zhihu.com/p/1962924833072451649
# 左视图 → 右视图 匹配器
left_matcher = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=SGBM_NUM_DISPARITIES,
    blockSize=SGBM_BLOCK_SIZE,
    P1=8 * 3 * SGBM_BLOCK_SIZE ** 2,
    P2=32 * 3 * SGBM_BLOCK_SIZE ** 2,
    disp12MaxDiff=SGBM_DISP12_MAX_DIFF,
    preFilterCap=SGBM_PRE_FILTER_CAP,
    uniquenessRatio=SGBM_UNIQUENESS_RATIO,
    speckleWindowSize=SGBM_SPECKLE_WINDOW_SIZE,
    speckleRange=SGBM_SPECKLE_RANGE,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
)

# 右视图 → 左视图 匹配器（用于左右一致性检查）
right_matcher = cv2.ximgproc.createRightMatcher(left_matcher)

# WLS 视差滤波后处理器：边缘保持平滑 + 左右一致性检查
wls_filter = cv2.ximgproc.createDisparityWLSFilter(left_matcher)
wls_filter.setLambda(WLS_LAMBDA)
wls_filter.setSigmaColor(WLS_SIGMA_COLOR)

# ===================== 结果存储 =====================
results_data = []
frame_idx = 0

print("\n开始处理视频...")
print("按 'q' 键可提前退出\n")

# ===================== 主循环 =====================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ---- 1. 拆分左右视图 ----
    if stereo_mode == 'side_by_side':
        left_raw = frame[:, :img_w]
        right_raw = frame[:, img_w:]
    else:
        left_raw = frame[:img_h, :]
        right_raw = frame[img_h:, :]

    # ---- 2. 立体校正（去畸变 + 极线对齐） ----
    left_rect = cv2.remap(left_raw, map_left_x, map_left_y, STEREO_INTERPOLATION)
    right_rect = cv2.remap(right_raw, map_right_x, map_right_y, STEREO_INTERPOLATION)

    # ---- 3. YOLO 检测 Person ----
    results_left = model(left_rect, classes=YOLO_CLASSES, verbose=False, conf=YOLO_CONFIDENCE)
    boxes_left = results_left[0].boxes

    # ---- 4. SGBM 计算原始视差 + WLS 滤波后处理 ----
    gray_left = cv2.cvtColor(left_rect, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(right_rect, cv2.COLOR_BGR2GRAY)

    # 左→右 原始视差
    dispL_raw = left_matcher.compute(gray_left, gray_right).astype(np.float32) / 16.0
    # 右→左 视差（用于左右一致性检查）
    dispR_raw = right_matcher.compute(gray_right, gray_left).astype(np.float32) / 16.0

    # WLS 滤波：结合左右一致性 + 边缘保持平滑
    # 第一遍：用左视图做引导，左右视差做一致性约束
    disparity_filtered = wls_filter.filter(
        disparity_map_left=dispL_raw,
        left_view=left_rect,
        disparity_map_right=dispR_raw
    )

    # ---- 4.5 使用 Q 矩阵将整张视差图转为 3D 点云 ----
    # cv2.reprojectImageTo3D 一次性得到每个像素的 (X, Y, Z) 相机坐标
    # 先清理 NaN/Inf，避免 reprojectImageTo3D 产生异常值
    disparity_clean = np.nan_to_num(disparity_filtered, nan=0.0, posinf=0.0, neginf=0.0)
    points_3d = cv2.reprojectImageTo3D(disparity_clean, Q)
    # points_3d 形状: (H, W, 3)，通道顺序: X, Y, Z

    # ---- 5. 每 N 帧记录一次结果 ----
    if frame_idx % DETECT_INTERVAL == 0:
        frame_results = []

        if boxes_left is not None and len(boxes_left) > 0:
            for i, box in enumerate(boxes_left):
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())

                # 转为整数用于索引
                x1_i = max(0, int(x1))
                y1_i = max(0, int(y1))
                x2_i = min(img_w - 1, int(x2))
                y2_i = min(img_h - 1, int(y2))

                # ---- 5a. 在检测框内从 3D 点云中提取有效坐标 ----
                # 从 reprojectImageTo3D 结果中裁剪人物区域
                roi_3d = points_3d[y1_i:y2_i, x1_i:x2_i, :]  # (h, w, 3)
                roi_x = roi_3d[:, :, 0]
                roi_y = roi_3d[:, :, 1]
                roi_z = roi_3d[:, :, 2]

                # 过滤条件：Z 在有效范围内
                valid_mask = (roi_z > DEPTH_MIN) & (roi_z < DEPTH_MAX)
                valid_x = roi_x[valid_mask]
                valid_y = roi_y[valid_mask]
                valid_z = roi_z[valid_mask]
                n_valid = len(valid_z)

                if n_valid < MIN_VALID_POINTS:
                    continue  # 有效3D点太少，跳过

                # ---- 5b. 用 IQR 方法滤除离群值，取中值作为人物坐标 ----
                # 以 Z 深度为基准做 IQR 过滤，确保 X/Y/Z 三者同步
                q1_z, q3_z = np.percentile(valid_z, [25, 75])
                iqr_z = q3_z - q1_z
                lo_z = q1_z - IQR_MULTIPLIER * iqr_z
                hi_z = q3_z + IQR_MULTIPLIER * iqr_z
                z_mask = (valid_z >= lo_z) & (valid_z <= hi_z)

                valid_x_f = valid_x[z_mask]
                valid_y_f = valid_y[z_mask]
                valid_z_f = valid_z[z_mask]

                if len(valid_z_f) < MIN_VALID_POINTS:
                    continue

                # 中值作为人物在相机坐标系下的坐标（比单点更鲁棒）
                X = float(np.median(valid_x_f))
                Y = float(np.median(valid_y_f))
                Z = float(np.median(valid_z_f))
                distance = np.sqrt(X**2 + Y**2 + Z**2)

                # 同时计算视差统计量（用于参考）
                roi_disp = disparity_filtered[y1_i:y2_i, x1_i:x2_i]
                valid_disp = roi_disp[(roi_disp > DISPARITY_MIN) & (roi_disp < DISPARITY_MAX)]
                median_disp = float(np.median(valid_disp)) if len(valid_disp) > 0 else 0

                # 合理性检查
                if Z <= DEPTH_MIN or Z > DEPTH_MAX or distance > DISTANCE_MAX:
                    continue

                # ---- 5c. 推算右视图对应框位置（用于验证） ----
                x1_r_est = x1 - median_disp
                x2_r_est = x2 - median_disp
                y1_r_est = y1
                y2_r_est = y2

                frame_results.append({
                    'Frame': frame_idx,
                    'Person_ID': len(frame_results),
                    'bbox_left_x1': int(x1), 'bbox_left_y1': int(y1),
                    'bbox_left_x2': int(x2), 'bbox_left_y2': int(y2),
                    'bbox_right_x1_est': int(x1_r_est), 'bbox_right_y1_est': int(y1_r_est),
                    'bbox_right_x2_est': int(x2_r_est), 'bbox_right_y2_est': int(y2_r_est),
                    'Median_Disparity_px': round(median_disp, 2),
                    'Valid_3D_Points': n_valid,
                    'X_cam_m': round(X, 3),
                    'Y_cam_m': round(Y, 3),
                    'Z_cam_m': round(Z, 3),
                    'Distance_m': round(distance, 3)
                })

        # 无检测结果时记录空行
        if len(frame_results) == 0:
            frame_results.append({
                'Frame': frame_idx,
                'Person_ID': -1,
                'bbox_left_x1': -1, 'bbox_left_y1': -1,
                'bbox_left_x2': -1, 'bbox_left_y2': -1,
                'bbox_right_x1_est': -1, 'bbox_right_y1_est': -1,
                'bbox_right_x2_est': -1, 'bbox_right_y2_est': -1,
                'Median_Disparity_px': -1,
                'Valid_3D_Points': -1,
                'X_cam_m': -1,
                'Y_cam_m': -1,
                'Z_cam_m': -1,
                'Distance_m': -1
            })

        results_data.extend(frame_results)

        # ---- 控制台实时输出 ----
        for fr in frame_results:
            if fr['Person_ID'] >= 0:
                print(
                    f"[Frame {fr['Frame']:5d}] Person {fr['Person_ID']}: "
                    f"X={fr['X_cam_m']:7.3f}m  Y={fr['Y_cam_m']:7.3f}m  "
                    f"Z={fr['Z_cam_m']:7.3f}m  Dist={fr['Distance_m']:7.3f}m  "
                    f"Disp={fr['Median_Disparity_px']:6.1f}px  "
                    f"pts={fr['Valid_3D_Points']}"
                )
            else:
                print(f"[Frame {fr['Frame']:5d}] 未检测到 Person")

    # ---- 6. 可视化 ----
    # 原始 SGBM 视差图彩色化
    dispL_vis = cv2.normalize(dispL_raw, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    dispL_color = cv2.applyColorMap(dispL_vis, cv2.COLORMAP_JET)

    # WLS 滤波后视差图彩色化（处理 NaN/Inf）
    dispF = np.nan_to_num(disparity_filtered, nan=0.0, posinf=0.0, neginf=0.0)
    dispF_vis = cv2.normalize(dispF, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    dispF_color = cv2.applyColorMap(dispF_vis, cv2.COLORMAP_JET)

    # 上方：左右校正视图拼接
    display_top = cv2.hconcat([left_rect, right_rect])

    # 下方：原始视差图 (左) + WLS滤波视差图 (右)
    disp_compare = cv2.hconcat([dispL_color, dispF_color])
    disp_resized = cv2.resize(disp_compare, (display_top.shape[1], display_top.shape[0]))
    # resize 后的半宽，用于文字定位
    half_disp_w = disp_resized.shape[1] // 2

    # 左右视图上绘制检测框
    if boxes_left is not None:
        for box in boxes_left:
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            conf = float(box.conf[0].cpu().numpy())
            cv2.rectangle(display_top, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(display_top, f'Person {conf:.2f}', (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 2)

    # 标注
    cv2.putText(display_top, 'Left (Rectified)', (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(display_top, 'Right (Rectified)', (img_w + 10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(display_top, f'Frame: {frame_idx}/{total_frames}',
                (10, display_top.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    # 视差图标注
    cv2.putText(disp_resized, 'SGBM Raw', (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(disp_resized, 'WLS Filtered', (half_disp_w + 10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # 上下拼接
    display_final = cv2.vconcat([display_top, disp_resized])

    if ENABLE_DISPLAY:
        cv2.imshow('Stereo Vision - Person Detection & Distance', display_final)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n用户中断处理。")
            break

    frame_idx += 1
    if frame_idx % 100 == 0:
        print(f"进度: {frame_idx}/{total_frames} ({100*frame_idx/total_frames:.1f}%)")

# ===================== 清理 & 保存 =====================
cap.release()
cv2.destroyAllWindows()

print(f"\n处理完成！共处理 {frame_idx} 帧。")

if len(results_data) > 0:
    df = pd.DataFrame(results_data)

    df_display = df.rename(columns={
        'Frame': '帧号',
        'Person_ID': '行人ID',
        'bbox_left_x1': '左框_x1', 'bbox_left_y1': '左框_y1',
        'bbox_left_x2': '左框_x2', 'bbox_left_y2': '左框_y2',
        'bbox_right_x1_est': '右框(推算)_x1', 'bbox_right_y1_est': '右框(推算)_y1',
        'bbox_right_x2_est': '右框(推算)_x2', 'bbox_right_y2_est': '右框(推算)_y2',
        'Median_Disparity_px': '中值视差(像素)',
        'Valid_3D_Points': '有效3D点数',
        'X_cam_m': 'X_相机坐标(m)',
        'Y_cam_m': 'Y_相机坐标(m)',
        'Z_cam_m': 'Z_深度(m)',
        'Distance_m': '距离(m)'
    })

    excel_path = OUTPUT_EXCEL
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        df_display.to_excel(writer, sheet_name='检测结果', index=False)

        ws = writer.sheets['检测结果']
        for col_idx, col_name in enumerate(df_display.columns, 1):
            max_len = max(
                len(str(col_name)),
                df_display[col_name].astype(str).str.len().max() if len(df_display) > 0 else 0
            )
            col_letter = get_column_letter(col_idx)
            ws.column_dimensions[col_letter].width = min(max_len + 4, 28)

    print(f"\n结果已保存到: {excel_path}")
    print(f"共 {len(df_display)} 条记录（每 {DETECT_INTERVAL} 帧一次）")

    # 统计
    detected = df_display[df_display['行人ID'] >= 0]
    print(f"其中有效检测 {len(detected)} 条")
    if len(detected) > 0:
        print(f"距离范围: {detected['距离(m)'].min():.3f}m ~ {detected['距离(m)'].max():.3f}m")
else:
    print("\n警告: 未生成任何检测结果。")
