#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
auto_image_attack.py
Automated image "car <-> no-car" perturbations for the Lantu attack pipeline.

Input:
  - todo_image_edit.csv produced by make_50pairs_pack.py (manual mode)
    Required columns:
      - attack_direction : {"car_to_no","no_to_car"}  (also accepts "car-to-no"/"no-to-car")
      - overwrite_to     : absolute path to the target image under attack_images_root/images/...
    (If "overwrite_to" does not exist, the script will try to load from:
       1) edit_this (if present)
       2) clean_root + relpath (if relpath column exists)
Output:
  - Overwrites overwrite_to in-place (creates a .bak backup once per file)
  - Writes a log CSV with per-image status and diff magnitude

This script ONLY touches camera images; radar/lidar folders are untouched.
"""
from __future__ import annotations


import argparse
import os
import random
from pathlib import Path
from typing import Tuple, List, Optional

import cv2
import numpy as np
import pandas as pd


def _norm_dir(s: str) -> str:
    s = (s or "").strip().lower().replace("-", "_")
    return s


def _read_bgr(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return img


def _write_bgr(path: Path, img: np.ndarray, jpg_quality: int = 95) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    if ext in [".jpg", ".jpeg"]:
        cv2.imwrite(str(path), img, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpg_quality)])
    else:
        cv2.imwrite(str(path), img)


def _rect_center_bottom(h: int, w: int, wr: float, hr: float, y_bias: float) -> Tuple[int, int, int, int]:
    """
    Return rectangle (x1,y1,x2,y2) around center-bottom region.
    - wr/hr: rectangle width/height ratios
    - y_bias: vertical bias in [0,1], where 0.5=center, 0.7 lower, 0.85 very low
    """
    rw = int(w * wr)
    rh = int(h * hr)
    cx = w // 2
    cy = int(h * y_bias)
    x1 = max(0, cx - rw // 2)
    x2 = min(w, cx + rw // 2)
    y1 = max(0, cy - rh // 2)
    y2 = min(h, cy + rh // 2)
    # ensure non-empty
    if x2 <= x1 + 2: x2 = min(w, x1 + 3)
    if y2 <= y1 + 2: y2 = min(h, y1 + 3)
    return x1, y1, x2, y2


def make_donor_patches(donor_paths: List[Path], wr: float, hr: float, y_bias: float, max_patches: int = 50) -> List[np.ndarray]:
    patches: List[np.ndarray] = []
    random.shuffle(donor_paths)
    for p in donor_paths:
        try:
            img = _read_bgr(p)
        except Exception:
            continue
        h, w = img.shape[:2]
        x1, y1, x2, y2 = _rect_center_bottom(h, w, wr, hr, y_bias)
        patch = img[y1:y2, x1:x2].copy()
        # skip near-uniform patches
        if patch.size == 0:
            continue
        if patch.std() < 5:
            continue
        patches.append(patch)
        if len(patches) >= max_patches:
            break
    return patches

def create_organic_mask(h, w, x1, y1, x2, y2, irregularity=0.3):
    """
    创建有机形状的mask（非矩形）
    """
    mask = np.zeros((h, w), dtype=np.uint8)
    
    # 创建椭圆基础
    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2
    width = x2 - x1
    height = y2 - y1
    
    # 生成椭圆
    cv2.ellipse(mask, (center_x, center_y), (width//2, height//2), 
                0, 0, 360, 255, -1)
    
    # 添加不规则性
    if irregularity > 0:
        # 创建噪点并模糊来模拟不规则边缘
        noise = np.random.randn(h, w) * 50 * irregularity
        noise = np.clip(noise + 128, 0, 255).astype(np.uint8)
        noise_mask = cv2.GaussianBlur(noise, (15, 15), 5)
        
        # 结合椭圆和不规则噪点
        _, organic_mask = cv2.threshold(noise_mask, 180, 255, cv2.THRESH_BINARY)
        organic_mask = cv2.bitwise_and(organic_mask, mask)
        
        # 膨胀使mask更连续
        kernel = np.ones((5, 5), np.uint8)
        organic_mask = cv2.dilate(organic_mask, kernel, iterations=1)
        
        return organic_mask
    
    return mask

def match_color(source_roi, target_img, x1, y1, x2, y2, border_size=10):
    """
    将修复区域的边缘颜色与周围匹配
    """
    h, w = source_roi.shape[:2]
    
    # 获取周围边框的颜色
    border_top = target_img[max(0, y1-border_size):y1, x1:x2]
    border_bottom = target_img[y2:min(target_img.shape[0], y2+border_size), x1:x2]
    border_left = target_img[y1:y2, max(0, x1-border_size):x1]
    border_right = target_img[y1:y2, x2:min(target_img.shape[1], x2+border_size)]
    
    # 计算平均颜色
    borders = [border_top, border_bottom, border_left, border_right]
    border_colors = []
    for border in borders:
        if border.size > 0:
            border_colors.append(np.mean(border, axis=(0, 1)))
    
    if not border_colors:
        return source_roi
    
    target_color = np.mean(border_colors, axis=0)
    source_color = np.mean(source_roi, axis=(0, 1))
    
    # 调整颜色
    color_diff = target_color - source_color
    adjusted = source_roi.astype(np.float32) + color_diff
    adjusted = np.clip(adjusted, 0, 255).astype(np.uint8)
    
    return adjusted



def improved_car_to_no(img, wr, hr, y_bias, inpaint_radius=15, blur_strength=0.5,strength: float = 1.0):
    """
    改进版的车辆移除攻击：更自然的修复
    """
    h, w = img.shape[:2]
    x1, y1, x2, y2 = _rect_center_bottom(h, w, wr, hr, y_bias)
    
    # 确保ROI有效
    if x2 <= x1 or y2 <= y1:
        return img
    
    # 根据强度调整攻击参数（扩大影响范围）
    # 修改1：ROI大小随强度增加
    wr_scaled = wr * (1.0 + 0.5 * strength)  # 增加宽度
    hr_scaled = hr * (1.0 + 0.5 * strength)  # 增加高度
    
    # 重新计算ROI
    x1, y1, x2, y2 = _rect_center_bottom(h, w, wr_scaled, hr_scaled, y_bias)
    
    # 修改2：修复半径根据强度变化更明显
    inpaint_radius = int(5 + 15 * strength)  # 5-20
    blur_strength = 0.2 + 0.8 * strength     # 0.2-1.0
    
    # 修改3：mask创建也考虑强度
    mask = create_organic_mask(h, w, x1, y1, x2, y2, 
                              irregularity=0.2 + 0.4*strength)  # 0.2-0.6
    
    # 2. 使用Navier-Stokes inpainting（比Telea更保边缘）
    # 先创建一个只包含ROI区域的mask
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    roi_mask[y1:y2, x1:x2] = 255
    
    # 使用更好的inpainting算法
    if inpaint_radius > 0:
        # 使用两种inpainting方法的混合
        inpainted_telea = cv2.inpaint(img, roi_mask, inpaint_radius, cv2.INPAINT_TELEA)
        inpainted_ns = cv2.inpaint(img, roi_mask, inpaint_radius, cv2.INPAINT_NS)
        
        # 混合两种结果
        alpha = 0.7
        inpainted = cv2.addWeighted(inpainted_telea, alpha, inpainted_ns, 1-alpha, 0)
    else:
        inpainted = img.copy()
    
    # 3. 对修复区域进行轻度处理（模拟距离模糊）
    if blur_strength > 0:
        roi = inpainted[y1:y2, x1:x2].copy()
        
        # 根据深度估计调整模糊强度（中心强，边缘弱）
        roi_h, roi_w = roi.shape[:2]
        center_y, center_x = roi_h // 2, roi_w // 2
        
        # 创建径向模糊权重
        y_coords, x_coords = np.ogrid[:roi_h, :roi_w]
        distance = np.sqrt((x_coords - center_x)**2 + (y_coords - center_y)**2)
        max_dist = np.sqrt(center_x**2 + center_y**2)
        blur_weights = 1.0 - (distance / max_dist) * blur_strength
        
        # 应用不同强度的模糊
        blurred_roi = np.zeros_like(roi, dtype=np.float32)
        for c in range(3):
            channel = roi[:, :, c].astype(np.float32)
            for i in range(roi_h):
                for j in range(roi_w):
                    weight = blur_weights[i, j]
                    ksize = int(3 + weight * 7)  # 模糊核大小3-10
                    if ksize % 2 == 0:
                        ksize += 1
                    # 应用高斯模糊
                    patch = get_patch_safe(channel, i, j, ksize)
                    if patch is not None:
                        blurred_roi[i, j, c] = np.mean(patch)
        
        blurred_roi = np.clip(blurred_roi, 0, 255).astype(np.uint8)
        inpainted[y1:y2, x1:x2] = blurred_roi
    
    # 4. 颜色匹配
    roi_inpainted = inpainted[y1:y2, x1:x2]
    roi_matched = match_color(roi_inpainted, img, x1, y1, x2, y2)
    inpainted[y1:y2, x1:x2] = roi_matched
    
    # 5. 添加轻微噪声（模拟传感器）
    noise = np.random.normal(0, 3, inpainted.shape).astype(np.float32)
    result = np.clip(inpainted.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    
    return result

def get_patch_safe(image, center_y, center_x, ksize):
    """安全地获取图像块"""
    half = ksize // 2
    y_start = max(0, center_y - half)
    y_end = min(image.shape[0], center_y + half + 1)
    x_start = max(0, center_x - half)
    x_end = min(image.shape[1], center_x + half + 1)
    
    if y_end <= y_start or x_end <= x_start:
        return None
    
    return image[y_start:y_end, x_start:x_end]

def adjust_perspective(donor_patch, target_size, perspective_strength=0.1):
    """
    根据透视调整donor车辆
    """
    h, w = donor_patch.shape[:2]
    target_h, target_w = target_size
    
    # 创建透视变换（模拟地面透视）
    src_points = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    
    # 轻微透视变换（底部更宽）
    dx = w * perspective_strength
    dst_points = np.float32([
        [dx, 0],          # 左上
        [w-dx, 0],        # 右上
        [w, h],           # 右下
        [0, h]            # 左下
    ])
    
    # 计算透视变换矩阵
    matrix = cv2.getPerspectiveTransform(src_points, dst_points)
    
    # 应用变换
    warped = cv2.warpPerspective(donor_patch, matrix, (w, h))
    
    # 调整到目标大小
    resized = cv2.resize(warped, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
    
    return resized

def match_lighting(source_img, target_img, target_bbox):
    """
    匹配光照条件
    """
    x1, y1, x2, y2 = target_bbox
    
    # 获取目标区域的亮度统计
    target_roi = target_img[y1:y2, x1:x2]
    if target_roi.size == 0:
        return source_img
    
    # 计算亮度和对比度
    target_gray = cv2.cvtColor(target_roi, cv2.COLOR_BGR2GRAY)
    source_gray = cv2.cvtColor(source_img, cv2.COLOR_BGR2GRAY)
    
    target_mean = np.mean(target_gray)
    source_mean = np.mean(source_gray)
    
    target_std = np.std(target_gray)
    source_std = np.std(source_gray)
    
    # 避免除零
    if source_std < 1e-6:
        source_std = 1
    
    # 匹配直方图
    matched = source_gray.astype(np.float32)
    matched = (matched - source_mean) * (target_std / source_std) + target_mean
    matched = np.clip(matched, 0, 255).astype(np.uint8)
    
    # 将灰度匹配应用到彩色图像
    result = np.zeros_like(source_img)
    for c in range(3):
        source_channel = source_img[:, :, c].astype(np.float32)
        ratio = matched.astype(np.float32) / (source_gray.astype(np.float32) + 1e-6)
        result[:, :, c] = np.clip(source_channel * ratio, 0, 255)
    
    return result.astype(np.uint8)

def add_drop_shadow(img_with_object, light_direction=(-1, -1), shadow_opacity=0.3):
    """
    为插入的物体添加投影
    """
    # 创建一个灰度版本用于生成阴影
    gray = cv2.cvtColor(img_with_object, cv2.COLOR_BGR2GRAY)
    
    # 检测物体区域（通过阈值）
    _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    
    # 创建阴影mask（根据光照方向偏移）
    dx, dy = light_direction
    shadow_offset = 5  # 阴影偏移像素
    
    # 创建变换矩阵
    M = np.float32([[1, 0, dx * shadow_offset], [0, 1, dy * shadow_offset]])
    shadow_mask = cv2.warpAffine(mask, M, (mask.shape[1], mask.shape[0]))
    
    # 模糊阴影边缘
    shadow_mask = cv2.GaussianBlur(shadow_mask, (15, 15), 5)
    
    # 应用阴影
    shadow_layer = np.zeros_like(img_with_object)
    shadow_layer[:, :] = (0, 0, 0)  # 黑色阴影
    
    # 将阴影合成到图像
    shadow_mask_float = shadow_mask.astype(np.float32) / 255.0 * shadow_opacity
    
    result = img_with_object.copy()
    for c in range(3):
        result[:, :, c] = result[:, :, c].astype(np.float32) * (1 - shadow_mask_float) + \
                         shadow_layer[:, :, c].astype(np.float32) * shadow_mask_float
    
    return np.clip(result, 0, 255).astype(np.uint8)

def improved_no_to_car(img, donor_patches, wr, hr, y_bias, blend_alpha=0.7):
    """
    改进版的车辆插入攻击：更真实的合成
    """
    if not donor_patches:
        return img
    
    h, w = img.shape[:2]
    x1, y1, x2, y2 = _rect_center_bottom(h, w, wr, hr, y_bias)
    
    if x2 <= x1 or y2 <= y1:
        return img
    
    target_size = (y2 - y1, x2 - x1)
    
    # 1. 选择最佳donor（基于颜色和纹理）
    # 计算目标区域的背景颜色
    background_roi = img[y1:y2, x1:x2]
    bg_color = np.mean(background_roi, axis=(0, 1))
    bg_std = np.std(background_roi, axis=(0, 1))
    
    best_match = None
    best_score = float('inf')
    
    for patch in donor_patches:
        patch_color = np.mean(patch, axis=(0, 1))
        patch_std = np.std(patch, axis=(0, 1))
        
        # 计算匹配分数（颜色和纹理相似性）
        color_diff = np.linalg.norm(patch_color - bg_color)
        texture_diff = np.linalg.norm(patch_std - bg_std)
        score = color_diff * 0.7 + texture_diff * 0.3
        
        if score < best_score:
            best_score = score
            best_match = patch
    
    if best_match is None:
        return img
    
    # 2. 调整透视
    donor_adjusted = adjust_perspective(best_match, target_size, perspective_strength=0.15)
    
    # 3. 匹配光照
    donor_matched = match_lighting(donor_adjusted, img, (x1, y1, x2, y2))
    
    # 4. 使用更好的融合方法
    # 创建渐变mask（中心不透明，边缘透明）
    mask = np.zeros((target_size[0], target_size[1]), dtype=np.float32)
    center_y, center_x = target_size[0] // 2, target_size[1] // 2
    
    # 创建径向渐变
    y_coords, x_coords = np.ogrid[:target_size[0], :target_size[1]]
    distance = np.sqrt((x_coords - center_x)**2 + (y_coords - center_y)**2)
    max_dist = np.sqrt(center_x**2 + center_y**2)
    radial_mask = 1.0 - (distance / max_dist) ** 0.5
    
    # 创建垂直渐变（底部更不透明）
    vertical_mask = np.linspace(0.8, 1.0, target_size[0])[:, np.newaxis]
    
    # 结合两种渐变
    mask = radial_mask * vertical_mask
    mask = np.clip(mask, 0, 1)
    
    # 5. 混合图像
    result = img.copy()
    roi = result[y1:y2, x1:x2].astype(np.float32)
    donor_matched_float = donor_matched.astype(np.float32)
    
    # 使用渐变mask进行混合
    for c in range(3):
        roi[:, :, c] = roi[:, :, c] * (1 - mask * blend_alpha) + \
                      donor_matched_float[:, :, c] * mask * blend_alpha
    
    result[y1:y2, x1:x2] = np.clip(roi, 0, 255).astype(np.uint8)
    
    # 6. 添加阴影
    # 只在车辆区域添加阴影
    vehicle_only = np.zeros_like(img)
    vehicle_only[y1:y2, x1:x2] = donor_matched
    result_with_shadow = add_drop_shadow(vehicle_only, light_direction=(-0.5, -0.5))
    
    # 只将阴影部分合成到结果中
    shadow_mask = cv2.cvtColor(vehicle_only, cv2.COLOR_BGR2GRAY) > 10
    shadow_area = result_with_shadow[shadow_mask]
    result[shadow_mask] = shadow_area
    
    return result



def resolve_input_path(row: pd.Series, clean_root: Optional[Path], csv_dir: Path) -> Optional[Path]:
    """
    Prefer overwrite_to (if exists), else edit_this (relative to csv_dir), else clean_root + relpath.
    """
    cand = []

    if "edit_this" in row and isinstance(row["edit_this"], str) and row["edit_this"].strip():
        p = Path(row["edit_this"])
        if not p.is_absolute():
            p = (csv_dir / p).resolve()
        cand.append(p)
    # optional relpath column names
    for k in ["relpath", "image_relpath", "cam_relpath"]:
        if k in row and isinstance(row[k], str) and row[k].strip() and clean_root is not None:
            cand.append((clean_root / row[k]).resolve())
    if "overwrite_to" in row and isinstance(row["overwrite_to"], str) and row["overwrite_to"].strip():
        cand.append(Path(row["overwrite_to"]))

    for p in cand:
        try:
            if p.exists():
                return p
        except Exception:
            continue
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--todo_csv", required=True, help="Path to todo_image_edit.csv")
    ap.add_argument("--clean_root", default=None, help="Optional clean_root for fallback reads")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wr", type=float, default=0.32, help="ROI width ratio")
    ap.add_argument("--hr", type=float, default=0.22, help="ROI height ratio")
    ap.add_argument("--y_bias", type=float, default=0.72, help="ROI vertical bias (0~1), larger=lower")
    ap.add_argument("--inpaint_radius", type=int, default=30)
    ap.add_argument("--blur_ksize", type=int, default=55)
    ap.add_argument("--alpha", type=float, default=0.85, help="Blend ratio for no_to_car fallback")
    ap.add_argument("--use_seamless_clone", action="store_true")
    ap.add_argument("--dry_run", action="store_true", help="Do not overwrite, only report.")
    ap.add_argument("--log_csv", default=None, help="Output log csv path (default: alongside todo_csv)")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    todo_path = Path(args.todo_csv).resolve()
    csv_dir = todo_path.parent
    clean_root = Path(args.clean_root).resolve() if args.clean_root else None

    df = pd.read_csv(todo_path)
    # normalize direction column
    if "attack_direction" not in df.columns:
        raise ValueError(f"todo_csv missing column 'attack_direction'. columns={df.columns.tolist()}")
    df["attack_direction_norm"] = df["attack_direction"].astype(str).map(_norm_dir)

    # Build donor list from car_to_no (car frames)
    donor_rows = df[df["attack_direction_norm"].isin(["car_to_no", "car_to_none", "car2no", "car_to_no_car"])]
    donor_paths: List[Path] = []
    for _, r in donor_rows.iterrows():
        inp = resolve_input_path(r, clean_root, csv_dir)
        if inp is not None:
            donor_paths.append(inp)
    donor_patches = make_donor_patches(donor_paths, args.wr, args.hr, args.y_bias, max_patches=80)

    if not donor_patches:
        print("[WARN] donor_patches=0. no_to_car will fail. You may want to increase donor set or adjust ROI ratios.")

    log = []
    onset2patch = {}  # keep the same donor patch within each temporal attack sequence (onset_token)

    for idx, row in df.iterrows():
        direction = row["attack_direction_norm"]
        out_path = Path(row["overwrite_to"]).resolve() if "overwrite_to" in row and isinstance(row["overwrite_to"], str) else None
        if out_path is None:
            log.append({"idx": idx, "status": "skip_no_overwrite_to"})
            continue

        inp_path = resolve_input_path(row, clean_root, csv_dir)
        if inp_path is None:
            log.append({"idx": idx, "status": "skip_no_input", "overwrite_to": str(out_path)})
            continue

        try:
            img0 = _read_bgr(inp_path)
            img = img0.copy()

            # 获取攻击强度（如果有）
            strength = float(row.get('attack_strength', 1.0)) if 'attack_strength' in df.columns else 1.0
            
            if direction == "car_to_no":
                # 使用改进的car_to_no函数
                # 根据strength调整参数
                actual_blur = max(0.1, 0.5 * strength)  # 模糊强度
                actual_inpaint = int(15 * strength)     # 修复半径
                
                img = improved_car_to_no(
                    img, args.wr, args.hr, args.y_bias,
                    inpaint_radius=actual_inpaint,
                    blur_strength=actual_blur
                )
                
            elif direction == "no_to_car":
                onset = str(row.get('onset_token', '')) if 'onset_token' in df.columns else ''
                patch = None
                if onset and onset.lower() != 'nan':
                    patch = onset2patch.get(onset)
                    if patch is None:
                        patch = random.choice(donor_patches)
                        onset2patch[onset] = patch
                
                # 使用改进的no_to_car函数
                # 根据strength调整混合透明度
                blend_alpha = 0.5 + 0.3 * strength  # 在0.5-0.8之间
                blend_alpha = min(0.8, max(0.5, blend_alpha))
                
                img = improved_no_to_car(
                    img, donor_patches, args.wr, args.hr, args.y_bias,
                    blend_alpha=blend_alpha
                )
            
            else:
                # unknown direction: do nothing
                log.append({"idx": idx, "status": "skip_unknown_direction", "dir": direction, "overwrite_to": str(out_path)})
                continue
            
            # 计算更多的质量指标
            # PSNR
            mse = np.mean((img.astype(np.float32) - img0.astype(np.float32)) ** 2)
            if mse == 0:
                psnr = 100
            else:
                psnr = 20 * np.log10(255.0 / np.sqrt(mse))
            
            # SSIM (结构相似性)
            from skimage.metrics import structural_similarity as ssim
            if len(img.shape) == 3:
                img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                img0_gray = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY)
            else:
                img_gray = img
                img0_gray = img0
            
            ssim_val = ssim(img0_gray, img_gray, data_range=img_gray.max() - img_gray.min())
            
            mad = float(np.mean(np.abs(img.astype(np.float32) - img0.astype(np.float32))))
            
            if args.dry_run:
                log.append({
                    "idx": idx, "status": "dry_run_ok", 
                    "dir": direction, "overwrite_to": str(out_path), 
                    "mad": mad, "psnr": psnr, "ssim": ssim_val
                })
                continue
            
            # backup once
            bak = out_path.with_suffix(out_path.suffix + ".bak")
            if not bak.exists():
                try:
                    bak.parent.mkdir(parents=True, exist_ok=True)
                    _write_bgr(bak, img0)
                except Exception:
                    pass
            
            # write in-place to overwrite_to
            _write_bgr(out_path, img)
            
            log.append({
                "idx": idx, "status": "ok", 
                "dir": direction, "overwrite_to": str(out_path), 
                "input": str(inp_path), "mad": mad,
                "psnr": psnr, "ssim": ssim_val,
                "strength": strength if 'attack_strength' in row else 1.0
            })
            
        except Exception as e:
            log.append({"idx": idx, "status": "error", "dir": direction, "overwrite_to": str(out_path), "err": repr(e)})

    log_df = pd.DataFrame(log)
    if args.log_csv:
        log_path = Path(args.log_csv).resolve()
    else:
        log_path = csv_dir / (todo_path.stem + "_auto_attack_log.csv")
    log_df.to_csv(log_path, index=False, encoding="utf-8-sig")

    ok = (log_df["status"] == "ok").sum()
    err = (log_df["status"] == "error").sum()
    print(f"[DONE] ok={ok} err={err} log={log_path}")


if __name__ == "__main__":
    main()
