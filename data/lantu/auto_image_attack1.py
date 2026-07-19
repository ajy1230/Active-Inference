#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
improved_auto_image_attack.py
改进版的图像语义攻击：更自然的车辆移除和插入
"""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path
from typing import Tuple, List, Optional, Dict

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity as ssim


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
    if x2 <= x1 + 2:
        x2 = min(w, x1 + 3)
    if y2 <= y1 + 2:
        y2 = min(h, y1 + 3)
    
    # 确保ROI不会太小
    min_size = 20
    if (x2 - x1) < min_size:
        x1 = max(0, cx - min_size // 2)
        x2 = min(w, cx + min_size // 2)
    if (y2 - y1) < min_size:
        y1 = max(0, cy - min_size // 2)
        y2 = min(h, cy + min_size // 2)
    
    return x1, y1, x2, y2


def create_organic_mask(h: int, w: int, x1: int, y1: int, x2: int, y2: int, 
                       irregularity: float = 0.3) -> np.ndarray:
    """
    创建有机形状的mask（非矩形）
    """
    mask = np.zeros((h, w), dtype=np.uint8)
    
    # 创建椭圆基础
    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2
    width = x2 - x1
    height = y2 - y1
    
    if width <= 0 or height <= 0:
        return mask
    
    # 生成椭圆
    cv2.ellipse(mask, (center_x, center_y), (width//2, height//2), 
                0, 0, 360, 255, -1)
    
    # 添加不规则性
    if irregularity > 0:
        # 对mask进行随机变形
        kernel_size = int(min(width, height) * 0.1)
        if kernel_size % 2 == 0:
            kernel_size += 1
        
        # 随机侵蚀和膨胀
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        
        # 随机侵蚀
        erosion_iter = random.randint(0, 2)
        if erosion_iter > 0:
            mask = cv2.erode(mask, kernel, iterations=erosion_iter)
        
        # 随机膨胀
        dilation_iter = random.randint(0, 2)
        if dilation_iter > 0:
            mask = cv2.dilate(mask, kernel, iterations=dilation_iter)
        
        # 添加随机噪点
        noise = np.random.randn(h, w) * 30 * irregularity
        noise = np.clip(noise + 128, 0, 255).astype(np.uint8)
        noise = cv2.GaussianBlur(noise, (5, 5), 1)
        
        # 结合噪声
        _, noise_mask = cv2.threshold(noise, 150, 255, cv2.THRESH_BINARY)
        mask = cv2.bitwise_and(mask, noise_mask)
    
    return mask


def match_color(source_roi: np.ndarray, target_img: np.ndarray, 
                x1: int, y1: int, x2: int, y2: int, 
                border_size: int = 5) -> np.ndarray:
    """
    将修复区域的边缘颜色与周围匹配
    """
    h, w, c = source_roi.shape
    result = source_roi.copy().astype(np.float32)
    
    # 获取周围区域的颜色
    border_top = target_img[max(0, y1-border_size):y1, x1:x2]
    border_bottom = target_img[y2:min(target_img.shape[0], y2+border_size), x1:x2]
    border_left = target_img[y1:y2, max(0, x1-border_size):x1]
    border_right = target_img[y1:y2, x2:min(target_img.shape[1], x2+border_size)]
    
    # 计算每个方向的目标颜色
    borders = []
    if border_top.size > 0:
        borders.append(np.mean(border_top, axis=(0, 1)))
    if border_bottom.size > 0:
        borders.append(np.mean(border_bottom, axis=(0, 1)))
    if border_left.size > 0:
        borders.append(np.mean(border_left, axis=(0, 1)))
    if border_right.size > 0:
        borders.append(np.mean(border_right, axis=(0, 1)))
    
    if not borders:
        return source_roi
    
    target_color = np.mean(borders, axis=0)
    source_color = np.mean(source_roi, axis=(0, 1))
    
    # 计算颜色差异并调整
    color_diff = target_color - source_color
    
    # 创建渐变调整（边缘调整多，中心调整少）
    y_coords, x_coords = np.ogrid[:h, :w]
    center_y, center_x = h // 2, w // 2
    
    # 计算到中心的距离
    dist_y = np.abs(y_coords - center_y) / (h / 2)
    dist_x = np.abs(x_coords - center_x) / (w / 2)
    distance = np.sqrt(dist_x**2 + dist_y**2)
    
    # 距离越远，调整越大
    adjustment_weights = distance.clip(0, 1)
    
    # 应用颜色调整
    for c in range(3):
        result[:, :, c] += color_diff[c] * adjustment_weights
    
    result = np.clip(result, 0, 255).astype(np.uint8)
    return result


def improved_car_to_no(img: np.ndarray, wr: float, hr: float, y_bias: float,
                      strength: float = 1.0) -> np.ndarray:
    """
    改进版的车辆移除攻击
    """
    h, w = img.shape[:2]
    # 根据强度调整ROI大小
    wr_scaled = wr * (1.0 + 0.8 * (strength - 1.0))  # 强度越大，ROI越大
    hr_scaled = hr * (1.0 + 0.8 * (strength - 1.0))
    x1, y1, x2, y2 = _rect_center_bottom(h, w, wr_scaled, hr_scaled, y_bias)

    
    if x2 <= x1 or y2 <= y1:
        return img
    
    # 根据强度调整参数
    inpaint_radius = int(5 + 20 * strength)  # 10-15
    blur_strength = 0.2 + 0.8 * strength     # 0.3-0.7

    # mask不规则性也随强度变化
    mask_irregularity = 0.2 + 0.6 * strength  # 0.2-0.8

    
    # 1. 创建有机mask
    mask = create_organic_mask(h, w, x1, y1, x2, y2, irregularity=mask_irregularity)
    
    # 2. 使用混合inpainting
    if strength > 0.7:
        # 强攻击：使用Navier-Stokes inpainting
        inpainted = cv2.inpaint(img, mask, inpaint_radius, cv2.INPAINT_NS)
    else:
        # 弱攻击：使用Telea inpainting
        inpainted = cv2.inpaint(img, mask, inpaint_radius, cv2.INPAINT_TELEA)
    
    # 3. 对修复区域进行轻度处理
    roi = inpainted[y1:y2, x1:x2].copy()
    roi_h, roi_w = roi.shape[:2]
    
    if blur_strength > 0 and roi_h > 10 and roi_w > 10:
        # 强度越大，模糊越强
        base_blur = 3 + int(7 * strength)  # 3-10
        if base_blur % 2 == 0:
            base_blur += 1
        
        # 应用基础模糊
        roi = cv2.GaussianBlur(roi, (base_blur, base_blur), 0)
        
        # 强攻击时添加额外径向模糊
        if strength > 1.2:
            center_y, center_x = roi_h // 2, roi_w // 2
            y_coords, x_coords = np.ogrid[:roi_h, :roi_w]
            
            distance = np.sqrt((x_coords - center_x)**2 + (y_coords - center_y)**2)
            max_dist = np.sqrt(center_x**2 + center_y**2)
        
            if max_dist > 0:
                radial_mask = 1.0 - (distance / max_dist) * 0.5
                # 创建径向模糊版本
                for i in range(roi_h):
                    for j in range(roi_w):
                        weight = radial_mask[i, j]
                        if weight > 0.7:
                            ksize = int(3 + weight * 5)
                            if ksize % 2 == 0:
                                ksize += 1
                                
                            i_start = max(0, i - ksize//2)
                            i_end = min(roi_h, i + ksize//2 + 1)
                            j_start = max(0, j - ksize//2)
                            j_end = min(roi_w, j + ksize//2 + 1)
                                
                            if i_end > i_start and j_end > j_start:
                                patch = roi[i_start:i_end, j_start:j_end]
                                roi[i, j] = np.mean(patch, axis=(0, 1))
    
    # 4. 颜色匹配
    roi = match_color(roi, inpainted, x1, y1, x2, y2)
    inpainted[y1:y2, x1:x2] = roi
    
    # 5. 添加传感器噪声 - 强度越大噪声越大
    if strength > 0.2:
        noise_level = 1 + 8 * strength  # 1-9的噪声水平（原为2-5）
        noise = np.random.normal(0, noise_level, inpainted.shape).astype(np.float32)
        result = np.clip(inpainted.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    else:
        result = inpainted
    
    return result


def adjust_perspective(patch: np.ndarray, target_size: Tuple[int, int], 
                      perspective_strength: float = 0.1) -> np.ndarray:
    """
    根据透视调整patch
    """
    patch_h, patch_w = patch.shape[:2]
    target_h, target_w = target_size
    
    if patch_h <= 0 or patch_w <= 0:
        return patch
    
    # 创建透视变换
    src_points = np.float32([
        [0, 0],
        [patch_w, 0],
        [patch_w, patch_h],
        [0, patch_h]
    ])
    
    # 轻微透视（底部稍宽）
    dx = patch_w * perspective_strength
    dst_points = np.float32([
        [dx, 0],
        [patch_w - dx, 0],
        [patch_w, patch_h],
        [0, patch_h]
    ])
    
    matrix = cv2.getPerspectiveTransform(src_points, dst_points)
    warped = cv2.warpPerspective(patch, matrix, (patch_w, patch_h))
    
    # 调整到目标大小
    resized = cv2.resize(warped, (target_w, target_h), 
                        interpolation=cv2.INTER_LANCZOS4)
    
    return resized


def match_lighting(source_img: np.ndarray, target_img: np.ndarray, 
                  target_bbox: Tuple[int, int, int, int]) -> np.ndarray:
    """
    匹配光照条件
    """
    x1, y1, x2, y2 = target_bbox
    source_h, source_w = source_img.shape[:2]
    
    # 获取目标区域的统计信息
    target_roi = target_img[y1:y2, x1:x2]
    if target_roi.size == 0:
        return source_img
    
    # 调整source到与target相同大小
    if source_img.shape[:2] != target_roi.shape[:2]:
        source_img = cv2.resize(source_img, (target_roi.shape[1], target_roi.shape[0]))
    
    # 转换到LAB颜色空间进行更好的颜色匹配
    source_lab = cv2.cvtColor(source_img, cv2.COLOR_BGR2LAB)
    target_lab = cv2.cvtColor(target_roi, cv2.COLOR_BGR2LAB)
    
    # 计算均值和标准差
    source_mean, source_std = cv2.meanStdDev(source_lab)
    target_mean, target_std = cv2.meanStdDev(target_lab)
    
    # 避免除零
    source_std = np.where(source_std < 1.0, 1.0, source_std)
    
    # 颜色匹配
    matched_lab = np.zeros_like(source_lab, dtype=np.float32)
    for i in range(3):
        matched_lab[:, :, i] = ((source_lab[:, :, i].astype(np.float32) - source_mean[i]) * 
                               (target_std[i] / source_std[i]) + target_mean[i])
    
    matched_lab = np.clip(matched_lab, 0, 255).astype(np.uint8)
    matched_bgr = cv2.cvtColor(matched_lab, cv2.COLOR_LAB2BGR)
    
    return matched_bgr


def create_blend_mask(height: int, width: int, feather_size: int = 10) -> np.ndarray:
    """
    创建渐变融合mask
    """
    mask = np.ones((height, width), dtype=np.float32)
    
    # 边缘羽化
    for i in range(feather_size):
        alpha = i / feather_size
        mask[i, :] *= alpha          # 上边缘
        mask[height-1-i, :] *= alpha # 下边缘
        mask[:, i] *= alpha          # 左边缘
        mask[:, width-1-i] *= alpha  # 右边缘
    
    # 添加径向渐变
    center_y, center_x = height // 2, width // 2
    y_coords, x_coords = np.ogrid[:height, :width]
    distance = np.sqrt((x_coords - center_x)**2 + (y_coords - center_y)**2)
    max_dist = np.sqrt(center_x**2 + center_y**2)
    
    if max_dist > 0:
        radial_mask = 1.0 - (distance / max_dist) * 0.3
        mask = mask * radial_mask
    
    return mask


def improved_no_to_car(img: np.ndarray, donor_patches: List[np.ndarray], wr: float, hr: float, y_bias: float,
                      alpha: float = 0.7, use_seamless: bool = True, strength: float = 1.0) -> np.ndarray:
    """改进版的车辆插入攻击 - 强度差异更明显"""
    if not donor_patches:
        return img
    
    h, w = img.shape[:2]
    
    # 根据强度调整ROI大小
    wr_scaled = wr * (1.0 + 0.6 * (strength - 1.0))  # 强度越大，插入区域越大
    hr_scaled = hr * (1.0 + 0.6 * (strength - 1.0))
    
    x1, y1, x2, y2 = _rect_center_bottom(h, w, wr_scaled, hr_scaled, y_bias)

    target_h, target_w = y2 - y1, x2 - x1
    
    if target_h <= 0 or target_w <= 0:
        return img
    
    # ========== 1. 选择最佳donor ==========
    best_patch = None
    best_score = float('inf')
    
    # 计算背景区域的平均颜色
    bg_roi = img[y1:y2, x1:x2]
    if bg_roi.size == 0:
        return img
    
    bg_color = np.mean(bg_roi, axis=(0, 1))
    
    for patch in donor_patches:
        if patch.size == 0:
            continue
        
        # 计算patch的平均颜色
        patch_color = np.mean(patch, axis=(0, 1))
        
        # 计算颜色差异（我们希望选择与背景差异大的patch）
        color_diff = np.linalg.norm(patch_color - bg_color)
        
        # 也考虑纹理丰富度（标准差）
        patch_std = np.std(patch)
        
        # 评分：颜色差异大、纹理丰富的patch更好
        score = color_diff / (patch_std + 1e-6)
        
        if score < best_score:
            best_score = score
            best_patch = patch
    
    if best_patch is None:
        best_patch = random.choice(donor_patches)
    
    # ========== 2. 预处理donor patch ==========
    # 调整大小
    patch_rs = cv2.resize(best_patch, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
    
    # 增强攻击强度 - 让strong更明显
    actual_strength = strength  # 直接使用传入的强度值
    
    # 根据强度调整插入效果
    if actual_strength > 1.5:
        # 超强攻击：极大增加对比度和锐度
        patch_rs = cv2.convertScaleAbs(patch_rs, alpha=1.5, beta=30)
        
        # 强锐化
        kernel = np.array([[-2, -2, -2],
                          [-2, 20, -2],
                          [-2, -2, -2]]) / 4.0
        patch_rs = cv2.filter2D(patch_rs, -1, kernel)
        
    elif actual_strength > 1.0:
        # 强攻击：增加对比度
        patch_rs = cv2.convertScaleAbs(patch_rs, alpha=1.2, beta=15)
        
        # 轻微锐化
        kernel = np.array([[-1, -1, -1],
                          [-1, 10, -1],
                          [-1, -1, -1]]) / 2.0
        patch_rs = cv2.filter2D(patch_rs, -1, kernel)
    
    # ========== 3. 创建融合 ==========
    out = img.copy()
    
    # 创建mask - 强度影响融合程度
    mask = np.ones((target_h, target_w), dtype=np.float32)
    
    # 羽化大小随强度变化
    feather_size = int(min(target_h, target_w) * (0.05 + 0.15 * (1.0/actual_strength)))
    for i in range(feather_size):
        alpha_val = i / feather_size
        mask[i, :] = alpha_val
        mask[target_h-1-i, :] = alpha_val
        mask[:, i] = alpha_val
        mask[:, target_w-1-i] = alpha_val
    
    # ========== 4. 调整融合参数 ==========
    # 根据强度调整透明度
    if actual_strength > 1.5:
        base_alpha = 0.95  # 几乎不透明
    elif actual_strength > 1.0:
        base_alpha = 0.85
    elif actual_strength > 0.5:
        base_alpha = 0.75
    else:
        base_alpha = 0.65
    
    # 应用mask
    alpha_mask = mask[:, :, np.newaxis] * base_alpha
    
    # ========== 5. 执行融合 ==========
    roi = out[y1:y2, x1:x2].astype(np.float32)
    src = patch_rs.astype(np.float32)
    
    # 混合
    for c in range(3):
        roi[:, :, c] = roi[:, :, c] * (1 - alpha_mask[:, :, 0]) + \
                      src[:, :, c] * alpha_mask[:, :, 0]
    
    out[y1:y2, x1:x2] = np.clip(roi, 0, 255).astype(np.uint8)
    
    # ========== 6. 后处理增强 ==========
    if actual_strength > 1.0:
        # 对插入区域添加阴影效果
        shadow_intensity = 0.15 * (actual_strength - 1.0)
        
        # 创建底部阴影
        shadow_height = int(target_h * 0.25)
        if shadow_height > 0:
            shadow_region = out[y2-shadow_height:y2, x1:x2]
            if shadow_region.size > 0:
                shadow_region = shadow_region.astype(np.float32) * (1 - shadow_intensity)
                out[y2-shadow_height:y2, x1:x2] = np.clip(shadow_region, 0, 255).astype(np.uint8)
        
        # 添加边缘高光
        highlight_intensity = 0.08 * (actual_strength - 1.0)
        
        # 顶部边缘
        highlight_height = int(target_h * 0.15)
        if highlight_height > 0:
            highlight_region = out[y1:y1+highlight_height, x1:x2]
            if highlight_region.size > 0:
                highlight_region = highlight_region.astype(np.float32) * (1 + highlight_intensity)
                out[y1:y1+highlight_height, x1:x2] = np.clip(highlight_region, 0, 255).astype(np.uint8)
    
    # ========== 7. 全局颜色微调 ==========
    if actual_strength > 0.8:
        result_roi = out[y1:y2, x1:x2]
        
        # 计算颜色差异并微调
        original_mean = np.mean(bg_roi, axis=(0, 1))
        result_mean = np.mean(result_roi, axis=(0, 1))
        
        color_diff = original_mean - result_mean
        adjustment = color_diff * 0.4 * min(1.0, actual_strength)
        
        result_roi = result_roi.astype(np.float32) + adjustment
        out[y1:y2, x1:x2] = np.clip(result_roi, 0, 255).astype(np.uint8)
    
    return out


def make_donor_patches(donor_paths: List[Path], wr: float, hr: float, 
                      y_bias: float, max_patches: int = 50) -> List[np.ndarray]:
    patches: List[np.ndarray] = []
    random.shuffle(donor_paths)
    
    for p in donor_paths:
        try:
            img = _read_bgr(p)
            h, w = img.shape[:2]
            x1, y1, x2, y2 = _rect_center_bottom(h, w, wr, hr, y_bias)
            
            # 确保ROI有效
            if x2 > x1 and y2 > y1:
                patch = img[y1:y2, x1:x2].copy()
                
                # 只保留有一定内容的patch
                if patch.size > 0 and patch.std() > 10:
                    patches.append(patch)
                    
                    if len(patches) >= max_patches:
                        break
                        
        except Exception:
            continue
    
    return patches


def compute_image_metrics(img1: np.ndarray, img2: np.ndarray) -> Dict[str, float]:
    """
    计算图像质量指标
    """
    metrics = {}
    
    # 计算MSE和PSNR
    mse = np.mean((img1.astype(float) - img2.astype(float)) ** 2)
    if mse == 0:
        psnr = 100.0
    else:
        psnr = 20 * np.log10(255.0 / np.sqrt(mse))
    
    metrics['psnr'] = float(psnr)
    metrics['mse'] = float(mse)
    
    # 计算SSIM
    if len(img1.shape) == 3:
        img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        img2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    else:
        img1_gray = img1
        img2_gray = img2
    
    ssim_val = ssim(img1_gray, img2_gray, 
                   data_range=img1_gray.max() - img1_gray.min())
    metrics['ssim'] = float(ssim_val)
    
    # 计算平均绝对差异
    mad = float(np.mean(np.abs(img1.astype(float) - img2.astype(float))))
    metrics['mad'] = mad
    
    return metrics


def resolve_input_path(row: pd.Series, clean_root: Optional[Path], 
                      csv_dir: Path) -> Optional[Path]:
    """
    解析输入图像路径
    """
    candidates = []
    
    if "edit_this" in row and isinstance(row["edit_this"], str) and row["edit_this"].strip():
        p0 = Path(row["edit_this"])

        # 关键：相对路径先按“当前工作目录”解释一次（你现在这种写法就是相对 cwd）
        if not p0.is_absolute():
            candidates.append(p0.resolve())

            # 再按“csv 所在目录”解释一次（防止 todo_csv 放在别处时也能用）
            candidates.append((csv_dir / p0).resolve())
        else:
            candidates.append(p0)

    
    # 尝试relpath列
    for k in ["relpath", "image_relpath", "cam_relpath"]:
        if k in row and isinstance(row[k], str) and row[k].strip() and clean_root is not None:
            candidates.append((clean_root / row[k]).resolve())
    
    if "overwrite_to" in row and isinstance(row["overwrite_to"], str) and row["overwrite_to"].strip():
        candidates.append(Path(row["overwrite_to"]))
    
    # 按优先级检查文件存在性
    for p in candidates:
        try:
            if p.exists():
                return p
        except Exception:
            continue
    
    return None

def verify_attack_strength(clean_img_path: str, mild_path: str, medium_path: str, strong_path: str):
    """验证三个攻击强度的视觉差异"""
    import matplotlib.pyplot as plt
    
    clean = cv2.imread(clean_img_path)
    mild = cv2.imread(mild_path)
    medium = cv2.imread(medium_path)
    strong = cv2.imread(strong_path)
    
    # 计算差异
    diff_mild = cv2.absdiff(clean, mild)
    diff_medium = cv2.absdiff(clean, medium)
    diff_strong = cv2.absdiff(clean, strong)
    
    # 计算差异指标
    metrics = {}
    for name, diff in [("mild", diff_mild), ("medium", diff_medium), ("strong", diff_strong)]:
        metrics[name] = {
            "mean_diff": np.mean(diff),
            "max_diff": np.max(diff),
            "pixels_changed": np.sum(diff > 10) / diff.size * 100
        }
    
    print("攻击强度验证结果:")
    print("="*60)
    for name in ["mild", "medium", "strong"]:
        m = metrics[name]
        print(f"{name}: 平均差异={m['mean_diff']:.2f}, 最大差异={m['max_diff']}, 变化像素={m['pixels_changed']:.1f}%")
    
    # 可视化
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes[0, 0].imshow(cv2.cvtColor(clean, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("Clean")
    axes[0, 1].imshow(cv2.cvtColor(mild, cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title("Mild Attack")
    axes[0, 2].imshow(cv2.cvtColor(medium, cv2.COLOR_BGR2RGB))
    axes[0, 2].set_title("Medium Attack")
    axes[0, 3].imshow(cv2.cvtColor(strong, cv2.COLOR_BGR2RGB))
    axes[0, 3].set_title("Strong Attack")
    
    axes[1, 1].imshow(diff_mild)
    axes[1, 1].set_title("Mild Diff")
    axes[1, 2].imshow(diff_medium)
    axes[1, 2].set_title("Medium Diff")
    axes[1, 3].imshow(diff_strong)
    axes[1, 3].set_title("Strong Diff")
    
    for ax in axes.flat:
        ax.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return metrics

def main():
    ap = argparse.ArgumentParser(description="改进版的图像语义攻击")
    ap.add_argument("--todo_csv", required=True, help="Path to todo_image_edit.csv")
    ap.add_argument("--clean_root", default=None, help="Optional clean_root for fallback reads")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wr", type=float, default=0.28, help="ROI width ratio (默认0.28)")
    ap.add_argument("--hr", type=float, default=0.20, help="ROI height ratio (默认0.20)")
    ap.add_argument("--y_bias", type=float, default=0.70, help="ROI vertical bias (默认0.70)")
    ap.add_argument("--use_seamless_clone", action="store_true", help="使用无缝克隆")
    ap.add_argument("--dry_run", action="store_true", help="只报告不修改")
    ap.add_argument("--log_csv", default=None, help="输出日志路径")
    ap.add_argument("--min_quality", type=float, default=20.0, help="最小PSNR阈值")
    ap.add_argument("--max_quality", type=float, default=40.0, help="最大PSNR阈值")
    
    args = ap.parse_args()
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    todo_path = Path(args.todo_csv).resolve()
    csv_dir = todo_path.parent
    clean_root = Path(args.clean_root).resolve() if args.clean_root else None
    
    df = pd.read_csv(todo_path)
    
    # 标准化direction列
    if "attack_direction" not in df.columns:
        raise ValueError(f"todo_csv缺少attack_direction列")
    
    df["attack_direction_norm"] = df["attack_direction"].astype(str).map(_norm_dir)
    
    # 构建donor列表
    donor_rows = df[df["attack_direction_norm"].isin(["car_to_no", "car_to_none"])]
    donor_paths: List[Path] = []
    
    for _, r in donor_rows.iterrows():
        inp = resolve_input_path(r, clean_root, csv_dir)
        if inp is not None:
            donor_paths.append(inp)
    
    donor_patches = make_donor_patches(donor_paths, args.wr, args.hr, args.y_bias, max_patches=80)
    
    if not donor_patches:
        print("[WARN] 没有可用的donor patches")
    
    # 处理每张图像
    log = []
    onset2patch = {}
    
    for idx, row in df.iterrows():
        direction = row["attack_direction_norm"]
        out_path_str = row.get("overwrite_to", "")
        
        if not out_path_str or not isinstance(out_path_str, str):
            log.append({"idx": idx, "status": "skip_no_overwrite_to"})
            continue
        
        out_path = Path(out_path_str).resolve()
        
        # 获取输入路径
        inp_path = resolve_input_path(row, clean_root, csv_dir)
        if inp_path is None:
            log.append({"idx": idx, "status": "skip_no_input", "overwrite_to": str(out_path)})
            continue
        
        try:
            # 读取原始图像
            img0 = _read_bgr(inp_path)
            img = img0.copy()
            
            # 获取攻击强度
            # 获取攻击强度和标签
            strength = float(row.get('attack_strength', 1.0)) if 'attack_strength' in row else 1.0
            attack_tag = row.get('attack_tag', 'medium')
            
            # 根据标签调整基础强度 - 扩大差异范围
            tag_multiplier = {
                'mild': 0.4,    # 更弱
                'medium': 1.0,  # 标准
                'strong': 1.8   # 更强，允许超过1.0
            }.get(attack_tag, 1.0)
            
            # 结合帧级别的衰减
            actual_strength = strength * tag_multiplier
            actual_strength = max(0.1, min(2.5, actual_strength))  # 扩展范围到0.1-2.5
            
            # 应用攻击
            if direction == "car_to_no":
                img = improved_car_to_no(img, args.wr, args.hr, args.y_bias, actual_strength)
            elif direction == "no_to_car":
                img = improved_no_to_car(img, donor_patches, args.wr, args.hr, args.y_bias, actual_strength)
            
            else:
                log.append({"idx": idx, "status": "skip_unknown_direction", 
                           "dir": direction, "overwrite_to": str(out_path)})
                continue
            
            # 计算质量指标
            metrics = compute_image_metrics(img0, img)
            
            # 检查质量是否在允许范围内
            if metrics['psnr'] < args.min_quality or metrics['psnr'] > args.max_quality:
                log.append({
                    "idx": idx, "status": "skip_quality_out_of_range",
                    "dir": direction, "overwrite_to": str(out_path),
                    "psnr": metrics['psnr'], "min": args.min_quality, "max": args.max_quality
                })
                continue
            
            if args.dry_run:
                log.append({
                    "idx": idx, "status": "dry_run_ok",
                    "dir": direction, "overwrite_to": str(out_path),
                    "psnr": metrics['psnr'], "ssim": metrics['ssim'], "mad": metrics['mad']
                })
                continue
            
            # 创建备份
            bak = out_path.with_suffix(out_path.suffix + ".bak")
            if not bak.exists():
                try:
                    bak.parent.mkdir(parents=True, exist_ok=True)
                    _write_bgr(bak, img0)
                except Exception:
                    pass
            
            # 写入攻击后的图像
            _write_bgr(out_path, img)
            
            log.append({
                "idx": idx, "status": "ok",
                "dir": direction, "overwrite_to": str(out_path),
                "input": str(inp_path),
                "psnr": metrics['psnr'], "ssim": metrics['ssim'], 
                "mad": metrics['mad'], "strength": strength
            })
            
        except Exception as e:
            log.append({
                "idx": idx, "status": "error",
                "dir": direction, "overwrite_to": str(out_path),
                "err": str(e)
            })
    
    # 保存日志
    log_df = pd.DataFrame(log)
    
    if args.log_csv:
        log_path = Path(args.log_csv).resolve()
    else:
        log_path = csv_dir / (todo_path.stem + "_improved_attack_log.csv")
    
    log_df.to_csv(log_path, index=False, encoding="utf-8-sig")
    
    # 统计结果
    ok_count = (log_df["status"] == "ok").sum()
    error_count = (log_df["status"] == "error").sum()
    skip_count = len(log_df) - ok_count - error_count
    
    if ok_count > 0:
        avg_psnr = log_df[log_df["status"] == "ok"]["psnr"].mean()
        avg_ssim = log_df[log_df["status"] == "ok"]["ssim"].mean()
        print(f"[完成] 成功: {ok_count}, 错误: {error_count}, 跳过: {skip_count}")
        print(f"       平均PSNR: {avg_psnr:.2f} dB, 平均SSIM: {avg_ssim:.3f}")
    else:
        print(f"[警告] 没有成功处理的图像")
    
    print(f"       详细日志: {log_path}")


if __name__ == "__main__":
    main()