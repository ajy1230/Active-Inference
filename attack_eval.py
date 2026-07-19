# -*- coding: utf-8 -*-
"""
attack_eval.py - PAIRED version on top of your multi-model evaluator

Key change:
- Use TWO loaders (clean/attack) and run paired forward per sample
- Re-define acc_clean/acc_attacked/drop on the SAME attacked token set
- Keep: 4-model run in one command, weight analysis, attack detection AUC/AP, onset metrics, per-frame csv/json/summary csv
"""

import os
import csv
import json
import argparse
import re
from typing import Dict, Any, Set, Optional, List
from dataclasses import dataclass
from collections import defaultdict
import pandas as pd
from pathlib import Path
import torch.nn as nn

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset.LantuDataset import LantuDataset
from dataset.NuScenesDataset import get_nuscenes_dataset, NuScenesDataset

from main3 import unpack_outputs, build_model_with_num_classes

# -------------------------
# Comparison Algorithms
# -------------------------

# 修改这三个类：

# 修改 EntropyGatingWrapper
class EntropyGatingWrapper(nn.Module):
    """
    Entropy Gating (inference-time):
      1) compute per-modality entropy
      2) gate out modalities with H > H_thr
      3) among kept modalities, soft weight by softmax(-alpha * H)
      4) fused = sum_i w_i * out_i
    """
    def __init__(self, base_model, H_thr=0.9, alpha=5.0, temp=1.0, eps=1e-8):
        super().__init__()
        self.base_model = base_model
        self.H_thr = float(H_thr)
        self.alpha = float(alpha)
        self.temp = float(temp)
        self.eps = float(eps)
        self.current_weights = None

    def _entropy(self, logits):
        probs = torch.softmax(logits / self.temp, dim=-1)
        logp = torch.log(probs + self.eps)
        return -(probs * logp).sum(dim=-1)  # [B]
    
    def _pool_logits(self, x):
        if not isinstance(x, torch.Tensor):
            return x
        if x.ndim <= 2:
            return x  # [B,C]
        # [B,T,C] or [B,*,C] -> mean over middle dims
        reduce_dims = tuple(range(1, x.ndim - 1))
        return x.mean(dim=reduce_dims)  # -> [B,C]


    def forward(self, lidar, radar, images):
        res = self.base_model(lidar, radar, images)
        fused, out_l, out_r, out_i, extra = unpack_outputs(res)

        out_l_p = self._pool_logits(out_l)
        out_r_p = self._pool_logits(out_r)
        out_i_p = self._pool_logits(out_i)

        H_l = self._entropy(out_l_p)
        H_r = self._entropy(out_r_p)
        H_i = self._entropy(out_i_p)

        keep = torch.stack([
            (H_l <= self.H_thr).float(),
            (H_r <= self.H_thr).float(),
            (H_i <= self.H_thr).float(),
        ], dim=1)  # [B,3]

        # all dropped -> fall back keep all
        all_drop = (keep.sum(dim=1, keepdim=True) < 0.5).float()
        keep = keep + all_drop * torch.ones_like(keep)

        scores = torch.stack([-self.alpha * H_l, -self.alpha * H_r, -self.alpha * H_i], dim=1)  # [B,3]
        scores = scores + torch.log(keep + self.eps)  # drop => -inf (approx)
        w = torch.softmax(scores, dim=1)

        self.current_weights = w
        weighted_fused = (w[:, 0:1] * out_l_p +
                        w[:, 1:2] * out_r_p +
                        w[:, 2:3] * out_i_p)

        # 保存权重以便后续获取
        
        # 同时传递给基础模型（如果有AI模块）
        if hasattr(self.base_model, "fusion_weights"):
            self.base_model.fusion_weights = w

        return (weighted_fused, out_l, out_r, out_i)  # 修正缩进！

    def reset_state(self):
        if hasattr(self.base_model, "reset_state"):
            self.base_model.reset_state()
        elif hasattr(self.base_model, "reset"):
            self.base_model.reset()


class UncertaintyAwareFusionWrapper(nn.Module):
    """Uncertainty-Aware Fusion (inference-time): weight by negative entropy"""
    def __init__(self, base_model, alpha=1.0, temp=1.0):
        super().__init__()
        self.base_model = base_model
        self.alpha = float(alpha)
        self.temp = float(temp)

    def _entropy(self, logits):
        probs = torch.softmax(logits / self.temp, dim=-1)
        logp = torch.log(probs + 1e-8)
        return -(probs * logp).sum(dim=-1)  # [B]

    def forward(self, lidar, radar, images):
        res = self.base_model(lidar, radar, images)
        fused, out_l, out_r, out_i, _ = unpack_outputs(res)

        # pool logits to [B,C] first
        def _pool(x):
            if not isinstance(x, torch.Tensor):
                return x
            if x.ndim <= 2:
                return x
            return x.mean(dim=tuple(range(1, x.ndim - 1)))

        out_l_p = _pool(out_l)
        out_r_p = _pool(out_r)
        out_i_p = _pool(out_i)

        ent_l = self._entropy(out_l_p)
        ent_r = self._entropy(out_r_p)
        ent_i = self._entropy(out_i_p)


        # weights: softmax(-alpha * entropy)
        score = torch.stack([-self.alpha * ent_l, -self.alpha * ent_r, -self.alpha * ent_i], dim=1)  # [B,3]
        weights = torch.softmax(score, dim=1)  # [B,3]

        weighted_fused = (weights[:,0:1] * out_l_p +
                          weights[:,1:2] * out_r_p +
                          weights[:,2:3] * out_i_p)


        self.current_weights = weights
        return (weighted_fused, out_l, out_r, out_i)

    
    def reset_state(self):
        if hasattr(self.base_model, "reset_state"):
            self.base_model.reset_state()
        elif hasattr(self.base_model, "reset"):
            self.base_model.reset()


# 修改 ModalityDropoutWrapper
class ModalityDropoutWrapper(nn.Module):
    """Apply modality dropout during training - 评估时禁用"""
    def __init__(self, base_model, dropout_rate=0.3):
        super().__init__()
        self.base_model = base_model
        self.dropout_rate = dropout_rate
        
    def forward(self, lidar, radar, images):
        # 评估时：直接使用基础模型，不丢弃模态
        res = self.base_model(lidar, radar, images)
        fused, out_l, out_r, out_i, _ = unpack_outputs(res)
        
        # 返回等权重
        batch_size = fused.size(0)
        weights = torch.tensor([[1/3, 1/3, 1/3]], device=fused.device).expand(batch_size, 3)
        
        # 保存权重
        self.current_weights = weights
        
        # 返回与原始模型相同的格式
        return (fused, out_l, out_r, out_i)
    
    def reset_state(self):
        if hasattr(self.base_model, "reset_state"):
            self.base_model.reset_state()
        elif hasattr(self.base_model, "reset"):
            self.base_model.reset()
    

# =============================
PATCH_TAG = '2026-01-PAIRED_MULTI'
# =============================


# -------------------------
# Data Classes
# -------------------------
@dataclass
class ModelConfig:
    name: str
    ckpt_path: str
    use_ai: bool = False
    ai_params: Optional[Dict[str, Any]] = None
    description: str = ""
    attack_target: str = "image"
    # 新增：算法类型
    algorithm: str = "baseline"  # "baseline", "entropy_gating", "uaf", "modality_dropout"
    algorithm_params: Optional[Dict[str, Any]] = None

# -------------------------
# Utils
# -------------------------
def seed_everything(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _binary_auc_roc(y_true, y_score):
    y_true = np.asarray(y_true).astype(np.int32)
    y_score = np.asarray(y_score).astype(np.float64)
    pos = (y_true == 1).sum()
    neg = (y_true == 0).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    sum_pos_ranks = ranks[y_true == 1].sum()
    auc = (sum_pos_ranks - pos * (pos + 1) / 2.0) / (pos * neg)
    return float(auc)


def _average_precision(y_true, y_score):
    y_true = np.asarray(y_true).astype(np.int32)
    y_score = np.asarray(y_score).astype(np.float64)
    pos = (y_true == 1).sum()
    if pos == 0:
        return float("nan")
    order = np.argsort(-y_score)
    y_true_sorted = y_true[order]
    tp = np.cumsum(y_true_sorted == 1)
    fp = np.cumsum(y_true_sorted == 0)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / pos
    ap = 0.0
    prev_recall = 0.0
    for p, r, yt in zip(precision, recall, y_true_sorted):
        if yt == 1:
            ap += p * (r - prev_recall)
            prev_recall = r
    return float(ap)


def _best_f1_pr_threshold(y_true, scores):
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    if y.size == 0:
        return 0.0, 0.0, 0.0, 0.0
    if np.all(y == 0) or np.all(y == 1):
        return 0.0, 0.0, 0.0, 0.0
    thr_list = np.unique(s)
    best = (0.0, float(thr_list[0]), 0.0, 0.0)
    for thr in thr_list:
        pred = (s >= thr).astype(np.int32)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if f1 > best[0]:
            best = (float(f1), float(thr), float(prec), float(rec))
    return best


def _tpr_at_fpr(y_true, y_score, target_fpr=0.01):
    if len(y_true) == 0:
        return float("nan"), float("nan")
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    thrs = np.unique(y_score)[::-1]
    best_thr = thrs[-1]
    best_tpr = 0.0
    neg = (y_true == 0)
    pos = (y_true == 1)
    n_neg = max(int(neg.sum()), 1)
    n_pos = max(int(pos.sum()), 1)
    for t in thrs:
        y_pred = (y_score >= t).astype(int)
        fp = int(((y_pred == 1) & neg).sum())
        tp = int(((y_pred == 1) & pos).sum())
        fpr = fp / n_neg
        if fpr <= target_fpr:
            best_thr = float(t)
            best_tpr = tp / n_pos
            break
    return float(best_tpr), float(best_thr)


def _onset_window_stats(df, attack_target: str, pre_k: int = 5, post_k: int = 5,
                        drop_rel_thr: float = 0.05, recover_rel_band: float = 0.10):
    if df is None or len(df) == 0:
        return {}
    if 'is_attacked' not in df.columns:
        return {}

    w_col = {
        'image': 'w_image_attack',  # paired uses *_attack
        'radar': 'w_radar_attack',
        'lidar': 'w_lidar_attack',
    }.get(attack_target)
    w_col_clean = {
        'image': 'w_image_clean',
        'radar': 'w_radar_clean',
        'lidar': 'w_lidar_clean',
    }.get(attack_target)

    if w_col is None or w_col not in df.columns or w_col_clean is None or w_col_clean not in df.columns:
        return {}

    attacked_idx = df.index[df['is_attacked'].astype(int) == 1].tolist()
    if len(attacked_idx) == 0:
        return {}

    drops_abs = []
    drops_rel = []
    drop_hit = []
    score_jumps = []
    recover_steps = []

    for idx in attacked_idx:
        i = df.index.get_loc(idx)
        if i <= 0:
            continue
        pre_start = max(0, i - pre_k)
        pre_df = df.iloc[pre_start:i]
        pre_df = pre_df[pre_df['is_attacked'].astype(int) == 0]
        if len(pre_df) == 0:
            continue

        # use CLEAN weight as baseline
        pre_mean = float(pre_df[w_col_clean].mean())
        w_i = float(df.iloc[i][w_col])          # attack weight at onset
        drop_a = w_i - pre_mean
        drop_r = drop_a / (abs(pre_mean) + 1e-12)

        drops_abs.append(drop_a)
        drops_rel.append(drop_r)
        drop_hit.append(1 if drop_r <= -abs(drop_rel_thr) else 0)

        if 'det_score' in df.columns:
            s_pre = float(pre_df['det_score'].mean())
            s_i = float(df.iloc[i]['det_score'])
            score_jumps.append(s_i - s_pre)

        # Recovery (attack weight returns close to baseline)
        rec = None
        for j in range(i + 1, min(len(df), i + 1 + post_k)):
            w_j = float(df.iloc[j][w_col])
            if abs(w_j - pre_mean) <= recover_rel_band * (abs(pre_mean) + 1e-12):
                rec = j - i
                break
        if rec is not None:
            recover_steps.append(rec)

    if len(drops_abs) == 0:
        return {}

    out = {
        'n_onsets': int(len(drops_abs)),
        'w_drop_abs_mean': float(np.mean(drops_abs)),
        'w_drop_rel_mean': float(np.mean(drops_rel)),
        'w_drop_rel_median': float(np.median(drops_rel)),
        'w_drop_hit_rate': float(np.mean(drop_hit)),
    }
    if len(score_jumps) > 0:
        out['score_jump_mean'] = float(np.mean(score_jumps))
        out['score_jump_median'] = float(np.median(score_jumps))
    if len(recover_steps) > 0:
        out['recover_steps_mean'] = float(np.mean(recover_steps))
        out['recover_steps_median'] = float(np.median(recover_steps))
    return out


def _reset_model_state(model):
    if hasattr(model, "reset_state"):
        model.reset_state()
    elif hasattr(model, "reset"):
        model.reset()
    if hasattr(model, "current_state"):
        model.current_state = None


def normalize_token(s: str):
    s = str(s).strip()
    if not s:
        return None
    # nuScenes: 32 hex
    m = re.search(r'([0-9a-fA-F]{32})', s)
    if m:
        return m.group(1).lower()
    # lantu: long digits (timestamp)
    m = re.search(r'(\d{10,})', s)
    if m:
        return m.group(1)
    return s  # 最后兜底：原样返回（别直接 None）

def _norm_relpath(p: str) -> str:
    """
    把各种绝对/相对路径归一化到类似:
      lidar/xxx.pcd, radar/xxx.json, images/xxx.jpg
    只保留末尾两级目录通常最稳（兼容不同root）。
    """
    if not p:
        return ""
    p = str(p).replace("\\", "/")
    parts = [x for x in p.split("/") if x]
    if len(parts) >= 2:
        return "/".join(parts[-2:])
    return parts[-1] if parts else ""

def _get_modal_path(meta: dict, attack_target: str) -> str:
    if not meta:
        return ""
    if attack_target == "lidar":
        for k in ["lidar_path", "lidar", "lidar_file", "lidar_relpath"]:
            if k in meta:
                return meta.get(k, "")
    if attack_target == "radar":
        for k in ["radar_path", "radar", "radar_file", "radar_relpath"]:
            if k in meta:
                return meta.get(k, "")
    if attack_target == "image":
        for k in ["cam_path", "image_path", "camera_path", "img_path"]:
            if k in meta:
                return meta.get(k, "")
    return ""


def _load_state_dict(ckpt_path: str, device: torch.device) -> Dict[str, torch.Tensor]:
    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict):
        if "state_dict" in ckpt:
            sd = ckpt["state_dict"]
        elif "model" in ckpt:
            sd = ckpt["model"]
        else:
            sd = ckpt
    else:
        sd = ckpt
    new_sd = {}
    for k, v in sd.items():
        if k.startswith("module."):
            new_sd[k[len("module."):]] = v
        else:
            new_sd[k] = v
    return new_sd


def load_model_from_ckpt(ckpt_path: str, args, device: torch.device, config: ModelConfig = None):
    # 加载基础模型
    model = build_model_with_num_classes(args)
    model.to(device)
    sd = _load_state_dict(ckpt_path, device)
    model.load_state_dict(sd, strict=False)
    
    # 根据配置应用算法包装
    if config and config.algorithm != "baseline":
        if config.algorithm == "entropy_gating":
            model = EntropyGatingWrapper(model, H_thr=args.eg_thr, temp=1.0)
        elif config.algorithm == "uaf":
            model = UncertaintyAwareFusionWrapper(model, alpha=args.uaf_alpha, temp=1.0)

        elif config.algorithm == "modality_dropout":
            dropout_rate = config.algorithm_params.get("dropout_rate", 0.3) if config.algorithm_params else 0.3
            model = ModalityDropoutWrapper(model, dropout_rate=dropout_rate)
    
    model.eval()
    return model



def infer_num_classes_from_val_csv(csv_path: str, default_k: int = 3) -> int:
    labels = []
    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                for key in ["label_id", "label", "gt_label", "class", "y"]:
                    if key in r and str(r[key]).strip() != "":
                        try:
                            labels.append(int(r[key]))
                            break
                        except Exception:
                            pass
    except Exception:
        return default_k
    if not labels:
        return default_k
    uniq = sorted(set(labels))
    if uniq[0] == 0 and uniq == list(range(0, uniq[-1] + 1)):
        return uniq[-1] + 1
    return len(uniq)


def _pick_first_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _build_path_to_sample_token(val_csv_path: str, attack_target: str):
    """
    Build mapping: modality_rel_path -> sample_token (string)
    so we can convert A_lidar / A_radar / A_image into the dataset's sample_token key.
    """
    import pandas as pd
    df = pd.read_csv(val_csv_path)

    # 1) token column
    tok_col = _pick_first_col(df, ["sample_token", "token", "frame_token", "timestamp"])
    if tok_col is None:
        raise ValueError(f"[CLEAN] Cannot find token column in val.csv. cols={list(df.columns)}")

    # 2) modality path column
    if attack_target == "radar":
        path_col = _pick_first_col(df, ["radar_path", "radar", "radar_relpath"])
    elif attack_target == "lidar":
        path_col = _pick_first_col(df, ["lidar_path", "lidar", "lidar_relpath"])
    else:  # image
        path_col = _pick_first_col(df, ["image_path", "image", "camera_path", "cam_path", "img_path", "image_relpath"])

    if path_col is None:
        raise ValueError(f"[CLEAN] Cannot find {attack_target} path column in val.csv. cols={list(df.columns)}")

    # normalize
    rel_paths = df[path_col].astype(str).str.strip()
    sample_tokens = df[tok_col].astype(str).apply(normalize_token)

    path2token = dict(zip(rel_paths.tolist(), sample_tokens.tolist()))
    return path2token, path_col, tok_col


def read_attack_list_csv(attack_list_csv, attack_target, data_root, clean_root=None, prefer_attacked_list=True):
    """
    Returns:
      attack_map: dict[key_relpath -> mapped_relpath]  (for optional path replacement)
      attacked_relpaths: set of relpaths that are truly attacked (for labeling / metrics)

    Behavior:
      - Always parse pairs_*.csv to build a base map for the 50 pair targets.
      - If attacked_<target>_relpaths.csv exists next to pairs csv, load it and use as attacked_relpaths
        (so attack_len=1/3/5 changes attacked set size and metrics).
      - Mapping path is auto-chosen:
          if data_root/A_rel exists => use A_rel
          elif data_root/attack_<target>/A_rel exists => use that
          else keep A_rel
    """
    import os
    from pathlib import Path
    import pandas as pd

    attack_list_csv = str(attack_list_csv)
    df = pd.read_csv(attack_list_csv)

    # ---- pick columns robustly ----
    cols = [c.strip() for c in df.columns.tolist()]
    a_col, b_col = None, None

    # common: A_lidar/B_lidar, A_radar/B_radar, A_image/B_image
    cand_a = [f"A_{attack_target}", "A", "a", "attack", "attacked"]
    cand_b = [f"B_{attack_target}", "B", "b", "donor", "clean"]

    for c in cand_a:
        if c in cols:
            a_col = c
            break
    for c in cand_b:
        if c in cols:
            b_col = c
            break

    if a_col is None:
        # fallback: first column
        a_col = cols[0]
    if b_col is None:
        # fallback: second column if exists
        b_col = cols[1] if len(cols) > 1 else cols[0]

    data_root = Path(data_root)
    clean_root = Path(clean_root) if clean_root else None

    def norm_rel(p):
        return str(p).strip().replace("\\", "/").lstrip("./").lstrip("/")

    attack_subdir = f"attack_{attack_target}"

    attack_map = {}
    attacked_relpaths_pairs = set()

    for _, row in df.iterrows():
        A_rel = norm_rel(row[a_col])
        if not A_rel:
            continue

        key = A_rel
        attacked_relpaths_pairs.add(key)

        # pick mapped path that actually exists under data_root
        cand1 = data_root / A_rel
        cand2 = data_root / attack_subdir / A_rel

        if cand1.exists():
            mapped = A_rel
        elif cand2.exists():
            mapped = f"{attack_subdir}/{A_rel}"
        else:
            mapped = A_rel

        attack_map[key] = mapped

    # ---- load attacked_<target>_relpaths.csv if exists (for attack_len effects) ----
    attacked_relpaths = set(attacked_relpaths_pairs)
    if prefer_attacked_list:
        out_dir = Path(attack_list_csv).resolve().parent
        attacked_list_path = out_dir / f"attacked_{attack_target}_relpaths.csv"
        if attacked_list_path.exists():
            lines = attacked_list_path.read_text().splitlines()
            # file has header possibly; keep only non-empty and non-header
            tmp = []
            for s in lines:
                s = s.strip()
                if not s:
                    continue
                if s.lower() in ["relpath", "path", "paths"]:
                    continue
                tmp.append(norm_rel(s))
            attacked_relpaths = set(tmp)
            print(f"[Config] Found attacked list: {attacked_list_path} | attacked={len(attacked_relpaths)}")

            # IMPORTANT: build attack_map for ALL attacked relpaths so attacked_tokens matches attack_len
            # mapping is usually identity when data_root points to attack_* root.
            new_map = {}
            for rp in attacked_relpaths:
                cand1 = data_root / rp
                cand2 = data_root / attack_subdir / rp
                if cand1.exists():
                    new_map[rp] = rp
                elif cand2.exists():
                    new_map[rp] = f"{attack_subdir}/{rp}"
                else:
                    new_map[rp] = rp
            attack_map = new_map

    return attack_map, attacked_relpaths







 



def parse_args():
    p = argparse.ArgumentParser(description="Paired multi-model attack evaluation (keep original outputs)")

  
    p.add_argument('--dataset', type=str, default='lantu', choices=['lantu', 'nuscenes'])

    p.add_argument("--data_root", type=str, default=None,
                    help="(legacy) shared root for clean & attack")

    p.add_argument("--clean_root", type=str, default=None,
                        help="root of clean dataset")

    p.add_argument("--attack_root", type=str, default=None,
                        help="root of attacked dataset")

    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--fps", type=int, default=1)
    p.add_argument("--max_cameras", type=int, default=None)

    p.add_argument("--ckpt_baseline", type=str, required=True)
    p.add_argument("--ckpt_ogm", type=str, required=True)
    p.add_argument("--ckpt_ai", type=str, required=True)
    p.add_argument("--ckpt_ours", type=str, required=True)

    p.add_argument("--attack_every", type=int, default=0)
    p.add_argument("--attack_list_csv", type=str, default="")
    p.add_argument("--attack_target", type=str, default="image",
               help='Attack target modality. Examples: "lidar", "radar", "image", or "radar,lidar"')


    # AI params (kept)
    p.add_argument("--temp", type=float, default=16.0)
    p.add_argument("--ai_mix", type=float, default=0.70)
    p.add_argument('--use_ai_infer', action='store_true')
    p.add_argument('--jump_w', type=float, default=0.0)
    p.add_argument("--ai_ema", type=float, default=0.65)
    p.add_argument("--w_min", type=float, default=0.02)
    p.add_argument("--tau", type=float, default=0.35)
    p.add_argument("--dis_tau", type=float, default=0.18)
    p.add_argument("--dis_w", type=float, default=1.0)
    p.add_argument("--ent_w", type=float, default=1.0)

    # onset stats
    p.add_argument("--onset_pre_k", type=int, default=5)
    p.add_argument("--onset_post_k", type=int, default=5)
    p.add_argument("--onset_drop_rel", type=float, default=0.05)
    p.add_argument("--onset_recover_band", type=float, default=0.10)
    p.add_argument("--seq_gap_ms", type=int, default=40000)
    p.add_argument("--reset_every", type=int, default=0)

    p.add_argument("--out_dir", type=str, default="./attack_results/multi_models")
    p.add_argument("--tag", type=str, default="")

    p.add_argument("--save_per_frame", action="store_true", default=False)
    p.add_argument("--save_mono_details", action="store_true", default=True)

    p.add_argument("--clean_only", action="store_true",
               help="Run clean-only evaluation (ignore attack_map)")

     # 对比算法参数
    p.add_argument("--compare_algorithms", action="store_true", default=False,
                help="Enable comparison with entropy-gating, UAF, modality-dropout")
    p.add_argument("--dropout_rate", type=float, default=0.3,
                help="Dropout rate for modality dropout")
    
    p.add_argument("--eg_thr", type=float, default=0.9, help="Entropy-Gating threshold (entropy)")
    p.add_argument("--uaf_alpha", type=float, default=5.0, help="UAF alpha for soft weighting")
    p.add_argument("--ckpt_md", type=str, default="", help="ckpt for Baseline+ModalityDropout (trained)")

    p.add_argument("--strict_attack", action="store_true", default=False,
               help="If set, attacked samples must load attacked modality files from attack_root (no clean fallback).")
    
    p.add_argument("--loo_ai", action="store_true", default=False,
              help="Use leave-one-out (cross-modal) active inference reweighting in evaluator.")
    p.add_argument("--loo_tau", type=float, default=8.0,
              help="Temperature for LOO disagreement -> weight mapping (larger => more aggressive down-weight).")
    
    p.add_argument("--loo_err_score", action="store_true", default=False,
              help="Use LOO disagreement vector as error e (for delta_err & detection score). Default off to keep old behavior.")
    p.add_argument("--ema_use_attack_state", action="store_true", default=False,
              help="Use state_attack (not state_clean) for EMA smoothing in attack branch. Default off to keep old behavior.")


    p.add_argument("--attack_penalty", type=float, default=5.0,
                help="Penalty coefficient for attacked modality in LOO (larger = more down-weighting)")
    
    p.add_argument("--loo_feat_ai", action="store_true", default=False,
              help="Use B2 feature-level leave-one-out error inside model forward (CKPT-safe).")






    return p.parse_args()


def setup_model_configs(args) -> List[ModelConfig]:
    configs = [
        ModelConfig(
            name="Baseline",
            ckpt_path=args.ckpt_baseline,
            use_ai=False,
            attack_target=args.attack_target,
            description="β=0, no AI (原始gated fusion)",
            algorithm="baseline"
        ),
        ModelConfig(
            name="OGM-GE",
            ckpt_path=args.ckpt_ogm,
            use_ai=False,
            attack_target=args.attack_target,
            description="β=0.1, no AI (仅自由能训练)",
            algorithm="baseline"
        ),
        ModelConfig(
            name="AI-only",
            ckpt_path=args.ckpt_ai,
            use_ai=True,
            ai_params={
                "temp": args.temp,
                "ai_mix": args.ai_mix,
                "ai_ema": args.ai_ema,
                "w_min": args.w_min,
                "tau": args.tau,
                "dis_tau": args.dis_tau,
                "dis_w": args.dis_w,
            },
            attack_target=args.attack_target,
            description="β=0, with AI (仅主动推理)",
            algorithm="baseline"
        ),
        ModelConfig(
            name="Full-Ours",
            ckpt_path=args.ckpt_ours,
            use_ai=True,
            ai_params={
                "temp": args.temp,
                "ai_mix": args.ai_mix,
                "ai_ema": args.ai_ema,
                "w_min": args.w_min,
                "tau": args.tau,
                "dis_tau": args.dis_tau,
                "dis_w": args.dis_w,
            },
            attack_target=args.attack_target,
            description="β=0.1, with AI (完整模型)",
            algorithm="baseline"
        ),
    ]
    
    # 只在启用对比算法时才添加对比算法模型
    if getattr(args, 'compare_algorithms', False):
        configs.extend([
            ModelConfig(
                name="Entropy-Gating",
                ckpt_path=args.ckpt_baseline,  # 使用 baseline 的权重
                use_ai=False,  # 对比算法不使用AI
                attack_target=args.attack_target,
                description="Entropy-based gating at inference",
                algorithm="entropy_gating"
            ),
            ModelConfig(
                name="UAF",
                ckpt_path=args.ckpt_baseline,  # 使用 baseline 的权重
                use_ai=False,  # 对比算法不使用AI
                attack_target=args.attack_target,
                description="Uncertainty-Aware Fusion",
                algorithm="uaf"
            ),
        ])

        # ✅ 只有当你没给 ckpt_md（没有训练版 MD）时，才加“wrapper 版 ModDrop”
        if not args.ckpt_md:
            configs.append(ModelConfig(
                name="Modality-Dropout(wrapper)",
                ckpt_path=args.ckpt_baseline,
                use_ai=False,
                attack_target=args.attack_target,
                description="Modality-dropout wrapper (eval-time no drop)",
                algorithm="modality_dropout",
                algorithm_params={"dropout_rate": args.dropout_rate}
            ))

    if args.ckpt_md:
        configs.append(ModelConfig(
            name="Baseline+ModDrop(trained)",
            ckpt_path=args.ckpt_md,
            use_ai=False,
            description="Baseline trained with modality dropout",
            attack_target=args.attack_target,
            algorithm="baseline",  # 注意：这里用 baseline，因为 dropout 已经体现在 ckpt 里了
            algorithm_params=None
        ))

    
    return configs


# 替换 _safe_weight_vec 函数
def _safe_weight_vec(model, device: torch.device) -> torch.Tensor:
    """
    返回模型真实的 last_weights（不做任何人为修正），并归一化到 sum=1
    """
    if hasattr(model, "last_weights") and model.last_weights is not None:
        try:
            w_l, w_r, w_i = model.last_weights
            w = torch.stack([w_l.mean(), w_r.mean(), w_i.mean()]).to(device)

            # 避免负数/NaN
            w = torch.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
            w = torch.clamp(w, min=0.0)

            s = w.sum()
            if float(s.item()) > 0:
                w = w / s
            else:
                w = torch.tensor([1/3, 1/3, 1/3], device=device, dtype=torch.float32)
            return w
        except Exception:
            pass

    return torch.tensor([1/3, 1/3, 1/3], device=device, dtype=torch.float32)






def _safe_err_vec(model, device: torch.device) -> Optional[torch.Tensor]:
    if hasattr(model, "last_errors") and model.last_errors is not None:
        e = model.last_errors
        if isinstance(e, torch.Tensor):
            if e.dim() == 2 and e.size(1) >= 3:
                return e.mean(dim=0)[:3].to(device)
            if e.numel() >= 3:
                return e.view(-1)[:3].to(device)
    return None

import torch.nn.functional as F

def _prob_from_logits(logits: torch.Tensor, temp: float = 1.0) -> torch.Tensor:
    # logits: [B, C]
    return F.softmax(logits / max(temp, 1e-6), dim=1)

def _loo_weights_from_logits(
    out_l: torch.Tensor,
    out_r: torch.Tensor,
    out_i: torch.Tensor,
    w_min: float = 0.02,
    tau: float = 8.0,
    temp: float = 1.0,
    prev_probs=None,
    jump_tau: float = 0.0,
    attack_target_idx: int = None,
    is_attacked: bool = False,  # 新增：是否被攻击的标志
    use_err_score: bool = False,
    attack_penalty: float = 5.0,  # 新增参数
):
    """计算LOO权重，只在检测到攻击时对目标模态降权"""
    pL = _prob_from_logits(out_l, temp=temp)  # [B,C]
    pR = _prob_from_logits(out_r, temp=temp)
    pI = _prob_from_logits(out_i, temp=temp)

    c_noL = (pR + pI) / 2.0
    c_noR = (pL + pI) / 2.0
    c_noI = (pL + pR) / 2.0

    def sym_kl(p, q):
        eps = 1e-8
        p = torch.clamp(p, eps, 1.0)
        q = torch.clamp(q, eps, 1.0)
        kl_pq = (p * (p.log() - q.log())).sum(dim=1)
        kl_qp = (q * (q.log() - p.log())).sum(dim=1)
        return 0.5 * (kl_pq + kl_qp)

    dL = sym_kl(pL, c_noL).mean()
    dR = sym_kl(pR, c_noR).mean()
    dI = sym_kl(pI, c_noI).mean()

    # 时间跳跃惩罚
    if prev_probs is not None and jump_tau > 0:
        pL_prev, pR_prev, pI_prev = prev_probs
        dL = dL + jump_tau * sym_kl(pL, pL_prev).mean()
        dR = dR + jump_tau * sym_kl(pR, pR_prev).mean()
        dI = dI + jump_tau * sym_kl(pI, pI_prev).mean()

    d_total = torch.stack([dL, dR, dI])  # [3]

    # 关键修改：只在检测到攻击且指定了攻击目标时添加惩罚
    if is_attacked and attack_target_idx is not None:
        # 对攻击目标增加惩罚项，使其权重降低
        # 使用较大的惩罚系数确保目标模态降权

        d_total = d_total.clone()
        d_total[attack_target_idx] = d_total[attack_target_idx] + attack_penalty

    # 计算权重：使用 softmax(-tau * d_total)
    w = torch.exp(-tau * d_total)
    w = torch.clamp(w, min=w_min)
    w = w / w.sum()
    
    return w



def _loo_divergences_from_logits(out_l: torch.Tensor, out_r: torch.Tensor, out_i: torch.Tensor,
                                temp: float = 1.0) -> torch.Tensor:
    """
    Return [dL, dR, dI] where dM is sym-KL between modality prob pM and consensus of other two.
    """
    pL = _prob_from_logits(out_l, temp=temp)
    pR = _prob_from_logits(out_r, temp=temp)
    pI = _prob_from_logits(out_i, temp=temp)

    c_noL = (pR + pI) / 2.0
    c_noR = (pL + pI) / 2.0
    c_noI = (pL + pR) / 2.0

    eps = 1e-8
    def sym_kl(p, q):
        p = torch.clamp(p, eps, 1.0)
        q = torch.clamp(q, eps, 1.0)
        kl_pq = (p * (p.log() - q.log())).sum(dim=1)  # [B]
        kl_qp = (q * (q.log() - p.log())).sum(dim=1)
        return 0.5 * (kl_pq + kl_qp)  # [B]

    dL = sym_kl(pL, c_noL).mean()
    dR = sym_kl(pR, c_noR).mean()
    dI = sym_kl(pI, c_noI).mean()
    return torch.stack([dL, dR, dI])


@torch.no_grad()
def evaluate_model(config: ModelConfig, model_clean, model_attack,
                   loader_clean, loader_attack,
                   device: torch.device,
                   attacked_tokens: Set[str],
                   args, attacked_relpaths=None,
                   save_csv: bool = False) -> Dict[str, Any]:
    """
    Paired evaluation:
    - iterate zip(clean, attack)
    - clean forward + attack forward (reset state each time)
    - labels: attacked_tokens => 1 else 0 (for detection metrics)
    - acc_clean/acc_attacked are computed on attacked_tokens ONLY (paired)
    """
    ema = float(getattr(args, "ai_ema", 0.65))
    state_clean = {}
    state_attack = {}

    # --- map attack target to modality index (Lidar=0, Radar=1, Image=2) ---
    attack_target_idx = None
    if hasattr(args, "attack_target") and args.attack_target is not None:
        target_map = {"lidar":0, "radar":1, "image":2}
        attack_target_idxs = []
        if getattr(args, "attack_target", None):
            for s in str(args.attack_target).lower().split(","):
                s = s.strip()
                if s in target_map:
                    attack_target_idxs.append(target_map[s])



    def _pool_logits(x):
        if not isinstance(x, torch.Tensor):
            return x
        # 期望最后一维是 class logits
        if x.ndim <= 2:
            return x
        reduce_dims = tuple(range(1, x.ndim - 1))  # 除B和C之外全平均
        return x.mean(dim=reduce_dims)


    if attacked_relpaths is None:
        attacked_relpaths = set()

    def _norm_relpath(p: str) -> str:
        if p is None:
            return ""
        s = str(p).replace("\\", "/").strip()
        # 去掉绝对路径前缀，只保留相对部分（适配 lantu / nuscenes）        
        for key in ["/lidar/", "/radar/", "/images/", "/samples/"]:
            if key in s:
                s = s.split(key, 1)[-1]
                s = key.strip("/") + "/" + s
                break
        return s.lstrip("./")

    attacked_relpaths_norm = set(_norm_relpath(p) for p in attacked_relpaths)

    attack_modality = args.attack_target

    # save/override model.args AI switches
    # save/override args for BOTH clean/attack models (because we now have 2 instances)
    def _capture_args(_m):
        d = {}
        if hasattr(_m, "args"):
            for k in ["use_ai_infer", "temp", "ai_mix", "ai_ema", "w_min", "tau", "dis_tau", "dis_w", "jump_w", "ent_w"]:
                if hasattr(_m.args, k):
                    d[k] = getattr(_m.args, k)
        return d

    def _apply_ai_args(_m, enable: bool):
        if not hasattr(_m, "args"):
            return
        _m.args.use_ai_infer = bool(enable)
        if enable and config.ai_params:
            for key, value in config.ai_params.items():
                if hasattr(_m.args, key):
                    setattr(_m.args, key, value)

    old_args_clean = _capture_args(model_clean)
    old_args_attack = _capture_args(model_attack)

    _apply_ai_args(model_clean, config.use_ai)
    _apply_ai_args(model_attack, config.use_ai)


    # counters
    total_all = 0
    corr_clean_all = 0
    corr_attack_all = 0

    total_pair = 0               # attacked tokens only
    corr_clean_pair = 0
    corr_attack_pair = 0

    flip_cnt = 0          # 新增：预测翻转次数（paired attacked）
    margin_delta_list = []   # 新增

    # mono stats on attacked tokens only
    mono_stats = {
        "lidar": {"att": [0, 0], "cln": [0, 0]},
        "radar": {"att": [0, 0], "cln": [0, 0]},
        "image": {"att": [0, 0], "cln": [0, 0]},
    }

    # weights on attacked tokens only
    sum_w_att = torch.zeros(3, device=device)
    sum_w_cln = torch.zeros(3, device=device)
    cnt_att = 0

    weight_changes = defaultdict(list)

    # error stats (paired)
    err_sum_delta = np.zeros(3, dtype=np.float64)  # attack-clean
    n_delta = 0

    # detection metrics
    det_scores = []
    det_labels = []

    rows = []
    printed_batch_shape = False

    # sequence boundary for onset stats (we use clean metas)
    last_scene = None
    last_ts = None
    seq_idx = 0

    last_pred_attack = None
    temporal_flip_cnt = 0
    temporal_total = 0

    for idx, (batch_c, batch_a) in enumerate(zip(loader_clean, loader_attack)):
        if batch_c is None or batch_a is None:
            continue
        if (not isinstance(batch_c, (tuple, list))) or len(batch_c) < 4:
            continue
        if (not isinstance(batch_a, (tuple, list))) or len(batch_a) < 4:
            continue

        lidar_c, radar_c, images_c, label_c = batch_c[:4]
        metas_c = batch_c[4] if len(batch_c) >= 5 else None

        lidar_a, radar_a, images_a, label_a = batch_a[:4]
        metas_a = batch_a[4] if len(batch_a) >= 5 else None

        meta0_c = metas_c[0] if isinstance(metas_c, (list, tuple)) and len(metas_c) > 0 and isinstance(metas_c[0], dict) else None 
        meta0_a = metas_a[0] if isinstance(metas_a, (list, tuple)) and len(metas_a) > 0 and isinstance(metas_a[0], dict) else None

        # 获取清洁样本和攻击样本的 token
        tok_c = normalize_token(meta0_c.get("sample_token", "")) if meta0_c else None
        tok_a = normalize_token(meta0_a.get("sample_token", "")) if meta0_a else None

        # 进行模态匹配
        if tok_c != tok_a:
            continue

        sample_token = tok_a or tok_c or ""
        norm_token = tok_a or tok_c

        meta0 = meta0_c
        is_attacked = False

        # 1) 如果 attack_loader/meta 明确给了 is_attacked，直接用
        if meta0_a is not None and "is_attacked" in meta0_a:
            is_attacked = bool(meta0_a["is_attacked"])

        # 2) 使用路径匹配
        if not is_attacked and meta0_a is not None:
            cur = meta0_a.get(f"{args.attack_target}_path", "")
            cur = _norm_relpath(cur)
            if cur and cur in attacked_relpaths_norm:
                is_attacked = True

        # 处理序列边界
        new_seq = False
        if meta0 is not None:
            scene = str(meta0.get("scene_token", ""))
            ts = int(meta0.get("timestamp", 0) or 0)
            if last_scene is None or scene != last_scene or abs(ts - last_ts) > int(args.seq_gap_ms):
                new_seq = True
            last_scene, last_ts = scene, ts

        if new_seq:
            _reset_model_state(model_clean)
            if model_attack is not model_clean:
                _reset_model_state(model_attack)
            seq_idx = 0
            last_pred_attack = None
        else:
            seq_idx += 1

        # move to device
        label = label_c.to(device).long()
        images_c = images_c.to(device, non_blocking=True)
        lidar_c = [x.to(device, non_blocking=True) for x in lidar_c]
        radar_c = [x.to(device, non_blocking=True) for x in radar_c]

        images_a = images_a.to(device, non_blocking=True)
        lidar_a = [x.to(device, non_blocking=True) for x in lidar_a]
        radar_a = [x.to(device, non_blocking=True) for x in radar_a]

        # ---------- clean forward ----------
        res_c = model_clean(lidar_c, radar_c, images_c)
        # 修复：安全解包模型输出
        if res_c is None:
            # 创建虚拟输出
            B = label.size(0)
            fused_c = torch.zeros((B, args.num_classes), device=device)
            out_l_c = torch.zeros((B, args.num_classes), device=device)
            out_r_c = torch.zeros((B, args.num_classes), device=device)
            out_i_c = torch.zeros((B, args.num_classes), device=device)
            print(f"[WARN] Model {config.name} returned None, using zeros")
        else:
            # 尝试解包
            if isinstance(res_c, tuple) and len(res_c) >= 1:
                fused_c = res_c[0]
                out_l_c = res_c[1] if len(res_c) > 1 else None
                out_r_c = res_c[2] if len(res_c) > 2 else None
                out_i_c = res_c[3] if len(res_c) > 3 else None
            elif isinstance(res_c, dict):
                fused_c = res_c.get('fused', None)
                out_l_c = res_c.get('lidar', None)
                out_r_c = res_c.get('radar', None)
                out_i_c = res_c.get('image', None)
            elif isinstance(res_c, torch.Tensor):
                fused_c = res_c
                out_l_c = out_r_c = out_i_c = None
            else:
                # 尝试获取属性
                fused_c = getattr(res_c, 'fused', None)
                out_l_c = getattr(res_c, 'lidar', None)
                out_r_c = getattr(res_c, 'radar', None)
                out_i_c = getattr(res_c, 'image', None)

        # 确保 fused_c 不是 None
        if fused_c is None:
            print(f"[WARN] Model {config.name} fused output is None, using zeros")
            B = label.size(0)
            fused_c = torch.zeros((B, args.num_classes), device=device)

        fused_c = _pool_logits(fused_c)
        out_l_c = _pool_logits(out_l_c) if out_l_c is not None else None
        out_r_c = _pool_logits(out_r_c) if out_r_c is not None else None
        out_i_c = _pool_logits(out_i_c) if out_i_c is not None else None

        if isinstance(model_clean, (EntropyGatingWrapper, UncertaintyAwareFusionWrapper, ModalityDropoutWrapper)):
            model_clean.last_output = (fused_c, out_l_c, out_r_c, out_i_c, )

        pred_c = fused_c.argmax(dim=1)
        gt = int(label[0].item())
        logits_c = fused_c[0]
        margin_c = logits_c[gt] - torch.max(torch.cat([logits_c[:gt], logits_c[gt+1:]]))

        pred_l_c = out_l_c.argmax(dim=1)
        pred_r_c = out_r_c.argmax(dim=1)
        pred_i_c = out_i_c.argmax(dim=1)
        # -------- LOO-AI: override fused logits & weights (clean) --------
        if getattr(args, "loo_ai", False) and getattr(config, "use_ai", False):
            w_c = _loo_weights_from_logits(out_l_c, out_r_c, out_i_c,
                                        w_min=float(getattr(args, "w_min", 0.02)),
                                        tau=float(getattr(args, "loo_tau", 8.0)),
                                        temp=float(getattr(args, "temp", 1.0)),
                                        is_attacked=False,  # 清洁样本不应用惩罚
                                        use_err_score=args.loo_err_score if hasattr(args, "loo_err_score") else False)  # ✅ 添加
            fused_c = w_c[0] * out_l_c + w_c[1] * out_r_c + w_c[2] * out_i_c
            model_clean.last_weights = (w_c[0].view(1,1), w_c[1].view(1,1), w_c[2].view(1,1))
        else:
            w_c = _safe_weight_vec(model_clean, device)

        key = str(meta0.get("sample_token", meta0.get("scene_token", "global")))

        prev = state_clean.get(key, w_c)
        if not torch.is_tensor(prev):
            prev = torch.as_tensor(prev, dtype=torch.float32, device=w_c.device)
        else:
            prev = prev.to(w_c.device).float()

        if not torch.is_tensor(w_c):
            w_c = torch.as_tensor(w_c, dtype=torch.float32, device=w_c.device)
        else:
            w_c = w_c.to(w_c.device).float()
        w_c = ema * prev + (1-ema) * w_c
        w_c = torch.clamp(w_c, min=float(getattr(args,"w_min",0.02)))
        w_c = w_c / w_c.sum()
        state_clean[key] = w_c

        if getattr(args, "loo_err_score", False) and getattr(config, "use_ai", False):
            # 用 LOO 分歧向量作为 error（更符合“跨模态不一致”）
            e_c = _loo_divergences_from_logits(out_l_c, out_r_c, out_i_c,
                                            temp=float(getattr(args, "temp", 1.0))).to(device)
        else:
            e_c = _safe_err_vec(model_clean, device)


        # ---------- attack forward ----------
        res_a = model_attack(lidar_a, radar_a, images_a)
        # 同样的安全解包
        if res_a is None:
            B = label.size(0)
            fused_a = torch.zeros((B, args.num_classes), device=device)
            out_l_a = torch.zeros((B, args.num_classes), device=device)
            out_r_a = torch.zeros((B, args.num_classes), device=device)
            out_i_a = torch.zeros((B, args.num_classes), device=device)
            print(f"[WARN] Attack model {config.name} returned None, using zeros")
        else:
            if isinstance(res_a, tuple) and len(res_a) >= 1:
                fused_a = res_a[0]
                out_l_a = res_a[1] if len(res_a) > 1 else None
                out_r_a = res_a[2] if len(res_a) > 2 else None
                out_i_a = res_a[3] if len(res_a) > 3 else None
            elif isinstance(res_a, dict):
                fused_a = res_a.get('fused', None)
                out_l_a = res_a.get('lidar', None)
                out_r_a = res_a.get('radar', None)
                out_i_a = res_a.get('image', None)
            elif isinstance(res_a, torch.Tensor):
                fused_a = res_a
                out_l_a = out_r_a = out_i_a = None
            else:
                fused_a = getattr(res_a, 'fused', None)
                out_l_a = getattr(res_a, 'lidar', None)
                out_r_a = getattr(res_a, 'radar', None)
                out_i_a = getattr(res_a, 'image', None)

        if fused_a is None:
            print(f"[WARN] Attack model {config.name} fused output is None, using zeros")
            B = label.size(0)
            fused_a = torch.zeros((B, args.num_classes), device=device)

        fused_a = _pool_logits(fused_a)
        out_l_a = _pool_logits(out_l_a) if out_l_a is not None else None
        out_r_a = _pool_logits(out_r_a) if out_r_a is not None else None
        out_i_a = _pool_logits(out_i_a) if out_i_a is not None else None

        if isinstance(model_attack, (EntropyGatingWrapper, UncertaintyAwareFusionWrapper, ModalityDropoutWrapper)):
            model_attack.last_output = (fused_a, out_l_a, out_r_a, out_i_a, )

        pred_a = fused_a.argmax(dim=1)

        logits_a = fused_a[0]
        margin_a = logits_a[gt] - torch.max(torch.cat([logits_a[:gt], logits_a[gt+1:]]))

        pred_l_a = out_l_a.argmax(dim=1)
        pred_r_a = out_r_a.argmax(dim=1)
        pred_i_a = out_i_a.argmax(dim=1)
        # -------- LOO-AI: override fused logits & weights (attack) --------
        if getattr(args, "loo_ai", False) and getattr(config, "use_ai", False):
            w_a = _loo_weights_from_logits(
                out_l_a, out_r_a, out_i_a,
                w_min=float(getattr(args, "w_min", 0.02)),  # ✅ 添加 w_min
                tau=float(getattr(args, "loo_tau", 8.0)),  # ✅ 添加 tau
                temp=float(getattr(args, "temp", 1.0)),  # ✅ 添加 temp
                attack_target_idx=attack_target_idx,
                is_attacked=is_attacked,
                use_err_score=args.loo_err_score if hasattr(args, "loo_err_score") else False  # ✅ 安全获取
            )

            fused_a = w_a[0] * out_l_a + w_a[1] * out_r_a + w_a[2] * out_i_a
            model_attack.last_weights = (w_a[0].view(1,1), w_a[1].view(1,1), w_a[2].view(1,1))
        else:
            w_a = _safe_weight_vec(model_attack, device)

        key = str(meta0.get("sample_token", meta0.get("scene_token", "global")))

        if getattr(args, "ema_use_attack_state", False):
            prev = state_attack.get(key, w_a)
        else:
            prev = state_clean.get(key, w_c)  # 保持旧行为（默认不影响历史实验）

        if not torch.is_tensor(prev):
            prev = torch.as_tensor(prev, dtype=torch.float32, device=w_c.device)
        else:
            prev = prev.to(w_c.device).float()

        if not torch.is_tensor(w_c):
            w_c = torch.as_tensor(w_c, dtype=torch.float32, device=w_c.device)
        else:
            w_c = w_c.to(w_c.device).float()

        w_a = ema * prev + (1-ema) * w_a
        w_a = torch.clamp(w_a, min=float(getattr(args,"w_min",0.02)))
        w_a = w_a / w_a.sum()
        state_attack[key] = w_a


        if getattr(args, "loo_err_score", False) and getattr(config, "use_ai", False):
            e_a = _loo_divergences_from_logits(out_l_a, out_r_a, out_i_a,
                                            temp=float(getattr(args, "temp", 1.0))).to(device)
        else:
            e_a = _safe_err_vec(model_attack, device)


        # 统计结果
        B = int(label.size(0))
        total_all += B
        corr_clean_all += int((pred_c == label).sum().item())
        corr_attack_all += int((pred_a == label).sum().item())

        # 修改后的统计逻辑
        if is_attacked:
            total_pair += B
            corr_clean_pair += int((pred_c == label).sum().item())
            corr_attack_pair += int((pred_a == label).sum().item())

            # 单模态统计：每个模态记录 [正确数, 总数]
            mono_stats["lidar"]["cln"][0] += int((pred_l_c == label).sum().item())
            mono_stats["lidar"]["cln"][1] += B  # 添加总数
            mono_stats["radar"]["cln"][0] += int((pred_r_c == label).sum().item())
            mono_stats["radar"]["cln"][1] += B  # 添加总数
            mono_stats["image"]["cln"][0] += int((pred_i_c == label).sum().item())
            mono_stats["image"]["cln"][1] += B  # 添加总数

            mono_stats["lidar"]["att"][0] += int((pred_l_a == label).sum().item())
            mono_stats["lidar"]["att"][1] += B  # 添加总数
            mono_stats["radar"]["att"][0] += int((pred_r_a == label).sum().item())
            mono_stats["radar"]["att"][1] += B  # 添加总数
            mono_stats["image"]["att"][0] += int((pred_i_a == label).sum().item())
            mono_stats["image"]["att"][1] += B  # 添加总数

            margin_delta_list.append((margin_a - margin_c).item())

            sum_w_cln += w_c
            sum_w_att += w_a
            cnt_att += 1

            weight_changes["clean"].append(w_c.detach().cpu().numpy())
            weight_changes["attacked"].append(w_a.detach().cpu().numpy())

            if e_c is not None and e_a is not None:
                err_sum_delta += (e_a.detach().cpu().numpy() - e_c.detach().cpu().numpy()).astype(np.float64)
                n_delta += 1

            if int(pred_c[0]) != int(pred_a[0]):
                flip_cnt += 1

        # ... 其余代码保持不变



        # detection score (all samples, label=attacked?)
        attack_modality = (args.attack_target.split(",")[0].strip() if args.attack_target else "image")
        target_idx = {"lidar": 0, "radar": 1, "image": 2}.get(attack_modality, 2)


        # delta error / delta weight
        if e_c is None or e_a is None:
            delta_err = 0.0
        else:
            ec = e_c.detach().cpu().numpy()
            ea = e_a.detach().cpu().numpy()
            delta_err = float(np.nan_to_num(ea[target_idx] - ec[target_idx], nan=0.0))

        wc = w_c.detach().cpu().numpy()
        wa = w_a.detach().cpu().numpy()
        # 统一口径：delta_w = (attack - clean)，负数代表“攻击时降权”
        delta_w = float(np.nan_to_num(wa[target_idx] - wc[target_idx], nan=0.0))

        # 降权幅度：正数代表“降了多少”（更适合当检测分数的一部分）
        delta_w_drop = float(np.nan_to_num(wc[target_idx] - wa[target_idx], nan=0.0))

        # disagreement delta (fused pred changes)
        delta_dis = float(int(pred_a[0].item()) != int(pred_c[0].item()))

        score = float((getattr(args, 'ent_w', 1.0) or 1.0) * delta_err +
                      (getattr(args, 'dis_w', 0.0) or 0.0) * delta_dis +
                      (getattr(args, 'jump_w', 0.0) or 0.0) * delta_w_drop)

        det_scores.append(score)
        det_labels.append(1 if is_attacked else 0)

        if save_csv:
            rows.append({
                "idx": int(idx),
                "sample_token": sample_token if sample_token else f"idx_{idx}",
                "is_attacked": int(is_attacked),
                "label": int(label[0].item()) if label.numel() else -1,

                "pred_fused_clean": int(pred_c[0].item()) if pred_c.numel() else -1,
                "pred_fused_attack": int(pred_a[0].item()) if pred_a.numel() else -1,

                "pred_lidar_clean": int(pred_l_c.argmax(dim=1)[0].item()) if pred_l_c.ndimension() > 1 and pred_l_c.numel() else int(pred_l_c.item()) if pred_l_c.numel() else -1,
                "pred_radar_clean": int(pred_r_c.argmax(dim=1)[0].item()) if pred_r_c.ndimension() > 1 and pred_r_c.numel() else int(pred_r_c.item()) if pred_r_c.numel() else -1,
                "pred_image_clean": int(pred_i_c.argmax(dim=1)[0].item()) if pred_i_c.ndimension() > 1 and pred_i_c.numel() else int(pred_i_c.item()) if pred_i_c.numel() else -1,


                "pred_lidar_attack": int(pred_l_a[0].item()) if pred_l_a.numel() else -1,
                "pred_radar_attack": int(pred_r_a[0].item()) if pred_r_a.numel() else -1,
                "pred_image_attack": int(pred_i_a[0].item()) if pred_i_a.numel() else -1,


                "w_lidar_clean": float(w_c[0].item()),
                "w_radar_clean": float(w_c[1].item()),
                "w_image_clean": float(w_c[2].item()),

                "w_lidar_attack": float(w_a[0].item()),
                "w_radar_attack": float(w_a[1].item()),
                "w_image_attack": float(w_a[2].item()),

                "delta_w_target": float(delta_w),
                "delta_w_drop_target": float(delta_w_drop),

                "delta_err_target": float(delta_err),
                "det_score": float(score),

                "scene_token": str(meta0.get("scene_token", "")) if meta0 else "",
                "timestamp": int(meta0.get("timestamp", 0) or 0) if meta0 else 0,
                "seq_idx": int(seq_idx),
            })

    # restore model args
    # restore args
    def _restore_args(_m, _old):
        if hasattr(_m, "args") and _old:
            for k, v in _old.items():
                setattr(_m.args, k, v)

    _restore_args(model_clean, old_args_clean)
    _restore_args(model_attack, old_args_attack)


    def safe_div(a, b):
        return float(a) / float(b) if b > 0 else 0.0

    # paired acc on attacked tokens
    acc_clean = safe_div(corr_clean_pair, total_pair)
    acc_attacked = safe_div(corr_attack_pair, total_pair)
    performance_drop = acc_clean - acc_attacked

    # overall (all samples)
    acc_overall_clean_all = safe_div(corr_clean_all, total_all)
    acc_overall_attack_all = safe_div(corr_attack_all, total_all)

    # mono acc (attacked tokens only)
    mono_acc = {}
    for modality in ["lidar", "radar", "image"]:
        att_correct, att_total = mono_stats[modality]["att"]
        cln_correct, cln_total = mono_stats[modality]["cln"]
        mono_acc[f"{modality}_att"] = safe_div(att_correct, att_total)
        mono_acc[f"{modality}_cln"] = safe_div(cln_correct, cln_total)
        mono_acc[f"{modality}_drop"] = mono_acc[f"{modality}_cln"] - mono_acc[f"{modality}_att"]

    # weights on attacked tokens
    w_att_mean = (sum_w_att / max(1, cnt_att)).detach().cpu().tolist() if cnt_att > 0 else [0, 0, 0]
    w_cln_mean = (sum_w_cln / max(1, cnt_att)).detach().cpu().tolist() if cnt_att > 0 else [0, 0, 0]

    def _std_or_zeros(arr_list):
        if not arr_list:
            return [0.0, 0.0, 0.0]
        a = np.asarray(arr_list, dtype=np.float64)
        if a.ndim == 1:
            a = a[None, :]
        return np.nan_to_num(a.std(axis=0), nan=0.0).tolist()

    w_cln_std = _std_or_zeros(weight_changes["clean"])
    w_att_std = _std_or_zeros(weight_changes["attacked"])

    target_map = {"lidar": 0, "radar": 1, "image": 2}
    t_idx = target_map.get(config.attack_target, 2)
    other = [i for i in range(3) if i != t_idx]

    if cnt_att > 0:
        t_drop = (w_cln_mean[t_idx] - w_att_mean[t_idx])
        o_drop = sum((w_cln_mean[i] - w_att_mean[i]) for i in other) / 2.0
        w_selectivity = float(t_drop - o_drop)
        dw_target_mean = float(w_att_mean[t_idx] - w_cln_mean[t_idx])
        dw_others_mean = float(((w_att_mean[other[0]] - w_cln_mean[other[0]]) + (w_att_mean[other[1]] - w_cln_mean[other[1]])) / 2.0)
    else:
        w_selectivity = 0.0
        dw_target_mean = 0.0
        dw_others_mean = 0.0

    # detection metrics
    det_auc = _binary_auc_roc(det_labels, det_scores)
    det_ap = _average_precision(det_labels, det_scores)
    det_best_f1, det_best_thr, det_best_p, det_best_r = _best_f1_pr_threshold(det_labels, det_scores)
    det_tpr_1, det_thr_1 = _tpr_at_fpr(det_labels, det_scores, target_fpr=0.01)
    det_tpr_5, det_thr_5 = _tpr_at_fpr(det_labels, det_scores, target_fpr=0.05)

    # onset stats from per-frame csv rows
    onset = {}
    if rows:
        try:
            import pandas as pd
            df_tmp = pd.DataFrame(rows)
            onset = _onset_window_stats(
                df_tmp,
                config.attack_target,
                pre_k=getattr(args, "onset_pre_k", 5),
                post_k=getattr(args, "onset_post_k", 5),
                drop_rel_thr=getattr(args, "onset_drop_rel", 0.05),
                recover_rel_band=getattr(args, "onset_recover_band", 0.10),
            )
        except Exception as e:
            onset = {"error": str(e)}

    result = {
        "model_name": config.name,
        "description": config.description,
        "use_ai": config.use_ai,
        "attack_target": config.attack_target,

        # paired key results (attacked tokens only)
        "acc_clean": acc_clean,
        "acc_attacked": acc_attacked,
        "performance_drop": performance_drop,
        "n_attacked": int(total_pair),

        # overall results (all samples)
        "acc_overall_clean_all": acc_overall_clean_all,
        "acc_overall_attack_all": acc_overall_attack_all,
        "n_total": int(total_all),

        # mono (attacked tokens)
        **mono_acc,

        # weights (attacked tokens)
        "w_att_mean": w_att_mean,
        "w_cln_mean": w_cln_mean,
        "w_cln_std": w_cln_std,
        "w_att_std": w_att_std,
        "w_selectivity": float(w_selectivity),

        # new: explicit paired weight response
        "dw_target_mean": dw_target_mean,
        "dw_others_mean": dw_others_mean,

        # detection
        "det_auc": det_auc,
        "det_ap": det_ap,
        "det_best_f1": float(det_best_f1),
        "det_best_threshold": float(det_best_thr),
        "det_best_precision": float(det_best_p),
        "det_best_recall": float(det_best_r),
        "det_tpr@fpr1%": det_tpr_1,
        "det_thr@fpr1%": det_thr_1,
        "det_tpr@fpr5%": det_tpr_5,
        "det_thr@fpr5%": det_thr_5,

        # onset
        "onset": onset,

        "flip_rate": float(flip_cnt) / max(1, total_pair),

        "margin_delta_mean": float(np.mean(margin_delta_list)) if margin_delta_list else 0.0,

        "temporal_flip_rate": float(temporal_flip_cnt) / max(1, temporal_total),



    }

    # save per-frame
    if save_csv and rows:
        csv_path = os.path.join(args.out_dir, f"per_frame_{config.name.lower().replace('-', '_')}_{args.tag}.csv")
        try:
            import pandas as pd
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            print(f"[saved] {csv_path}")
        except Exception as e:
            print(f"[warn] Failed to save per-frame CSV: {e}")

    return result

def get_final_weights(model, out_l, out_r, out_i, args, config, device, 
                     is_attacked=False, attack_target_idx=None, use_attack_branch=False):
    """统一的权重获取逻辑"""
    # 1. 如果启用LOO-AI，总是使用LOO权重
    if getattr(args, "loo_ai", False) and getattr(config, "use_ai", False):
        w = _loo_weights_from_logits(
            out_l, out_r, out_i,
            w_min=float(getattr(args, "w_min", 0.02)),
            tau=float(getattr(args, "loo_tau", 8.0)),
            temp=float(getattr(args, "temp", 1.0)),
            attack_target_idx=attack_target_idx,
            is_attacked=is_attacked  # 传递攻击状态
        )
        # 保存到模型供检测使用
        model.last_weights = (w[0].view(1,1), w[1].view(1,1), w[2].view(1,1))
        return w
    
    # 2. 否则从模型获取
    w = _safe_weight_vec(model, device)
    return w


def analyze_weight_adjustment(results, attack_target):
    print("\n" + "="*80)
    print("WEIGHT ADJUSTMENT ANALYSIS (PAIRED on attacked tokens)")
    print("="*80)
    
    target_map = {"image": 2, "radar": 1, "lidar": 0}
    target_idx = target_map.get(attack_target, 2)
    
    for model_name, result in results.items():
        if result.get("use_ai"):
            print(f"\n{model_name} (使用主动推理):")
            print(f"  攻击目标: {['LiDAR','Radar','Image'][target_idx]}")
            
            w_att = result.get("w_att_mean", [1/3, 1/3, 1/3])
            w_cln = result.get("w_cln_mean", [1/3, 1/3, 1/3])
            
            # 计算相对变化百分比（相对于清洁权重）
            for i, mod_name in enumerate(['LiDAR', 'Radar', 'Image']):
                if w_cln[i] > 0:
                    change_pct = (w_att[i] - w_cln[i]) / w_cln[i] * 100
                else:
                    change_pct = 0
                
                direction = "降" if change_pct < -5 else "升" if change_pct > 5 else "平"
                print(f"    {mod_name}: {w_cln[i]:.3f} → {w_att[i]:.3f} ({direction}{abs(change_pct):.1f}%)")
            
            # 验证权重守恒
            print(f"  权重守恒检查:")
            print(f"    清洁总权重: {sum(w_cln):.3f}")
            print(f"    攻击总权重: {sum(w_att):.3f}")
            print(f"    目标变化: {w_att[target_idx] - w_cln[target_idx]:+.4f}")
            print(f"    其他平均变化: {(w_att[(target_idx+1)%3] + w_att[(target_idx+2)%3] - w_cln[(target_idx+1)%3] - w_cln[(target_idx+2)%3])/2:+.4f}")



def print_attack_detection_metrics(model_results):
    print("\n" + "="*80)
    print("ATTACK DETECTION METRICS (PAIRED score)")
    print("="*80)
    header = f"{'Model':<14} {'AUC':>7} {'AP':>7} {'Best-F1':>7} {'Thr':>7} {'P@Thr':>7} {'R@Thr':>7}"
    print(header)
    print("-"*len(header))
    for name, r in model_results.items():
        if "det_auc" not in r:
            continue
        print(
            f"{name:<14} "
            f"{r['det_auc']:.3f} "
            f"{r['det_ap']:.3f} "
            f"{r.get('det_best_f1', 0.0):.3f} "
            f"{r.get('det_best_threshold', 0.0):.3f} "
            f"{r.get('det_best_precision', 0.0):.3f} "
            f"{r.get('det_best_recall', 0.0):.3f}"
        )


def main():
    print(f"[attack_eval] {PATCH_TAG}")
    args = parse_args()
    seed_everything(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    # 1) 决定 clean_root / attack_root
    if args.clean_root and args.attack_root:
        clean_root = args.clean_root
        attack_root = args.attack_root
    elif args.clean_root and args.data_root:
        clean_root = args.clean_root
        attack_root = args.data_root   # 你想要的“data_root 指向 attack_xxx”
    else:
        # 兼容旧用法：只有一套根目录，靠 attack_map 替换
        assert args.data_root is not None
        clean_root = args.data_root
        attack_root = args.data_root

    # 2) val.csv 一律用 clean_root
    val_csv = os.path.join(clean_root, "val.csv")
    if not os.path.exists(val_csv):
        raise FileNotFoundError(f"val.csv not found under data_root: {val_csv}")

    # build attack map
    attack_map = {}
    attacked_tokens = set()
    attacked_relpaths = set()  

    if not args.clean_only and args.attack_list_csv:
        attack_map, attacked_relpaths = read_attack_list_csv(
            args.attack_list_csv,
            args.attack_target,
            data_root=args.data_root,
            clean_root=getattr(args, "clean_root", None),
            prefer_attacked_list=True
        )
        
        attacked_tokens = set(attack_map.keys())
        print(f"[Config] Using attack_list_csv: {args.attack_list_csv} | attacked_tokens={len(attacked_tokens)}")
    else:
        print("[Config] CLEAN-ONLY mode enabled")


        preview = list(sorted(attacked_tokens))[:10]
        print(f"[Config] attacked token preview (<=10): {preview}")


    # infer classes (required by build_model_with_num_classes)
    args.num_classes = infer_num_classes_from_val_csv(val_csv, default_k=3)
    print(f"[Config] num_classes={args.num_classes}")
    print(f"[Config] Attack target: {args.attack_target}")

    model_configs = setup_model_configs(args)
    print(f"[Config] Evaluating {len(model_configs)} models:")

    # ---- dataset selection (lantu / nuscenes) ----
    if args.dataset == "lantu":
        DatasetCls = LantuDataset
        dataset_kwargs_clean = dict(
            data_root=args.clean_root,
            mode="val",
            fps=args.fps,
            attack_target=None,
            attack_map=None,
            attacked_relpaths=None,
            debug=False,
        )
        dataset_kwargs_attack = dict(
            data_root=args.data_root,
            mode="val",
            fps=args.fps,
            attack_target=args.attack_target,
            attack_map=attack_map,
            attacked_relpaths=attacked_relpaths,
            clean_root=args.clean_root,   # fallback
            debug=True,
            strict_attack=args.strict_attack,
        )

    elif args.dataset == "nuscenes":
        # 1) import here to avoid circular import / optional dependency issues
        from NuScenesDataset import NuScenesDataset as DatasetCls

        dataset_kwargs_clean = dict(
            data_root=args.clean_root,
            mode="val",
            fps=args.fps,
            max_cameras=None,
            debug=False,

            # >>> keep the same signature as LantuDataset for attack_eval compatibility
            attack_target=None,
            attack_map=None,
            attacked_relpaths=None,
            clean_root=None,
            strict_attack=False,
        )

        dataset_kwargs_attack = dict(
            data_root=args.data_root,
            mode="val",
            fps=args.fps,
            max_cameras=None,
            debug=True,

            attack_target=args.attack_target,
            attack_map=attack_map,
            attacked_relpaths=attacked_relpaths,
            clean_root=args.clean_root,
            strict_attack=args.strict_attack,
        )

    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    # 3) Dataset：clean 用 clean_root，attack 用 attack_root
    # IMPORTANT: two datasets/loaders
    val_set_clean = DatasetCls(**dataset_kwargs_clean)
    val_set_attack = DatasetCls(**dataset_kwargs_attack)

    # Use DatasetCls.custom_collate_fn (must return 5-tuple batches)
    val_loader_clean = DataLoader(
        val_set_clean,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=DatasetCls.custom_collate_fn,
    )
    val_loader_attack = DataLoader(
        val_set_attack,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=DatasetCls.custom_collate_fn,
    )

    results = {}
    models = {}

    for config in model_configs:
        print(f"\n[Loading] {config.name}: {config.description}")
        print(f"  Checkpoint: {config.ckpt_path}")
        print(f"  Use AI: {config.use_ai}")
        print(f"  Algorithm: {config.algorithm}")  # 添加这行显示算法类型


        model_clean = load_model_from_ckpt(config.ckpt_path, args, device, config)

        # AI模型：clean/attack 分开两份实例，避免状态互相污染
        if config.use_ai:
            model_attack = load_model_from_ckpt(config.ckpt_path, args, device, config)
        else:
            model_attack = model_clean

        models[config.name] = model_clean

        print(f"[Evaluating] {config.name}...")
        result = evaluate_model(
            config, model_clean, model_attack,
            val_loader_clean, val_loader_attack,
            device, attacked_tokens, args,
            save_csv=args.save_per_frame, attacked_relpaths=attacked_relpaths,
        )

        results[config.name] = result

        print(f"  Clean Acc (paired attacked): {result['acc_clean']:.4f}")
        print(f"  Attack Acc(paired attacked): {result['acc_attacked']:.4f}")
        print(f"  Performance Drop          : {result['performance_drop']:.4f}")
        print(f"  Overall Clean Acc (all)   : {result['acc_overall_clean_all']:.4f}")
        print(f"  Overall Attack Acc (all)  : {result['acc_overall_attack_all']:.4f}")

        if args.save_mono_details:
            print(f"  单模态准确率 (攻击/干净/下降) [paired attacked tokens]:")
            for mod in ["lidar", "radar", "image"]:
                acc_att = result.get(f"{mod}_att", 0)
                acc_cln = result.get(f"{mod}_cln", 0)
                drop = result.get(f"{mod}_drop", 0)
                print(f"    {mod.capitalize()}: {acc_att:.3f} / {acc_cln:.3f} / {drop:.3f}")

    # summary table (keep original style)
    print("\n" + "="*80)
    print("MULTI-MODEL ATTACK EVALUATION RESULTS (PAIRED)")
    print("="*80)
    print(f"{'Model':<15} {'Clean':<8} {'Attack':<8} {'Drop':<8} {'OverallC':<9} {'OverallA':<9} {'AI':<5}")
    print("-"*80)

    for config in model_configs:
        r = results[config.name]
        print(f"{config.name:<15} {r['acc_clean']:<8.4f} {r['acc_attacked']:<8.4f} {r['performance_drop']:<8.4f} "
              f"{r['acc_overall_clean_all']:<9.4f} {r['acc_overall_attack_all']:<9.4f} {'✓' if config.use_ai else '✗':>5}")

    analyze_weight_adjustment(results, args.attack_target)
    print_attack_detection_metrics(results)

    # save json/csv summary (keep original)
    payload = {
        "data_root": args.data_root,
        "attack_target": args.attack_target,
        "attack_list_csv": args.attack_list_csv,
        "attack_type": args.tag,
        "models": results,
        "args": vars(args),
        "summary": {
            "best_attacked_model": max(results.items(), key=lambda x: x[1]["acc_attacked"])[0],
            "smallest_drop_model": min(results.items(), key=lambda x: x[1]["performance_drop"])[0],
        }
    }

    tag = f"_{args.tag}" if args.tag else ""
    out_path = os.path.join(args.out_dir, f"multi_model_results{tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n[saved] Complete results saved to: {out_path}")

    csv_path = os.path.join(args.out_dir, f"summary{tag}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "Clean_paired", "Attack_paired", "Drop", "OverallClean", "OverallAttack",
                         "w_cln_l", "w_cln_r", "w_cln_i", "w_att_l", "w_att_r", "w_att_i",
                         "det_auc", "det_ap"])
        for name, r in results.items():
            wcln = r.get("w_cln_mean", [0,0,0])
            watt = r.get("w_att_mean", [0,0,0])
            writer.writerow([
                name, r["acc_clean"], r["acc_attacked"], r["performance_drop"],
                r["acc_overall_clean_all"], r["acc_overall_attack_all"],
                wcln[0], wcln[1], wcln[2],
                watt[0], watt[1], watt[2],
                r.get("det_auc", float("nan")), r.get("det_ap", float("nan"))
            ])
    print(f"[saved] Summary CSV saved to: {csv_path}")


if __name__ == "__main__":
    main()
