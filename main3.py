import argparse, os, time, csv, json
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

# 与工程一致的导入
from dataset.LantuDataset import LantuDataset
from models.basic_model_patched import AVClassifier
from utils.utils import setup_seed, weight_init
from dataset.NuScenesDataset import NuScenesDataset

# ---------------------------
# 数据集工厂函数
# ---------------------------
def get_dataset_class(dataset_name):
    """根据数据集名称返回对应的数据集类"""
    dataset_map = {
        'lantu': LantuDataset,
        'nuscenes': NuScenesDataset,
        # 可以继续添加其他数据集
    }
    
    dataset_name_lower = dataset_name.lower() if dataset_name else 'lantu'
    
    if dataset_name_lower not in dataset_map:
        available = list(dataset_map.keys())
        raise ValueError(f"不支持的数据集: {dataset_name}。可用数据集: {available}")
    
    return dataset_map[dataset_name_lower]

def get_dataset_collate_fn(dataset_class):
    """获取数据集的collate函数"""
    return getattr(dataset_class, 'custom_collate_fn', None)

# ---------------------------
# 辅助：读取 CSV 的标签集合
# ---------------------------
def _read_label_set_from_csv(csv_path: Path):
    labels = set()
    if not csv_path.exists():
        return labels
    with open(csv_path, 'r', encoding='utf-8') as f:
        r = csv.DictReader(f)
        for row in r:
            v = row.get('label_id', None)
            if v is None or v == '':
                continue
            try:
                y = int(v)
                labels.add(y)
            except Exception:
                pass
    return labels

# ---------------------------
# 自动推断 + 校验 + 打印
# ---------------------------
def infer_and_validate_num_classes(
    data_root: str,
    user_num_classes: Optional[int],
    modes: Tuple[str, str] = ('train', 'val'),
    save_dir: Optional[str] = None
):
    data_root = Path(data_root)
    set_train = _read_label_set_from_csv(data_root / f"{modes[0]}.csv")
    set_val   = _read_label_set_from_csv(data_root / f"{modes[1]}.csv")
    label_set_all = set_train.union(set_val)

    if not label_set_all:
        print("[warn] 未在 CSV 中找到任何 label_id，回退为 1 类（全零标签）。")
        inferred = 1
    else:
        if any(l < 0 for l in label_set_all):
            raise ValueError(f"[error] 检测到负标签：{sorted([l for l in label_set_all if l < 0])}。")

        max_plus_one = max(label_set_all) + 1
        unique_cnt   = len(label_set_all)
        inferred = max_plus_one

        print(f"[auto] 训练集标签集合：{sorted(set_train)}")
        print(f"[auto] 验证集标签集合：{sorted(set_val)}")
        print(f"[auto] 全部标签集合：  {sorted(label_set_all)}")
        print(f"[auto] max(label)+1 = {max_plus_one}，唯一标签数 = {unique_cnt}"
              + ("（存在非连续标签集合，属于正常情况）" if max_plus_one != unique_cnt else "（标签集合连续）"))

        unseen_in_train = sorted([v for v in set_val if v not in set_train])
        if unseen_in_train:
            print(f"[warn] 验证集含有训练集中未出现的标签：{unseen_in_train}。")
        if unique_cnt == 1:
            only = next(iter(label_set_all))
            print(f"[warn] 仅检测到单一标签 {only}。训练将退化，建议重新生成 CSV 以包含 ≥2 个类别。")

    final_num_classes = inferred
    if user_num_classes is not None and user_num_classes > 0:
        final_num_classes = int(user_num_classes)
        print(f"[override] 使用命令行指定的 num_classes={final_num_classes}（覆盖自动推断 {inferred}）。")

    meta = {
        "auto_inferred_num_classes": inferred,
        "final_num_classes": final_num_classes,
        "label_set_train": sorted(set_train),
        "label_set_val": sorted(set_val),
        "label_set_all": sorted(label_set_all)
    }
    if save_dir is not None:
        try:
            os.makedirs(save_dir, exist_ok=True)
            meta_path = Path(save_dir) / "training_meta.json"
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)
            print(f"[meta] 训练配置已保存：{meta_path}")
        except Exception as e:
            print(f"[meta-warn] 无法写入 training_meta.json：{e}")

    return final_num_classes, meta

# ---------------------------
# 参数
# ---------------------------
def get_arguments():
    p = argparse.ArgumentParser()

    # 标准参数
    p.add_argument('--data_root', type=str,
                   default="/root/autodl-tmp/nuScenes/processed_nuscenes")
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--optimizer', type=str, default='adam', choices=['adam','sgd'])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num_classes', type=int, default=None,
                   help='若不指定(或<=0)，将从 train/val CSV 的 label_id 自动推断')
    p.add_argument('--fps', type=int, default=1)
    p.add_argument('--max_cameras', type=int, default=None)
    p.add_argument('--alpha', type=float, default=0.3, help='OGM_GE 权重系数')
    p.add_argument('--beta', type=float, default=0.0, help='自由能调制系数，0 表示关闭（退化为原始 OGM_GE）')
    p.add_argument('--modality_dropout_rate', type=float, default=0.0,
               help='训练期：以该概率随机置零一个模态（lidar/radar/image），0=关闭')

    p.add_argument('--gamma_lambda', type=float, default=1e-3,
               help='precision 平衡正则的权重，防止某个模态 precision 过大')

    p.add_argument('--modulation', type=str, default='OGM_GE', choices=['none','OGM_GE'])
    p.add_argument('--fusion_method', type=str, default='gated', help='只用于日志标识')
    p.add_argument('--logdir', type=str, default='./runs')
    p.add_argument('--save_dir', type=str, default='./checkpoints')

        # 动态模态权重的 softmax 锐度（弱模态补偿强度）
    p.add_argument('--balance_gamma', type=float, default=2.0,
                        help='Higher value gives more weight to weaker modalities')

    # L_balance 公平正则的权重
    p.add_argument('--gamma_balance', type=float, default=0.3,
                        help='Strength of modality fairness regularization')

    
    # 新增：数据集选择参数
    p.add_argument('--dataset', type=str, default='lantu', 
                   choices=['lantu', 'nuscenes'],
                   help='选择使用的数据集')

    # ✅ 新增：单模态 CE 辅助损失权重（不影响 OGM_GE 自身原理）
    p.add_argument(
        '--lambda_modal', type=float, default=0.1,
        help='单模态 CE 辅助损失的权重 (L_l + L_r + L_i)，设为 0 表示关闭该辅助项'
    )

        # 雷达分支的 supervised contrastive loss 权重
    p.add_argument(
        '--radar_contrastive_weight', type=float, default=0.0,
        help='雷达分支的 supervised contrastive loss 权重，>0 时启用'
    )

    p.add_argument('--aux_alpha', type=float, default=0.0,
               help='弱模态动态加权强度：w_dyn = (loss_rel) ** aux_alpha；0 表示关闭')



        # ✅ 新增：加强雷达分支 —— 给雷达 CE 更高权重
    p.add_argument(
        '--radar_boost', type=float, default=2.0,
        help='>1 时会在单模态辅助损失里放大 Radar 的 CE 权重，用来重点提升雷达模态'
    )

    p.add_argument("--use_state_transition", action="store_true", default=False)


    # 兼容旧命令的别名
    p.add_argument('--train', action='store_true', help='兼容旧脚本，无实际作用')
    p.add_argument('--ckpt_path', type=str, default=None, help='= save_dir 的别名')
    p.add_argument('--learning_rate', type=float, default=None, help='= lr 的别名')
    p.add_argument('--gpu_ids', type=str, default=None, help='例如 "0" 或 "0,1"')
    p.add_argument('--lr_decay_step', type=int, default=0, help='StepLR: 步长，不启用则设为 0')
    p.add_argument('--lr_decay_ratio', type=float, default=1.0, help='StepLR: 衰减系数 gamma，<=0或>=1表示不启用')

    p.add_argument("--use_ai_infer", action="store_true")
    p.add_argument("--temp", type=float, default=3.0)
    p.add_argument("--ai_mix", type=float, default=0.5)

        # 主动推理相关参数
    p.add_argument('--ai_ema', type=float, default=0.3,
                   help='AI weight EMA smoothing factor')
    p.add_argument('--w_min', type=float, default=0.10,
                   help='Minimum weight for any modality')
    p.add_argument('--err_ema', type=float, default=0.05,
                   help='Error EMA smoothing factor')
    p.add_argument('--tau', type=float, default=0.35,
                   help='Threshold for jump gate')
    p.add_argument('--dis_tau', type=float, default=0.18,
                   help='Threshold for discrepancy gate')
    p.add_argument('--dis_w', type=float, default=1.0,
                   help='Weight for discrepancy gate')
    p.add_argument('--var_floor', type=float, default=1e-4,
                   help='Minimum variance for z-score calculation')
    p.add_argument('--ai_prior_mix', type=float, default=0.0,
                   help='Mix AI reliability with uniform prior')

    # ---- 论文 Eq.19-24 对应的新超参数 ----
    p.add_argument('--latent_dim', type=int, default=64,
                   help='Gaussian latent space dimension for KL regularization')
    p.add_argument('--gamma_kl', type=float, default=1e-3,
                   help='KL divergence weight (γ in Eq.24)')
    p.add_argument('--alpha_e', type=float, default=1.0,
                   help='Prediction-error sensitivity for contribution score (Eq.19)')
    p.add_argument('--alpha_rho', type=float, default=0.5,
                   help='Scaling factor for modulation coefficient (Eq.21)')
    p.add_argument('--sigma_h', type=float, default=0.0,
                   help='Std of Gaussian noise enhancement (GE, Eq.27); 0 disables GE')
    p.add_argument('--modulation_starts', type=int, default=0,
                   help='Epoch where OGM-GE gradient modulation begins')
    p.add_argument('--modulation_ends', type=int, default=50,
                   help='Epoch where OGM-GE gradient modulation ends')
    

    return p.parse_args()

# ---------------------------
# 小工具
# ---------------------------
def softmax(logits): 
    return F.softmax(logits, dim=1)

def entropy_from_probs(p, eps=1e-8): 
    return -(p * (p+eps).log()).sum(dim=1)

def radar_supcon_loss(feat: torch.Tensor, label: torch.Tensor, tau: float = 0.1) -> torch.Tensor:
    """
    简单的 supervised contrastive loss：
    - feat:  [B, D] 的雷达特征
    - label: [B] 的类别标签
    - tau:   温度系数（越小越“尖锐”）
    """
    device = feat.device
    B      = feat.size(0)

    if B <= 1:
        return torch.tensor(0.0, device=device)

    # 归一化特征
    feat = F.normalize(feat, dim=1)

    # 相似度矩阵 [B, B]
    sim = torch.matmul(feat, feat.t()) / tau

    # 同类掩码
    label = label.view(-1, 1)
    mask  = torch.eq(label, label.t()).float().to(device)  # 1 同类, 0 非同类

    # 去掉对角线（自己和自己不算正样本）
    logits_mask = torch.ones_like(mask) - torch.eye(B, device=device)
    mask        = mask * logits_mask

    # exp(sim)，只对非自身位置求和
    exp_sim = torch.exp(sim) * logits_mask

    # log p_ij = sim_ij - log Σ_k exp(sim_ik)
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)

    # 对每个样本 i，平均所有正样本 j 的 log_prob
    mean_log_prob_pos = (mask * log_prob).sum(dim=1) / (mask.sum(dim=1) + 1e-8)

    # loss 取负号再平均
    loss = -mean_log_prob_pos.mean()
    return loss


# ====== 模型构造与自动改头 ======
def _get_parent_and_attr(model: nn.Module, dotted: str):
    parts = dotted.split('.')
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]

def _replace_last_linear(model: nn.Module, num_classes: int) -> bool:
    """优先替换常见分类头；否则回退到全模型最后一个nn.Linear"""
    preferred = ['classifier', 'fc', 'head', 'cls', 'final', 'out']
    for name in preferred:
        if hasattr(model, name):
            m = getattr(model, name)
            if isinstance(m, nn.Linear):
                if m.out_features != num_classes:
                    setattr(model, name, nn.Linear(m.in_features, num_classes))
                return True
            if isinstance(m, nn.Module):
                last_linear, last_name = None, None
                for n, mod in m.named_modules():
                    if isinstance(mod, nn.Linear):
                        last_linear, last_name = mod, n
                if last_linear is not None and last_linear.out_features != num_classes:
                    parent, attr = _get_parent_and_attr(m, last_name)
                    setattr(parent, attr, nn.Linear(last_linear.in_features, num_classes))
                return last_linear is not None

    # 全模型回退
    last_linear, last_name = None, None
    for n, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            last_linear, last_name = mod, n
    if last_linear is None:
        return False
    if last_linear.out_features != num_classes:
        parent, attr = _get_parent_and_attr(model, last_name)
        setattr(parent, attr, nn.Linear(last_linear.in_features, num_classes))
    return True

def build_model_with_num_classes(args) -> nn.Module:
    """
    兼容多种 AVClassifier 构造签名：
      - AVClassifier(args, num_classes=...) / AVClassifier(args=args, num_classes=...)
      - AVClassifier(args) / AVClassifier(args=args)
    若构造成功但输出维度不匹配，则自动替换最后一层 Linear 为 args.num_classes。
    """
    errs = []

    # 1) 带 args + num_classes 的常见签名
    for k in ('num_classes', 'class_num', 'n_classes'):
        try:
            m = AVClassifier(args, **{k: args.num_classes})
            return m
        except TypeError as e:
            errs.append(f"AVClassifier(args, {k}=...) -> {e}")
        except Exception as e:
            errs.append(f"AVClassifier(args, {k}=...) -> {e}")
        try:
            m = AVClassifier(args=args, **{k: args.num_classes})
            return m
        except TypeError as e:
            errs.append(f"AVClassifier(args=..., {k}=...) -> {e}")
        except Exception as e:
            errs.append(f"AVClassifier(args=..., {k}=...) -> {e}")

    # 2) 仅 args 的签名
    try:
        m = AVClassifier(args)
    except Exception as e1:
        errs.append(f"AVClassifier(args) -> {e1}")
        try:
            m = AVClassifier(args=args)
        except Exception as e2:
            errs.append(f"AVClassifier(args=...) -> {e2}")
            raise RuntimeError("无法构造 AVClassifier：{}\nTried:\n- {}".format(e2, "\n- ".join(errs)))

    # 3) 自动把分类头改成 num_classes
    ok = _replace_last_linear(m, args.num_classes)
    if not ok:
        raise RuntimeError(
            "已成功以 AVClassifier(args) 构造，但无法自动定位分类头以改到 num_classes={}. "
            "请检查模型最后的分类层命名（例如 classifier/fc/head/cls/final/out）。".format(args.num_classes)
        )
    return m

# ---------------------------
# 统一解包模型输出（兼容 1/2/3/4/5 返回）
# ---------------------------
def unpack_outputs(res):
    """
    统一解包模型输出（兼容 1/2/3/4/5 返回）：
      - out
      - (out, aux)
      - (out, out_l, out_r) / (out, out_l, out_i) / 任意 3
      - (out, out_l, out_r, out_i)
      - (lidar_feat, radar_feat, image_feat, fused_logits, (out_l, out_r, out_i))  # 你的当前形式
    若缺少 out_l/out_r/out_i，会用 out 兜底返回。
    额外返回 used_fallback=True/False 方便上层打印告警。
    """
    used_fallback = False

    # 非 tuple：只返回主输出
    if not isinstance(res, tuple):
        out = res
        out_l = out_r = out_i = out
        used_fallback = True
        return out, out_l, out_r, out_i, used_fallback

    # 5 元组且最后一个是包含 3 个张量的 tuple —— 你的 forward 形式
    if len(res) == 5 and isinstance(res[-1], tuple) and len(res[-1]) == 3:
        # 约定：res[3] 是 fused logits；res[4] 是 (out_l, out_r, out_i)
        out = res[3]
        out_l, out_r, out_i = res[4]
        return out, out_l, out_r, out_i, used_fallback  # False

    # 4 元组：完全匹配
    if len(res) == 4:
        out, out_l, out_r, out_i = res
        return out, out_l, out_r, out_i, used_fallback  # False

    # 3 元组：视作 (out, out_l, out_r)，image 用 out 兜底
    if len(res) == 3:
        out, a, b = res
        out_l = a
        out_r = b
        out_i = out
        used_fallback = True
        return out, out_l, out_r, out_i, used_fallback

    # 2 元组：只认为第一个是 out，其余兜底
    if len(res) == 2:
        out, _ = res
        out_l = out_r = out_i = out
        used_fallback = True
        return out, out_l, out_r, out_i, used_fallback

    # 其他奇形怪状：保底
    out = res[0]
    out_l = out_r = out_i = out
    used_fallback = True
    return out, out_l, out_r, out_i, used_fallback


def compute_fair_gap(acc_lidar: float, acc_radar: float, acc_image: float) -> float:
    """
    三模态公平性指标：gap 越小，三模态越接近。
    """
    return (
        (acc_image - acc_radar) ** 2
        + (acc_image - acc_lidar) ** 2
        + (acc_lidar - acc_radar) ** 2
    )


# ---------------------------
# 验证（包含：整体准确率、三模态各自准确率、整体验证损失）
# ---------------------------
def valid(args, model, device, dataloader, criterion=None):
    """
    验证：baseline 只统计主任务/aux acc；ours（beta>0 或 use_ai_infer）额外统计 errors/lambdas/weights/free-energy。
    返回 9 个值：
      avg_overall, acc_per, acc_per_l, acc_per_r, acc_per_i, avg_loss, avg_e2_l, avg_e2_r, avg_e2_i
    """
    import torch
    import torch.nn as nn
    import numpy as np

    model.eval()
    if criterion is None:
        # 读取 train.csv 计算类别权重（如果已经加权，使用类别权重）
        class_weights = None
        try:
            import pandas as pd
            import numpy as np
            train_csv = os.path.join(args.data_root, "train.csv")
            if os.path.exists(train_csv):
                df_train = pd.read_csv(train_csv)
                if "label_id" in df_train.columns:
                    n_cls = int(args.num_classes) if args.num_classes else df_train["label_id"].max() + 1
                    counts = np.bincount(df_train["label_id"].astype(int), minlength=n_cls).astype(np.float32)

                    # 处理缺失类
                    weights = np.zeros_like(counts, dtype=np.float32)
                    nonzero = counts > 0
                    weights[nonzero] = counts.sum() / (len(counts[nonzero]) * counts[nonzero])
                    weights = weights / (weights[nonzero].mean() + 1e-12)

                    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

                    print(f"[class-balance] train label counts: {counts.astype(int).tolist()}")
                    print(f"[class-balance] class weights: {weights.tolist()}")
            else:
                print("[class-balance] train.csv not found!")
        except Exception as e:
            print(f"[class-balance] Failed to build class weights: {e}, fallback to plain CE")

        criterion = nn.CrossEntropyLoss(weight=class_weights)  # 使用计算出的权重


    ncls = getattr(args, "num_classes", 3)
    lambda_modal = float(getattr(args, "lambda_modal", 0.0))

    # ours 才需要的统计开关（你要求的统一收口条件）
    log_ours = (float(getattr(args, "beta", 0.0)) > 0.0) or bool(getattr(args, "use_ai_infer", False))

    # per-class 计数
    acc   = [0.0] * ncls
    acc_l = [0.0] * ncls
    acc_r = [0.0] * ncls
    acc_i = [0.0] * ncls
    num   = [0.0] * ncls

    total = 0
    correct_overall = 0
    correct_lidar = 0
    correct_radar = 0
    correct_image = 0

    loss_sum = 0.0

    # ours: e^2/free-energy 统计（验证集）
    val_sum_e2_lidar = 0.0
    val_sum_e2_radar = 0.0
    val_sum_e2_image = 0.0
    val_count_e2 = 0

    # ours: lambdas/weights 统计（可选打印用）
    sum_lambdas = None
    sum_weights = None
    count_lw = 0

    def _safe_get_3tuple(x):
        """把各种形态的 last_* 统一成 (a,b,c)；拿不到就返回 None"""
        if x is None:
            return None
        if isinstance(x, torch.Tensor):
            # 可能是 shape=(3,) 或 (B,3)
            if x.numel() >= 3:
                x_flat = x.view(-1)
                return (x_flat[0].item(), x_flat[1].item(), x_flat[2].item())
            return None
        if isinstance(x, (list, tuple)) and len(x) >= 3:
            def _to_float(v):
                if isinstance(v, torch.Tensor):
                    return float(v.detach().mean().item())
                try:
                    return float(v)
                except Exception:
                    return 0.0
            return (_to_float(x[0]), _to_float(x[1]), _to_float(x[2]))
        return None

    with torch.no_grad():
        for step, batch in enumerate(dataloader):
            if batch is None:
                continue

            # 兼容 dataset 返回额外信息（token / meta / timestamp 等）
            if isinstance(batch, (list, tuple)) and len(batch) >= 4:
                lidar_list, radar_list, images, label = batch[:4]
            else:
                raise ValueError(f"[valid] Unexpected batch: type={type(batch)}, len={len(batch) if hasattr(batch,'__len__') else 'NA'}")

            # 搬到 device
            lidar_list = [t.to(device, non_blocking=True) for t in lidar_list]
            radar_list = [t.to(device, non_blocking=True) for t in radar_list]
            images = images.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True).long()

            # forward：尽量兼容各种返回结构
            res = model(lidar_list, radar_list, images)

            fused_logits = None
            out_l = out_r = out_i = None

            if isinstance(res, torch.Tensor):
                fused_logits = res
            elif isinstance(res, (list, tuple)):
                # 常见结构 1: (fused, (l, r, i))
                if len(res) >= 2 and isinstance(res[1], (list, tuple)) and len(res[1]) >= 3:
                    fused_logits = res[0]
                    out_l, out_r, out_i = res[1][:3]
                # 常见结构 2: (fused, l, r, i, ...)
                elif len(res) >= 4 and all(isinstance(res[k], torch.Tensor) for k in [0, 1, 2, 3]):
                    fused_logits = res[0]
                    out_l, out_r, out_i = res[1], res[2], res[3]
                else:
                    # 兜底：取第一个 tensor 当 fused
                    for item in res:
                        if isinstance(item, torch.Tensor):
                            fused_logits = item
                            break
            else:
                raise TypeError(f"[valid] Unexpected model output type: {type(res)}")

            if fused_logits is None:
                raise ValueError("[valid] fused_logits is None. Please check model forward return.")

            # 主任务 loss
            loss_main = criterion(fused_logits, label)

            # 单模态辅助 loss（baseline/ours 都可以有，你的 baseline 就是 gated+mono）
            loss_aux = 0.0
            if lambda_modal > 0 and all(x is not None for x in [out_l, out_r, out_i]):
                loss_aux = (criterion(out_l, label) + criterion(out_r, label) + criterion(out_i, label)) / 3.0
                loss = loss_main + lambda_modal * loss_aux
            else:
                loss = loss_main

            loss_sum += float(loss.detach().item())

            # overall acc
            pred = fused_logits.argmax(dim=1)
            correct_overall += int((pred == label).sum().item())
            total += int(label.numel())

            # per-class acc（overall）
            for c in range(ncls):
                mask = (label == c)
                cnt = int(mask.sum().item())
                if cnt > 0:
                    num[c] += cnt
                    acc[c] += int((pred[mask] == c).sum().item())

            # 单模态 acc（如果可用）
            if all(x is not None for x in [out_l, out_r, out_i]):
                pred_l = out_l.argmax(dim=1)
                pred_r = out_r.argmax(dim=1)
                pred_i = out_i.argmax(dim=1)

                correct_lidar += int((pred_l == label).sum().item())
                correct_radar += int((pred_r == label).sum().item())
                correct_image += int((pred_i == label).sum().item())

                for c in range(ncls):
                    mask = (label == c)
                    cnt = int(mask.sum().item())
                    if cnt > 0:
                        acc_l[c] += int((pred_l[mask] == c).sum().item())
                        acc_r[c] += int((pred_r[mask] == c).sum().item())
                        acc_i[c] += int((pred_i[mask] == c).sum().item())

            # ===== ours-only logs: errors / lambdas / weights / e2 =====
            if log_ours:
                # errors：只拿前三个，不够就跳过
                errs = getattr(model, "last_errors", None)
                e3 = _safe_get_3tuple(errs)
                if e3 is not None:
                    e_lidar, e_radar, e_image = e3
                    val_sum_e2_lidar += float(e_lidar)
                    val_sum_e2_radar += float(e_radar)
                    val_sum_e2_image += float(e_image)
                    val_count_e2 += 1

                # lambdas/weights（用于你后面画曲线/统计均值）
                lam3 = _safe_get_3tuple(getattr(model, "last_lambdas", None))
                w3   = _safe_get_3tuple(getattr(model, "last_weights", None))

                if lam3 is not None:
                    if sum_lambdas is None:
                        sum_lambdas = [0.0, 0.0, 0.0]
                    sum_lambdas[0] += lam3[0]
                    sum_lambdas[1] += lam3[1]
                    sum_lambdas[2] += lam3[2]

                if w3 is not None:
                    if sum_weights is None:
                        sum_weights = [0.0, 0.0, 0.0]
                    sum_weights[0] += w3[0]
                    sum_weights[1] += w3[1]
                    sum_weights[2] += w3[2]

                if (lam3 is not None) or (w3 is not None):
                    count_lw += 1

    def safe_div(a, b):
        return (a / b) if b > 0 else 0.0

    avg_overall = safe_div(correct_overall, total)

    # per-class acc
    acc_per   = [safe_div(acc[c],   num[c]) for c in range(ncls)]
    acc_per_l = [safe_div(acc_l[c], num[c]) for c in range(ncls)]
    acc_per_r = [safe_div(acc_r[c], num[c]) for c in range(ncls)]
    acc_per_i = [safe_div(acc_i[c], num[c]) for c in range(ncls)]

    avg_loss = safe_div(loss_sum, len(dataloader) if len(dataloader) > 0 else 1)

    # ours-only: 平均 e2
    avg_val_e2_lidar = avg_val_e2_radar = avg_val_e2_image = 0.0
    if log_ours and val_count_e2 > 0:
        avg_val_e2_lidar = val_sum_e2_lidar / val_count_e2
        avg_val_e2_radar = val_sum_e2_radar / val_count_e2
        avg_val_e2_image = val_sum_e2_image / val_count_e2
        print(
            "[Val FreeEnergy] e2_lidar={:.4f} | e2_radar={:.4f} | e2_image={:.4f}".format(
                avg_val_e2_lidar, avg_val_e2_radar, avg_val_e2_image
            )
        )

    # ours-only: lambdas/weights 均值（可选输出，便于你看权重是否真在变）
    if log_ours and count_lw > 0:
        if sum_lambdas is not None:
            print("[Val Lambdas] mean_lidar={:.4f} | mean_radar={:.4f} | mean_image={:.4f}".format(
                sum_lambdas[0]/count_lw, sum_lambdas[1]/count_lw, sum_lambdas[2]/count_lw
            ))
        if sum_weights is not None:
            print("[Val Weights] mean_lidar={:.4f} | mean_radar={:.4f} | mean_image={:.4f}".format(
                sum_weights[0]/count_lw, sum_weights[1]/count_lw, sum_weights[2]/count_lw
            ))

    print(
        "[Val] overall={:.3f} | loss={:.4f}".format(avg_overall, avg_loss)
    )

    # ====== 计算三模态差距 gap ======
    gap = compute_fair_gap(
        acc_lidar=float(np.mean(acc_per_l)) if isinstance(acc_per_l, list) else float(acc_per_l),
        acc_radar=float(np.mean(acc_per_r)) if isinstance(acc_per_r, list) else float(acc_per_r),
        acc_image=float(np.mean(acc_per_i)) if isinstance(acc_per_i, list) else float(acc_per_i),
    )
    print(f"  Fair Gap (smaller = modalities more similar): {gap:.6f}")

    # 返回 9 个值（保持和你现在工程里常见 unpack 兼容）
    return avg_overall, acc_per, acc_per_l, acc_per_r, acc_per_i, avg_loss, avg_val_e2_lidar, avg_val_e2_radar, avg_val_e2_image



# ---------------------------
# 训练 1 个 epoch （加入 β-自由能调制 + 单模态 CE 辅助项）
# ---------------------------
# ---------------------------
# 训练 1 个 epoch （主动推理 + 自由能）
# ---------------------------
def train_one_epoch(args, model, device, optimizer, criterion, dataloader, epoch, writer=None):
    """
    训练 1 个 epoch：
      - 主任务 loss: L_task = CE(fused_logits, label)
      - 自由能项:      beta * Σ_m λ^m ||e^m||^2
      - 精度正则:      gamma_lambda * R(λ)，其中 R(λ) = Σ_m (log λ^m - 平均)^2
      - 单模态辅助:    lambda_modal * L_modal_aux
      - 雷达对比学习:  radar_contrastive_weight * L_radar_contrast
    """
    model.train()
    
    # 关键修改：在每个epoch开始时重置AI状态
    if hasattr(model, 'reset_state'):
        model.reset_state()
    
    tic = time.time()
    
    beta         = float(getattr(args, "beta", 0.0))                  # 自由能系数
    gamma_lambda = float(getattr(args, "gamma_lambda", 1e-3))         # 精度均衡正则
    lambda_modal = float(getattr(args, "lambda_modal", 0.0))          # 单模态 CE 总权重
    radar_boost  = float(getattr(args, "radar_boost", 1.0))           # 雷达 CE 放大因子
    radar_contrastive_weight = float(getattr(args, "radar_contrastive_weight", 0.0))

    # ==== 训练集准确率统计 ====
    train_correct_overall = 0
    train_correct_lidar   = 0
    train_correct_radar   = 0
    train_correct_image   = 0
    train_total           = 0

    # ==== 训练集 e^2 统计 ====
    sum_e2_lidar = 0.0
    sum_e2_radar = 0.0
    sum_e2_image = 0.0
    e2_count     = 0

    for step, batch in enumerate(dataloader):
        if batch is None:
            continue

        # 兼容 dataset 返回额外信息（token / meta / timestamp 等）
        if isinstance(batch, (list, tuple)) and len(batch) >= 4:
            lidar_list, radar_list, images, label = batch[:4]
        else:
            raise ValueError(f"Unexpected batch type/len: {type(batch)} / {getattr(batch, '__len__', None)}")

        # 搬到 GPU
        lidar_list = [t.to(device, non_blocking=True) for t in lidar_list]
        radar_list = [t.to(device, non_blocking=True) for t in radar_list]
        images     = images.to(device, non_blocking=True)
        label      = label.to(device, non_blocking=True).long()

        optimizer.zero_grad(set_to_none=True)

        # ---------- 1. 前向 ----------
        # 在每个batch开始时手动重置状态，确保每个batch独立
        model.prev_z = None
        model.prev_feat_l = None
        model.prev_feat_r = None
        model.prev_feat_i = None
        
        import random
        import torch

        def apply_modality_dropout(lidar_list, radar_list, images, rate: float):
            """训练期：随机drop一个模态（整模态置零）。"""
            if rate is None or rate <= 0:
                return lidar_list, radar_list, images, None

            # 只在训练时启用（train_one_epoch 本身就是训练，但这里更保险）
            if not torch.is_grad_enabled():
                return lidar_list, radar_list, images, None

            if random.random() > rate:
                return lidar_list, radar_list, images, None

            choice = random.choice(["lidar", "radar", "image"])
            if choice == "lidar":
                lidar_list = [torch.zeros_like(x) for x in lidar_list]
            elif choice == "radar":
                radar_list = [torch.zeros_like(x) for x in radar_list]
            else:
                images = torch.zeros_like(images)

            return lidar_list, radar_list, images, choice

        lidar_list, radar_list, images, dropped = apply_modality_dropout(
            lidar_list, radar_list, images, args.modality_dropout_rate
        )
        res = model(lidar_list, radar_list, images)

        # 显式解包各种可能的返回形式
        if isinstance(res, tuple):
            if len(res) == 4 and all(torch.is_tensor(x) for x in res):
                # 期望形式：(fused_logits, out_lidar, out_radar, out_image)
                fused_logits, out_l, out_r, out_i = res
            elif len(res) == 5 and isinstance(res[-1], tuple) and len(res[-1]) == 3:
                # 兼容旧形式：(lidar_feat, radar_feat, image_feat, fused_logits, (out_l, out_r, out_i))
                fused_logits = res[3]
                out_l, out_r, out_i = res[4]
            else:
                # 其他奇怪形式，回退到 unpack_outputs
                fused_logits, out_l, out_r, out_i, _ = unpack_outputs(res)
        else:
            fused_logits = res
            out_l = out_r = out_i = fused_logits

        out = fused_logits  # 主融合输出 [B, C]

        # ---------- 2. CE 损失 ----------
        loss_main = criterion(out, label)      # 主任务（融合）
        loss_l    = criterion(out_l, label)    # LiDAR 单模态
        loss_r    = criterion(out_r, label)    # Radar 单模态
        loss_i    = criterion(out_i, label)    # Image 单模态

        # ====== 单模态辅助（雷达 CE 更重）======
        # ====== 单模态辅助（支持 radar_boost + alpha 动态加权） ======
        w_base = torch.tensor([1.0, float(radar_boost), 1.0], device=device)

        aux_alpha = float(getattr(args, "aux_alpha", 0.0))
        if aux_alpha > 0.0:
            # 用当前 batch 的单模态 CE 作为“弱/难”的信号：loss 越大 => 权重越大
            # 这里用 detach，避免权重本身参与反向导致不稳定
            losses_det = torch.stack([loss_l, loss_r, loss_i]).detach()
            rel = losses_det / (losses_det.mean() + 1e-8)          # 归一化到均值 1
            w_dyn = torch.pow(rel, aux_alpha)                          #  控制倾斜强度
            w = w_base * w_dyn
        else:
            w = w_base

        w_sum = w.sum() + 1e-8
        modal_aux = (w[0] * loss_l + w[1] * loss_r + w[2] * loss_i) / w_sum


        # ---------- 3. 自由能项 + 精度正则 + KL ----------
        L_free   = torch.tensor(0.0, device=device)
        R_lambda = torch.tensor(0.0, device=device)
        L_kl     = torch.tensor(0.0, device=device)
        lambda_l2 = torch.tensor(0.0, device=device)
        gamma_kl = float(getattr(args, "gamma_kl", 1e-3))

        if beta > 0.0 and hasattr(model, "last_feat_errors") and (model.last_feat_errors is not None):
            # free-energy training uses feature prediction errors
            e_lidar, e_radar, e_image = model.last_feat_errors        # each [B], RMSE
            lambda_l, lambda_r, lambda_i = model.last_lambdas          # each [B], per-sample

            # ---- Precision-weighted prediction error (Eq.24 β-term) ----
            L_free = (
                (lambda_l * (e_lidar ** 2)).mean()
              + (lambda_r * (e_radar ** 2)).mean()
              + (lambda_i * (e_image ** 2)).mean()
            )
            # Mild L2 penalty on λ magnitude to prevent unbounded growth
            lambda_l2 = 1e-6 * ((lambda_l ** 2).mean() + (lambda_r ** 2).mean() + (lambda_i ** 2).mean()) / 3.0

            # ---- Precision-balance regularizer (Eq.22-23) ----
            log_l = torch.log(lambda_l + 1e-8)
            log_r = torch.log(lambda_r + 1e-8)
            log_i = torch.log(lambda_i + 1e-8)
            log_mean = (log_l.mean() + log_r.mean() + log_i.mean()) / 3.0
            R_lambda = (
                ((log_l.mean() - log_mean) ** 2)
              + ((log_r.mean() - log_mean) ** 2)
              + ((log_i.mean() - log_mean) ** 2)
            )

            # ---- KL divergence: KL(q(z_t) || N(0,I)) (Eq.24 γ-term) ----
            if gamma_kl > 0.0 and hasattr(model, "last_latent_mu") and model.last_latent_mu is not None:
                mu = model.last_latent_mu         # [B, latent_dim]
                logvar = model.last_latent_logvar  # [B, latent_dim]
                # KL(N(μ,σ²) || N(0,I)) = -0.5 * mean(Σ(1 + log σ² - μ² - σ²))
                L_kl = -0.5 * torch.mean(
                    torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1)
                )

            # 统计 e^2 (for logging)
            with torch.no_grad():
                bsz = label.size(0)
                sum_e2_lidar += (e_lidar ** 2).mean().item() * bsz
                sum_e2_radar += (e_radar ** 2).mean().item() * bsz
                sum_e2_image += (e_image ** 2).mean().item() * bsz
                e2_count     += bsz

        # ---------- 4. 雷达对比学习损失 ----------
        L_contrast = torch.tensor(0.0, device=device)
        if radar_contrastive_weight > 0.0 and getattr(model, "last_radar_feat", None) is not None:
            radar_feat = model.last_radar_feat
            try:
                L_contrast = radar_supcon_loss(radar_feat, label)
            except Exception as e:
                print(f"[warn] radar_supcon_loss 计算失败: {e}")
                L_contrast = torch.tensor(0.0, device=device)

        # ---------- 5. 总损失 ----------
        total_loss = (
            loss_main
            + beta * L_free
            + gamma_lambda * R_lambda
            + gamma_kl * L_kl
            + lambda_l2
            + lambda_modal * modal_aux
            + radar_contrastive_weight * L_contrast
        )

        # ---------- 6. 反向 + 贡献感知梯度调制 (Eq.19-23) ----------
        total_loss.backward()

        # ---- Contribution-aware gradient modulation (paper Eq.19-23) ----
        alpha_e     = float(getattr(args, "alpha_e", 1.0))
        alpha_rho   = float(getattr(args, "alpha_rho", 0.5))
        sigma_h     = float(getattr(args, "sigma_h", 0.0))
        mod_starts  = int(getattr(args, "modulation_starts", 0))
        mod_ends    = int(getattr(args, "modulation_ends", 50))
        do_modulate = (mod_starts <= epoch <= mod_ends)

        # ---- OGM-GE gradient modulation based on task-loss ratios (original CVPR2022 logic) ----
        if do_modulate and float(getattr(args, "alpha", 0.0)) > 0.0:
            with torch.no_grad():
                # Use mono-modal softmax scores on the correct class as "contribution" signal
                probs_l = F.softmax(out_l, dim=1)  # [B, C]
                probs_r = F.softmax(out_r, dim=1)
                probs_i = F.softmax(out_i, dim=1)

                # Score per modality = softmax score on the correct label (as in OGM-GE)
                score_l = probs_l[range(label.size(0)), label].mean()
                score_r = probs_r[range(label.size(0)), label].mean()
                score_i = probs_i[range(label.size(0)), label].mean()

                # Imbalance ratios: modality m vs average of the other two
                eps_r = 1e-8
                ratio_l = score_l / ((score_r + score_i) / 2.0 + eps_r)
                ratio_r = score_r / ((score_l + score_i) / 2.0 + eps_r)
                ratio_i = score_i / ((score_l + score_r) / 2.0 + eps_r)

                alpha_ogm = float(getattr(args, "alpha", 0.3))
                # k_m = 1 - tanh(alpha * relu(ratio_m)), only modulate the dominant (ratio > 1)
                k_l = 1.0 - torch.tanh(torch.tensor(alpha_ogm * max(0.0, ratio_l.item()))) if ratio_l > 1.0 else 1.0
                k_r = 1.0 - torch.tanh(torch.tensor(alpha_ogm * max(0.0, ratio_r.item()))) if ratio_r > 1.0 else 1.0
                k_i = 1.0 - torch.tanh(torch.tensor(alpha_ogm * max(0.0, ratio_i.item()))) if ratio_i > 1.0 else 1.0

                # Apply modulation to encoder gradients + optional GE noise
                for name, param in model.named_parameters():
                    if param.grad is None:
                        continue
                    if 'lidar_net' in name:
                        old_grad = param.grad.clone()
                        param.grad = param.grad * k_l
                        if sigma_h > 0:
                            param.grad += sigma_h * old_grad.std() * torch.randn_like(param.grad)
                    elif 'radar_net' in name:
                        old_grad = param.grad.clone()
                        param.grad = param.grad * k_r
                        if sigma_h > 0:
                            param.grad += sigma_h * old_grad.std() * torch.randn_like(param.grad)
                    elif 'visual_net' in name:
                        old_grad = param.grad.clone()
                        param.grad = param.grad * k_i
                        if sigma_h > 0:
                            param.grad += sigma_h * old_grad.std() * torch.randn_like(param.grad)

                if (step + 1) % 50 == 0:
                    print(f"[OGM] ratio L/R/I={ratio_l:.3f}/{ratio_r:.3f}/{ratio_i:.3f} | "
                          f"k L/R/I={k_l:.3f}/{k_r:.3f}/{k_i:.3f} | "
                          f"score L/R/I={score_l:.3f}/{score_r:.3f}/{score_i:.3f}")

        # ---- Gradient logging (existing) ----
        if hasattr(model, "prev_feat_l") and model.prev_feat_l is not None:
            grad_l = [param.grad for param in model.parameters() if "lidar" in param.name]
            grad_r = [param.grad for param in model.parameters() if "radar" in param.name]
            grad_i = [param.grad for param in model.parameters() if "image" in param.name]

            grad_l2 = torch.norm(grad_l, p=2).item()  # 计算L2范数
            grad_r2 = torch.norm(grad_r, p=2).item()
            grad_i2 = torch.norm(grad_i, p=2).item()

            # 可以将这些梯度贡献保存到日志中或者一个列表中以便后续分析
            print(f"Gradients - LiDAR: {grad_l2:.4f}, Radar: {grad_r2:.4f}, Image: {grad_i2:.4f}")

            # TensorBoard记录梯度贡献
            writer.add_scalar("train/grad_lidar", grad_l2, global_step=epoch)
            writer.add_scalar("train/grad_radar", grad_r2, global_step=epoch)
            writer.add_scalar("train/grad_image", grad_i2, global_step=epoch)


        if not torch.isfinite(total_loss):
            print(f"[NaN detected] epoch={epoch} step={step}")
            optimizer.zero_grad()
            continue

        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        # ---------- 7. 训练集准确率统计 ----------
        with torch.no_grad():
            pred        = out.argmax(dim=1)
            pred_lidar  = out_l.argmax(dim=1)
            pred_radar  = out_r.argmax(dim=1)
            pred_image  = out_i.argmax(dim=1)

            train_correct_overall += (pred == label).sum().item()
            train_correct_lidar   += (pred_lidar == label).sum().item()
            train_correct_radar   += (pred_radar == label).sum().item()
            train_correct_image   += (pred_image == label).sum().item()
            train_total           += label.size(0)

        # ---------- 8. TensorBoard step 级日志 ----------
        if writer is not None:
            global_step = epoch * len(dataloader) + step
            writer.add_scalar("train/total_loss",      total_loss.detach().item(), global_step)
            writer.add_scalar("train/loss_main",       loss_main.detach().item(),  global_step)
            writer.add_scalar("train/loss_lidar",      loss_l.detach().item(),     global_step)
            writer.add_scalar("train/loss_radar",      loss_r.detach().item(),     global_step)
            writer.add_scalar("train/loss_image",      loss_i.detach().item(),     global_step)
            writer.add_scalar("train/loss_modal_aux",  modal_aux.detach().item(),  global_step)
            writer.add_scalar("train/L_free",          L_free.detach().item(),     global_step)
            writer.add_scalar("train/R_lambda",        R_lambda.detach().item(),   global_step)
            writer.add_scalar("train/L_kl",            L_kl.detach().item(),       global_step)
            writer.add_scalar("train/L_contrast_radar", L_contrast.detach().item(), global_step)

        # ---------- 9. 控制台打印 ----------
        if (step + 1) % 20 == 0:
            dt = time.time() - tic
            tic = time.time()
            acc_overall = train_correct_overall / max(train_total, 1)
            print(
                f"Epoch {epoch:02d} Step {step+1:04d} | "
                f"loss={total_loss.detach().item():.4f} "
                f"(main={loss_main.detach().item():.4f}, "
                f"free={L_free.detach().item():.4f}, "
                f"kl={L_kl.detach().item():.4f}, "
                f"R_lambda={R_lambda.detach().item():.4f}, "
                f"aux={modal_aux.detach().item():.4f}, "
                f"contrast={L_contrast.detach().item():.4f}) | "
                f"acc_overall={acc_overall:.3f} | dt={dt:.2f}s"
            )

    # ---- epoch 级统计 ----
    train_acc_overall = train_correct_overall / max(train_total, 1)
    train_acc_lidar   = train_correct_lidar   / max(train_total, 1)
    train_acc_radar   = train_correct_radar   / max(train_total, 1)
    train_acc_image   = train_correct_image   / max(train_total, 1)

    # 保存准确率到TensorBoard
    writer.add_scalar("train/lidar_accuracy", train_acc_lidar, global_step=epoch)
    writer.add_scalar("train/radar_accuracy", train_acc_radar, global_step=epoch)
    writer.add_scalar("train/image_accuracy", train_acc_image, global_step=epoch)

    if e2_count > 0:
        avg_e2_lidar = sum_e2_lidar / e2_count
        avg_e2_radar = sum_e2_radar / e2_count
        avg_e2_image = sum_e2_image / e2_count
    else:
        avg_e2_lidar = avg_e2_radar = avg_e2_image = 0.0

    with torch.no_grad():
        # Use per-sample precision means for epoch-level logging
        if hasattr(model, "last_precisions") and model.last_precisions is not None:
            lambda_l = model.last_precisions[0].mean().item()
            lambda_r = model.last_precisions[1].mean().item()
            lambda_i = model.last_precisions[2].mean().item()
        else:
            # Fallback to global scalars (legacy checkpoints)
            lambda_l = model.log_lambda_lidar.exp().item()
            lambda_r = model.log_lambda_radar.exp().item()
            lambda_i = model.log_lambda_image.exp().item()

    print(
        f"[Train] Epoch {epoch:02d} | "
        f"overall={train_acc_overall:.3f}, "
        f"lidar={train_acc_lidar:.3f}, "
        f"radar={train_acc_radar:.3f}, "
        f"image={train_acc_image:.3f}"
    )

    if writer is not None:
        writer.add_scalar("epoch_train/acc_overall", train_acc_overall, epoch+1)
        writer.add_scalar("epoch_train/acc_lidar",   train_acc_lidar,   epoch+1)
        writer.add_scalar("epoch_train/acc_radar",   train_acc_radar,   epoch+1)
        writer.add_scalar("epoch_train/acc_image",   train_acc_image,   epoch+1)

        writer.add_scalar("epoch_train/e2_lidar", avg_e2_lidar, epoch+1)
        writer.add_scalar("epoch_train/e2_radar", avg_e2_radar, epoch+1)
        writer.add_scalar("epoch_train/e2_image", avg_e2_image, epoch+1)

        writer.add_scalar("epoch_train/lambda_lidar", lambda_l, epoch+1)
        writer.add_scalar("epoch_train/lambda_radar", lambda_r, epoch+1)
        writer.add_scalar("epoch_train/lambda_image", lambda_i, epoch+1)

    return (
        train_acc_overall,
        train_acc_lidar,
        train_acc_radar,
        train_acc_image,
        avg_e2_lidar,
        avg_e2_radar,
        avg_e2_image,
        lambda_l,
        lambda_r,
        lambda_i,
    )





# ---------------------------
# 主入口
# ---------------------------
def main():
    args = get_arguments()

    
    setup_seed(args.seed)

    # ---- 兼容/别名参数映射 ----
    if args.ckpt_path is not None and args.ckpt_path != "":
        print(f"[compat] 使用 --ckpt_path 覆盖 save_dir：{args.ckpt_path}")
        args.save_dir = args.ckpt_path
    if args.learning_rate is not None and args.learning_rate > 0:
        print(f"[compat] 使用 --learning_rate 覆盖 lr：{args.learning_rate}")
        args.lr = args.learning_rate

    # ---- GPU 选择（兼容 --gpu_ids）----
    if args.gpu_ids:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join([s.strip() for s in str(args.gpu_ids).split(",")])
        print(f"[compat] CUDA_VISIBLE_DEVICES = {os.environ['CUDA_VISIBLE_DEVICES']}")

    # ---- 自动推断/校验 num_classes + 保存 meta ----
    final_num_classes, meta = infer_and_validate_num_classes(
        data_root=args.data_root,
        user_num_classes=args.num_classes,
        modes=('train', 'val'),
        save_dir=args.save_dir
    )
    args.num_classes = final_num_classes

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)
    writer = SummaryWriter(args.logdir)

    # 记录 meta 到 TensorBoard
    writer.add_text("meta/num_classes", str(args.num_classes))
    writer.add_text("meta/label_set_all", json.dumps(meta.get("label_set_all", [])))
    writer.add_text("meta/label_set_train", json.dumps(meta.get("label_set_train", [])))
    writer.add_text("meta/label_set_val", json.dumps(meta.get("label_set_val", [])))
    writer.add_text("meta/dataset", args.dataset)

    # ---- 创建训练日志CSV文件 ----
    log_csv_path = os.path.join(args.save_dir, "training_log.csv")
    with open(log_csv_path, 'w', newline='', encoding='utf-8') as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(['epoch', 'overall_accuracy', 'lidar_accuracy', 'radar_accuracy',
                             'image_accuracy', 'val_loss', 'timestamp'])
        
        # ---- 新增：详细指标 CSV（包含 train/val + e^2 + λ）----
    metrics_csv_path = os.path.join(args.save_dir, "metrics_detailed.csv")
    with open(metrics_csv_path, 'w', newline='', encoding='utf-8') as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow([
            'epoch',
            # train accuracy
            'train_overall_acc', 'train_lidar_acc', 'train_radar_acc', 'train_image_acc',
            # val accuracy
            'val_overall_acc', 'val_lidar_acc', 'val_radar_acc', 'val_image_acc',
            # loss & gap
            'val_loss', 'fair_gap',
            # train free-energy terms
            'train_e2_lidar', 'train_e2_radar', 'train_e2_image',
            # val free-energy terms
            'val_e2_lidar', 'val_e2_radar', 'val_e2_image',
            # precision lambdas (共享一套参数)
            'lambda_lidar', 'lambda_radar', 'lambda_image',
            # timestamp
            'timestamp',
        ])


    # ---- 数据加载 ----
    print(f"[dataset] 使用数据集: {args.dataset}")

    # 动态选择数据集类
    DatasetClass = get_dataset_class(args.dataset)
    collate_fn = get_dataset_collate_fn(DatasetClass)

    if collate_fn is None:
        raise ValueError(f"数据集 {args.dataset} 没有定义 custom_collate_fn")

    train_set = DatasetClass(args.data_root, mode='train', fps=args.fps,
                             max_cameras=args.max_cameras, debug=False)
    val_set   = DatasetClass(args.data_root, mode='val',   fps=args.fps,
                             max_cameras=args.max_cameras, debug=False)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True,
                              collate_fn=collate_fn)
    val_loader   = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True,
                              collate_fn=collate_fn)

    # ---- 模型（自适应构造 + 自动改头）----
    model = build_model_with_num_classes(args)
    model.apply(weight_init)
    model.to(device)

    # ---- 优化器 / 学习率调度 ----
    # 1) 按 train.csv 自动统计类别权重（缓解类别不平衡）
    class_weights = None
    try:
        import pandas as pd
        import numpy as np

        train_csv = os.path.join(args.data_root, "train.csv")
        if os.path.exists(train_csv):
            df_train = pd.read_csv(train_csv)
            if "label_id" in df_train.columns:
                # 使用当前 args.num_classes，保证长度和模型输出一致
                n_cls = int(args.num_classes) if (args.num_classes is not None and args.num_classes > 0) else int(df_train["label_id"].max()) + 1
                counts = np.bincount(df_train["label_id"].astype(int).values, minlength=n_cls).astype(np.float32)

                # 处理缺失类（如某类在 train 中不存在）：
                # 该类无法学习，权重设为 0，避免数值爆炸
                weights = np.zeros_like(counts, dtype=np.float32)
                nonzero = counts > 0
                if nonzero.any():
                    # 反频率权重（再做均值归一化）
                    weights[nonzero] = counts[nonzero].sum() / (len(counts[nonzero]) * counts[nonzero])
                    weights = weights / (weights[nonzero].mean() + 1e-12)

                class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

                print("[class-balance] train label counts:", counts.astype(int).tolist())
                print("[class-balance] class weights:", [round(float(x), 4) for x in weights.tolist()])
            else:
                print("[class-balance] train.csv has no label_id column, fallback to plain CE")
        else:
            print(f"[class-balance] train.csv not found at: {train_csv}, fallback to plain CE")
    except Exception as e:
        print(f"[class-balance] failed to build class weights: {e}, fallback to plain CE")
        class_weights = None

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    if args.optimizer == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
    else:
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)


    scheduler = None
    if args.lr_decay_step and args.lr_decay_step > 0 and (0.0 < args.lr_decay_ratio < 1.0):
        from torch.optim.lr_scheduler import StepLR
        scheduler = StepLR(optimizer, step_size=args.lr_decay_step, gamma=args.lr_decay_ratio)
        print(f"[scheduler] StepLR 开启：step={args.lr_decay_step}, gamma={args.lr_decay_ratio}")
    else:
        print("[scheduler] 未启用（如需启用请设置 --lr_decay_step > 0 且 0<--lr_decay_ratio<1）")

    # ---- 训练循环 ----
    best_acc = 0.0                    # 按 overall_acc 选的 best
    best_gap = float("inf")           # 按三模态差距选的 best_fair
    best_fair_epoch = -1

    for epoch in range(args.epochs):
        print(f"Epoch: {epoch}:  Start training ...")
        (
            train_acc_overall,
            train_acc_lidar,
            train_acc_radar,
            train_acc_image,
            train_e2_lidar,
            train_e2_radar,
            train_e2_image,
            lambda_lidar,
            lambda_radar,
            lambda_image,
        ) = train_one_epoch(args, model, device, optimizer, criterion, train_loader, epoch, writer)

        print("  Start validation ...")
        # valid 现在返回 9 个值：overall, per_class, lidar_per_class, radar_per_class, image_per_class, avg_val_loss, val_e2_lidar, val_e2_radar, val_e2_image
        (
            overall_acc,
            acc_per,
            acc_l,
            acc_r,
            acc_i,
            val_loss,
            val_e2_lidar,
            val_e2_radar,
            val_e2_image,
        ) = valid(args, model, device, val_loader, criterion=criterion)


        # 三个模态的“平均准确率”（per-class 平均）
        lidar_acc_mean = float(np.mean(acc_l))
        radar_acc_mean = float(np.mean(acc_r))
        image_acc_mean = float(np.mean(acc_i))

        print("  Acc: {:.3f}, LiDAR Acc: {:.3f}, Radar Acc: {:.3f}, Image Acc: {:.3f}, Val Loss: {:.4f}"
              .format(overall_acc, lidar_acc_mean, radar_acc_mean, image_acc_mean, val_loss))

        # ====== 计算三模态差距 gap ======
        gap = compute_fair_gap(
            acc_lidar=lidar_acc_mean,
            acc_radar=radar_acc_mean,
            acc_image=image_acc_mean,
        )
        print(f"  Fair Gap (smaller = modalities more similar): {gap:.6f}")

        # ---- 保存每轮结果到CSV ----
        with open(log_csv_path, 'a', newline='', encoding='utf-8') as f:
            csv_writer = csv.writer(f)
            csv_writer.writerow([
                epoch,
                f"{overall_acc:.6f}",
                f"{lidar_acc_mean:.6f}",
                f"{radar_acc_mean:.6f}",
                f"{image_acc_mean:.6f}",
                f"{val_loss:.6f}",
                time.strftime("%Y-%m-%d %H:%M:%S")
            ])
        print(f"  ✅ 训练结果已保存到: {log_csv_path}")

                # ---- 新增：保存详细指标到 metrics_detailed.csv ----
        with open(metrics_csv_path, 'a', newline='', encoding='utf-8') as f:
            csv_writer = csv.writer(f)
            csv_writer.writerow([
                epoch,
                # train accuracy
                f"{train_acc_overall:.6f}",
                f"{train_acc_lidar:.6f}",
                f"{train_acc_radar:.6f}",
                f"{train_acc_image:.6f}",
                # val accuracy
                f"{overall_acc:.6f}",
                f"{lidar_acc_mean:.6f}",
                f"{radar_acc_mean:.6f}",
                f"{image_acc_mean:.6f}",
                # loss & fair gap
                f"{val_loss:.6f}",
                f"{gap:.6f}",
                # train free-energy
                f"{train_e2_lidar:.6f}",
                f"{train_e2_radar:.6f}",
                f"{train_e2_image:.6f}",
                # val free-energy
                f"{val_e2_lidar:.6f}",
                f"{val_e2_radar:.6f}",
                f"{val_e2_image:.6f}",
                # precision lambdas
                f"{lambda_lidar:.6f}",
                f"{lambda_radar:.6f}",
                f"{lambda_image:.6f}",
                # timestamp
                time.strftime("%Y-%m-%d %H:%M:%S"),
            ])
        print(f"  ✅ 详细指标已保存到: {metrics_csv_path}")


        # 写入 TensorBoard
        if writer:
            writer.add_scalar("val/overall_acc", overall_acc, epoch+1)
            writer.add_scalar("val/lidar_acc_mean_per_class", lidar_acc_mean, epoch+1)
            writer.add_scalar("val/radar_acc_mean_per_class", radar_acc_mean, epoch+1)
            writer.add_scalar("val/image_acc_mean_per_class", image_acc_mean, epoch+1)
            writer.add_scalar("val/loss", val_loss, epoch+1)
            writer.add_scalar("val/fair_gap", gap, epoch+1)
            writer.add_text("meta/modulation",
                            f"OGM_GE(beta={args.beta}, alpha={args.alpha})",
                            epoch+1)

        if scheduler is not None:
            scheduler.step()
            try:
                cur_lr = scheduler.get_last_lr()[0]
            except Exception:
                cur_lr = optimizer.param_groups[0]["lr"]
            print(f"  [scheduler] lr -> {cur_lr:.6f}")
            if writer:
                writer.add_scalar("train/lr", cur_lr, epoch+1)

        # ==== 1) 按 overall_acc 选 best 模型（保留原逻辑） ====
        if overall_acc > best_acc:
            best_acc = overall_acc
            os.makedirs(args.save_dir, exist_ok=True)
            ckpt_path = os.path.join(
                args.save_dir,
                f"best_model_of_dataset_{args.dataset}_{args.modulation}"
                f"_alpha_{args.alpha}_beta_{args.beta}"
                f"_auxalpha_{getattr(args,'aux_alpha',0.0)}"
                f"_optimizer_{args.optimizer}_epoch_{epoch}_acc_{best_acc:.3f}.pth"

            )
            torch.save({
                'model': model.state_dict(),
                'epoch': epoch,
                'acc': best_acc,
                'num_classes': args.num_classes,
                'label_set_all': meta.get("label_set_all", []),
                'label_set_train': meta.get("label_set_train", []),
                'label_set_val': meta.get("label_set_val", []),
                'modulation': args.modulation,
                'fusion': args.fusion_method,
                'alpha': args.alpha,
                'beta': args.beta,
                'dataset': args.dataset,
                'aux_alpha': getattr(args, 'aux_alpha', 0.0),

            }, ckpt_path)
            print("  ✅ Best (by overall_acc) improved, saved:", ckpt_path)

        # ==== 2) ⭐ 按三模态差距最小选 best_fair 模型 ====
        if gap < best_gap:
            best_gap = gap
            best_fair_epoch = epoch
            os.makedirs(args.save_dir, exist_ok=True)
            fair_ckpt_path = os.path.join(
                args.save_dir,
                f"best_fair_model_dataset_{args.dataset}_{args.modulation}_epoch_{epoch}_gap_{best_gap:.6f}.pth"
            )
            torch.save({
                'model': model.state_dict(),
                'epoch': epoch,
                'fair_gap': best_gap,
                'overall_acc': overall_acc,
                'lidar_acc_mean': lidar_acc_mean,
                'radar_acc_mean': radar_acc_mean,
                'image_acc_mean': image_acc_mean,
                'num_classes': args.num_classes,
                'label_set_all': meta.get("label_set_all", []),
                'label_set_train': meta.get("label_set_train", []),
                'label_set_val': meta.get("label_set_val", []),
                'modulation': args.modulation,
                'fusion': args.fusion_method,
                'alpha': args.alpha,
                'beta': args.beta,
                'dataset': args.dataset,
            }, fair_ckpt_path)
            print("  ⭐ New best FAIR model (by gap) saved:", fair_ckpt_path)

    print(f"[Summary] Best overall_acc = {best_acc:.4f}")
    print(f"[Summary] Best FAIR gap = {best_gap:.6f} at epoch {best_fair_epoch}")

    writer.close()

if __name__ == "__main__":
    main()