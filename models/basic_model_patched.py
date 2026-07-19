import torch
import torch.nn as nn
import torch.nn.functional as F

import torch

def js(p, q, eps=1e-8):
    """
    计算两组概率分布的 Jensen-Shannon divergence。
    p 和 q 是 [B, C] 的张量，表示每个样本的概率分布。
    """
    # 保证数值稳定性，避免出现 0 的情况
    p = torch.clamp(p, min=eps, max=1.0 - eps)
    q = torch.clamp(q, min=eps, max=1.0 - eps)

    # 计算 M = (p + q) / 2
    m = 0.5 * (p + q)

    # 计算 Jensen-Shannon Divergence
    js_divergence = 0.5 * (torch.sum(p * torch.log(p / m), dim=1) + torch.sum(q * torch.log(q / m), dim=1))
    
    # Ensure js_divergence has a shape of [B, 1] for softmax compatibility
    return js_divergence  # shape [B]





# 避免将 dtype=None / device=None 透传到 torch.empty 引发 TypeError
def _safe_linear(in_features, out_features, **factory_kwargs):
    factory_kwargs = {k: v for k, v in factory_kwargs.items() if v is not None}
    return nn.Linear(in_features, out_features, **factory_kwargs)

# --- TV compat layer: torchvision 0.12 没有 Weights API；0.13+ 有 ---
try:
    from torchvision.models import resnet18 as tv_resnet18, ResNet18_Weights

    def build_resnet18(pretrained: bool):
        return tv_resnet18(
            weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        )

    HAS_TV_WEIGHTS = True
except Exception:
    from torchvision.models import resnet18 as tv_resnet18

    def build_resnet18(pretrained: bool):
        return tv_resnet18(pretrained=pretrained)

    HAS_TV_WEIGHTS = False

# Import fusion modules
from .fusion_modules import (
    SumFusion,
    ConcatFusion,
    FiLM,
    GatedFusion,
    TriModalFiLM,
    TriModalGated,
)


class _ConcatHead(nn.Module):
    """一个简单的全连接分类头，输入是已经融合好的特征."""
    def __init__(self, in_dim: int, n_classes: int):
        super().__init__()
        # main.py 会访问 fusion_module.fc_out
        self.fc_out = _safe_linear(in_dim, n_classes)

    def forward(self, x):
        return self.fc_out(x)


class _NoFusionHead(nn.Module):
    """No feature fusion: independent heads per modality + average logits."""
    def __init__(self, dim_lidar: int, dim_radar: int, dim_image: int, n_classes: int):
        super().__init__()
        self.fc_lidar = nn.Linear(dim_lidar, n_classes)
        self.fc_radar = nn.Linear(dim_radar, n_classes)
        self.fc_image = nn.Linear(dim_image, n_classes)
        # 让 main.py 访问 fusion_module.fc_out 不会挂
        self.fc_out = nn.Identity()

    def forward(self, lidar_feat, radar_feat, image_feat):
        out_l = self.fc_lidar(lidar_feat)
        out_r = self.fc_radar(radar_feat)
        out_i = self.fc_image(image_feat)
        # “无融合”模式下，直接平均三个模态的 logits
        return (out_l + out_r + out_i) / 3.0, (out_l, out_r, out_i)


class AVClassifier(nn.Module):

    def __init__(self, args, num_classes=None, **kwargs):
        """
        args: 命令行参数对象
        num_classes: 由 main3.py 中 build_model_with_num_classes 传入的类别数，
                     若为 None，则回退到 args.num_classes 或默认值。
        """
        super().__init__()

        self.lidar_feat_dim = 128
        self.radar_feat_dim = 128

        self.args = args
        fusion = getattr(args, "fusion_method", "gated")  # 默认可以设成 gated
        dataset = getattr(args, "dataset", "lantu")       # 默认改为 lantu

        if not hasattr(self.args, "ai_mix"):
            # attack_eval.py already passes --ai_mix; we use it as the blend between gated baseline and AI fusion
            self.args.ai_mix = 0.5
        if not hasattr(self.args, "ai_prior_mix"):
            # internal: how much to mix AI reliability with a uniform prior (helps avoid overconfidence)
            self.args.ai_prior_mix = 0.0

        if isinstance(dataset, str):
            dataset = dataset.strip().lower()

        # === 先确定最终的 n_classes ===
        # 优先使用显式传入的 num_classes（build_model_with_num_classes 会传进来）
        if num_classes is None or num_classes <= 0:
            # 其次使用 args.num_classes（从 CSV 自动推断得到）
            num_classes = getattr(args, "num_classes", None)

        # 如果还拿不到，再根据数据集给一个兜底默认值
        if num_classes is None or num_classes <= 0:
            if dataset == "nuscenes":
                num_classes = 6
            elif dataset == "vggsound":
                num_classes = 309
            elif dataset == "kineticsound":
                num_classes = 31
            elif dataset == "cremad":
                num_classes = 6
            elif dataset == "ave":
                num_classes = 28
            elif dataset == "lantu":
                num_classes = 10  # 兜底，实际训练时会被 CSV 推断覆盖
            else:
                raise NotImplementedError(f"Unsupported dataset: {dataset}")

        n_classes = int(num_classes)
        self.num_classes = n_classes

        # === 下面开始是你原来的 encoder / visual / classifier / fusion 等 ===
        # LiDAR: 每个点 4 维 (例如 x, y, z, intensity)
        self.lidar_net = nn.Sequential(
            nn.Linear(4, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Linear(256, 128),
            nn.ReLU(),
        )

        # Radar: 每个点 6 维
        self.radar_net = nn.Sequential(
            nn.Linear(6, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(p=0.3),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Linear(256, 128),
            nn.ReLU(),
        )

        # Visual backbone -> 512-d feature
        self.visual_net = build_resnet18(pretrained=True)
        if hasattr(self.visual_net, "fc") and isinstance(self.visual_net.fc, nn.Linear):
            self.visual_net.fc = nn.Identity()

        # --- 图像特征降维层（仅用于单模态分类器） ---
        self.fc_image = nn.Linear(512, 128)

        # --- 单模态分类器（都使用 128 维特征） ---
        self.mono_lidar_classifier = nn.Linear(self.lidar_feat_dim, n_classes)
        self.mono_radar_classifier = nn.Linear(self.radar_feat_dim, n_classes)
        self.mono_image_classifier = nn.Linear(128, n_classes)

        # --- Gated fusion baseline (logit-level) ---
        # 输入使用 (lidar_feat[128], radar_feat[128], image_feat_128[128]) => 共 384
        # 输出 3 个 gate logit，softmax 后得到三模态权重
        self.gate_net = nn.Sequential(
            nn.Linear(self.lidar_feat_dim + self.radar_feat_dim + 128, 128),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(128, 3),
        )

        def init_weights(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)
                nn.init.constant_(m.bias, 0.0)

        self.mono_lidar_classifier.apply(init_weights)
        self.mono_radar_classifier.apply(init_weights)
        self.mono_image_classifier.apply(init_weights)

        # --- fusion / heads ---
        self.fusion_kind = fusion
        if fusion == "gated":
            self.fusion_module = TriModalGated(
                self.lidar_feat_dim, self.radar_feat_dim, 512, n_classes
            )
        elif fusion == "none":
            self.fusion_module = _NoFusionHead(
                self.lidar_feat_dim, self.radar_feat_dim, 512, n_classes
            )
        else:
            raise NotImplementedError(f"Unsupported fusion method: {fusion}")

        # ========= 主动推理 decoder + 精度参数 =========
        self.hidden_dim = self.lidar_feat_dim + self.radar_feat_dim + 512  # 768
        self.dec_lidar = nn.Linear(self.hidden_dim, self.lidar_feat_dim)   # 768 -> 128
        self.dec_radar = nn.Linear(self.hidden_dim, self.radar_feat_dim)   # 768 -> 128
        self.dec_image = nn.Linear(self.hidden_dim, 512)                   # 768 -> 512

        # ---- Per-sample precision heads P_m([f_t^m; z_t]) (Eq.15 in paper) ----
        prec_hidden = 64
        self.prec_head_lidar = nn.Sequential(
            nn.Linear(self.lidar_feat_dim + self.hidden_dim, prec_hidden),
            nn.ReLU(),
            nn.Linear(prec_hidden, 1),
        )
        self.prec_head_radar = nn.Sequential(
            nn.Linear(self.radar_feat_dim + self.hidden_dim, prec_hidden),
            nn.ReLU(),
            nn.Linear(prec_hidden, 1),
        )
        self.prec_head_image = nn.Sequential(
            nn.Linear(512 + self.hidden_dim, prec_hidden),
            nn.ReLU(),
            nn.Linear(prec_hidden, 1),
        )

        # ---- Gaussian latent head for KL regularization (Eq.24 γ-term) ----
        self.latent_dim = int(getattr(args, 'latent_dim', 64))
        self.latent_mu_head = nn.Linear(self.hidden_dim, self.latent_dim)
        self.latent_logvar_head = nn.Linear(self.hidden_dim, self.latent_dim)

        # ---- (Deprecated) global scalar λ kept for checkpoint backward-compat ----
        self.log_lambda_lidar = nn.Parameter(torch.zeros(1))
        self.log_lambda_radar = nn.Parameter(torch.zeros(1))
        self.log_lambda_image = nn.Parameter(torch.zeros(1))

        self.last_errors = None  # temporal jump / discrepancy errors for attack_eval
        self.last_lambdas = None
        self.last_feat_errors = None  # (e_lidar, e_radar, e_image) for free-energy training
        self.last_latent_mu = None    # latent μ for KL computation
        self.last_latent_logvar = None  # latent log σ² for KL computation
        self.last_precisions = None   # per-sample λ^m for logging

        # ====== Temporal state for Active Inference (state transition) ======
        self.ai_state_dim = 256  # 可调：128/256/512 都行，先用 256 稳妥
        self.ai_gru = nn.GRUCell(input_size=self.hidden_dim, hidden_size=self.ai_state_dim)

        # Predict current modality features from previous state h_{t-1}
        self.ai_pred_lidar = nn.Linear(self.ai_state_dim, self.lidar_feat_dim)  # 256->128
        self.ai_pred_radar = nn.Linear(self.ai_state_dim, self.radar_feat_dim)  # 256->128
        self.ai_pred_image = nn.Linear(self.ai_state_dim, 512)                  # 256->512

        self.last_e2_seq = None       # list of (e2_l, e2_r, e2_i) each [B]
        self.last_w_seq = None        # list of (w_l, w_r, w_i) each [B]


        # ========= 增强的主动推理状态转移架构 =========
        self.hidden_dim = self.lidar_feat_dim + self.radar_feat_dim + 512  # 768
        self.ai_state_dim = 256  # 状态维度
        
        # 增强的GRU状态转移（可以换成LSTM或更复杂的RNN）
        self.ai_gru = nn.GRUCell(
            input_size=self.hidden_dim,  # 输入: 当前融合特征
            hidden_size=self.ai_state_dim,  # 隐藏状态
        )
        
        # 从状态预测各模态特征
        self.ai_pred_lidar = nn.Sequential(
            nn.Linear(self.ai_state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, self.lidar_feat_dim)
        )
        self.ai_pred_radar = nn.Sequential(
            nn.Linear(self.ai_state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, self.radar_feat_dim)
        )
        self.ai_pred_image = nn.Sequential(
            nn.Linear(self.ai_state_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 512)
        )
        
        # 从状态预测下一时刻的状态（用于生成先验）
        self.ai_state_pred = nn.Sequential(
            nn.Linear(self.ai_state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, self.ai_state_dim)
        )
        
        # 预测误差的精度参数（learnable precision）
        self.log_precision_lidar = nn.Parameter(torch.zeros(1))
        self.log_precision_radar = nn.Parameter(torch.zeros(1))
        self.log_precision_image = nn.Parameter(torch.zeros(1))
        
        # 状态初始化的可学习参数
        self.init_state = nn.Parameter(torch.zeros(1, self.ai_state_dim))
        
        # 当前状态（训练时也会保持）
        self.current_state = None


        # 方便外面拿到雷达特征做对比学习
        self.last_radar_feat = None

                # =========================
        # State transition for Active Inference (inference-time)
        # =========================
        # 上一时刻的“隐状态”（我们用上一帧的 z_t 作为 state）
        self.prev_z = None

        # 只在推断时用；训练时不依赖 prev_z
        # reset_state() 会在新序列开始时被 attack_eval 调用
        # 这样就有“状态转移”意义：t-1 -> t
        # =========================

        # =========================
        # (CKPT-SAFE) Optional modules / buffers
        # 默认关闭：保证老 ckpt strict=True 可以加载
        # =========================
        self.enable_xpred_stats = bool(getattr(self.args, "enable_xpred_stats", False))

        if self.enable_xpred_stats:
            # 只有打开开关时才注册这些新 module/buffer
            self.xpred_l_from_ri = nn.Sequential(
                nn.Linear(self.radar_feat_dim + 512, 256),
                nn.ReLU(inplace=True),
                nn.Linear(256, self.lidar_feat_dim),
            )

            self.xpred_r_from_li = nn.Sequential(
                nn.Linear(self.lidar_feat_dim + 512, 256),
                nn.ReLU(inplace=True),
                nn.Linear(256, self.radar_feat_dim),
            )

            self.xpred_i_from_lr = nn.Sequential(
                nn.Linear(self.lidar_feat_dim + self.radar_feat_dim, 512),
                nn.ReLU(inplace=True),
                nn.Linear(512, 512),
            )

            # 这些 buffer 会写进 state_dict，老 ckpt 没有它们会 strict 报错
            self.register_buffer("err_mu", torch.zeros(3))
            self.register_buffer("err_var", torch.ones(3))
            self.register_buffer("dis_mu", torch.zeros(3))
            self.register_buffer("dis_var", torch.ones(3))
        else:
            # 不注册进 state_dict，strict=True 完全兼容老 ckpt
            self.xpred_l_from_ri = None
            self.xpred_r_from_li = None
            self.xpred_i_from_lr = None
            self.err_mu = None
            self.err_var = None
            self.dis_mu = None
            self.dis_var = None

        # for logging (attack_eval can read them)
        self.last_weights = None
        self.last_z_err = None
        self.last_z_dis = None
        self.last_score = None

    
 

    def reset_state(self, batch_size=1):
        """Reset temporal states at sequence boundary."""
        import torch
        device = next(self.parameters()).device
        self.current_state = self.init_state.expand(batch_size, -1).to(device).clone()

        self.prev_z = None
        self.prev_rel = None

        # --- prob temporal caches (for JS jump) ---
        if hasattr(self, "prev_p_l"):
            self.prev_p_l = None
            self.prev_p_r = None
            self.prev_p_i = None

        # --- 重置历史概率 ---
        self.prev_prob_l = None
        self.prev_prob_r = None
        self.prev_prob_i = None

        # --- (optional) feature-gate EMA stats (NOT in state_dict; safe) ---
        self.feat_ema_mean = None

        # If these were registered buffers (Tensor), zero them instead of setting None.
        if isinstance(getattr(self, "err_mu", None), torch.Tensor):
            self.err_mu.zero_()
        else:
            self.err_mu = None

        if isinstance(getattr(self, "err_var", None), torch.Tensor):
            self.err_var.fill_(1.0)
        else:
            self.err_var = None

        if isinstance(getattr(self, "dis_mu", None), torch.Tensor):
            self.dis_mu.zero_()
        else:
            self.dis_mu = None

        if isinstance(getattr(self, "dis_var", None), torch.Tensor):
            self.dis_var.fill_(1.0)
        else:
            self.dis_var = None

        # cached debug tensors (optional)
        self.last_errors = None
        self.last_dis = None
        self.last_z_gate = None
        self.last_weights = None












    def forward(self, lidar_list, radar_list, images):
        """
        Return:
        fused_logits, out_lidar, out_radar, out_image

        Side effects (for eval_one logging):
        self.last_weights = (w_l, w_r, w_i)  each [B]
        self.last_errors  = diagnostic errors [B,3]
        self.last_z_gate  = diagnostic score  [B,3]
        self.last_z       = reserved (zeros)  [B,3]
        """
        import torch
        import torch.nn.functional as F

        eps = 1e-8
        B = images.size(0)
        device = images.device

        is_training = self.training

        # -------------------------
        # 0) lazy init states
        # -------------------------
        if not hasattr(self, "prev_z"):
            self.prev_z = None
        if not hasattr(self, "prev_feat_l"):
            self.prev_feat_l = None
        if not hasattr(self, "prev_feat_r"):
            self.prev_feat_r = None
        if not hasattr(self, "prev_feat_i"):
            self.prev_feat_i = None

        if not hasattr(self, "prev_prob_l"):
            self.prev_prob_l = None
        if not hasattr(self, "prev_prob_r"):
            self.prev_prob_r = None
        if not hasattr(self, "prev_prob_i"):
            self.prev_prob_i = None

        # 用于 LOO 误差归一化（B2）
        if not hasattr(self, "err_mu"):
            self.err_mu = None
        if not hasattr(self, "err_var"):
            self.err_var = None

        # AI 权重 EMA
        if not hasattr(self, "lam_ema"):
            self.lam_ema = None

        # -------------------------
        # 1) encode features
        # -------------------------
        lidar_features = self._encode_points(lidar_list, self.lidar_net)     # [B, Dl] (通常128)
        radar_features = self._encode_points(radar_list, self.radar_net)     # [B, Dr] (通常128)
        image_raw_features = self._images_to_feat(images)                    # [B, 512]
        image_features_128 = self.fc_image(image_raw_features)              # [B, 128]

        out_lidar = self.mono_lidar_classifier(lidar_features)               # [B, C]
        out_radar = self.mono_radar_classifier(radar_features)               # [B, C]
        out_image = self.mono_image_classifier(image_features_128)           # [B, C]

        # Store radar features for contrastive loss
        self.last_radar_feat = radar_features

        # latent for free-energy/decoder branch
        z_t = torch.cat([lidar_features, radar_features, image_raw_features], dim=1)  # [B, 128+128+512]

        # -------------------------
        # 1.5) free-energy feature prediction errors (for training with beta>0)
        # 关键修复：
        # - 训练时：允许 decoder 有梯度，但不回传到 encoder（z_t 用 detach）
        # - eval时：no_grad 省显存
        # -------------------------
        if is_training:
            z_t_det = torch.cat(
                [lidar_features.detach(), radar_features.detach(), image_raw_features.detach()],
                dim=1
            )
            pred_l = self.dec_lidar(z_t_det)
            pred_r = self.dec_radar(z_t_det)
            pred_i = self.dec_image(z_t_det)
        else:
            with torch.no_grad():
                pred_l = self.dec_lidar(z_t)
                pred_r = self.dec_radar(z_t)
                pred_i = self.dec_image(z_t)

        e_lidar_feat = torch.sqrt(((lidar_features.detach() - pred_l) ** 2).mean(dim=1) + eps)      # [B]
        e_radar_feat = torch.sqrt(((radar_features.detach() - pred_r) ** 2).mean(dim=1) + eps)      # [B]
        e_image_feat = torch.sqrt(((image_raw_features.detach() - pred_i) ** 2).mean(dim=1) + eps)  # [B]

        # ---- Per-sample dynamic precision λ_t^m = softplus(P_m([f_t^m; z_t])) + ε (Eq.15) ----
        # Use detached z_t to avoid encoder gradients flowing through precision head during training
        z_t_for_prec = z_t.detach() if is_training else z_t
        prec_in_l = torch.cat([lidar_features, z_t_for_prec], dim=1)       # [B, 128+768]
        prec_in_r = torch.cat([radar_features, z_t_for_prec], dim=1)       # [B, 128+768]
        prec_in_i = torch.cat([image_raw_features, z_t_for_prec], dim=1)   # [B, 512+768]
        lambda_l = F.softplus(self.prec_head_lidar(prec_in_l)).squeeze(1) + eps  # [B]
        lambda_r = F.softplus(self.prec_head_radar(prec_in_r)).squeeze(1) + eps  # [B]
        lambda_i = F.softplus(self.prec_head_image(prec_in_i)).squeeze(1) + eps  # [B]

        # ---- Gaussian latent head: μ(z_t), log σ²(z_t) for KL regularization (Eq.24 γ-term) ----
        latent_mu = self.latent_mu_head(z_t_for_prec)            # [B, latent_dim]
        latent_logvar = self.latent_logvar_head(z_t_for_prec)    # [B, latent_dim]

        self.last_feat_errors = (e_lidar_feat, e_radar_feat, e_image_feat)
        self.last_lambdas = (lambda_l, lambda_r, lambda_i)
        self.last_latent_mu = latent_mu
        self.last_latent_logvar = latent_logvar
        self.last_precisions = (lambda_l.detach(), lambda_r.detach(), lambda_i.detach())

        # -------------------------
        # 2) gating baseline weights (always on)
        # -------------------------
        gate_in = torch.cat([lidar_features, radar_features, image_features_128], dim=1)  # [B, 384]
        gate_logits = self.gate_net(gate_in)  # [B, 3]
        w_gate = F.softmax(gate_logits, dim=1)  # [B,3]

        # -------------------------
        # 3) active inference weights (optional)
        # -------------------------
        ai_on = bool(getattr(self.args, "use_ai_infer", False))
        use_b2 = bool(getattr(self.args, "loo_feat_ai", False))

        w_ai = torch.full((B, 3), 1.0 / 3.0, device=device, dtype=out_lidar.dtype)

        # logging buffers (always defined)
        last_errors = torch.zeros((B, 3), device=device, dtype=out_lidar.dtype)
        last_z = torch.zeros((B, 3), device=device, dtype=out_lidar.dtype)
        last_z_gate = torch.zeros((B, 3), device=device, dtype=out_lidar.dtype)

        if ai_on:
            if use_b2:
                # ===== B2: feature-level leave-one-out prediction error + 归一化 =====
                eps_local = 1e-8

                zeros_l = torch.zeros_like(lidar_features)      # [B,128]
                zeros_r = torch.zeros_like(radar_features)      # [B,128]
                zeros_i = torch.zeros_like(image_raw_features)  # [B,512]

                z_no_l = torch.cat([zeros_l, radar_features, image_raw_features], dim=1)
                z_no_r = torch.cat([lidar_features, zeros_r, image_raw_features], dim=1)
                z_no_i = torch.cat([lidar_features, radar_features, zeros_i], dim=1)

                # 推理阶段不需要给 decoder 回传梯度；训练阶段也不建议把 AI 的权重分支参与训练
                # 所以这里统一 no_grad（只作为推理权重信号）
                with torch.no_grad():
                    pred_l_ri = self.dec_lidar(z_no_l)  # [B,128]
                    pred_r_li = self.dec_radar(z_no_r)  # [B,128]
                    pred_i_lr = self.dec_image(z_no_i)  # [B,512]

                e_l = torch.sqrt(((lidar_features - pred_l_ri) ** 2).mean(dim=1) + eps_local)        # [B]
                e_r = torch.sqrt(((radar_features - pred_r_li) ** 2).mean(dim=1) + eps_local)        # [B]
                e_i = torch.sqrt(((image_raw_features - pred_i_lr) ** 2).mean(dim=1) + eps_local)    # [B]

                e = torch.stack([e_l, e_r, e_i], dim=1)  # [B,3]

                # --- 关键：对三模态误差做 EMA 归一化，防止尺度不一致导致某模态永远贴 w_min ---
                mom = float(getattr(self.args, "loo_norm_mom", 0.95))
                if (self.err_mu is None) or (self.err_var is None) or (not isinstance(self.err_mu, torch.Tensor)):
                    mu = e.mean(dim=0).detach()
                    var = e.var(dim=0, unbiased=False).detach() + 1e-6
                    self.err_mu = mu
                    self.err_var = var
                else:
                    mu = e.mean(dim=0).detach()
                    var = e.var(dim=0, unbiased=False).detach() + 1e-6
                    self.err_mu = mom * self.err_mu + (1.0 - mom) * mu
                    self.err_var = mom * self.err_var + (1.0 - mom) * var

                e_norm = (e - self.err_mu) / torch.sqrt(self.err_var + 1e-6)  # [B,3]

                loo_tau = float(getattr(self.args, "loo_tau", 10.0))
                temp = float(getattr(self.args, "temp", 1.0))
                score = loo_tau * e_norm  # [B,3]

                # weights ∝ exp(-score/temp)
                neg_s = -score / max(temp, 1e-6)
                max_neg_s, _ = torch.max(neg_s, dim=1, keepdim=True)
                w_ai = torch.exp(neg_s - max_neg_s)
                w_ai = w_ai / (w_ai.sum(dim=1, keepdim=True) + eps_local)

                # clamp + renorm
                w_min = float(getattr(self.args, "w_min", 0.005))
                w_ai = w_ai.clamp(min=w_min, max=1.0 - 2.0 * w_min)
                w_ai = w_ai / (w_ai.sum(dim=1, keepdim=True) + eps_local)

                # EMA smoothing on weights
                ai_ema = float(getattr(self.args, "ai_ema", 0.5))
                if (self.lam_ema is None) or (not isinstance(self.lam_ema, torch.Tensor)) or (self.lam_ema.shape != w_ai.shape):
                    self.lam_ema = w_ai.detach()
                else:
                    self.lam_ema = ai_ema * self.lam_ema + (1.0 - ai_ema) * w_ai.detach()
                w_ai = self.lam_ema

                # logs
                last_errors = e_norm.detach()
                last_z_gate = score.detach()

            else:
                # ===== 原来的 JS/entropy 不一致性权重（保留）=====
                prob_l = F.softmax(out_lidar, dim=1)
                prob_r = F.softmax(out_radar, dim=1)
                prob_i = F.softmax(out_image, dim=1)

                p_oth_l = (prob_r + prob_i) * 0.5
                p_oth_r = (prob_l + prob_i) * 0.5
                p_oth_i = (prob_l + prob_r) * 0.5

                # 注意：你文件里的 js() 返回 [B,1]，所以这里 squeeze(1)
                dis_l = js(prob_l, p_oth_l, eps=eps).reshape(-1)  # always [B]
                dis_r = js(prob_r, p_oth_r, eps=eps).reshape(-1)
                dis_i = js(prob_i, p_oth_i, eps=eps).reshape(-1)


                if (self.prev_prob_l is not None) and (self.prev_prob_r is not None) and (self.prev_prob_i is not None):
                    jump_l = js(prob_l, self.prev_prob_l, eps=eps)
                    if jump_l.dim() > 1:
                        jump_l = jump_l.squeeze(1)  # 仅在维度大于1时执行squeeze

                    jump_r = js(prob_r, self.prev_prob_r, eps=eps)
                    if jump_r.dim() > 1:
                        jump_r = jump_r.squeeze(1)  # 仅在维度大于1时执行 squeeze

                    jump_i = js(prob_i, self.prev_prob_i, eps=eps)
                    if jump_i.dim() > 1:
                        jump_i = jump_i.squeeze(1)  # 仅在维度大于1时执行 squeeze

                else:
                    jump_l = torch.zeros_like(dis_l)
                    jump_r = torch.zeros_like(dis_r)
                    jump_i = torch.zeros_like(dis_i)

                ent_l = -torch.sum(prob_l * torch.log(prob_l + eps), dim=1)
                ent_r = -torch.sum(prob_r * torch.log(prob_r + eps), dim=1)
                ent_i = -torch.sum(prob_i * torch.log(prob_i + eps), dim=1)

                dis_w = float(getattr(self.args, "dis_w", 1.0))
                jump_w = float(getattr(self.args, "jump_w", 0.0))
                ent_w = float(getattr(self.args, "ent_w", 0.0))

                score_l = dis_w * dis_l + jump_w * jump_l + ent_w * ent_l
                score_r = dis_w * dis_r + jump_w * jump_r + ent_w * ent_r
                score_i = dis_w * dis_i + jump_w * jump_i + ent_w * ent_i

                score = torch.stack([score_l, score_r, score_i], dim=1)  # [B,3]

                temp = float(getattr(self.args, "temp", 1.0))
                neg_s = -score / max(temp, 1e-6)
                max_neg_s, _ = torch.max(neg_s, dim=1, keepdim=True)
                w_ai_raw = torch.exp(neg_s - max_neg_s)
                w_ai = w_ai_raw / (w_ai_raw.sum(dim=1, keepdim=True) + eps)

                w_min = float(getattr(self.args, "w_min", 0.02))
                w_ai = w_ai.clamp(min=w_min, max=1.0 - 2.0 * w_min)
                w_ai = w_ai / (w_ai.sum(dim=1, keepdim=True) + eps)

                ai_ema = float(getattr(self.args, "ai_ema", 0.65))
                if (self.lam_ema is None) or (not isinstance(self.lam_ema, torch.Tensor)) or (self.lam_ema.shape != w_ai.shape):
                    self.lam_ema = w_ai.detach()
                else:
                    self.lam_ema = ai_ema * self.lam_ema + (1.0 - ai_ema) * w_ai.detach()
                w_ai = self.lam_ema

                last_errors = torch.stack([dis_l, dis_r, dis_i], dim=1).detach()
                last_z_gate = score.detach()

                # update prob history
                self.prev_prob_l = prob_l.detach()
                self.prev_prob_r = prob_r.detach()
                self.prev_prob_i = prob_i.detach()

        # -------------------------
        # 4) fuse logits
        # -------------------------
        fused_gate = w_gate[:, 0:1] * out_lidar + w_gate[:, 1:2] * out_radar + w_gate[:, 2:3] * out_image
        fused_ai = w_ai[:, 0:1] * out_lidar + w_ai[:, 1:2] * out_radar + w_ai[:, 2:3] * out_image

        if ai_on:
            ai_mix = float(getattr(self.args, "ai_mix", 0.5))
            fused = (1.0 - ai_mix) * fused_gate + ai_mix * fused_ai
            w_final = (1.0 - ai_mix) * w_gate + ai_mix * w_ai
        else:
            fused = fused_gate
            w_final = w_gate

        # -------------------------
        # 5) update memory (only for eval)
        # -------------------------
        if not is_training:
            self.prev_z = z_t.detach()
            self.prev_feat_l = lidar_features.detach()
            self.prev_feat_r = radar_features.detach()
            self.prev_feat_i = image_features_128.detach()
        else:
            self.prev_z = None
            self.prev_feat_l = None
            self.prev_feat_r = None
            self.prev_feat_i = None

        # -------------------------
        # 6) save logging
        # -------------------------
        self.last_weights = (w_final[:, 0].detach(), w_final[:, 1].detach(), w_final[:, 2].detach())
        self.last_errors = last_errors
        self.last_z = last_z
        self.last_z_gate = last_z_gate  # ✅ 修复：原来你写成 last_gate 了

        return fused, out_lidar, out_radar, out_image






















































































    def _get_mono_logits(self, lidar_f, radar_f, image_f):
        out_l = self.mono_lidar_classifier(lidar_f)
        out_r = self.mono_radar_classifier(radar_f)
        out_i = self.mono_image_classifier(image_f)
        return out_l, out_r, out_i

    # ---- helpers ----
    def _encode_points(self, points_list, encoder, max_points=4096):
        """
        将可变长度点云列表聚合为 [B, feat_dim] 的特征。

        points_list: list[Tensor]，每个元素形状为 (Ni, C)，Ni 为该样本点数
        encoder:     对单个点做编码的 MLP（例如 self.lidar_net / self.radar_net）
        max_points:  每个样本最多使用多少点（避免特别大的点云太吵 / 太慢）
        """
        batch_feats = []

        # 从 encoder 中自动推断输出维度和 device
        dev = next(encoder.parameters()).device
        feat_dim = None
        # 从后往前找最后一个 Linear，取它的 out_features
        for m in reversed(list(encoder.modules())):
            if isinstance(m, nn.Linear):
                feat_dim = m.out_features
                break
        if feat_dim is None:
            feat_dim = 128  # 兜底

        for pts in points_list:
            # 空点云，直接给一个零向量
            if (
                pts is None
                or pts.numel() == 0
                or (pts.dim() >= 1 and pts.shape[0] == 0)
            ):
                feat = torch.zeros(feat_dim, device=dev)
                batch_feats.append(feat)
                continue

            pts = pts.to(dev)

            # 如果点太多，随机采样一部分点
            if pts.size(0) > max_points:
                idx = torch.randperm(pts.size(0), device=dev)[:max_points]
                pts = pts[idx]  # (max_points, C)

            # 简单归一化：减均值 / 除标准差
            mean = pts.mean(dim=0, keepdim=True)
            std = pts.std(dim=0, keepdim=True) + 1e-6
            pts_norm = (pts - mean) / std  # (N, C)

            # 点级特征
            point_feats = encoder(pts_norm)  # (N, feat_dim)

            # 对该样本的所有点做平均池化 → 一个向量
            feat = point_feats.mean(dim=0)  # (feat_dim,)

            batch_feats.append(feat)

        # 拼回 batch 维度 → (B, feat_dim)
        batch_feats = torch.stack(batch_feats, dim=0)
        return batch_feats
    
    def _images_to_feat(self, images):
        """
        images: [B, 3, T, H, W] -> [B, 512] by mean over T
        若 T==0，则返回全 0 图像特征，避免在空维度上取 mean 产生 NaN。
        """
        B, _, T, H, W = images.shape
        if T == 0:
            dev = images.device
            return torch.zeros(B, 512, device=dev, dtype=images.dtype)

        # [B, 3, T, H, W] -> [B*T, 3, H, W]
        images_bt = images.permute(0, 2, 1, 3, 4).reshape(B * T, 3, H, W)
        image_features_bt = self.visual_net(images_bt)  # [B*T, 512]
        image_features = image_features_bt.reshape(B, T, -1).mean(dim=1)  # [B, 512]
        return image_features


    def _images_to_feat_seq(self, images):
        """
        images: [B, 3, T, H, W] -> [B, T, 512]
        """
        B, _, T, H, W = images.shape
        if T == 0:
            dev = images.device
            return torch.zeros(B, 0, 512, device=dev, dtype=images.dtype)

        images_bt = images.permute(0, 2, 1, 3, 4).reshape(B * T, 3, H, W)  # [B*T,3,H,W]
        feat_bt = self.visual_net(images_bt)                                # [B*T,512]
        feat_seq = feat_bt.reshape(B, T, -1)                                 # [B,T,512]
        return feat_seq