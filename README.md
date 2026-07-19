# Active Inference for Robust Multimodal Fusion

Official implementation of **Reliability-Aware Multimodal Fusion under Sensor Attacks: Gradient Balancing with Active-Inference Precision**.

## Install
```bash
conda create -n ogm python=3.9 && conda activate ogm
pip install torch torchvision numpy pandas opencv-python scikit-image open3d tensorboard
```

## Quick Start
```bash
bash run_retrain_v1.sh
```

## Training
```bash
# Baseline
python main3.py --dataset lantu --data_root /path/to/data --fusion_method gated --batch_size 8 --epochs 50 --lr 1e-4 --modulation none --beta 0.0 --lambda_modal 0.7 --aux_alpha 0.3 --ckpt_path ./ckpt_baseline

# Active Inference only
python main3.py --dataset lantu --data_root /path/to/data --fusion_method gated --batch_size 8 --epochs 50 --lr 1e-4 --beta 0.01 --gamma_lambda 0.0001 --gamma_kl 0.0001 --lambda_modal 0.7 --aux_alpha 0.3 --ckpt_path ./ckpt_ai_only

# Full model (OGM-GE + Active Inference)
python main3.py --dataset lantu --data_root /path/to/data --fusion_method gated --batch_size 8 --epochs 80 --lr 1e-4 --modulation OGM_GE --alpha 0.3 --beta 0.01 --gamma_lambda 0.0001 --gamma_kl 0.0001 --use_ai_infer --ai_mix 0.5 --lambda_modal 0.7 --ckpt_path ./ckpt_full_ours
```

## Evaluation
```bash
python attack_eval.py --clean_root /path/to/clean --data_root /path/to/attack --ckpt_baseline ckpt_baseline/best_model.pth --ckpt_ogm ckpt_ogm/best_model.pth --ckpt_ai ckpt_ai/best_model.pth --ckpt_ours ckpt_full/best_model.pth --attack_target image --compare_algorithms --out_dir ./results
```

## Architecture
- **Image**: ResNet-18 (pretrained) -> 512-d
- **LiDAR**: 4-layer MLP + BN (4->128->256->128)
- **Radar**: 6-layer MLP + BN + Dropout (6->128->256->256->128)
- **Fusion**: Gated logit-level (384->128->3) + softmax
- **Precision**: Per-sample dynamic via softplus(P([f;z]))

## Citation
If you find this useful, please cite our paper.

## License
GPL v3.0. Based on [OGM-GE (CVPR 2022)](https://github.com/GeWu-Lab/OGM-GE_CVPR2022).
