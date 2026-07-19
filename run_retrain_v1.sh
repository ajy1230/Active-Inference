#!/bin/bash
cd /home/datacenter/an/Active-Inference
source /home/datacenter/miniconda/etc/profile.d/conda.sh
conda activate ogm

C="--dataset lantu --data_root /home/datacenter/an/processed_lantu --fusion_method gated --batch_size 8 --lr 1e-4 --lr_decay_step 10 --lr_decay_ratio 0.8 --num_workers 4"
L="--lambda_modal 0.7 --radar_boost 1.0 --aux_alpha 0.3 --radar_contrastive_weight 0.1"
# v1 best params: beta=0.01, gamma_kl=1e-4, gamma_lambda=1e-4, alpha_e=0.1, alpha_rho=0.1
FREE="--beta 0.01 --gamma_lambda 0.0001 --gamma_kl 0.0001"
MOD="--modulation OGM_GE --alpha 0.3 --modulation_starts 0 --modulation_ends 50"

echo "===== RETRAIN v1 (beta=0.01) START: $(date) ====="

echo "[1/3] OGM-GE+FreeE..."
CUDA_VISIBLE_DEVICES=0 python -u main3.py $C --epochs 50 $MOD $FREE $L --ckpt_path ./ckpt_lantu_ab2_ogmge_freeE_S2_50ep --logdir runs_tmp 2>&1 | tee ckpt_lantu_ab2_ogmge_freeE_S2_50ep/train.log
echo "[1/3] DONE: $(date)"

echo "[2/3] AI only..."
CUDA_VISIBLE_DEVICES=0 python -u main3.py $C --epochs 50 --modulation none --alpha 0.0 $FREE $L --ckpt_path ./ckpt_lantu_ab3_ai_only_S2_50ep --logdir runs_tmp 2>&1 | tee ckpt_lantu_ab3_ai_only_S2_50ep/train.log
echo "[2/3] DONE: $(date)"

echo "[3/3] Full Ours..."
CUDA_VISIBLE_DEVICES=0 python -u main3.py $C --epochs 80 $MOD $FREE $L --use_ai_infer --ai_mix 0.5 --ai_ema 0.5 --w_min 0.02 --temp 3.0 --ckpt_path ./ckpt_lantu_ab4_full_ours_S2_80ep --logdir runs_tmp 2>&1 | tee ckpt_lantu_ab4_full_ours_S2_80ep/train.log
echo "[3/3] DONE: $(date)"

echo "===== TRAINING DONE ====="

BEST_BSL=$(ls -t ckpt_lantu_baseline_S2_50ep/best_model_*_beta_0.0_*_acc_*.pth 2>/dev/null | head -1)
BEST_AB2=$(ls -t ckpt_lantu_ab2_ogmge_freeE_S2_50ep/best_model_*_acc_*.pth 2>/dev/null | head -1)
BEST_AB3=$(ls -t ckpt_lantu_ab3_ai_only_S2_50ep/best_model_*_acc_*.pth 2>/dev/null | head -1)
BEST_AB4=$(ls -t ckpt_lantu_ab4_full_ours_S2_80ep/best_model_*_acc_*.pth 2>/dev/null | head -1)
BEST_MD=$(ls -t ckpt_lantu_baseline_moddrop0.3_50ep/best_model_*_acc_*.pth 2>/dev/null | head -1)

for ckpt in "$BEST_BSL" "$BEST_AB2" "$BEST_AB3" "$BEST_AB4" "$BEST_MD"; do
    [ ! -f "$ckpt" ] && echo "ERROR: $ckpt missing!" && exit 1
done

CKPT="--ckpt_baseline $BEST_BSL --ckpt_ogm $BEST_AB2 --ckpt_ai $BEST_AB3 --ckpt_ours $BEST_AB4 --ckpt_md $BEST_MD"
EVAL="--clean_root /home/datacenter/an/processed_lantu --batch_size 1 --num_workers 0 --fps 1 --compare_algorithms"
AI="--use_ai_infer --ai_mix 0.9 --dis_w 15.0 --jump_w 2.0 --dis_tau 0.15 --ent_w 3.0 --temp 0.2 --w_min 0.05"

# Run eval for all 3 attack lengths
for LEN in 1 3 5; do
    echo "===== EVAL LEN=$LEN START: $(date) ====="
    mkdir -p attack_results/clean_test_len${LEN} attack_results/image_disagree${LEN} attack_results/lidar_disagree${LEN} attack_results/radar_disagree${LEN}

    echo "--- Clean len=$LEN ---"
    CUDA_VISIBLE_DEVICES=0 python -u attack_eval.py $EVAL --data_root /home/datacenter/an/processed_lantu $CKPT --attack_every 0 --out_dir ./attack_results/clean_test_len${LEN} --tag clean_test_len${LEN} 2>&1 | tee ./attack_results/clean_test_len${LEN}/console.log
    echo "Clean len=$LEN DONE: $(date)"

    echo "--- Image len=$LEN ---"
    CUDA_VISIBLE_DEVICES=0 python -u attack_eval.py $EVAL --data_root /home/datacenter/an/attack_images $CKPT --attack_target image --attack_list_csv ./pairs_out_len${LEN}/pairs_image_50.csv --tag image_disagree --save_mono_details --save_per_frame --strict_attack --out_dir ./attack_results/image_disagree${LEN} $AI 2>&1 | tee ./attack_results/image_disagree${LEN}/console.log
    echo "Image len=$LEN DONE: $(date)"

    echo "--- LiDAR len=$LEN ---"
    CUDA_VISIBLE_DEVICES=0 python -u attack_eval.py $EVAL --data_root /home/datacenter/an/attack_lidar $CKPT --attack_target lidar --attack_list_csv ./pairs_out_len${LEN}/pairs_lidar_50.csv --tag lidar_disagree --save_mono_details --save_per_frame --strict_attack --out_dir ./attack_results/lidar_disagree${LEN} $AI 2>&1 | tee ./attack_results/lidar_disagree${LEN}/console.log
    echo "LiDAR len=$LEN DONE: $(date)"

    echo "--- Radar len=$LEN ---"
    CUDA_VISIBLE_DEVICES=0 python -u attack_eval.py $EVAL --data_root /home/datacenter/an/attack_radar $CKPT --attack_target radar --attack_list_csv ./pairs_out_len${LEN}/pairs_radar_50.csv --tag radar_disagree --save_mono_details --save_per_frame --strict_attack --out_dir ./attack_results/radar_disagree${LEN} $AI 2>&1 | tee ./attack_results/radar_disagree${LEN}/console.log
    echo "Radar len=$LEN DONE: $(date)"

    echo "===== EVAL LEN=$LEN DONE: $(date) ====="
done

echo "===== ALL DONE: $(date) ====="
