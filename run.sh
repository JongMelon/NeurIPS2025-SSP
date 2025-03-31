export CUDA_VISIBLE_DEVICES=1,2
export OMP_NUM_THREADS=1

TOTAL_NUM_GPUS=2

PORT=$(python -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()')
echo "Using port: $PORT"

data_path="/data/dataset/zhukai/HMDB51"
dataset="HMDB51"


declare -a base_lr_list=("1e-3")

# declare -a tuning_configs=("ffn_adapt" "vpt" "fulltune" "svp")
# declare -a tuning_configs=("ffn_adapt")
declare -a tuning_configs=("ours")

for base_learning_rate in "${base_lr_list[@]}"
do
    for tuning_config in "${tuning_configs[@]}"
    do

        output_dir="/data/ckpt/zhukai/VideoMamba-PEFT/output/output-ViM-$tuning_config-$base_learning_rate-$dataset"
        log_dir="/data/ckpt/zhukai/VideoMamba-PEFT/logs/logs-ViM-$tuning_config-$base_learning_rate-$dataset"
        error_dir="/data/ckpt/zhukai/VideoMamba-PEFT/errors/errors-ViM-$tuning_config-$base_learning_rate-$dataset"

        run_time_log_dir="${log_dir}/run_time_logs-ViM-$tuning_config-$dataset.log"
        mkdir -p $log_dir

        #mkdir -p $error_dir

        python3 -m torch.distributed.run \
            --nproc_per_node=$TOTAL_NUM_GPUS \
            --master_port=$PORT \
            main_video.py \
            --enable_deepspeed \
            --model videomamba_middle \
            --finetune /data/ckpt/zhukai/VideoMamba-Checkpoints/videomamba_m16_k400_mask_ft_f8_res224.pth \
            --data_path $data_path \
            --data_set $dataset \
            --nb_classes 51 \
            --log_dir $log_dir \
            --output_dir $output_dir \
            --batch_size 8 \
            --num_sample 2 \
            --input_size 224 \
            --short_side_size 224 \
            --save_ckpt_freq 100 \
            --num_frames 8 \
            --num_workers 2 \
            --warmup_epochs 5 \
            --tubelet_size 1 \
            --epochs 100 \
            --update_freq 2 \
            --lr $base_learning_rate \
            --layer_decay 0.8 \
            --drop_path 0.4 \
            --opt adamw \
            --opt_betas 0.9 0.999 \
            --weight_decay 0.05 \
            --test_num_segment 4 \
            --test_num_crop 3 \
            --dist_eval \
            --test_best \
            --bf16 \
            --$tuning_config \
            --vpt_num 2 \
            --ours_alloc \
        > "${run_time_log_dir}" 2>&1

        echo "Finished running $tuning_config with lr=$base_learning_rate on $dataset, runtime logs are saved in $run_time_log_dir"

    done
done
