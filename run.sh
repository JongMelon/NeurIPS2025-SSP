export CUDA_VISIBLE_DEVICES=2,4
export OMP_NUM_THREADS=1

TOTAL_NUM_GPUS=2

PORT=$(python -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()')
echo "Using port: $PORT"

declare -a datasets=("Breakfast")

declare -A dataset_classes
dataset_classes["diving48"]=48
dataset_classes["HMDB51"]=51
dataset_classes["UCF101"]=101
dataset_classes["ssv2"]=174
dataset_classes["Breakfast"]=10

declare -A dataset_num_frames
dataset_num_frames["HMDB51"]=8
dataset_num_frames["UCF101"]=8
dataset_num_frames["ssv2"]=8
dataset_num_frames["diving48"]=16
dataset_num_frames["Breakfast"]=32

declare -a base_lr_list=("1e-3")

# declare -a tuning_configs=("ffn_adapt" "vpt" "fulltune" "svp")
# declare -a tuning_configs=("ffn_adapt")
declare -a tuning_configs=("ffn_adapt" "vpt" "svp" "st_adapter")


for dataset in "${datasets[@]}"
do

    nb_classes=${dataset_classes[$dataset]}
    data_path="/data/dataset/zhukai/$dataset"

    num_frames=${dataset_num_frames[$dataset]}

    real_dataset=$dataset
    if [[ $dataset == "Breakfast" ]]; then
        real_dataset="Kinetics_sparse"
    fi

    echo "Training on dataset: $dataset, Number of classes: $nb_classes"

    for base_learning_rate in "${base_lr_list[@]}"
    do
        for tuning_config in "${tuning_configs[@]}"
        do

            output_dir="/data/ckpt/zhukai/VideoMamba-PEFT/output/$dataset/output-ViM-$tuning_config-$base_learning_rate"
            log_dir="/data/ckpt/zhukai/VideoMamba-PEFT/logs/$dataset/logs-ViM-$tuning_config-$base_learning_rate"
            #error_dir="/data/ckpt/zhukai/VideoMamba-PEFT/errors/errors-ViM-$tuning_config-$base_learning_rate-$dataset"

            run_time_log_dir="${log_dir}/run_time_logs-ViM-$tuning_config-$dataset.log"
            mkdir -p $log_dir

            #mkdir -p $error_dir

            finetune_path="/data/ckpt/zhukai/VideoMamba-Checkpoints/videomamba_m16_k400_mask_ft_f${num_frames}_res224.pth"

            python3 -m torch.distributed.run \
                --nproc_per_node=$TOTAL_NUM_GPUS \
                --master_port=$PORT \
                main_video.py \
                --enable_deepspeed \
                --model videomamba_middle \
                --finetune $finetune_path \
                --data_path $data_path \
                --data_set $real_dataset \
                --nb_classes $nb_classes \
                --log_dir $log_dir \
                --output_dir $output_dir \
                --batch_size 2 \
                --num_sample 2 \
                --input_size 224 \
                --short_side_size 224 \
                --save_ckpt_freq 100 \
                --num_frames $num_frames \
                --num_workers 2 \
                --warmup_epochs 10 \
                --tubelet_size 1 \
                --epochs 20 \
                --update_freq 16 \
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
                --ours_num 3 \
                --vpt_num 80 \
            > "${run_time_log_dir}" 2>&1

            echo "Finished running $tuning_config with lr=$base_learning_rate on $dataset, runtime logs are saved in $run_time_log_dir"

        done
    done

    echo "Completed all configurations for dataset: $dataset"
    echo "-----------------------------------------------------"
done

echo "All training tasks completed!"
