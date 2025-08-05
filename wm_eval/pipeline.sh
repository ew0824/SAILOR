#!/bin/bash
# Quick batch for remaining checkpoints (5 episodes each)
set -e
export PYTHONPATH=$PYTHONPATH:$(pwd)/..

echo "🚀 Quick batch processing remaining checkpoints (5 episodes each)..."

# Remaining checkpoints to process
# declare -a checkpoints=(
#     "384/384_r0_latest_residual_checkpoint.pt:384/r0"
#     "384/384_r1_latest_residual_checkpoint.pt:384/r1" 
#     "384/384_r2_latest_residual_checkpoint.pt:384/r2"
#     "768/768_r0_latest_residual_checkpoint.pt:768/r0"
#     "768/768_r1_latest_residual_checkpoint.pt:768/r1"
#     "768/768_r2_latest_residual_checkpoint.pt:768/r2"
# )

declare -a checkpoints=(
    "512/residual_checkpoint_round_0.pt:512/r0"
    "512/residual_checkpoint_round_10.pt:512/r1"
    "512/residual_checkpoint_round_20.pt:512/r2",
    "512/residual_checkpoint_round_30.pt:512/r3",
    "512/residual_checkpoint_round_40.pt:512/r4",
    "512/residual_checkpoint_round_50.pt:512/r5",
    "512/residual_checkpoint_round_60.pt:512/r6",
    "512/residual_checkpoint_round_70.pt:512/r7",
    "512/residual_checkpoint_round_80.pt:512/r8",
    "512/residual_checkpoint_round_90.pt:512/r9",
    "1024/residual_checkpoint_round_0.pt:1024/r0",
    "1024/residual_checkpoint_round_10.pt:1024/r1",
    "1024/residual_checkpoint_round_20.pt:1024/r2",
    "1024/residual_checkpoint_round_30.pt:1024/r3",
    "1024/residual_checkpoint_round_40.pt:1024/r4",
    "1024/residual_checkpoint_round_50.pt:1024/r5",
    "1024/residual_checkpoint_round_60.pt:1024/r6",
    "1024/residual_checkpoint_round_70.pt:1024/r7",
    "1024/residual_checkpoint_round_80.pt:1024/r8",
    "1024/residual_checkpoint_round_86.pt:1024/r9",
)

for checkpoint_info in "${checkpoints[@]}"; do
    IFS=':' read -r checkpoint_path result_dir <<< "$checkpoint_info"
    network_size=$(echo $result_dir | cut -d'/' -f1)
    run_id=$(echo $result_dir | cut -d'/' -f2)
    
    echo "🔧 Processing ${network_size}_${run_id}..."
    rm -rf eval/results/${result_dir} && mkdir -p eval/results/${result_dir}
    
    # Reconstruct (5 episodes)
    python reconstruct_video.py \
        --checkpoint checkpoints/${checkpoint_path} \
        --episodes episodes/can_episodes_50.pkl \
        --output_dir results/${result_dir} \
        --max_episodes 5 \
        --device cuda:0 \
        --image_size 64 \
        --state_dim 9
    
    # Evaluate quality
    python eval_video_quality.py \
        --eval_dir results/${result_dir} \
        --output results/${result_dir}/quality_metrics.json
    
    echo "✅ ${network_size}_${run_id} done!"
done

echo "🎉 All remaining checkpoints processed!" 