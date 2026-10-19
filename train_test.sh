# CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=1 torchrun --nnodes 1 --nproc_per_node 4 --master_port 49935  main.py \
# --cfg [CONFIG_PATH] \
# --data-path [YOUR_DATA_PATH] \
# --output [LOG_PATH] \
# --tag [REMARK_TAG] \
# --repeat \
# --rnum [TARGET_REPEAT_NUM]
# --num_experts NUM \
# --top_k NUM\


# examples:


# export HF_ENDPOINT=https://hf-mirror.com
# CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=1 torchrun --nnodes 1 --nproc_per_node 4 --master_port 49941  main.py \
# --cfg 'configs/swin/swin_csiq.yaml' \
# --data-path '/home/icci402/Tang/DeepSeekMoE/Datasets/CSIQ/CSIQ原始数据/csiq' \
# --output 'Output' \
# --tag 'CSIQ_test' \
# --repeat \
# --rnum 10 \
# --num_experts 8 \
# --top_k 2\

# export HF_ENDPOINT=https://hf-mirror.com
# CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=1 torchrun --nnodes 1 --nproc_per_node 4 --master_port 49941  main_V2.py \
# --cfg 'configs/swin/swin_csiq_v2.yaml' \
# --data-path '/home/icci402/Tang/DeepSeekMoE/Datasets/CSIQ/CSIQ原始数据/csiq' \
# --output 'Output' \
# --tag 'CSIQ_test' \
# --repeat \
# --rnum 10 \
# --num_experts 8 \
# --top_k 2\

# export HF_ENDPOINT=https://hf-mirror.com
# CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=1 torchrun --nnodes 1 --nproc_per_node 4 --master_port 49941  main_V3.py \
# --cfg 'configs/swin/swin_csiq_v3.yaml' \
# --data-path '/home/icci402/Tang/DeepSeekMoE/Datasets/CSIQ/CSIQ原始数据/csiq' \
# --output 'Output' \
# --tag 'CSIQ_test' \
# --repeat \
# --rnum 10 \
# --num_experts 8 \
# --top_k 2\


# export HF_ENDPOINT=https://hf-mirror.com
# CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=1 torchrun --nnodes 1 --nproc_per_node 4 --master_port 49941  COCO_main.py \
# --cfg 'configs/swin/swin_coco.yaml' \
# --data-path '/home/icci402/Tang/DeepSeekMoE/Datasets' \
# --output 'Output' \
# --tag 'COCO_test' \
# --repeat \
# --rnum 10 \
# --num_experts 8 \
# --top_k 2\

# export HF_ENDPOINT=https://hf-mirror.com
# CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=1 torchrun --nnodes 1 --nproc_per_node 4 --master_port 49941  Kadid100K_main.py \
# --cfg 'configs/swin/swin_kadid100K.yaml' \
# --data-path '/home/icci402/Tang/DeepSeekMoE/Datasets/KADID_100K/' \
# --output 'Output' \
# --tag 'kadid100K_test' \
# --repeat \
# --rnum 10 \
# --num_experts 8 \
# --top_k 2\

# export HF_ENDPOINT=https://hf-mirror.com
# CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=1 torchrun --nnodes 1 --nproc_per_node 4 --master_port 49941  rank_main.py \
# --cfg 'configs/swin/swin_rank.yaml' \
# --data-path '/home/icci402/Tang/DeepSeekMoE/Datasets/Phase3_BIQ2021_PIPAL_7_3/' \
# --output 'Output' \
# --tag 'Rank_test' \
# --repeat \
# --rnum 10 \
# --num_experts 8 \
# --top_k 2\


# export HF_ENDPOINT=https://hf-mirror.com
# CUDA_VISIBLE_DEVICES=2,3 OMP_NUM_THREADS=1 torchrun --nnodes 1 --nproc_per_node 2 --master_port 49941  main_V2.py \
# --cfg 'configs/swin/swin_csiq_v2.yaml' \
# --data-path 'Datasets/CSIQ/CSIQ原始数据/csiq' \
# --output 'Output' \
# --tag 'CSIQ_test_Experts' \
# --repeat \
# --rnum 10 \
# --num_experts 4 \ 
# --top_k 2\

# export HF_ENDPOINT=https://hf-mirror.com
# CUDA_VISIBLE_DEVICES=2,3 OMP_NUM_THREADS=1 torchrun --nnodes 1 --nproc_per_node 2 --master_port 49941  main_V2.py \
# --cfg 'configs/swin/swin_live_v2.yaml' \
# --data-path 'Datasets/LIVE/databaserelease2' \
# --output 'Output' \
# --tag 'LIVE_test_Experts' \
# --repeat \
# --rnum 10 \
# --num_experts 4 \
# --top_k 2\

# export HF_ENDPOINT=https://hf-mirror.com
# CUDA_VISIBLE_DEVICES=2,3 OMP_NUM_THREADS=1 torchrun --nnodes 1 --nproc_per_node 2 --master_port 49941  main_V2.py \
# --cfg 'configs/swin/swin_tid2013_v2.yaml' \
# --data-path 'Datasets/TID2013/tid2013' \
# --output 'Output' \
# --tag 'TID2013_test' \
# --repeat \
# --rnum 1 \
# --num_experts 8 \
# --top_k 2\

# export HF_ENDPOINT=https://hf-mirror.com
# CUDA_VISIBLE_DEVICES=2,3 OMP_NUM_THREADS=1 torchrun --nnodes 1 --nproc_per_node 2 --master_port 49941  main_V2.py \
# --cfg 'configs/swin/swin_kadid_v2.yaml' \
# --data-path 'Datasets/kadid10k' \
# --output 'Output' \
# --tag 'KADID10K_test' \
# --repeat \
# --rnum 1 \
# --num_experts 8 \
# --top_k 2\

#export HF_ENDPOINT=https://hf-mirror.com
#CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=1 torchrun --nnodes 1 --nproc_per_node 4 --master_port 49941  main_V2.py \
#--cfg 'configs/swin/swin_live_v2.yaml' \
#--data-path 'Datasets/LIVE/databaserelease2' \
#--output 'Output' \
#--tag 'LIVE_test_Experts' \
#--repeat \
#--rnum 10 \
#--depth 8 \
#--num_experts 4 \
#--top_k 2\
#
#export HF_ENDPOINT=https://hf-mirror.com
#CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=1 torchrun --nnodes 1 --nproc_per_node 4 --master_port 49941  main_V4.py \
#--cfg 'configs/swin/swin_livec_v2.yaml' \
#--data-path 'Datasets/ChallengeDB_release/ChallengeDB_release' \
#--output 'Output' \
#--tag 'LIVEC_test_Experts' \
#--repeat \
#--rnum 10 \
#--depth 8 \
#--num_experts 8 \
#--top_k 2\
#
# export HF_ENDPOINT=https://hf-mirror.com
# CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=1 torchrun --nnodes 1 --nproc_per_node 4 --master_port 49941  main_V4.py \
# --cfg 'configs/swin/swin_koniq_v2.yaml' \
# --data-path 'Datasets/KonIQ-10k' \
# --output 'Output' \
# --tag 'KonIQ_test_Experts' \
# --repeat \
# --rnum 1 \
# --num_experts 8 \
# --depth 8 \
# --top_k 2\
#
#export HF_ENDPOINT=https://hf-mirror.com
#CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=1 torchrun --nnodes 1 --nproc_per_node 4 --master_port 49941  main_V4.py \
#--cfg 'configs/swin/swin_spqa_v2.yaml' \
#--data-path 'Datasets/SPAQ zip' \
#--output 'Output' \
#--tag 'SPAQ_test_Experts' \
#--repeat \
#--rnum 10 \
#--num_experts 8 \
#--depth 8 \
#--top_k 2\



# export HF_ENDPOINT=https://hf-mirror.com
# CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 torchrun --nnodes 1 --nproc_per_node 1 --master_port 49946  main_with_moe_analysis.py \
# --cfg 'configs/swin/swin_kadid_v2.yaml' \
# --data-path 'Datasets/kadid10k' \
# --output 'Output' \
# --moe-analysis \
# --num_experts 8 \
# --resume 'ckpt_epoch_23.pth' \
# --depth 4 \
# --top_k 2\

#  export HF_ENDPOINT=https://hf-mirror.com
#  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 torchrun --nnodes 1 --nproc_per_node 1 --master_port 49946  main_with_moe_analysis_koniq_quality.py \
#  --cfg 'configs/swin/swin_koniq_v2.yaml' \
#  --data-path 'Datasets/KonIQ-10k' \
#  --output 'Output' \
#  --moe-analysis \
#  --num_experts 4 \
#  --moe-analysis \
#  --moe-analysis-target quality \
#  --moe-quality-num-classes 5 \
#  --resume '/home/icci402/Tang/Life-IQA-main/ckpt_epoch_5.pth' \
#  --top_k 2 \
#  --depth 4 \
#  --moe-analysis-save moe_quality_activation_heatmap.png\

# export HF_ENDPOINT=https://hf-mirror.com
# CUDA_VISIBLE_DEVICES=2,3 OMP_NUM_THREADS=1 torchrun --nnodes 1 --nproc_per_node 2 --master_port 49941  main_V2.py \
# --cfg 'configs/swin/swin_tid2013_v2.yaml' \
# --data-path 'Datasets/TID2013/tid2013' \
# --output 'Output' \
# --tag 'TID2013_test' \
# --repeat \
# --rnum 1 \
# --num_experts 8 \
# --top_k 2\

#export HF_ENDPOINT=https://hf-mirror.com
# CUDA_VISIBLE_DEVICES=0,4,5,3 OMP_NUM_THREADS=1 torchrun --nnodes 1 --nproc_per_node 4 --master_port 49941  main_V2.py \
# --cfg 'configs/swin/swin_tid2013_v2.yaml' \
# --data-path '/home/icci402/Tang/Life-IQA-main/Datasets/TID2013/tid2013' \
# --output 'Output' \
# --tag 'TID2013_test_4Experts' \
# --repeat \
# --rnum 10 \
# --depth 4 \
# --num_experts 2 \
# --top_k 2\

# export HF_ENDPOINT=https://hf-mirror.com
# CUDA_VISIBLE_DEVICES=0,4,5,3 OMP_NUM_THREADS=1 torchrun --nnodes 1 --nproc_per_node 4 --master_port 49941  main_V2.py \
# --cfg 'configs/swin/swin_tid2013_v2.yaml' \
# --data-path '/home/icci402/Tang/Life-IQA-main/Datasets/TID2013/tid2013' \
# --output 'Output' \
# --tag 'TID2013_test_4Experts' \
# --repeat \
# --rnum 10 \
# --depth 4 \
# --num_experts 1 \
# --top_k 2\


export HF_ENDPOINT=https://hf-mirror.com
 CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=1 torchrun --nnodes 1 --nproc_per_node 4 --master_port 49941  main_V2.py \
 --cfg 'configs/swin/swin_tid2013_v2.yaml' \
 --data-path '/home/icci402/Tang/Life-IQA-main/Datasets/TID2013/tid2013' \
 --output 'Output' \
 --tag 'TID2013_test_6Experts' \
 --repeat \
 --rnum 10 \
 --depth 4 \
 --num_experts 3 \
 --top_k 2\

# export HF_ENDPOINT=https://hf-mirror.com
#  CUDA_VISIBLE_DEVICES=0,4,5,3 OMP_NUM_THREADS=1 torchrun --nnodes 1 --nproc_per_node 4 --master_port 49941  main_V2.py \
#  --cfg 'configs/swin/swin_tid2013_v2.yaml' \
#  --data-path '/home/icci402/Tang/Life-IQA-main/Datasets/TID2013/tid2013' \
#  --output 'Output' \
#  --tag 'TID2013_test_8Experts' \
#  --repeat \
#  --rnum 10 \
#  --depth 4 \
#  --num_experts 4 \
#  --top_k 2\