#!/bin/bash
cd ~/projects/Deformable-3D-Gaussians
run() {
  name=$1; scene=$2; iters=$3; shift 3
  nvidia-smi --query-gpu=memory.used --format=csv -l 5 > vram_$name.log &
  LOGGER=$!
  env "$@" python train.py -s data/$scene -m output/$name --eval --is_blender --iterations $iters > train_$name.log 2>&1
  kill $LOGGER
}
run base_jj_full jumpingjacks 40000 SPLATWISE_GATE=0
run base_balls_full bouncingballs 40000 SPLATWISE_GATE=0
run gate_balls_full bouncingballs 40000 SPLATWISE_GATE=1 SPLATWISE_LAMBDA=0.0005
echo done > batch2_done.txt
