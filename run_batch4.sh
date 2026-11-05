#!/bin/bash
cd ~/projects/Deformable-3D-Gaussians
run() { name=$1; scene=$2; shift 2; env "$@" python train.py -s data/$scene -m output/$name --eval --is_blender --iterations 40000 > train_$name.log 2>&1; }
run gate_trex trex SPLATWISE_GATE=1 SPLATWISE_LAMBDA=0.0005
python viz_gate.py -m output/gate_trex > viz_trex.txt 2>&1
run base_trex trex SPLATWISE_GATE=0
python static_check.py -m output/base_trex > static_trex.txt 2>&1
for n in gate_trex base_trex; do python render.py -m output/$n --mode render --skip_train > r_$n.txt 2>&1; python metrics.py -m output/$n > m_$n.txt 2>&1; done
SPLATWISE_SKIP=0.02 python render.py -m output/gate_trex --mode render --skip_train > r_gate_trex_skip.txt 2>&1
SPLATWISE_SKIP=0.02 python metrics.py -m output/gate_trex > m_gate_trex_skip.txt 2>&1
echo done > batch4_done.txt
