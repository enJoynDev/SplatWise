#!/bin/bash
cd ~/projects/Deformable-3D-Gaussians
run() {
  name=$1; scene=$2; shift 2
  env "$@" python train.py -s data/$scene -m output/$name --eval --is_blender --iterations 40000 > train_$name.log 2>&1
}
for s in hook standup; do
  run base_$s $s SPLATWISE_GATE=0
  run gate_$s $s SPLATWISE_GATE=1 SPLATWISE_LAMBDA=0.0005
  python viz_gate.py -m output/gate_$s > viz_$s.txt 2>&1
  python render.py -m output/gate_$s --mode render --skip_train > r_gate_$s.txt 2>&1
  python metrics.py -m output/gate_$s > m_gate_$s.txt 2>&1
  SPLATWISE_SKIP=0.02 python render.py -m output/gate_$s --mode render --skip_train > r_gate_${s}_skip.txt 2>&1
  SPLATWISE_SKIP=0.02 python metrics.py -m output/gate_$s > m_gate_${s}_skip.txt 2>&1
  python render.py -m output/base_$s --mode render --skip_train > r_base_$s.txt 2>&1
  python metrics.py -m output/base_$s > m_base_$s.txt 2>&1
done
echo done > batch3_done.txt
