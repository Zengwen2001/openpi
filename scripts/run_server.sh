

nsys profile \
  --trace=cuda,nvtx \
  --capture-range=cudaProfilerApi \
  --wait primary \
  --cuda-graph-trace=node \
  python /mnt/public/zengwen/openpi/scripts/serve_policy.py \
    policy:checkpoint \
    --policy.config pi05_libero \
    --policy.dir /mnt/public/zengwen/openpi/pi_models/pi05_libero


nsys profile \
  --trace=cuda,nvtx \
  --capture-range=cudaProfilerApi \
  --wait primary \
  --cuda-graph-trace=node \
  python /mnt/public/zengwen/openpi/scripts/serve_policy.py \
    policy:checkpoint \
    --policy.config pi05_libero \
    --policy.dir /mnt/public/zengwen/openpi/pi_jax/openpi-assets/checkpoints/pi05_libero

nsys profile \
  --trace=cuda,nvtx \
  --capture-range=cudaProfilerApi \
  --cuda-graph-trace=node \
  --wait primary \
  python /mnt/public/zengwen/openpi/scripts/serve_policy.py \
    --backend triton \
    --port 8010 \
    --triton.checkpoint /mnt/public/zengwen/openpi/jax-pkl/converted_checkpoint.pkl \
    policy:checkpoint \
    --policy.config pi05_libero \
    --policy.dir /mnt/public/zengwen/openpi/pi_models/pi05_libero 