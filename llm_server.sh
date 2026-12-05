export HF_HOME=/data/

CUDA_VISIBLE_DEVICES=0 \
python -m sglang.launch_server \
  --model-path openai/gpt-oss-120b \
  --host 127.0.0.1 \
  --port 30000 \
  --reasoning-parser gpt-oss