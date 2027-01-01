# Live run on small free models

Three open models on one computer, served by [llama.cpp](https://github.com/ggml-org/llama.cpp). Any server that speaks the OpenAI format works, Ollama included.

| Name | Model | File |
| --- | --- | --- |
| big | Qwen3 4B | [Qwen/Qwen3-4B-GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF), Q4_K_M |
| small | Qwen2.5 1.5B | [Qwen/Qwen2.5-1.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF), q4_k_m |
| tiny | Qwen2.5 0.5B | [Qwen/Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF), q4_k_m |

```sh
llama-server -m qwen3-4b.gguf   --alias big   --port 9001 -c 4096 -np 1 --jinja --reasoning-budget 0
llama-server -m qwen2.5-1.5b.gguf --alias small --port 9002 -c 4096 -np 1
llama-server -m qwen2.5-0.5b.gguf --alias tiny  --port 9003 -c 4096 -np 1

docker compose up --build -d          # dashboard on http://localhost:3000/d/switching
python -m live.shop "stolen card alerts" --until switched
```

On Linux, add `--host 0.0.0.0` to each `llama-server` so the containers can reach it. That also opens it to your network, so only do it behind a firewall.

To see it switch back, stop the small model and start the tiny one in its place, as `--alias small --port 9002`. Nothing tells the gateway. Then send more requests:

```sh
python -m live.shop "stolen card alerts" --seed 2 --until trial
```
