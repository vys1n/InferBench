# InferBench
CPU-only inference benchmarking wrapper for llama.cpp. No model weights included.

## Setup (Arch Linux)
```sh
sudo pacman -S --needed git cmake base-devel python python-pip
 git clone https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF
cmake --build llama.cpp/build --target llama-bench -j2
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdir -p models
```
Download Qwen2.5-0.5B-Instruct GGUF Q4_K_M and optionally Q8_0 from https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF into models/. Use the actual filenames in the following command.
```sh
python benchmark.py --bench ./llama.cpp/build/bin/llama-bench --models models/*gguf --threads 1 2 4 --prompt 128 --tokens 64 --repeats 3
streamlit run dashboard.py
```
Run from the project directory. Start with one model and --threads 1 2 --repeats 1 for a smoke test. Use three or more repeats for final experiments. Keep power mode and background load constant. Record `lscpu`, `free -h`, `git -C llama.cpp rev-parse HEAD` and model filenames.

## Metrics
llama-bench supplies mean throughput, standard deviation and mean phase duration. The wrapper samples process RSS and CPU every 100 ms across the entire invocation, including loading; CPU can exceed 100% on multicore systems. RSS is not total system RAM and sampled peak can underestimate true peak. Prompt and generation tests are separate synthetic workloads, not interactive chat or TTFT. No accuracy or energy measurements are implemented. CSV, raw JSON and metadata are saved in results/. Existing results in that directory are overwritten; use --out for separate experiments.

## Attribution
Inference engine: https://github.com/ggml-org/llama.cpp (MIT). Model: Qwen2.5-0.5B-Instruct-GGUF, check model card for license. The project is a benchmarking orchestration and visualization layer, not a new inference engine.
