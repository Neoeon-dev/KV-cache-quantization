import subprocess
import sys

repo = "/kaggle/working/kvcache"
subprocess.run(["nvidia-smi", "-L"], check=True)
subprocess.run([
    "git", "clone", "--depth", "1",
    "https://github.com/Neoeon-dev/KV-cache-quantization.git", repo,
], check=True)
subprocess.run([
    sys.executable, "-m", "pip", "install", "-q",
    "transformers>=5.0", "accelerate",
], check=True)
subprocess.run([
    sys.executable, "scripts/run_benchmark.py",
    "--preset", "smoke",
    "--device", "cuda",
    "--dtype", "float16",
    "--fail-fast",
    "--out", "/kaggle/working/results/gpu_smoke_0.5b",
], cwd=repo, check=True)
