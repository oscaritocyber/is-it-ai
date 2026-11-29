"""Local compiler caches and runtime for training."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for variable, directory in [("TORCHINDUCTOR_CACHE_DIR", "cache/inductor"),
                            ("TRITON_CACHE_DIR", "cache/triton"),
                            ("CUDA_CACHE_PATH", "cache/cuda")]:
    path = ROOT / directory
    path.mkdir(parents=True, exist_ok=True)
    os.environ[variable] = str(path)
os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"


def configure(seed):
    import random
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    torch._dynamo.config.suppress_errors = False
    return torch.device("cuda")


def compile_model(model):
    import torch
    return torch.compile(model, backend="inductor", fullgraph=True, dynamic=False,
                         options={"triton.cudagraphs": False})
