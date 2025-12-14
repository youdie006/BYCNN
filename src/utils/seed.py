import os
import random
from typing import Optional

import numpy as np
import torch


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int, base_seed: Optional[int] = None) -> None:
    seed = torch.initial_seed()
    if base_seed is not None:
        seed = base_seed + worker_id
    np.random.seed(seed % (2**32))
    random.seed(seed % (2**32))
