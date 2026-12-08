import os
from pathlib import Path

ARTIFACTS: Path = Path(os.getenv("ARTIFACTS", default=".artifacts"))
HIDDEN_DIM: int = int(os.getenv("DIM", default="32"))
DEVICE: str = os.getenv("DEVICE", default="cpu")