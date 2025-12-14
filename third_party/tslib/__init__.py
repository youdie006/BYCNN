# Vendored TSLib package (models/layers/utils).
# Add package root to sys.path to satisfy legacy absolute imports like `from layers...`.
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
