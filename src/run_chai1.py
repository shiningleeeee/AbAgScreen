"""Backward-compatible CLI shim -> abagscreen.run_chai1."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from abagscreen.run_chai1 import main
if __name__ == "__main__":
    main()
