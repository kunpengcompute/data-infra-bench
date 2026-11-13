#!/usr/bin/env python3
"""Launch one of the seven active business pipelines using the shared typical configuration."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runner.primary_launch import main

if __name__ == "__main__":
    raise SystemExit(main())
