"""Standalone Stage 1A inference, without importing Isaac Lab or Kit."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source" / "instinct_rl"))
