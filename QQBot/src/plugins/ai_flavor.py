"""Compatibility import for the shared reply filter."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from shared.ai_flavor import HARD_PATTERNS, find_ai_flavor, has_ai_flavor, filter_reply
