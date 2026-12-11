import sys
from pathlib import Path

# The data/ scripts are run directly (python data/xxx.py), not as a package,
# so make them importable from the tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
