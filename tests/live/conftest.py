import sys
from pathlib import Path

# The tests are imported by file (importmode=importlib), so their helper module isn't found
# unless its folder is on the path.
sys.path.insert(0, str(Path(__file__).parent))
