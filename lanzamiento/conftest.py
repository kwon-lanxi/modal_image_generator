"""Make deployment-shared modules available to local service tests."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
