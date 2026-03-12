"""
LUMEN GUI Launcher
Simple script to launch the GUI application
"""

import sys
from pathlib import Path

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

# Check dependencies
try:
    from PyQt5.QtWidgets import QApplication, QMessageBox
    import torch
    import numpy as np
    import pandas as pd
except ImportError as e:
    print(f"Error: Missing required package: {e}")
    print("\nPlease install all requirements:")
    print("pip install -r requirements.txt")
    sys.exit(1)

# Launch GUI
if __name__ == '__main__':
    from gui import main
    main()
