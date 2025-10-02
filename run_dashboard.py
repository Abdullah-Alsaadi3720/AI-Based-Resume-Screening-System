#!/usr/bin/env python3
"""
Integrated Dashboard Launcher
Launch the AI Resume Screening Dashboard with integrated pipeline execution
"""

import sys
import os
from pathlib import Path

# Add the src directory to Python path
current_dir = Path(__file__).parent
src_dir = current_dir / "src"
sys.path.insert(0, str(src_dir))

def main():
    try:
        from gui.dashboard import main as dashboard_main
        print("Launching AI Resume Screening Dashboard...")
        print("Features: Pipeline execution, real-time progress, results visualization")
        print("Ready to analyze resume-job matching with bias assessment!")
        print()
        dashboard_main()
    except ImportError as e:
        print(f"Error importing dashboard: {e}")
        print()
        print("Please install all dependencies first:")
        print("   pip install -r requirements.txt")
        print()
        print("Required packages: sentence-transformers, matplotlib, scikit-learn, fairlearn")
        sys.exit(1)
    except Exception as e:
        print(f"Error running dashboard: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()