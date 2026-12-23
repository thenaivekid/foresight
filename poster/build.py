"""Build poster.html from the chosen layout in variants.py (charts are inlined SVG)."""
import subprocess, sys, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
subprocess.run([sys.executable, "variants.py", "--final", "D2"], check=True)
