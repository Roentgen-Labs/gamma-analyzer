"""Entry point for Streamlit Community Cloud or any server: `streamlit run streamlit_app.py`."""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
runpy.run_path(str(Path(__file__).parent / "src" / "gamma_analyzer" / "app.py"), run_name="__main__")
