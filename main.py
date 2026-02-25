from __future__ import annotations

import sys
from pathlib import Path


def _ensure_src_on_path() -> None:
    """
    Ensures <project_root>/src is on sys.path so imports work regardless of where main.py is run from.
    No absolute paths; everything is derived from this file location.
    """
    project_root = Path(__file__).resolve().parent
    src_path = project_root / "src"
    if not src_path.exists():
        raise FileNotFoundError(f"Expected src/ folder at: {src_path}")

    src_str = str(src_path)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)


def main() -> None:
    _ensure_src_on_path()

    # Import after sys.path fix
    from ui_pyqt import launch_app

    launch_app()


if __name__ == "__main__":
    main()
