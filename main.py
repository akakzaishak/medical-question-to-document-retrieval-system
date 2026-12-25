import subprocess
import sys
from pathlib import Path


def main():
    """Launch the MedIR Streamlit application."""

    project_root = Path(__file__).resolve().parent
    app_path = project_root / "app" / "streamlit_app.py"

    if not app_path.exists():
        raise FileNotFoundError(
            f"Streamlit application not found: {app_path}"
        )

    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
    ]

    subprocess.run(command, cwd=project_root, check=True)


if __name__ == "__main__":
    main()
