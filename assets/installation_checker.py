import os
from pathlib import Path


class InstallationError(Exception):
    def __init__(self, message="InstallationError"):
        self.message = message
        super().__init__(self.message)


def check_installation(directory=None):
    target_dir = os.getcwd() if directory is None else os.fspath(directory)
    if os.name != "nt":
        return

    parts_lower = {part.lower() for part in Path(target_dir).parts}
    if any("onedrive" in part for part in parts_lower):
        raise InstallationError(
            "Installation Error: The current working directory is located in OneDrive. "
            "Please move Redpanda-VC to a local folder outside OneDrive."
        )
    if " " in target_dir:
        raise InstallationError(
            "Installation Error: The current working directory contains spaces. "
            "Please move Redpanda-VC to a folder without spaces in its path."
        )
    try:
        target_dir.encode("ascii")
    except UnicodeEncodeError:
        raise InstallationError(
            "Installation Error: The current working directory contains non-ASCII characters. "
            "Please move Redpanda-VC to a folder with only ASCII characters in its path."
        )
