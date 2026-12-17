"""Dataset progress for terminals and line-by-line notebook launchers."""

import sys

from tqdm import tqdm


class DatasetProgress(tqdm):
    def __init__(self, iterable, desc, *, total=None, enabled=True):
        super().__init__(
            iterable, desc=desc, total=total, unit="clip", disable=not enabled,
            mininterval=0.25 if sys.stderr.isatty() else 3.0, miniters=1,
        )

    @staticmethod
    def status_printer(file):
        if file.isatty():
            return tqdm.status_printer(file)
        # Both the benchmark launcher and the Colab cell read complete lines.
        # Emit the initial 0% before even the first audio header is opened.
        return lambda line: print(line, file=file, flush=True)
