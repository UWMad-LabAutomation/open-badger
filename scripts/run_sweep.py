"""Run the experiments of a sweep config one after another (see ``open_badger.training.sweep_runner``)."""

import sys

from open_badger.training.sweep_runner import main

if __name__ == "__main__":
    sys.exit(main())
