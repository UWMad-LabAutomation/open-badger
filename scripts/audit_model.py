"""Audit trainable parameters, precision, optimizer groups and inputs before a run (see ``open_badger.training.audit``)."""

import sys

from open_badger.training.audit import main

if __name__ == "__main__":
    sys.exit(main())
