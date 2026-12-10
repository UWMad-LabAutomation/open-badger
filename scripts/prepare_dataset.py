"""Download or open a LeRobot dataset and ensure quantile statistics (see ``open_badger.data.preparation``)."""

import sys

from open_badger.data.preparation import main

if __name__ == "__main__":
    sys.exit(main())
