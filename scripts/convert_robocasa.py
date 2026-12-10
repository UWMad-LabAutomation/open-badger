"""Convert RoboCasa task datasets into one LeRobot dataset with episode outcomes (see ``open_badger.data.robocasa``)."""

import sys

from open_badger.data.robocasa import main

if __name__ == "__main__":
    sys.exit(main())
