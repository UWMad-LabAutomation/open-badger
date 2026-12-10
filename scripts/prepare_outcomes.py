"""Write meta/episode_outcomes.json from a simulator results file (see ``open_badger.data.outcomes``)."""

import sys

from open_badger.data.outcomes import main

if __name__ == "__main__":
    sys.exit(main())
