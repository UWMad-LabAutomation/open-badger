"""Stage data, submit and follow SageMaker training jobs (see ``open_badger.launch.jobs``)."""

import sys

from open_badger.launch.jobs import main

if __name__ == "__main__":
    sys.exit(main())
