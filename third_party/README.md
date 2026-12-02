# Document upstream model libraries, versions, licenses, and integration notes.

## Collection backend

`yam-abc-reproduce.lock.json` pins the Apache-2.0 collection fork and its I2RT
submodule. `python3 scripts/collect.py setup` installs the ignored checkout and
its separate environment. The Docker image also checks out those pinned sources
under `/opt/yam-abc-reproduce` and installs the GUI, camera, LeRobot, and deploy
extras into the checkout's isolated `.venv`. See [collection setup](../docs/collection.md).
