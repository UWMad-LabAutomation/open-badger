"""Download the RoboCasa kitchen assets the recorded scenes use, at pinned Hugging Face revisions, into the RoboCasa install.

Same archives and destinations as RoboCasa 1.0.0's download_kitchen_assets.py, without its prompt. The AI-generated
object pack (5.8 GB) is left out: no recorded episode of the evaluated tasks uses it.
"""

import os
import sys
from zipfile import ZipFile

from huggingface_hub import hf_hub_download

ROBOCASA_ASSETS = ("robocasa/robocasa-assets", "1b92c3d02ca4354984fec961357db0bff7b32166")
# Renamed from nvidia/PhysicalAI-Kitchen-Assets; split into per-category archives after this revision (2026-03-07).
LIGHTWHEEL_ASSETS = ("nvidia/PhysicalAI-Robotics-Manipulation-Objects-Kitchen-MJCF", "474f169c579db89828cd99fd167f179b099fd85a")

ARCHIVES = (
    (ROBOCASA_ASSETS, "textures.zip", "models/assets/textures"),
    (ROBOCASA_ASSETS, "generative_textures.zip", "models/assets/generative_textures"),
    (LIGHTWHEEL_ASSETS, "fixtures_lightwheel.zip", "models/assets/fixtures"),
    (ROBOCASA_ASSETS, "objaverse.zip", "models/assets/objects/objaverse"),
    (LIGHTWHEEL_ASSETS, "objects_lightwheel.zip", "models/assets/objects/lightwheel"),
)


def main(package_dir: str) -> None:
    for (repo, revision), filename, folder in ARCHIVES:
        target = os.path.join(package_dir, folder)
        print(f"{repo}@{revision[:10]}/{filename} -> {target}", flush=True)
        path = hf_hub_download(repo_id=repo, repo_type="dataset", filename=filename, revision=revision)
        # RoboCasa extracts each archive into the parent of its folder.
        with ZipFile(path) as archive:
            archive.extractall(os.path.dirname(target))
        os.remove(os.path.realpath(path))
        if not os.path.isdir(target):
            sys.exit(f"{filename} did not produce {target}")


if __name__ == "__main__":
    main(sys.argv[1])
