"""Encode every critic clip with the frozen V-JEPA 2.1 encoder into the latent cache (see ``open_badger.data.encode_latents``)."""

import sys

from open_badger.data.encode_latents import main

if __name__ == "__main__":
    sys.exit(main())
