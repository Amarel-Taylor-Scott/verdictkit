"""Enable ``python3 -m backcheck``."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
