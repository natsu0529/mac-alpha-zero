"""Play Othello against a saved checkpoint.

Same as `mac-alpha-zero play othello PATH`; without PATH, that command downloads the
released weights.
"""

import sys

from mac_alpha_zero.cli import main

if __name__ == "__main__":
    main(["play", "othello", *sys.argv[1:]])
