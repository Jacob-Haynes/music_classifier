"""Shortcut for `python dj.py tag` (kept so the old command still works)."""
import sys

from dj import main

if __name__ == "__main__":
    main(["tag", *sys.argv[1:]])
