"""Shortcut for `python dj.py organise` (kept so the old command still works)."""
import sys

from dj import main

if __name__ == "__main__":
    main(["organise", *sys.argv[1:]])
