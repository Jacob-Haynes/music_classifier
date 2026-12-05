"""Shortcut for `python dj.py repair` (kept so the old command still works)."""
import sys

from dj import main

if __name__ == "__main__":
    main(["repair", *sys.argv[1:]])
