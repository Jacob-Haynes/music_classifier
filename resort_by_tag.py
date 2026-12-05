"""Shortcut for `python dj.py resort` (kept so the old command still works)."""
import sys

from dj import main

if __name__ == "__main__":
    main(["resort", *sys.argv[1:]])
