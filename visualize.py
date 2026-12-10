"""Visualize using the same model and settings as test.py."""
import sys
from test import main

if __name__ == "__main__":
    main(sys.argv[1:] + ["--visualize"])
