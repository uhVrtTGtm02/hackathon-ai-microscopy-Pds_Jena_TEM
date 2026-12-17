"""Predict all 92 cases and write predictions.csv."""

import sys

from tem_inverse.predict import main

if __name__ == "__main__":
    sys.exit(main(part="all"))
