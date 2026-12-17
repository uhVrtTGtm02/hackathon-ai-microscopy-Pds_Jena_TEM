"""Reproduce Part A: defocus and astigmatism of the 60 images with P*.

python part_a/run.py --data external/kit/challenges/03-analysis-ground-truth/data --output runs/part_a.csv

The method itself is in src/tem_inverse/part_a. The README in this folder lists its files in reading order.
"""

import sys

from tem_inverse.predict import main

if __name__ == "__main__":
    sys.exit(main(part="a"))
