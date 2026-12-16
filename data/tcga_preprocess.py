"""Build the four TCGA cohorts from the project's prepared source matrices.

Usage: ``python data/tcga_preprocess.py [--sd-threshold 3.5]``.
"""

from __future__ import annotations

if __package__:
    from .TCGA.build_tcga_pan_cancer import main
else:
    from TCGA.build_tcga_pan_cancer import main


if __name__ == "__main__":
    main()
