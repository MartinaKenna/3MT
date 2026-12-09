# Dataset provenance

Dataset: WILDTRACK, EPFL CVLAB.
Official page: https://www.epfl.ch/labs/cvlab/data/data-wildtrack/
Official archive, retrieved over HTTPS:
https://documents.epfl.ch/groups/c/cv/cvlab-unit/www/data/Wildtrack/Wildtrack_dataset_full.zip

Retrieved on September 17, 2026, using partial HTTP requests and zipfile CRC
verification, without downloading the entire approximately 6.8 GB archive.

## Original files

- `Wildtrack_dataset/annotations_positions/00000000.json`: 49,547 bytes.
  SHA-256: `0886efdd049eb03ab7f2f51f43f583ada15480f9156615ea92a7b8a015cacc93`.
- `Wildtrack_dataset/Image_subsets/C1/00000000.png`: 2,900,268 bytes.
- `Wildtrack_dataset/Image_subsets/C2/00000000.png`: 2,629,234 bytes.

These are unmodified original files, not synthetic fixtures. Both PNG images
are 1920 x 1080. Bounding boxes are drawn as SVG overlays; source pixels and
annotation coordinates remain unchanged.

This project does not grant a new license for WILDTRACK data. Refer to the
original distributor's terms, including for visualizations embedding the images.

Publication: T. Chavdarova et al., *WILDTRACK: A Multi-Camera HD Dataset for
Dense Unscripted Pedestrian Detection*, CVPR 2018, pp. 5030-5039.
DOI: 10.1109/CVPR.2018.00528.
