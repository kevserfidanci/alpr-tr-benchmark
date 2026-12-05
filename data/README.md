# Test data

## Videos (not redistributed)

The four test clips are excerpts of public YouTube videos (see `videos.csv` for URLs and
channels). They are not included because of the uploaders' copyright. To reproduce:

1. Obtain the clips and save them as `videos/V1.mp4` … `videos/V4.mp4`.
2. Run `python scripts/verify_videos.py`. Resolution and frame count must match
   `videos.csv`; the SHA-256 column identifies the exact files used in the paper.

`clip_start` / `clip_end` are empty: the clip boundaries in the source videos were not recorded.

## Ground truth and OCR logs (not public)

Licence plates are personal data under the Turkish Personal Data Protection Law (KVKK),
so the plate lists and the per-reading OCR logs (`reads.csv`) are **not** part of the public repository. They are deposited as a
restricted-access file in the Zenodo record and are shared with researchers on request
for reproduction purposes.

Place the files as `data/ground_truth/V1.txt` … `V4.txt`: one plate per line, Turkish
format (e.g. `XX ABC 123`), `#` starts a comment. The scoring scripts compare exact
normalised strings (A–Z, 0–9). No plate is shown in the paper or in this repository.
