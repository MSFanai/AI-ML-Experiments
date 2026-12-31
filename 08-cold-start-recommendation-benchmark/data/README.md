# Local MovieLens cache

Run `& .\.venv\Scripts\python.exe -m src.data` in the experiment directory.
The first run downloads [ml-100k.zip](https://files.grouplens.org/datasets/movielens/ml-100k.zip)
over HTTPS. Later runs validate the cached bytes and records offline.

For manual setup, create `data/raw/` and put the untouched official ZIP at
`data/raw/ml-100k.zip`. Run the same command to verify it. If validation
fails, keep the existing file for diagnosis, move it aside under a different
name within `data/raw/`, then retry. The automatic download uses an atomic
hard link in the same directory, supported on NTFS. Manual placement also
works on filesystems without hard links.

- [Publisher MD5](https://files.grouplens.org/datasets/movielens/ml-100k.zip.md5)
  for accidental corruption is `0e33842e24a9c977be4e0107933c0723`.
- SHA-256 observed on the verified official ZIP and pinned locally is
  `50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229`.

The loader allows three attempts with a 30-second socket timeout, rejects
redirects and caps the archive at 8 MiB. It opens only `ml-100k/u.data`
(tab-separated ratings, 4 MiB cap) and `ml-100k/u.item` (Latin-1, pipes,
19 flags, 512 KiB cap). No extraction, scripts or demographic data are needed.

Use this [GroupLens, University of Minnesota dataset](https://grouplens.org/datasets/movielens/100k/)
for noncommercial research under the [original terms](https://files.grouplens.org/datasets/movielens/ml-100k/README).
Keep all data local. Redistribution requires separate permission. Acknowledge
F. Maxwell Harper and Joseph A. Konstan (2015),
[The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872).
