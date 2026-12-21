"""Fetch the pinned public CSV and verify it before installation."""

from urllib.request import urlopen

from .config import DATA, SOURCE, checksum


def verify(path):
    if checksum(path) != SOURCE["sha256"]:
        raise ValueError("Bitext checksum mismatch. Check the source and local file.")


def download(path=DATA):
    if path.exists():
        verify(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    url = "{repository}/resolve/{revision}/{file}".format(**SOURCE)
    temp = path.with_suffix(".csv.tmp")
    try:
        with urlopen(url, timeout=90) as response, temp.open("wb") as out:
            while block := response.read(1024 * 1024):
                out.write(block)
                if out.tell() > 19_202_474:
                    raise ValueError("Unexpected dataset size")
        verify(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    download()
    print("Verified Bitext CSV", SOURCE["sha256"])
