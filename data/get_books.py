"""
Download about 4.6 MB of public-domain novels for the third scaling corpus (advanced 1):
    python data/get_books.py          -> data_books/*.txt   (not committed; about 4.6 MB)

The texts are Project Gutenberg books as packaged by the Natural Language Toolkit (NLTK) project, fetched from its
GitHub repository (github.com/nltk/nltk_data) and checked against a fixed SHA-256 fingerprint.
"""
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.zip"
SHA256 = "2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611"
BOOKS = ["austen-emma", "austen-persuasion", "austen-sense", "carroll-alice", "chesterton-ball", "chesterton-brown",
         "chesterton-thursday", "melville-moby_dick"]
OUT = Path(__file__).resolve().parent.parent / "data_books"


def main() -> None:
    if all((OUT / f"{b}.txt").exists() for b in BOOKS):
        print(f"already there: {OUT}")
        return
    print(f"downloading {URL} ...")
    raw = urllib.request.urlopen(URL, timeout=120).read()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        sys.exit("the download does not match the expected fingerprint; not using it")
    OUT.mkdir(exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for b in BOOKS:
            (OUT / f"{b}.txt").write_bytes(z.read(f"gutenberg/{b}.txt"))
    print(f"wrote {len(BOOKS)} books, {sum((OUT / f'{b}.txt').stat().st_size for b in BOOKS) / 1e6:.1f} MB -> {OUT}")


if __name__ == "__main__":
    main()
