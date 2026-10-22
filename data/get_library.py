"""
Download the LIBRARY: 26 more public-domain novels for the flagship (advanced 9), about 29 MB, 7 times the eight novels.
    python data/get_library.py        -> data_library/*.txt   (not committed)

Each book is a Project Gutenberg text as mirrored on GitHub by the GITenberg project (github.com/GITenberg), checked
against a fixed SHA-256 fingerprint, with Project Gutenberg's header and licence footer removed. Books already among
the eight novels (Persuasion, Sense and Sensibility) are left out, so no held-out paragraph can appear in training.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

BOOKS = [  # (GITenberg repository, SHA-256 of the downloaded file)
    ("A-Tale-of-Two-Cities_98", "e4733dca6c496f6b21f38ef270bbdb88a2243a57690494f3ba84fb3fd8708a12"),
    ("Anna-Karenina_1399", "1886bafcba5ff19dbdeb12290b2abacbe7ea8d55db6a9def72e118ddc50612dd"),
    ("Bleak-House_1023", "51c12bd20b0c8efbe08578b4966adb9ece1805f2ff8d96e6b02c4562a4797449"),
    ("David-Copperfield_766", "c43537db85ec5df721765a9516d951aec99920b0cf1abcf1eb0a790191ccbc11"),
    ("Dracula_345", "c802711470ddb2aaca81432fc101ed29c154e7c3d32df4172478695c33f68eae"),
    ("Frankenstein_84", "63905aed2ed77e597845305ff6730cb4d01851d5f321ce1904d4691685f70514"),
    ("Great-Expectations_1400", "64cd8797f6439d21be03154b8e3e97c4fe8c0df6f032a98871a5554c0621c500"),
    ("Heart-of-Darkness_219", "260565338cdc2493f4489dd525511c2fea0a3670c310abc62601fb8e90068018"),
    ("Jane-Eyre_1260", "bc74b04ec70c9283323f5043f3305c4b08e70650a96ca5a9e1c5e5c5b4c0aa9a"),
    ("Little-Women_514", "b20d98130841548c2137476e18fb1fe3bc7d666202985cafa09b5e02e54f7d7f"),
    ("Mansfield-Park_141", "f119e47af0a5d4f8ec9df400e4a52ba1299d2e8113de57d632c44a2ac84ce7a0"),
    ("Middlemarch_145", "f499b77eb0e4e34edc3bae6b968e3241c8327384631bd26e8eec76b726915a7d"),
    ("Northanger-Abbey_121", "64d01d2b7fcf2fb2ce095e857ec2adb0867ee1b25df2fbe1e3a6aa9b6e244c68"),
    ("Oliver-Twist_730", "439543573a12e30e9bc1472ca8d2754a0bc20d06cc529a0f3efb148816792a0d"),
    ("Pride-and-Prejudice_1342", "441e778a4297bfc944dc254810e8ded3134cfb0e36d73eef6bb312b4ffd74d6a"),
    ("Silas-Marner_550", "46b39559666acdce85bfbea4d98df3b3db0e044bcbacd22f4a55ba86be76a189"),
    ("The-Adventures-of-Sherlock-Holmes_1661", "2a0ce5568625a304f54fbb6bfdeeadf527a1437254b5f0e06b5a9e233d4784a2"),
    ("The-Count-of-Monte-Cristo_1184", "5ece5c0e4543ece87b9a8bfd7bc84ca99b743b578fe49c8f278555a02dfabea0"),
    ("The-Hound-of-the-Baskervilles_2852", "f128d1476b176d1273da92aa0394dc55ad605995a914c83c3464a52f226f3b46"),
    ("The-Mill-on-the-Floss_6688", "42910b7d6a7f6ca7f1342d5327601f810b3c190f47515f49537afd2c807b32a5"),
    ("The-Picture-of-Dorian-Gray_174", "0c9a2cbf188ca6534c60381b764ac37bf4594b16971aea5cc8263e83b9ce9a05"),
    ("The-Scarlet-Letter_33", "2341afcae7b06db1c80549fd700ddf10e8af12ca8e774c4747840a9ab8e81a14"),
    ("Treasure-Island_120", "6c37a18a886b4c12eaf4e5ff301813186616c7ee899c268db94eddd433027da7"),
    ("Vanity-Fair_599", "f87d4d8827cae32ddd94bea0558baaf48af26885a35777b5cb88c7aecf1297a9"),
    ("War-and-Peace_2600", "31b5d23be25fe9ad27eca1e78f9f449ae2e17adf07ce62238a79425c53a96646"),
    ("Wuthering-Heights_768", "2ff1cd2fa12ecff82da679e889ca7645e132e7bcfd55768ea42a955abe12c1e1"),
]
OUT = Path(__file__).resolve().parent.parent / "data_library"


def strip(text: str) -> str:
    """Keep only the book: between the '*** START OF' line and the '*** END OF' line."""
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if "START OF" in l and l.lstrip().startswith("***"))
    end = next(i for i, l in enumerate(lines) if ("END OF" in l and l.lstrip().startswith("***")) or l.startswith("End of the Project Gutenberg")
               or l.startswith("End of Project Gutenberg"))
    return "\n".join(lines[start + 1:end]).strip() + "\n"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for repo, sha in BOOKS:
        out = OUT / f"{repo}.txt"
        if out.exists():
            continue
        book_id = repo.rsplit("_", 1)[1]
        url = f"https://raw.githubusercontent.com/GITenberg/{repo}/master/{book_id}.txt"
        raw = urllib.request.urlopen(url, timeout=120).read()
        if hashlib.sha256(raw).hexdigest() != sha:
            sys.exit(f"{repo}: the download does not match the expected fingerprint; not using it")
        out.write_text(strip(raw.decode("utf-8", errors="replace")))
        print(f"  {repo}  {out.stat().st_size / 1e6:.1f} MB")
    total = sum(f.stat().st_size for f in OUT.glob("*.txt"))
    print(f"{len(BOOKS)} books, {total / 1e6:.1f} MB -> {OUT}")


if __name__ == "__main__":
    main()
