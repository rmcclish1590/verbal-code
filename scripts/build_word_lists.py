#!/usr/bin/env python3
"""Build verbal_code/common_words.txt and names_in_s.txt from SCOWL.

    apt-get download scowl && dpkg -x scowl_*.deb /tmp/scowl
    python3 scripts/build_word_lists.py /tmp/scowl/usr/share/dict/scowl

common_words.txt: SCOWL's sizes 10 to 35 (common English with its inflected
forms), lowercase, three letters or more. Names are left out on purpose:
"Caitlin" may have to become "Kaitlyn".
names_in_s.txt: names and capitalised words that end in "s", up to size 50,
so "James" isn't taken for the plural of a name that sounds like "Jame".
Licence: verbal_code/WORD_LISTS_LICENSE.
"""

import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "verbal_code"


def read(root: Path, kinds: tuple[str, ...], largest: int) -> set[str]:
    words: set[str] = set()
    for region in ("english", "american"):
        for kind in kinds:
            for path in root.glob(f"{region}-{kind}.*"):
                if int(path.suffix[1:]) <= largest:
                    words.update(path.read_text("latin-1").split())
    return {w for w in words if w.isascii() and w.isalpha() and len(w) >= 3}


def main() -> None:
    root = Path(sys.argv[1])
    common = {w for w in read(root, ("words",), 35) if w.islower()}
    names = {w.lower() for w in read(root, ("upper", "proper-names"), 50)
             if w.endswith("s")} - common
    for name, words in (("common_words.txt", common), ("names_in_s.txt", names)):
        (OUT / name).write_text("\n".join(sorted(words)) + "\n", "ascii")
        print(f"{name}: {len(words)} words")


if __name__ == "__main__":
    main()
