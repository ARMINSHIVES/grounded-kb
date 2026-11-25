"""Download the MSC2020 classification into taxonomy_sources/MSC_2020.csv for kb_topics.py.

  python scripts/fetch_msc2020.py

MSC2020 is published by zbMATH Open and Mathematical Reviews under CC BY-NC-SA 4.0, so this repository doesn't ship
it. Downloading it is your decision and its licence terms apply to your copy (non-commercial use, attribution, share
alike). Without the file, kb_topics.py builds the taxonomy without the MSC math classes.
"""
import sys
import urllib.request
from pathlib import Path

URL = "https://msc2020.org/MSC_2020.csv"
OUT = Path(__file__).resolve().parent.parent / "taxonomy_sources" / "MSC_2020.csv"


def main():
    req = urllib.request.Request(URL, headers={"User-Agent": "grounded-kb/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    rows = data.decode("utf-8", "replace").splitlines()
    # The file is tab-separated with a header row; 6,603 codes in the 2020 edition.
    if len(rows) < 6000 or "\t" not in rows[0]:
        sys.exit(f"Unexpected content from {URL} ({len(rows)} lines); not saved.")
    OUT.write_bytes(data)
    print(f"Saved {len(rows) - 1} MSC2020 codes to {OUT}. Licence: CC BY-NC-SA 4.0 (https://msc2020.org).")


if __name__ == "__main__":
    main()
