"""Download the pages listed in sources.csv and save their text to data/raw/.

Run:  python -m chatbot.fetch

You can also drop your own .txt, .md or .pdf files into data/raw/ by hand;
`chatbot.ingest` picks up everything in that folder.
"""

import csv
import json
import re
import sys

import requests
from bs4 import BeautifulSoup

from . import config

HEADERS = {"User-Agent": "nthu-student-chatbot (student project; contact via GitHub)"}


def slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", name).strip("-").lower()[:60] or "page"


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "header", "footer", "form"]):
        tag.decompose()
    main = soup.find("main") or soup.find(id="content") or soup.body or soup
    return main.get_text("\n", strip=True)


def read_sources() -> list[dict]:
    with open(config.SOURCES_FILE, newline="", encoding="utf-8") as f:
        return [row for row in csv.DictReader(f) if row.get("url", "").strip()]


def main() -> None:
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    sources = read_sources()
    print(f"Fetching {len(sources)} pages...")
    ok = 0
    for row in sources:
        name, url = row["name"].strip(), row["url"].strip()
        try:
            resp = requests.get(url, headers=HEADERS, timeout=30)
            resp.raise_for_status()
            resp.encoding = resp.apparent_encoding or resp.encoding
            text = html_to_text(resp.text)
        except requests.RequestException as e:
            print(f"  FAILED  {name}: {e}", file=sys.stderr)
            continue
        slug = slugify(name)
        (config.RAW_DIR / f"{slug}.txt").write_text(text, encoding="utf-8")
        (config.RAW_DIR / f"{slug}.meta.json").write_text(
            json.dumps({"source": name, "url": url, "language": row.get("language", "")}, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"  saved   {name} ({len(text):,} characters)")
        ok += 1
    print(f"Done: {ok}/{len(sources)} pages saved to {config.RAW_DIR}")
    if ok:
        print("Open a few files and check the text looks right before running `python -m chatbot.ingest`.")


if __name__ == "__main__":
    main()
