"""Download the official UR Fall Detection RGB camera-0 clips.

The URFD dataset is licensed CC BY-NC-SA 4.0 for non-commercial academic use.
This script downloads only MP4 clips and does not download depth or sensor data.
"""

from __future__ import annotations

import argparse
import re
import tempfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

OFFICIAL_PAGE = "https://fenix.ur.edu.pl/~mkepski/ds/uf.html"
OFFICIAL_BASE = "https://fenix.ur.edu.pl/~mkepski/ds/"
VIDEO_NAME = re.compile(r"^(fall|adl)-\d+-cam0\.mp4$", re.IGNORECASE)


class DatasetLinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.video_links = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        attributes = dict(attrs)
        href = attributes.get("href")
        if not href:
            return
        name = Path(href).name
        if href.startswith("./data/") and VIDEO_NAME.fullmatch(name):
            self.video_links.add(name)


def discover_video_names() -> list[str]:
    request = Request(OFFICIAL_PAGE, headers={"User-Agent": "FallDetectionResearchProject/1.0"})
    with urlopen(request, timeout=30) as response:
        page = response.read().decode("utf-8", errors="replace")
    parser = DatasetLinkParser()
    parser.feed(page)
    names = sorted(parser.video_links)
    if not names:
        raise RuntimeError(f"No supported camera-0 video links found at {OFFICIAL_PAGE}")
    return names


def download_dataset(dataset_root: Path) -> tuple[int, int]:
    names = discover_video_names()
    downloaded = 0
    skipped = 0
    for name in names:
        label = "fall" if name.startswith("fall-") else "non_fall"
        destination = dataset_root / label / name
        if destination.is_file() and destination.stat().st_size > 0:
            skipped += 1
            print(f"Already present: {destination}")
            continue

        url = urljoin(OFFICIAL_BASE, f"data/{name}")
        parsed_url = urlparse(url)
        if parsed_url.scheme != "https" or parsed_url.netloc != "fenix.ur.edu.pl":
            raise ValueError(f"Refusing unexpected dataset URL: {url}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        request = Request(url, headers={"User-Agent": "FallDetectionResearchProject/1.0"})
        with urlopen(request, timeout=60) as response:
            content_type = response.headers.get_content_type()
            if content_type not in {"video/mp4", "application/octet-stream"}:
                raise RuntimeError(f"Unexpected content type {content_type!r} for {url}")
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=destination.parent,
                prefix=f"{destination.name}.",
                suffix=".part",
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                try:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        temporary.write(chunk)
                except Exception:
                    temporary_path.unlink(missing_ok=True)
                    raise

        if temporary_path.stat().st_size == 0:
            temporary_path.unlink(missing_ok=True)
            raise RuntimeError(f"Downloaded an empty video: {url}")
        temporary_path.replace(destination)
        downloaded += 1
        print(f"Downloaded {destination} ({destination.stat().st_size:,} bytes)")

    return downloaded, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--accept-license",
        action="store_true",
        help="Confirm acceptance of CC BY-NC-SA 4.0 non-commercial academic-use terms",
    )
    args = parser.parse_args()
    if not args.accept_license:
        parser.error(
            "The URFD dataset is CC BY-NC-SA 4.0; review its terms and pass "
            "--accept-license to download"
        )

    downloaded, skipped = download_dataset(args.output)
    print(
        f"Complete: {downloaded} downloaded, {skipped} already present. "
        "Dataset videos are local and excluded from Git."
    )
    print(f"Official dataset page: {OFFICIAL_PAGE}")


if __name__ == "__main__":
    main()
