"""Download images from Flickr for dataset generation."""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from urllib.request import urlretrieve

from flickrapi import FlickrAPI

API_KEY = "a8ec5b10abfe2575345dfea6e3d327d8"
API_SECRET = "f56e4f9d66227e87"
DEFAULT_WAIT_TIME = 1
DEFAULT_PER_PAGE = 400


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keyword", type=str, help="Search keyword used to fetch images.")
    parser.add_argument(
        "--destination",
        type=str,
        default=None,
        help="Directory where images will be stored (defaults to the keyword).",
    )
    parser.add_argument(
        "--per-page",
        type=int,
        default=DEFAULT_PER_PAGE,
        help="Maximum number of images to request from Flickr.",
    )
    parser.add_argument(
        "--wait",
        type=float,
        default=DEFAULT_WAIT_TIME,
        help="Seconds to wait between downloads to avoid rate limiting.",
    )
    return parser.parse_args()


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def download_images(keyword: str, destination: Path, per_page: int, wait: float) -> None:
    flickr = FlickrAPI(API_KEY, API_SECRET, format="parsed-json")
    result = flickr.photos.search(
        text=keyword,
        per_page=per_page,
        media="photos",
        sort="relevance",
        safe_search=1,
        extras="url_q, license",
    )

    photos = result.get("photos", {})
    for photo in photos.get("photo", []):
        url_q = photo.get("url_q")
        if not url_q:
            continue
        filepath = destination / f"{photo['id']}.jpg"
        if filepath.exists():
            continue
        urlretrieve(url_q, filepath)
        time.sleep(wait)


def main() -> None:
    args = parse_args()
    destination = Path(args.destination or args.keyword)
    ensure_directory(destination)
    download_images(args.keyword, destination, per_page=args.per_page, wait=args.wait)


if __name__ == "__main__":
    main()
