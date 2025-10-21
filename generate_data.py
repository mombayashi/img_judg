"""CLI utility to build the training/validation dataset."""
from __future__ import annotations

import argparse
from pathlib import Path

from data_utils import DEFAULT_CLASSES, prepare_dataset


def build_parser(
    *,
    default_image_size: int = 150,
    default_output: str = "imagefiles.npy",
    default_normalize: bool = True,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image-size",
        type=int,
        default=default_image_size,
        help="Target square image size in pixels.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=default_output,
        help="Destination .npy file for the dataset.",
    )
    normalize_group = parser.add_mutually_exclusive_group()
    normalize_group.add_argument(
        "--normalize",
        dest="normalize",
        action="store_true",
        help="Enable pixel value normalization (divide by 255).",
    )
    normalize_group.add_argument(
        "--no-normalize",
        dest="normalize",
        action="store_false",
        help="Disable pixel value normalization.",
    )
    parser.set_defaults(normalize=default_normalize)
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.25,
        help="Fraction of samples used for the test split.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=None,
        help="Optional random seed used for shuffling.",
    )
    return parser


def run_from_args(args: argparse.Namespace) -> Path:
    prepare_dataset(
        classes=DEFAULT_CLASSES,
        image_size=args.image_size,
        normalize=args.normalize,
        output_path=args.output,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    return Path(args.output)


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    output_path = run_from_args(args)
    print(f"Saved dataset to {output_path.resolve()}")


if __name__ == "__main__":
    main()
