"""Convenience wrapper for generating a 224px dataset used by VGG16."""
from __future__ import annotations

from generate_data import build_parser, run_from_args


def main(argv: list[str] | None = None) -> None:
    parser = build_parser(
        default_image_size=224,
        default_output="imagefiles_224.npy",
        default_normalize=False,
    )
    args = parser.parse_args(argv)
    output_path = run_from_args(args)
    print(f"Saved dataset to {output_path.resolve()}")


if __name__ == "__main__":
    main()
