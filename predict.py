"""Run inference against a trained model for car vs motorbike classification."""
from __future__ import annotations

import argparse

from tensorflow.keras.models import load_model

from data_utils import DEFAULT_CLASSES, prepare_image_for_inference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=str, help="Path to the image to classify.")
    parser.add_argument(
        "--model",
        type=str,
        default="vgg16_transfer.h5",
        help="Keras model file used for inference.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Image size expected by the model.",
    )
    normalize_group = parser.add_mutually_exclusive_group()
    normalize_group.add_argument(
        "--normalize",
        dest="normalize",
        action="store_true",
        help="Scale pixel values to the [0, 1] range (default).",
    )
    normalize_group.add_argument(
        "--no-normalize",
        dest="normalize",
        action="store_false",
        help="Keep raw pixel values without scaling.",
    )
    parser.set_defaults(normalize=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = load_model(args.model)
    image_array = prepare_image_for_inference(
        args.image, image_size=args.image_size, normalize=args.normalize
    )
    result = model.predict(image_array, verbose=0)[0]
    predicted_index = int(result.argmax())
    percentage = int(result[predicted_index] * 100)

    print(DEFAULT_CLASSES[predicted_index], percentage)


if __name__ == "__main__":
    main()
