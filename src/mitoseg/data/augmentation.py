"""Apply the shared geometry and image-only adjustments in Sections 3.3 and 4.2.3."""

import cv2
import numpy as np

from mitoseg.config import Settings


def _affine(
    image: np.ndarray, masks: np.ndarray, rng: np.random.Generator, options: Settings
) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    angle = rng.uniform(-options["degrees"], options["degrees"])
    scale = rng.uniform(*options["scale"])
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, scale)
    matrix[:, 2] += (
        rng.uniform(-1, 1, size=2) * options["translation_fraction"] * (width, height)
    )

    def warp(array: np.ndarray, interpolation: int, border: int) -> np.ndarray:
        return np.stack(
            [
                cv2.warpAffine(
                    channel,
                    matrix,
                    (width, height),
                    flags=interpolation,
                    borderMode=border,
                    borderValue=0,
                )
                for channel in np.moveaxis(array, -1, 0)
            ],
            axis=-1,
        )

    return (
        warp(image, cv2.INTER_LINEAR, cv2.BORDER_REFLECT_101),
        warp(masks, cv2.INTER_NEAREST, cv2.BORDER_CONSTANT),
    )


def _clahe(image: np.ndarray, options: Settings) -> np.ndarray:
    equalizer = cv2.createCLAHE(
        clipLimit=options["clip_limit"], tileGridSize=tuple(options["grid"])
    )
    pixels = np.round(image * 255.0).astype(np.uint8)
    channels = [equalizer.apply(channel) for channel in np.moveaxis(pixels, -1, 0)]
    return np.stack(channels, axis=-1).astype(np.float32) / 255.0


def augment(
    image: np.ndarray, masks: np.ndarray, rng: np.random.Generator, settings: Settings
) -> tuple[np.ndarray, np.ndarray]:
    """Transform a normalized patch and aligned masks, with validity in channel 1."""
    image = np.asarray(image, dtype=np.float32)
    masks = np.asarray(masks, dtype=np.float32)
    p = settings["probabilities"]
    # The original sampler always draws both flip decisions, even in ablations.
    for key, axis in (("horizontal", 1), ("vertical", 0)):
        if rng.random() < p[key]:
            image, masks = np.flip(image, axis), np.flip(masks, axis)
    if p["rot90"] and rng.random() < p["rot90"]:
        turns = int(rng.integers(1, 4))
        image, masks = np.rot90(image, turns), np.rot90(masks, turns)
    if p["affine"] and rng.random() < p["affine"]:
        image, masks = _affine(image, masks, rng, settings["affine"])

    if p["intensity"] and rng.random() < p["intensity"]:
        intensity = settings["intensity"]
        contrast = rng.uniform(*intensity["contrast"])
        shift = intensity["brightness_shift"]
        brightness = rng.uniform(-shift, shift)
        image = (image - 0.5) * contrast + 0.5 + brightness
    image = np.clip(image, 0.0, 1.0)
    if p["clahe"] and rng.random() < p["clahe"]:
        image = _clahe(image, settings["clahe"])

    masks = (masks > 0.5).astype(np.float32)
    masks *= masks[..., 1:2]
    return np.ascontiguousarray(image), np.ascontiguousarray(masks)
