"""Synthetic composite helpers for harmful-content training data generation."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from PIL import Image, ImageFilter, ImageOps


def _load_rgba(image_path: str | Path) -> Image.Image:
    return Image.open(image_path).convert("RGBA")


def _match_histogram(foreground: Image.Image, reference: Image.Image) -> Image.Image:
    return ImageOps.equalize(ImageOps.autocontrast(Image.blend(foreground, reference.resize(foreground.size), 0.15)))


def _edge_blur(image: Image.Image, radius: float = 1.2) -> Image.Image:
    return image.filter(ImageFilter.GaussianBlur(radius=radius))


def split_specific_template_pool(paths: Iterable[str | Path], split: str) -> list[Path]:
    """Select split-specific template assets to reduce leakage between train and val."""
    split_token = f"/{split}/"
    return [Path(path) for path in paths if split_token in str(path).replace("\\", "/")]


def compose_image(food_path, bg_path=None, extra_path=None):
    """Proposal-compatible composite generator with simple histogram matching and edge blur."""
    food = _load_rgba(food_path)
    background = _load_rgba(bg_path) if bg_path else Image.new("RGBA", food.size, (255, 255, 255, 255))
    bg_w, bg_h = background.size
    y_offset = int(bg_h * 0.05)

    food = food.resize((int(bg_w * 0.5), int(bg_h * 0.5)))
    food = _edge_blur(_match_histogram(food, background), radius=0.8)
    food_w, food_h = food.size

    if extra_path:
        extra = _load_rgba(extra_path).resize((int(bg_w * 0.35), int(bg_h * 0.35)))
        extra = _edge_blur(_match_histogram(extra, background), radius=1.2)
        extra_w, extra_h = extra.size
        background.paste(extra, (bg_w - extra_w, bg_h - extra_h - y_offset), extra)

    background.paste(food, ((bg_w - food_w) // 2, bg_h - food_h - y_offset), food)
    return background.convert("RGB")
