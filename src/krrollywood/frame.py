"""
The size of the frames a video is made of, and the room its scenes leave around what
they show.

A frame is a :class:`~krrood_image.image.ColorImage`; positions on it are
:class:`~krrood_image.coordinates.ImagePoint` and rectangles
:class:`~krrood_image.coordinates.ImageBox`, in pixels from its top left corner.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from krrood_image.coordinates import ImageResolution
from krrood_image.image import ColorImage

# %% the size of a frame


@dataclass(frozen=True, kw_only=True)
class Resolution(ImageResolution):
    """
    The size every frame of a video has, and the room its scenes leave around what they
    show.
    """

    margin: int = 32
    """
    The margin every frame keeps all round, in pixels.
    """

    subtitle_band_share: float = 0.14
    """
    The share of the frame's height, at its bottom, left clear for the captions: two
    rows of them on a fixed baseline, with their margin.
    """

    @classmethod
    def standard(cls) -> Resolution:
        """
        :return: 720 rows by 1280 columns: sharp enough to read the smallest letters and
            small enough to encode minutes of video in a few megabytes.
        """
        return cls(width=1280, height=720)

    @classmethod
    def from_image(cls, *, image: ColorImage) -> Resolution:
        """
        :param image: A frame.
        :return: Its size, with the default margin and subtitle band.
        """
        return cls(width=image.resolution.width, height=image.resolution.height)

    @property
    def shape(self) -> tuple[int, int, int]:
        """
        The array shape of one frame this size.
        """
        return (self.height, self.width, 3)

    @property
    def stage_height(self) -> float:
        """
        How far down a scene may draw: the rows above the band left for subtitles.
        """
        return self.height * (1.0 - self.subtitle_band_share)

    def blank(self, *, grey: int = 255) -> ColorImage:
        """
        :param grey: The grey every pixel is set to.
        :return: A frame this size of one grey.
        """
        return ColorImage(pixels=np.full(self.shape, grey, dtype=np.uint8))
