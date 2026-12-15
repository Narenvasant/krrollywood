"""
Footage played back in a video: a recording read from its file, framed, filling the
frame, sped up and saying by how much, with a second view of the same stretch small in
its corner.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

from krrood.patterns.role import Role
from krrood_image.coordinates import ImagePoint


from krrood_image.coordinates import ImageBox
from krrood_image.image import ColorImage
from krrollywood.frame import Resolution
from krrollywood.lettering import FontFace
from krrollywood.theme import VideoTheme
from krrollywood.typesetting import Anchor, TextSize, Typesetting
from krrollywood.video import Video

# %% what of a picture is shown


@dataclass(frozen=True, kw_only=True)
class Framing:
    """
    The margins cut off a camera picture before it is shown, in the picture's pixels.

    It is applied to the drawn picture, after any findings are drawn on it, so nothing
    drawn in the camera's pixel coordinates has to move.
    """

    top: int = 0
    """
    Rows cut off the top.
    """

    left: int = 0
    """
    Columns cut off the left.
    """

    right: int = 0
    """
    Columns cut off the right.
    """

    bottom: int = 0
    """
    Rows cut off the bottom.
    """

    def cropped(self, *, picture: ColorImage) -> ColorImage:
        """
        :param picture: A picture.
        :return: What is left of it inside the margins.
        """
        height, width = picture.pixels.shape[:2]
        return ColorImage(
            pixels=picture.pixels[
                self.top : height - self.bottom, self.left : width - self.right
            ]
        )


# %% a stretch of a recording


@dataclass(kw_only=True)
class ViewOfTheRun:
    """
    One camera's view of a stretch of a run.
    """

    video: Video
    """
    What the camera recorded.
    """

    starts_at: timedelta
    """
    Where in the video the stretch starts: the moment that matches the stretch's start
    in every other viewpoint of it.
    """

    framing: Framing = field(default_factory=Framing)
    """
    What of each picture is shown.
    """

    def frame_at(self, *, into: timedelta) -> ColorImage:
        """
        :param into: How far into the stretch.
        :return: What the camera saw then, framed.
        """
        return self.framing.cropped(
            picture=self.video.frame_at(moment=self.starts_at + into)
        )


# %% badges on footage


@dataclass(eq=False, kw_only=True)
class FootageFrame(Role[ColorImage]):
    """
    A frame of footage, which carries badges: short labels on dark boxes, in white
    letters whatever the theme.
    """

    theme: VideoTheme = field(default_factory=VideoTheme.neutral)
    """
    The colours the badge is drawn in.
    """

    badge_height: int = 36
    """
    Pixels a badge is tall.
    """

    badge_padding: int = 14
    """
    Pixels between a badge's edge and its text.
    """

    def badged(
        self, *, text: str, at: ImagePoint, anchor: Anchor = Anchor.LEFT_TOP
    ) -> ColorImage:
        """
        :param text: What the badge says.
        :param at: Where its corner goes.
        :param anchor: Which corner: the left top, the right top or the right middle
            standing for the right bottom.
        :return: A copy of the frame with the badge on it.
        """
        lettering = Typesetting(
            size=TextSize.LABEL, face=FontFace.BOLD, color=self.theme.footage_text
        )
        width = lettering.text_width(text=text) + 2 * self.badge_padding
        x, y = float(at.x), float(at.y)
        if anchor is Anchor.LEFT_TOP:
            badge = ImageBox.from_corner_and_size(
                left=x, top=y, width=width, height=self.badge_height
            )
        elif anchor is Anchor.RIGHT_TOP:
            badge = ImageBox.from_corner_and_size(
                left=x - width, top=y, width=width, height=self.badge_height
            )
        else:
            badge = ImageBox.from_corner_and_size(
                left=x - width,
                top=y - self.badge_height,
                width=width,
                height=self.badge_height,
            )
        frame = self.role_taker.filled(around=badge, color=self.theme.footage_badge)
        centre = ImagePoint(
            x=(badge.left + badge.right) / 2, y=(badge.top + badge.bottom) / 2
        )
        return lettering.written(
            frame=frame, text=text, at=centre, anchor=Anchor.CENTRE_MIDDLE
        )

    def speed_badged(self, *, speed: float) -> ColorImage:
        """
        :param speed: How many recorded seconds pass per second played.
        :return: A copy of the frame with the speed-up in its top right corner.
        """
        resolution = Resolution.from_image(image=self.role_taker)
        return self.badged(
            text=f"×{speed:g}",
            at=ImagePoint(x=resolution.width - resolution.margin, y=resolution.margin),
            anchor=Anchor.RIGHT_TOP,
        )
