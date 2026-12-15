"""
Subtitles drawn into the picture, so they are part of the video itself.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
from krrood_image.coordinates import ImagePoint
from typing_extensions import Sequence


from krrood_image.coordinates import ImageBox
from krrood_image.image import ColorImage
from krrollywood.frame import Resolution
from krrollywood.narration import NarratedTimeline
from krrollywood.shading import EvenShade, GradientShade, Shade
from krrollywood.subtitles import SubtitleCue, SubtitleRoom
from krrollywood.theme import VideoTheme
from krrollywood.timeline import VideoTimeline
from krrollywood.typesetting import Anchor, TextSize, Typesetting

# %% how the rows are drawn


@dataclass(kw_only=True)
class CaptionStyle(ABC):
    """
    How the rows of a subtitle are drawn into a frame.
    """

    shade: Shade
    """
    What the rows are read on wherever they are written over a picture.
    """

    theme: VideoTheme = field(default_factory=VideoTheme.neutral)
    """
    The colours the rows are written in.
    """

    row_pitch: int = 38
    """
    Pixels from one row to the next.
    """

    @abstractmethod
    def captioned(self, *, frame: ColorImage, rows: Sequence[str]) -> ColorImage:
        """
        :param frame: The frame.
        :param rows: The rows of the subtitle, at most two.
        :return: A copy of the frame with the rows written in.
        """


@dataclass(kw_only=True)
class BandCaption(CaptionStyle):
    """
    Rows written in the band every scene keeps clear at the bottom of the picture, from
    one fixed baseline: in the theme's text colour on its page, and white on a band
    shaded towards black wherever footage fills the frame.
    """

    shade: Shade = GradientShade(darkness=0.72)
    """
    What the band over footage is shaded with.
    """

    top: int = 12
    """
    Pixels under the stage the first row hangs from: the rows keep one baseline whether
    one or two are written.
    """

    page_likeness: int = 20
    """
    How far the band's mean colour may lie from the page's, per channel, for the band to
    be the page rather than footage.
    """

    def captioned(self, *, frame: ColorImage, rows: Sequence[str]) -> ColorImage:
        """
        :param frame: The frame.
        :param rows: The rows of the subtitle, at most two.
        :return: A copy of the frame with the rows written in the band.
        """
        resolution = Resolution.from_image(image=frame)
        band_top = resolution.stage_height
        on_page = self.is_page(band=ColorImage(pixels=frame.pixels[int(band_top) :]))
        if not on_page:
            frame = self.shade.over(
                frame=frame,
                area=ImageBox.from_corner_and_size(
                    left=0,
                    top=band_top - self.top * 2,
                    width=resolution.width,
                    height=resolution.height - band_top + self.top * 2,
                ),
            )
        lettering = Typesetting(
            size=TextSize.BODY,
            color=self.theme.text if on_page else self.theme.footage_text,
            typeface=self.theme.typeface,
        )
        for number, row in enumerate(rows):
            frame = lettering.written(
                frame=frame,
                text=row,
                at=ImagePoint(
                    x=resolution.width / 2,
                    y=band_top + self.top + number * self.row_pitch,
                ),
                anchor=Anchor.CENTRE_TOP,
            )
        return frame

    def is_page(self, *, band: ColorImage) -> bool:
        """
        :param band: The band of a frame.
        :return: Whether it is the theme's page rather than footage.
        """
        mean = band.pixels.reshape(-1, 3).mean(axis=0)
        page = np.array(tuple(self.theme.page.to_red_green_blue_bytes()))
        return bool(np.abs(mean - page).max() <= self.page_likeness)


@dataclass(kw_only=True)
class BoxedCaption(CaptionStyle):
    """
    Rows written in white on a box shaded towards black, centred over the bottom of the
    picture, so they read on any scene alike.
    """

    shade: Shade = EvenShade(darkness=0.66, corner_radius=11)
    """
    What the box behind the rows is shaded with.
    """

    padding: int = 25
    """
    Pixels between the rows and the sides of the box.
    """

    padding_above_and_below: int = 14
    """
    Pixels between the rows and the top and bottom of the box.
    """

    margin: int = 20
    """
    Pixels between the box and the bottom of the frame.
    """

    def captioned(self, *, frame: ColorImage, rows: Sequence[str]) -> ColorImage:
        """
        :param frame: The frame.
        :param rows: The rows of the subtitle, at most two.
        :return: A copy of the frame with the rows written on a shaded box.
        """
        resolution = frame.resolution
        lettering = Typesetting(size=TextSize.BODY, color=self.theme.footage_text)
        width = max(lettering.text_width(text=row) for row in rows) + 2 * self.padding
        height = (
            TextSize.BODY
            + (len(rows) - 1) * self.row_pitch
            + 2 * self.padding_above_and_below
        )
        top = resolution.height - self.margin - height
        box = ImageBox.from_corner_and_size(
            left=(resolution.width - width) / 2, top=top, width=width, height=height
        )
        frame = self.shade.over(frame=frame, area=box)
        for number, row in enumerate(rows):
            frame = lettering.written(
                frame=frame,
                text=row,
                at=ImagePoint(
                    x=resolution.width / 2,
                    y=top + self.padding_above_and_below + number * self.row_pitch,
                ),
                anchor=Anchor.CENTRE_TOP,
            )
        return frame


# %% a timeline with its captions


@dataclass(kw_only=True)
class Subtitled(VideoTimeline):
    """
    A timeline with its captions drawn into the picture.
    """

    cues: list[SubtitleCue] = field(default_factory=list)
    """
    The subtitles, in order, each fitting the room.
    """

    room: SubtitleRoom = field(default_factory=SubtitleRoom.burned_in)
    """
    How much text one subtitle shows: the rows a cue is written on.
    """

    captions: CaptionStyle = field(default_factory=BandCaption)
    """
    How a cue's rows are drawn.
    """

    @classmethod
    def over(
        cls,
        *,
        narrated: NarratedTimeline,
        room: SubtitleRoom | None = None,
        captions: CaptionStyle | None = None,
    ) -> Subtitled:
        """
        :param narrated: A timeline with what is said over it, its overlays kept.
        :param room: How much text one subtitle shows; the burned-in room if not given.
        :param captions: How a cue's rows are drawn; in the band if not given.
        :return: The timeline with the narration's subtitles drawn into the picture.
        """
        fitting = room if room is not None else SubtitleRoom.burned_in()
        timeline = narrated.role_taker
        return cls(
            scenes=timeline.scenes,
            style=timeline.style,
            cues=narrated.narration.cues(room=fitting),
            room=fitting,
            captions=captions if captions is not None else BandCaption(),
        )

    def cue_at(self, *, moment: timedelta) -> SubtitleCue | None:
        """
        :param moment: A moment of the video.
        :return: The subtitle shown then, if one is.
        """
        return next((cue for cue in self.cues if cue.start <= moment < cue.end), None)

    def frame_at(self, *, moment: timedelta) -> ColorImage:
        """
        :param moment: The moment, from the video's start.
        :return: What the video shows then, with the subtitle of the moment drawn in.
        """
        frame = super().frame_at(moment=moment)
        cue = self.cue_at(moment=moment)
        if cue is None:
            return frame
        return self.captions.captioned(frame=frame, rows=cue.rows(room=self.room))
