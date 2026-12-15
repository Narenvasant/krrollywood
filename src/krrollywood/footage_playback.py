"""
Footage played back: a stretch of a run filling the frame, and a title over it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

from krrood_image.coordinates import ImagePoint

from krrood_image.coordinates import ImageBox
from krrood_image.image import ColorImage
from krrollywood.footage import FootageFrame, ViewOfTheRun
from krrollywood.frame import Resolution
from krrollywood.lettering import FontFace
from krrollywood.shading import EvenShade, Shade
from krrollywood.theme import VideoTheme
from krrollywood.timeline import FrameFade
from krrollywood.typesetting import Anchor, TextSize, Typesetting
from krrollywood.video import Video

# %% the frame filled with footage


@dataclass(frozen=True, kw_only=True)
class InsetStill:
    """
    A picture the inset shows before it runs, such as what a camera saw at one moment
    with what was found on it drawn, and for how long it is shown.
    """

    picture: ColorImage
    """
    The picture.
    """

    shown_for: timedelta
    """
    How long it is shown, from the footage's start.
    """


@dataclass(kw_only=True)
class FootagePlayback(Video):
    """
    A stretch of a run filling the whole frame, played faster than recorded with the
    speed-up badged in the top right corner, and optionally a second view of the same
    stretch small in the bottom right corner, in step.
    """

    full_view: ViewOfTheRun
    """
    The camera that fills the frame.
    """

    length: timedelta
    """
    How much of the recording the stretch runs for.
    """

    speed: float = 2.0
    """
    How many recorded seconds pass per second played.
    """

    inset: ViewOfTheRun | None = None
    """
    The second view, or None to show the one camera.
    """

    inset_still: InsetStill | None = None
    """
    What the inset shows before it runs, if anything.
    """

    resolution: Resolution = field(default_factory=Resolution.standard)
    """
    The size it is drawn at: the video's own, the footage filling it.
    """

    inset_width: int = 300
    """
    Pixels wide the second view is in the corner of the footage, at the video's size.
    """

    theme: VideoTheme = field(default_factory=VideoTheme.neutral)
    """
    The colours of the badge and of the frame around the inset.
    """

    @property
    def duration(self) -> timedelta:
        """
        How long the stretch plays at its speed.
        """
        return self.length / self.speed

    @property
    def inset_panel(self) -> ImageBox[float]:
        """
        Where the inset lies: the bottom right corner of the footage, above the band the
        captions are read on.
        """
        sample = self.inset.frame_at(into=timedelta(0))
        sample_height, sample_width = sample.pixels.shape[:2]
        height = self.inset_width * sample_height / sample_width
        return ImageBox.from_corner_and_size(
            left=self.resolution.width - self.resolution.margin - self.inset_width,
            top=self.resolution.stage_height - self.resolution.margin / 2 - height,
            width=self.inset_width,
            height=height,
        )

    def inset_picture_at(self, *, moment: timedelta) -> ColorImage:
        """
        :param moment: A moment of the footage played back.
        :return: What the inset shows then: what it holds first, else the second view.
        """
        if self.inset_still is not None and moment < self.inset_still.shown_for:
            return self.inset_still.picture
        return self.inset.frame_at(into=moment * self.speed)

    def frame_at(self, *, moment: timedelta) -> ColorImage:
        """
        :param moment: A moment of the footage played back, from its start.
        :return: The footage then, with the inset in its corner and the speed badged.
        """
        frame = self.resolution.blank(grey=0).pasted(
            picture=self.full_view.frame_at(into=moment * self.speed),
            into=ImageBox.covering(resolution=self.resolution),
        )
        if self.inset is not None:
            panel = self.inset_panel
            frame = frame.filled(
                around=ImageBox.from_corner_and_size(
                    left=panel.left - 3,
                    top=panel.top - 3,
                    width=panel.width + 6,
                    height=panel.height + 6,
                ),
                color=self.theme.footage_text,
            )
            frame = frame.pasted(
                picture=self.inset_picture_at(moment=moment), into=panel
            )
        # footage at its own pace carries no badge
        if self.speed == 1.0:
            return frame
        return FootageFrame(role_taker=frame, theme=self.theme).speed_badged(
            speed=self.speed
        )


@dataclass(kw_only=True)
class TitleOverFootage(Video):
    """
    A title over footage, the footage shaded so the title is what is read; the title
    fades out at the end.
    """

    footage: Video
    """
    What plays under the title, for as long as it lasts.
    """

    title: str
    """
    The title.
    """

    line: str
    """
    What stands under the title, in smaller letters.
    """

    title_for: timedelta
    """
    How long the title stands, before it fades out.
    """

    fade: timedelta = timedelta(seconds=0.25)
    """
    How long the title takes to fade out.
    """

    shade: Shade = EvenShade(darkness=0.55)
    """
    What the footage is shaded with under the title.
    """

    theme: VideoTheme = field(default_factory=VideoTheme.neutral)
    """
    The colour the title is written in.
    """

    title_width_reduction: int = 120
    """
    Pixels narrower than the space inside the margins a title is wrapped to.
    """

    title_raise: int = 20
    """
    Pixels above the middle of the stage the title is centred.
    """

    line_drop: int = 44
    """
    Pixels below the title's last row the line is centred.
    """

    row_height_share: float = 0.7
    """
    The share of the title's letter height each of its rows takes when the line is
    placed under them.
    """

    @property
    def duration(self) -> timedelta:
        """
        How long the footage under the title plays.
        """
        return self.footage.duration

    def title_at(self, *, moment: timedelta) -> float:
        """
        :param moment: A moment from the start.
        :return: How far the title is up then, from zero to one.
        """
        return 1.0 - FrameFade(duration=self.fade).weight_at(
            elapsed=moment - self.title_for
        )

    def frame_at(self, *, moment: timedelta) -> ColorImage:
        """
        :param moment: A moment from the start.
        :return: The footage then, with the title over it while it stands.
        """
        frame = self.footage.frame_at(moment=moment)
        weight = self.title_at(moment=moment)
        if weight <= 0.0:
            return frame
        resolution = Resolution.from_image(image=frame)
        shaded = self.shade.over(
            frame=frame, area=ImageBox.covering(resolution=resolution)
        )
        heading = Typesetting(
            size=TextSize.CLAIM, face=FontFace.BOLD, color=self.theme.footage_text
        )
        text = heading.wrapped(
            text=self.title,
            width=resolution.width - 2 * resolution.margin - self.title_width_reduction,
        )
        rows = text.count("\n") + 1
        middle = resolution.stage_height / 2 - self.title_raise
        centre = resolution.width / 2
        written = heading.written(
            frame=shaded,
            text=text,
            at=ImagePoint(x=centre, y=middle),
            anchor=Anchor.CENTRE_MIDDLE,
        )
        written = Typesetting(
            size=TextSize.BODY, color=self.theme.footage_text
        ).written(
            frame=written,
            text=self.line,
            at=ImagePoint(
                x=centre,
                y=middle
                + rows * TextSize.CLAIM * self.row_height_share
                + self.line_drop,
            ),
            anchor=Anchor.CENTRE_MIDDLE,
        )
        return frame.blended(other=written, weight=weight)
