"""
Animated scenes to start a video from.

Each is a :class:`~krrollywood.manim_drawing.ManimScenePainting` holding only what it shows, so a
video writes its own words and keeps the look of the package. None of them draws a
progress bar or a caption; the production draws both over every scene.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    FadeIn,
    GrowFromCenter,
    Line,
    ReplacementTransform,
    VGroup,
)

from krrollywood.manim_drawing import (
    ManimAnimationStep,
    ManimCard,
    ManimChapterHeader,
    ManimDriftingConstellation,
    ManimHeadline,
    ManimLetterWeight,
    ManimScenePainter,
    ManimScenePainting,
)
from krrollywood.theme import VideoTheme

# %% a title


@dataclass(kw_only=True)
class ManimTitleCard(ManimScenePainting):
    """
    A title and a line under it, over a drifting background: the opening of a video.

    It plays one beat per line said over it, writing the title on the first and holding
    it for the rest.
    """

    heading: str
    """
    The title.
    """

    standfirst: str
    """
    The line under the title.
    """

    widest: float = 12.4
    """
    How wide the title may be before it is narrowed, in Manim's units.
    """

    heading_size: float = 46.0
    """
    The height of the title's letters.
    """

    standfirst_size: float = 34.0
    """
    The height of the letters under it.
    """

    def beats(
        self, *, painter: ManimScenePainter, theme: VideoTheme
    ) -> list[tuple[ManimAnimationStep, ...]]:
        background = ManimDriftingConstellation(color=theme.accent).built()
        heading = ManimHeadline(
            words=self.heading,
            size=self.heading_size,
            weight=ManimLetterWeight.BOLD,
            theme=theme,
        ).fitted_to(width=self.widest)
        standfirst = ManimHeadline(
            words=self.standfirst,
            size=self.standfirst_size,
            color=theme.muted,
            theme=theme,
        ).fitted_to(width=self.widest)
        title = VGroup(heading, standfirst).arrange(DOWN, buff=0.28)
        rule = Line(
            LEFT * 1.4,
            RIGHT * 1.4,
            stroke_color=theme.accent.to_hexadecimal(),
            stroke_width=4,
        ).next_to(title, DOWN, buff=0.38)
        painter.add(background)
        beats: list[tuple[ManimAnimationStep, ...]] = [
            (
                ManimAnimationStep(
                    length=timedelta(seconds=0.9),
                    drawn=(FadeIn(heading, shift=UP * 0.2),),
                ),
                ManimAnimationStep(
                    length=timedelta(seconds=0.6),
                    drawn=(FadeIn(standfirst), GrowFromCenter(rule)),
                ),
            )
        ]
        beats.extend((ManimAnimationStep(),) for _ in range(painter.beat_count - 1))
        return beats


# %% numbered cards, one per beat


@dataclass(frozen=True, kw_only=True)
class NumberedCard:
    """
    One card of a numbered list: its number and what it says.
    """

    number: str
    """
    The card's number, as it is written on it.
    """

    words: str
    """
    What the card says under its number.
    """


@dataclass(kw_only=True)
class ManimNumberedCards(ManimScenePainting):
    """
    Numbered cards revealed one per beat, under a chapter header: a list the narration
    walks through.
    """

    heading: str
    """
    What the chapter is about, shown in the corner.
    """

    cards: tuple[NumberedCard, ...]
    """
    The cards, in the order they are revealed.
    """

    number: str = "01"
    """
    Which chapter it is, shown in the corner.
    """

    card_width: float = 3.4
    """
    How wide one card is, in Manim's units.
    """

    card_height: float = 1.6
    """
    How tall one card is, in Manim's units.
    """

    def beats(
        self, *, painter: ManimScenePainter, theme: VideoTheme
    ) -> list[tuple[ManimAnimationStep, ...]]:
        painter.add(
            ManimChapterHeader(
                number=self.number, title=self.heading, theme=theme
            ).built()
        )
        built = [
            ManimCard(
                heading=card.number,
                body=(card.words,),
                color=theme.accent,
                theme=theme,
                width=self.card_width,
                height=self.card_height,
            ).built()
            for card in self.cards
        ]
        VGroup(*built).arrange(RIGHT, buff=0.4)
        return [
            (ManimAnimationStep(drawn=(FadeIn(card, shift=UP * 0.3),)),)
            for card in built
        ]


# %% cards of a heading and lines


@dataclass(frozen=True, kw_only=True)
class CardText:
    """
    What one card says: a heading and the lines under it.
    """

    heading: str
    """
    What the card is about.
    """

    body: tuple[str, ...]
    """
    The lines under the heading, one per row.
    """


@dataclass(kw_only=True)
class ManimOverviewCards(ManimScenePainting):
    """
    Cards shown together, then held: what a video is about, in one frame.
    """

    heading: str
    """
    What the chapter is about, shown in the corner.
    """

    cards: tuple[CardText, ...]
    """
    The cards, from left to right.
    """

    number: str = "00"
    """
    Which chapter it is, shown in the corner.
    """

    def beats(
        self, *, painter: ManimScenePainter, theme: VideoTheme
    ) -> list[tuple[ManimAnimationStep, ...]]:
        painter.add(
            ManimChapterHeader(
                number=self.number, title=self.heading, theme=theme
            ).built()
        )
        built = [
            ManimCard(
                heading=card.heading,
                body=card.body,
                color=theme.accent,
                theme=theme,
            ).built()
            for card in self.cards
        ]
        VGroup(*built).arrange(RIGHT, buff=0.35)
        beats: list[tuple[ManimAnimationStep, ...]] = [
            (
                ManimAnimationStep(
                    drawn=tuple(FadeIn(card, shift=UP * 0.25) for card in built)
                ),
            )
        ]
        beats.extend((ManimAnimationStep(),) for _ in range(painter.beat_count - 1))
        return beats


# %% summary cards and a closing line


@dataclass(kw_only=True)
class ManimClosingCards(ManimScenePainting):
    """
    A card per point to take away, one per beat, replaced by a closing line on the last
    beat.
    """

    heading: str
    """
    What the chapter is about, shown in the corner.
    """

    points: tuple[CardText, ...]
    """
    The summary cards, in the order they are revealed.
    """

    farewell: str
    """
    The closing line, shown on the last beat.
    """

    number: str = "99"
    """
    Which chapter it is, shown in the corner.
    """

    farewell_size: float = 44.0
    """
    The height of the closing line's letters.
    """

    def beats(
        self, *, painter: ManimScenePainter, theme: VideoTheme
    ) -> list[tuple[ManimAnimationStep, ...]]:
        painter.add(
            ManimChapterHeader(
                number=self.number, title=self.heading, theme=theme
            ).built()
        )
        built = [
            ManimCard(
                heading=point.heading,
                body=point.body,
                color=theme.accent,
                theme=theme,
            ).built()
            for point in self.points
        ]
        shown = VGroup(*built).arrange(RIGHT, buff=0.35)
        beats: list[tuple[ManimAnimationStep, ...]] = [
            (ManimAnimationStep(drawn=(FadeIn(card, shift=UP * 0.25),)),)
            for card in built
        ]
        farewell = ManimHeadline(
            words=self.farewell,
            size=self.farewell_size,
            weight=ManimLetterWeight.BOLD,
            theme=theme,
        ).built()
        beats.append(
            (ManimAnimationStep(drawn=(ReplacementTransform(shown, farewell),)),)
        )
        return beats
