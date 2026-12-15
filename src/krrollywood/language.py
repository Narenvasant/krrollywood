"""
The languages a video is narrated and subtitled in.
"""

from __future__ import annotations

from enum import StrEnum

# %% languages


class Language(StrEnum):
    """
    A language, as its IETF BCP 47 tag.
    """

    AMERICAN_ENGLISH = "en-US"
    """
    English as spoken in the United States.
    """

    @property
    def three_letter_code(self) -> str:
        """
        The language's ISO 639-2 code, which tells a player what language an mp4 track
        is in; it does not tell regional varieties apart.
        """
        return {Language.AMERICAN_ENGLISH: "eng"}[self]
