"""MusicAI Remote Script for Ableton Live 12 (GPL-3.0-or-later).

Install with `python ableton/install.py`, then in Live: Settings -> Link, Tempo
& MIDI -> Control Surface -> MusicAI (Input/Output: None).
"""

from .MusicAI import MusicAI


def create_instance(c_instance):
    return MusicAI(c_instance)
