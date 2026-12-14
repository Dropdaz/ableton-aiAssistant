import wave

import numpy as np
from symusic import Note, Score, Tempo, Track

from render_audio import SR, render, write_wav


def test_render_drums_bass_pad(tmp_path):
    s = Score(480)
    s.tempos.append(Tempo(0, 120.0))
    d, b, p = Track("d", 0, True), Track("b", 38, False), Track("p", 89, False)
    for i in range(8):
        d.notes.append(Note(i * 480, 60, 36, 120))
        d.notes.append(Note(i * 480 + 240, 60, 42, 80))
        b.notes.append(Note(i * 480 + 240, 200, 29, 100))
    p.notes.append(Note(0, 8 * 480, 60, 70))
    s.tracks.extend([d, b, p])
    audio = render([s])
    assert audio.shape[1] == 2 and abs(len(audio) / SR - 5.5) < 0.6
    assert np.max(np.abs(audio)) <= 0.9 and np.sqrt((audio ** 2).mean()) > 0.02
    write_wav(audio, tmp_path / "x.wav")
    with wave.open(str(tmp_path / "x.wav")) as w:
        assert w.getnchannels() == 2 and w.getframerate() == SR
