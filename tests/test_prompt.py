import pytest

from interface.prompt import PromptError, parse_key, parse_prompt


@pytest.mark.parametrize("text, action, params", [
    ("analyze", "analyze", {}),
    ("tempo 132", "set_tempo", {"bpm": 132.0}),
    ("varia la pista 2 clip 1 con el bombo", "vary", {"track": 2, "clip": 1, "mode": "vary", "lock_kick": True}),
    ("continue track 2 clip 0 12 bars", "vary", {"mode": "continue", "bars": 12, "track": 2}),
    ("relleno", "vary", {"mode": "fill", "track": None}),
    ("regenera compases 1 a 3 de la pista 0 clip 2", "vary",
     {"mode": "infill", "start_bar": 1, "end_bar": 3, "track": 0, "clip": 2}),
    ("bajo en La menor para la pista 3", "accompany", {"part": "bass", "key": "A", "scale": "minor", "track": 3}),
    ("pad en Fa# menor", "accompany", {"part": "pad", "key": "F#", "scale": "minor"}),
    ("transpose track 1 clip 0 -2", "transpose", {"track": 1, "clip": 0, "semitones": -2}),
    ("dark hypnotic track in F minor, 128 bpm, 32 bars", "arrange",
     {"style": "hypnotic", "key": "F", "scale": "minor", "bpm": 128, "bars": 32}),
    ("tema industrial oscuro en Mi frigio a 140", "arrange",
     {"style": "industrial", "key": "E", "scale": "phrygian", "bpm": 140}),
    ("hard groove drums, loose and wild, 16 bars", "drums",
     {"style": "hard_groove", "bars": 16, "temperature": 1.15, "quantize": 0.2}),
])
def test_prompts(text, action, params):
    r = parse_prompt(text)
    assert r["action"] == action
    for k, v in params.items():
        assert r["params"][k] == v, (k, r)


def test_keys():
    assert parse_key("in Bb dorian") == ("A#", "dorian")
    assert parse_key("tema en Am") == ("A", "minor")
    assert parse_key("en sol") == ("G", None)
    assert parse_key("no key here") == (None, None)


@pytest.mark.parametrize("bad", ["", "hola", "tempo 5000", "transpose track 1", "infill bars", "track at 300"])
def test_errors(bad):
    with pytest.raises(PromptError):
        parse_prompt(bad)


def test_song_prompts():
    assert parse_prompt("canción hipnótica en Fa menor")["action"] == "song"
    assert parse_prompt("industrial song with intro, 140 bpm")["params"]["bpm"] == 140
    assert parse_prompt("dark hypnotic track in F minor")["action"] == "arrange"


def test_song_forms():
    assert parse_prompt("hypnotic dj tool in G")["params"]["form"] == "dj"
    r = parse_prompt("versión larga industrial en Mi")
    assert r["action"] == "song" and r["params"]["form"] == "extended"


def test_song_in_the_timeline():
    r = parse_prompt("canción hipnótica en Fa menor en el arrangement")
    assert r["action"] == "song" and r["params"]["arrangement"] is True
