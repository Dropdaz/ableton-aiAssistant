import json
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
import torch
from anticipation.vocab import VOCAB_SIZE
from transformers import GPT2Config, GPT2LMHeadModel

from model.velocity import VelocityModel
from server.app import Generator, make_handler


@pytest.fixture()
def server(tmp_path):
    torch.manual_seed(0)
    gen = Generator.__new__(Generator)          # skip loading the real model
    gen.model_path = "tiny-test"
    gen.model = GPT2LMHeadModel(GPT2Config(vocab_size=VOCAB_SIZE, n_embd=32, n_layer=1, n_head=2)).eval()
    gen.velocity = VelocityModel({})
    gen.out_dir = tmp_path
    gen.lock = threading.Lock()
    gen._bass_model = gen.model
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(gen))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_web_page(server):
    with urllib.request.urlopen(server + "/") as r:
        assert b"MusicAI" in r.read()


def test_health(server):
    with urllib.request.urlopen(server + "/health") as r:
        assert json.loads(r.read())["styles"] == ["experimental", "hard_groove", "hypnotic", "industrial"]


def test_generate_writes_midi_and_validates(server):
    code, body = post(server + "/generate", {"style": "hypnotic", "bars": 2, "seed_bars": 1, "seed": 1, "dry_run": True})
    assert code == 200, body
    assert Path(body["result"]["file"]).exists() and body["result"]["ableton"]["beats"] >= 4
    code, body = post(server + "/generate", {"style": "industrial", "bars": 3, "seed_bars": 1, "seed": 2,
                                             "bass_key": "E", "dry_run": True})
    assert code == 200, body
    assert Path(body["result"]["bass"]["file"]).exists() and "ableton_bass" in body["result"]
    assert post(server + "/generate", {"style": "polka"})[0] == 400
    assert "bars" in post(server + "/generate", {"bars": 1000})[1]["error"]


# ------------------------------------------------------------ actions on a fake open set
from live_fakes import Client, song_with_drum_loop  # noqa: E402
from server.app import Generator as _Gen  # noqa: E402


@pytest.fixture()
def live_server(server, monkeypatch):
    s = song_with_drum_loop(monkeypatch)
    monkeypatch.setattr(_Gen, "client", staticmethod(lambda req: Client(s)))
    return server, s


def test_live_overview_and_analyze(live_server):
    url, song = live_server
    with urllib.request.urlopen(url + "/live") as r:
        body = json.loads(r.read())
    assert body["result"]["selection"]["clip_index"] == 0
    code, body = post(url + "/prompt", {"text": "analiza"})
    assert code == 200 and body["result"]["parsed"]["action"] == "analyze"
    assert body["result"]["result"]["report"]["tracks"][0]["main_clip"]["role"] in ("drums", "percussion-like")


def test_transpose_vary_and_pad_go_to_new_clips(live_server):
    url, song = live_server
    original = list(song.tracks[0].clip_slots[0].clip.notes)
    code, body = post(url + "/prompt", {"text": "transpose track 0 clip 0 +2"})
    assert code == 200, body
    new = song.tracks[0].clip_slots[1].clip
    assert new.name == "loop +2" and sorted(n[0] for n in new.notes)[0] == 38
    code, body = post(url + "/vary", {"seed": 1})                      # the selected clip
    assert code == 200, body
    assert song.tracks[0].clip_slots[0].clip.notes == original         # source untouched
    code, body = post(url + "/accompany", {"part": "pad", "key": "F", "scale": "minor", "seed": 2})
    assert code == 200, body
    pad_track = song.tracks[body["result"]["ableton"]["track_index"]]
    assert pad_track.name == "AI pad F" and pad_track.clip_slots[0].clip.notes
    assert any("Hybrid Reverb" in w for w in body["result"]["warnings"])   # not in the fake browser


def test_prompt_arrange_rules_only_and_errors(live_server):
    url, song = live_server
    code, body = post(url + "/arrange", {"style": "industrial", "key": "E", "bars": 8, "rules_only": True,
                                          "seed": 3, "dry_run": True})
    assert code == 200, body
    assert Path(body["result"]["script"]).exists() and set(body["result"]["files"]) == {"drums", "bass", "pad", "stab"}
    assert post(url + "/prompt", {"text": "hola"})[0] == 400
    assert post(url + "/transpose", {"semitones": 99})[0] == 400
    assert post(url + "/arrange", {"bars": 64})[0] == 400


def test_fill_and_infill_keep_the_rest_of_the_clip(live_server):
    url, song = live_server
    original = list(song.tracks[0].clip_slots[0].clip.notes)
    code, body = post(url + "/prompt", {"text": "relleno"})
    assert code == 200, body
    new = song.tracks[0].clip_slots[body["result"]["result"]["ableton"]["clip_index"]].clip
    assert new.length == 4.0
    first_half = sorted((n[0], n[1]) for n in new.notes if n[1] < 2.0)
    assert first_half == sorted((n[0], n[1]) for n in original if n[1] < 2.0)   # only the last 2 beats change
    code, body = post(url + "/vary", {"mode": "infill", "start_bar": 0, "end_bar": 1, "seed": 4})
    assert code == 200, body
    assert post(url + "/vary", {"mode": "infill", "start_bar": 0, "end_bar": 9})[0] == 400
    assert song.tracks[0].clip_slots[0].clip.notes == original


def test_song_endpoint_rules_only(live_server):
    url, song = live_server
    rows = len(song.scenes)
    code, body = post(url + "/song", {"style": "hypnotic", "key": "G", "rules_only": True, "seed": 1, "ableton": True})
    assert code == 200, body
    assert len(song.scenes) == rows + 5 and body["result"]["bars"] == 112


def test_audio_preview_served_only_from_generated(live_server, tmp_path_factory):
    url, _ = live_server
    code, body = post(url + "/arrange", {"style": "industrial", "key": "E", "bars": 8, "rules_only": True, "seed": 2})
    assert code == 200, body
    preview = body["result"]["preview"]
    with urllib.request.urlopen(url + "/audio?path=" + urllib.parse.quote(preview)) as r:
        assert r.headers["Content-Type"] == "audio/wav" and r.read(4) == b"RIFF"
    outside = tmp_path_factory.mktemp("elsewhere") / "x.wav"
    outside.write_bytes(b"RIFF")
    for bad in (str(outside), preview.replace(".wav", ".mid"), "../../README.md"):
        try:
            urllib.request.urlopen(url + "/audio?path=" + urllib.parse.quote(bad))
            assert False, bad
        except urllib.error.HTTPError as e:
            assert e.code == 404


def test_generation_survives_live_being_closed(server, monkeypatch):
    from ableton.client import LiveError

    def closed(req):
        raise LiveError("Cannot reach Ableton")
    monkeypatch.setattr(_Gen, "client", staticmethod(closed))
    code, body = post(server + "/song", {"style": "hypnotic", "key": "A", "rules_only": True, "seed": 4, "ableton": True})
    assert code == 200, body
    assert "Cannot reach" in body["result"]["ableton_error"] and Path(body["result"]["script"]).exists()


def test_page_script_has_no_raw_newlines_in_strings():
    """A string literal broken over two lines kills every button of the page."""
    import re
    html = (Path(__file__).resolve().parent.parent / "server" / "index.html").read_text(encoding="utf-8")
    script = html.split("<script>", 1)[1].split("</script>", 1)[0]
    for line in script.splitlines():
        code = re.sub(r"`[^`]*`|'[^']*'", "", line)            # template and single-quoted literals
        assert code.count('"') % 2 == 0, line


def test_song_matches_the_open_set(live_server):
    url, song = live_server
    song.tempo = 64.0                                    # half time: doubled into the techno range
    code, body = post(url + "/prompt", {"text": "hypnotic song that fits my set", "rules_only": True, "ableton": False})
    assert code == 200, body
    r = body["result"]["result"]
    assert r["matched"]["bpm"] == 128 and r["bpm"] == 128


def test_history_and_send_later(live_server):
    url, song = live_server
    code, body = post(url + "/song", {"style": "industrial", "key": "E", "rules_only": True, "seed": 6})
    assert code == 200, body
    with urllib.request.urlopen(url + "/history") as r:
        items = json.loads(r.read())["result"]["items"]
    item = next(i for i in items if i["script"] == body["result"]["script"])
    assert item["kind"] == "song" and item["preview"].endswith("full_song.wav")
    assert len({i["script"] for i in items}) == len(items)
    tracks = len(song.tracks)
    code, sent = post(url + "/send", {"script": item["script"]})
    assert code == 200, sent
    assert len(song.tracks) == tracks + 4
    code, bad = post(url + "/send", {"script": str(Path(__file__))})
    assert code == 400


def test_vary_a_chord_clip_uses_the_pitched_path(live_server):
    from live_fakes import Clip
    url, song = live_server
    song.create_midi_track(-1)                            # a user track with a chord clip
    chords = [(p, float(b * 2), 1.5, 90.0, False) for b in range(2) for p in (53, 56, 60, 63)]
    song.tracks[1].clip_slots[0].clip = Clip(4.0, chords)
    song.tracks[1].clip_slots[0].clip.name = "chords"
    code, body = post(url + "/vary", {"track": 1, "clip": 0, "mode": "vary", "seed": 3})
    assert code == 200, body
    assert body["result"]["clip_kind"] == "chords"
    code, body = post(url + "/vary", {"track": 1, "clip": 0, "mode": "fill"})
    assert code == 400 and "drum clips" in body["error"]
    code, body = post(url + "/vary", {"track": 0, "clip": 0, "mode": "vary", "seed": 1})
    assert code == 200 and body["result"]["clip_kind"] == "drums"


def test_bass_for_a_chord_clip_follows_its_chords(live_server):
    from live_fakes import Clip
    url, song = live_server
    song.create_midi_track(-1)
    # F minor, then Db major, two bars each
    chords = [(p, 0.0, 8.0, 90.0, False) for p in (53, 56, 60)] + [(p, 8.0, 8.0, 90.0, False) for p in (49, 53, 56)]
    song.tracks[1].clip_slots[0].clip = Clip(16.0, chords)
    code, body = post(url + "/accompany", {"track": 1, "clip": 0, "part": "bass", "key": "F", "scale": "minor",
                                           "style": "hypnotic", "seed": 2})
    assert code == 200, body
    assert body["result"]["follows"] == "the clip's chords"
    from symusic import Score
    notes = Score(body["result"]["file"]).tracks[0].notes
    tpq = 480
    second = [n.pitch % 12 for n in notes if 8 * tpq <= n.time < 16 * tpq]
    assert second and sum(p == 1 for p in second) > len(second) / 2      # Db under the Db chord


def test_results_carry_a_readable_summary(live_server):
    url, song = live_server
    code, body = post(url + "/prompt", {"text": "industrial song in E", "rules_only": True, "ableton": False})
    assert code == 200, body
    text = body["result"]["text"]
    assert text.startswith("Song: industrial in E") and "Files:" in text and "\n" in text
