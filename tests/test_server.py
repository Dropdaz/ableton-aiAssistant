import json
import threading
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
        assert json.loads(r.read())["styles"] == ["hard_groove", "hypnotic", "industrial"]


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
