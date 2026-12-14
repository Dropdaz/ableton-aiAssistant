"""Quick audio preview of generated MIDI, with no instruments to install.

A tiny numpy synthesizer: sine kick with a pitch drop, noise hats/claps/snares,
pitched noise and sine percussion, additive-saw bass and detuned pads. It is
only meant to check rhythm, structure and harmony away from Live (on the phone,
in a browser); the real sound comes from Live's instruments.

Usage:
    python render_audio.py generated/songs/hypnotic_F_minor_132bpm_011/full_song.mid
    python render_audio.py drums.mid bass.mid pad.mid --out preview.wav    # mixed together
"""

import argparse
import wave
from pathlib import Path

import numpy as np
from symusic import Score

SR = 44100
RNG = np.random.default_rng(0)


def _env(n, attack, decay_s):
    t = np.arange(n) / SR
    a = np.minimum(1.0, t / max(attack, 1e-4))
    return a * np.exp(-t / max(decay_s, 1e-4))


def _noise(n):
    return RNG.uniform(-1, 1, n)


def _highpass(x):
    return np.diff(x, prepend=0.0)


def _smooth(x, k):
    return np.convolve(x, np.ones(k) / k, mode="same")


def kick(vel):
    n = int(0.35 * SR)
    t = np.arange(n) / SR
    freq = 48 + 110 * np.exp(-t * 28)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    body = np.sin(phase) * np.exp(-t * 7)
    click = _highpass(_noise(n)) * np.exp(-t * 300) * 0.3
    return vel * (body + click)


def hat(vel, open_=False):
    n = int((0.35 if open_ else 0.06) * SR)
    x = _highpass(_highpass(_noise(n)))
    return vel * 0.25 * x * _env(n, 0.001, 0.12 if open_ else 0.018)


def clap(vel, snare=False):
    n = int(0.25 * SR)
    x = _highpass(_noise(n)) * 0.6
    env = _env(n, 0.001, 0.06 if snare else 0.09)
    if not snare:                                       # three quick hits then the tail
        for d in (0.0, 0.011, 0.022):
            i = int(d * SR)
            env[i:i + int(0.008 * SR)] += 0.8
    out = x * env
    if snare:
        t = np.arange(n) / SR
        out += np.sin(2 * np.pi * 185 * t) * np.exp(-t * 30) * 0.5
    return vel * 0.5 * out


def tone_perc(vel, freq, decay=0.12, metallic=False):
    n = int(decay * 3 * SR)
    t = np.arange(n) / SR
    x = np.sin(2 * np.pi * freq * t)
    if metallic:
        x += 0.6 * np.sin(2 * np.pi * freq * 1.47 * t) + 0.4 * np.sin(2 * np.pi * freq * 2.09 * t)
    return vel * 0.35 * x * np.exp(-t / decay)


def drum(pitch, vel):
    if pitch in (35, 36):
        return kick(vel)
    if pitch in (42, 44):
        return hat(vel)
    if pitch in (46,):
        return hat(vel, open_=True)
    if pitch in (39,):
        return clap(vel)
    if pitch in (38, 40):
        return clap(vel, snare=True)
    if pitch in (49, 57, 51, 59, 53):                   # cymbals and rides
        return hat(vel * 0.7, open_=True)
    if pitch in (37, 75, 76, 77):                       # rim, claves, blocks
        return tone_perc(vel, 1700 if pitch == 37 else 2500, 0.03)
    if pitch in (56, 54, 70, 69):                       # cowbell, tambourine, shaker
        return tone_perc(vel, 800, 0.08, metallic=True) if pitch == 56 else hat(vel * 0.6)
    if 41 <= pitch <= 50:                               # toms
        return tone_perc(vel, 70 + (pitch - 41) * 18, 0.18)
    if 60 <= pitch <= 64:                               # bongos, congas
        return tone_perc(vel, 180 + (64 - pitch) * 60, 0.1)
    return tone_perc(vel, 400, 0.05)


def midi_hz(p):
    return 440.0 * 2 ** ((p - 69) / 12)


_TABLES = {}


def saw(freq, n, harmonics):
    """Band-limited saw (first `harmonics` partials) read from a one-period wavetable."""
    harmonics = max(1, min(harmonics, int(SR / 2.2 / freq)))
    if harmonics not in _TABLES:
        ph = np.arange(4096) / 4096
        _TABLES[harmonics] = sum(np.sin(2 * np.pi * k * ph) / k for k in range(1, harmonics + 1))
    idx = (np.arange(n) * (freq / SR * 4096)).astype(np.int64) % 4096
    return _TABLES[harmonics][idx]


def bass(pitch, vel, dur):
    n = int((dur + 0.05) * SR)
    x = saw(midi_hz(pitch), n, 7) * 0.5 + np.sin(2 * np.pi * midi_hz(pitch) * np.arange(n) / SR) * 0.5
    env = np.minimum(1.0, np.arange(n) / (0.004 * SR)) * np.exp(-np.arange(n) / SR / 0.35)
    rel = int(0.05 * SR)
    env[-rel:] *= np.linspace(1, 0, rel)
    return vel * 0.45 * x * env


def pad(pitch, vel, dur):
    n = int((dur + 0.6) * SR)
    f = midi_hz(pitch)
    x = sum(saw(f * d, n, 5) for d in (0.997, 1.0, 1.004)) / 3
    t = np.arange(n) / SR
    env = np.minimum(1.0, t / 0.8) * np.where(t < dur, 1.0, np.exp(-(t - dur) / 0.25))
    return vel * 0.12 * x * env


def pluck(pitch, vel, dur):
    """Short filtered saw for stabs: fast attack, quick decay, a softer copy 3/16 later (a hint of echo)."""
    n = int((dur + 0.35) * SR)
    f = midi_hz(pitch)
    x = (saw(f * 0.998, n, 8) + saw(f * 1.003, n, 8)) / 2
    t = np.arange(n) / SR
    env = np.minimum(1.0, t / 0.003) * np.exp(-t / max(0.06, dur * 0.6))
    y = vel * 0.1 * x * env
    lag = int(0.09 * SR)
    if n > lag:
        y[lag:] += 0.35 * y[:-lag]
    return y


def reverb(x: np.ndarray, seconds: float = 1.8, seed: int = 1) -> np.ndarray:
    """Stereo convolution with decaying noise (a different tail per side), via FFT."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    decay = np.exp(-t * 6.9 / seconds)                  # -60 dB at `seconds`
    pre = int(0.02 * SR)                                 # 20 ms pre-delay
    out = np.zeros_like(x)
    size = 1 << int(np.ceil(np.log2(len(x) + n + pre)))
    for ch in range(x.shape[1]):
        ir = np.zeros(n + pre)
        ir[pre:] = _smooth(rng.uniform(-1, 1, n), 3) * decay
        ir /= np.sqrt(np.sum(ir ** 2)) or 1.0
        y = np.fft.irfft(np.fft.rfft(x[:, ch], size) * np.fft.rfft(ir, size), size)
        out[:, ch] = y[:len(x)]
    return out * 0.6


def render(scores: list[Score], tail: float = 1.5) -> np.ndarray:
    events, end = [], 0.0
    for score in scores:
        tempo = score.tempos[0].qpm if len(score.tempos) else 120.0
        sec = 60.0 / tempo / score.ticks_per_quarter
        for track in score.tracks:
            kind = "drums" if track.is_drum else "stab" if track.name == "Stab" else \
                ("bass" if track.notes and np.median([n.pitch for n in track.notes]) < 48 else "pad")
            for n in track.notes:
                t, d = n.time * sec, n.duration * sec
                events.append((kind, t, d, n.pitch, n.velocity / 127))
                end = max(end, t + d)
    out = np.zeros((int((end + tail) * SR), 2))
    wet = np.zeros_like(out)                             # pads and stabs also go to a reverb
    pan = {"drums": (1.0, 1.0), "bass": (1.0, 1.0), "pad": (0.8, 1.0), "stab": (0.9, 0.75)}
    cache = {}
    for kind, t, d, p, v in events:
        # identical hits are synthesized once: velocity in 32 steps, lengths in 10 ms steps
        k = (kind, p, round(v * 32), 0 if kind == "drums" else round(d * 100))
        if k not in cache:
            vq, dq = k[2] / 32, k[3] / 100
            cache[k] = (drum(p, vq) if kind == "drums" else bass(p, vq, dq) if kind == "bass"
                        else pluck(p, vq, dq) if kind == "stab" else pad(p, vq, dq))
        x = cache[k]
        i = int(t * SR)
        x = x[: len(out) - i]
        l, r = pan[kind]
        if kind == "pad":                                # spread voices across the stereo field
            l, r = (0.7, 1.0) if p % 2 else (1.0, 0.7)
        out[i:i + len(x), 0] += x * l
        out[i:i + len(x), 1] += x * r
        if kind in ("pad", "stab"):
            send = 0.5 if kind == "pad" else 0.35
            wet[i:i + len(x), 0] += x * l * send
            wet[i:i + len(x), 1] += x * r * send
    if np.any(wet):
        out += reverb(wet)
    peak = np.max(np.abs(out)) or 1.0
    return np.tanh(out / peak * 1.4) * 0.89              # gentle saturation instead of hard clipping


def write_wav(audio: np.ndarray, path: Path):
    data = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data.tobytes())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("midi", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, default=None, help="default: next to the first file, .wav")
    args = ap.parse_args(argv)
    out = args.out or args.midi[0].with_suffix(".wav")
    audio = render([Score(str(p)) for p in args.midi])
    write_wav(audio, out)
    print(f"{out}: {len(audio) / SR:.1f} s")


if __name__ == "__main__":
    main()
