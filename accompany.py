"""A new part for an existing clip: bass, pad or stabs (phase 6).

  drum clip    bass (base model, locked to the drums), pad, or stabs on a pad progression
  chord clip   bass and stabs that follow the clip's own chords (looped); a pad of its own

The server uses make_part() on the clip selected in Live. From the command line it works
offline on a clip of a .als file (only read), and writes the new part, the source clip and a
WAV preview of both together:

    python accompany.py --als "My Song Project/My Song.als" --track Strum --part bass
    python accompany.py --als set.als --track 2 --part stab --key F --scale minor --style hypnotic
"""

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "data")]

from symusic import Score, Tempo  # noqa: E402

PARTS = ("bass", "pad", "stab")


def style_for_tempo(bpm: float) -> str:
    return "hypnotic" if bpm < 134 else "industrial" if bpm >= 145 else "hard_groove"


def make_part(notes: list[dict], length: float, loop_beats: float, bpm: float, part: str, key: str,
              scale: str | None, style: str, seed: int, bass_model=None, harmony=None):
    """-> (score, energy per bar, bars, follows_clip_chords).

    notes: the clip's notes as Live gives them (start / duration in beats).
    bass_model: a function returning the base model (only called for a bass over drums).
    """
    from arrange import score_notes
    from automation.curves import energy_per_bar
    from continue_clip import loop_to, notes_to_score, pitched_role
    from techno_pad import pad
    if part not in PARTS:
        raise ValueError(f"part must be one of {PARTS}")
    bars = max(4, min(32, int(math.ceil(loop_beats / 4))))
    chords = None
    if pitched_role(notes, length) == "chords":
        # a chord clip: the new part follows these chords (looped), not a progression of its own
        chords = loop_to(notes_to_score(notes, bpm, 4), loop_beats, bars * 4)
        chords.tracks[0].name = "Pad"
    source = loop_to(notes_to_score(notes, bpm), loop_beats, bars * 4)
    # no drums to read the energy from on a chord clip: keep everything open
    energy = [1.0] * bars if chords is not None else energy_per_bar(score_notes(source), bars)
    follows = chords is not None and part != "pad"
    if part == "bass" and chords is not None:
        from techno_bass import bassline, follow_chords
        score = follow_chords(bassline(style, key, bars, bpm, seed, scale), chords, key)
    elif part == "bass":
        from generate_bass import generate_bass
        tr, _ = generate_bass(bass_model(), source, style, key, scale, seed_bars=min(2, bars - 1), seed=seed)
        score = Score(480)
        score.tempos.append(Tempo(0, float(bpm)))
        score.tracks.append(tr)
    elif part == "stab":
        from techno_stab import stab
        if chords is None:
            chords = pad(style, key, bars, bpm, seed, scale, harmony=harmony)
        score = stab(style, key, chords, bars, bpm, seed, scale, rest_bars=0)
    else:
        score = pad(style, key, bars, bpm, seed, scale, harmony=harmony)
    return score, energy, bars, follows


def _pick(live_set: dict, track: str, clip: int | None):
    """(track dict, clip dict): track by index or (part of its) name; clip by slot, else the longest."""
    tracks = live_set["tracks"]
    if track.isdigit():
        t = next((t for t in tracks if t["index"] == int(track)), None)
    else:
        t = next((t for t in tracks if t["name"].lower() == track.lower()), None) or \
            next((t for t in tracks if track.lower() in t["name"].lower()), None)
    if t is None or not t["clips"]:
        raise SystemExit(f"no track {track!r} with MIDI clips; tracks: {', '.join(x['name'] for x in tracks)}")
    if clip is not None:
        c = next((c for c in t["clips"] if c.get("slot") == clip), None)
        if c is None:
            raise SystemExit(f"track {t['name']!r} has no clip in slot {clip}")
    else:
        c = max(t["clips"], key=lambda c: len(c["notes"]))
    return t, c


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--als", required=True, type=Path, help="a Live set (only read)")
    ap.add_argument("--track", required=True, help="track index or name")
    ap.add_argument("--clip", type=int, default=None, help="session slot (default: the clip with most notes)")
    ap.add_argument("--part", choices=PARTS, default="bass")
    ap.add_argument("--key", default=None, help="default: detected in the set")
    ap.add_argument("--scale", default=None)
    ap.add_argument("--style", default=None, help="default: from the tempo")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-beats", type=float, default=32.0, help="use at most this much of the clip as the loop")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "generated" / "accompany")
    args = ap.parse_args(argv)

    from analysis.als_parser import read_als
    from analysis.report import analyze_set
    from continue_clip import notes_to_score, pitched_role
    from render_audio import render, write_wav
    live_set = read_als(args.als)
    t, c = _pick(live_set, args.track, args.clip)
    bpm = float(live_set["tempo"])
    key, scale = args.key, args.scale
    if key is None:
        suggestion = analyze_set(live_set).get("suggested_bass") or {}
        key, scale = suggestion.get("key", "A"), scale or suggestion.get("scale")
    style = args.style or style_for_tempo(bpm)
    loop_beats = min(c["length"], args.max_beats)
    notes = [n for n in c["notes"] if n["start"] < loop_beats and not n.get("mute")]

    def bass_model():
        from generate_bass import BASE_MODEL
        from model.amt import load_model
        return load_model(BASE_MODEL, "cpu")

    score, _, bars, follows = make_part(notes, c["length"], loop_beats, bpm, args.part, key, scale, style,
                                        args.seed, bass_model)
    out = args.out_dir / f"{t['name'].replace(' ', '_')}_{args.part}_{key.replace('#', 's')}_{args.seed:03d}"
    out.mkdir(parents=True, exist_ok=True)
    score.dump_midi(out / f"{args.part}.mid")
    from continue_clip import ROLE_PROGRAM, loop_to
    role = pitched_role(notes, c["length"])
    src = loop_to(notes_to_score(notes, bpm, ROLE_PROGRAM.get(role) if role else None), loop_beats, bars * 4)
    src.dump_midi(out / "source.mid")
    write_wav(render([src, score]), out / "preview.wav")
    print(f"{t['name']} / {c['name'] or 'clip'} ({role or 'drums'}), {bars} bars at {bpm:g} BPM, "
          f"{key} {scale or ''} {style}: {len(score.tracks[0].notes)} notes"
          + (" following the clip's chords" if follows else ""))
    print(f"wrote {out} (part, source and preview.wav)")
    return {"dir": str(out), "follows": follows}


if __name__ == "__main__":
    main()
