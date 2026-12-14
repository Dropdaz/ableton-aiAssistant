"""Build a whole techno track as scenes: intro, groove A, breakdown, groove B, outro.

Each section is a row of NEW scenes appended at the end of the set (your
scenes and clips are untouched), with one clip per part (drums, bass, pad),
so the track can be played scene by scene or recorded into the Arrangement.

  intro      kick + hats of groove A, the pad fading in
  groove A   drums (fine-tuned model, structure mode), bass (model), pad
  breakdown  hats and percussion only, the pad in front, no bass
  groove B   a second take of drums and bass (another seed), pad
  outro      kick + hats of groove B, the pad fading out

Forms (--form):
  classic    intro 16, groove A 32, breakdown 16, groove B 32, outro 16   (112 bars)
  extended   classic with a third take, "peak", after groove B            (144 bars)
  dj         32-bar drums-only intro and outro to mix in and out          (144 bars)

The last two bars of every breakdown build up: a snare roll from 8ths to
32nds with a crescendo, into the return of the kick.

Automation is computed over the whole track from the drums' energy and then
cut per clip, so the filter opens across phrases, closes in the breakdown,
and the reverb swells into the return of the kick.

Usage:
    python build_song.py --style hypnotic --key F
    python build_song.py --style industrial --key E --rules-only --ableton
    python build_song.py --style hard_groove --key A --ableton --kit 909
    python build_song.py --style hypnotic --key G --form dj
"""

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "data"))

from symusic import Note, Score, Tempo, Track  # noqa: E402

from arrange import CHAINS, DRUM_CHAIN, KITS, PARTS, automation_for, check_parts, make_parts, score_notes  # noqa: E402
from automation.curves import BEATS_PER_BAR, energy_per_bar, volume_fade  # noqa: E402
from session import language as L  # noqa: E402
from techno_bass import STYLE_SCALE, follow_chords  # noqa: E402
from techno_pad import pad  # noqa: E402
from techno_stab import stab  # noqa: E402

# (section, bars, take, first bar of the take, kind); a take is one 32-bar generation.
FORMS = {
    "classic": [("intro", 16, "A", 0, "intro"), ("groove A", 32, "A", 0, "groove"),
                ("breakdown", 16, "A", 16, "breakdown"), ("groove B", 32, "B", 0, "groove"),
                ("outro", 16, "B", 16, "outro")],
    "extended": [("intro", 16, "A", 0, "intro"), ("groove A", 32, "A", 0, "groove"),
                 ("breakdown", 16, "A", 16, "breakdown"), ("groove B", 32, "B", 0, "groove"),
                 ("peak", 32, "C", 0, "groove"), ("outro", 16, "C", 16, "outro")],
    "dj": [("intro", 32, "A", 0, "drums"), ("groove A", 32, "A", 0, "groove"),
           ("breakdown", 16, "A", 16, "breakdown"), ("groove B", 32, "B", 0, "groove"),
           ("outro", 32, "B", 0, "drums")],
}
SECTIONS = [(name, bars) for name, bars, *_ in FORMS["classic"]]
SNARE = 38


def sections(form: str = "classic"):
    return [(name, bars) for name, bars, *_ in FORMS[form]]
KICK_AND_HATS = {35, 36, 42, 44, 46}
NO_KICK_SNARE = lambda p: p not in {35, 36, 38, 39, 40}  # noqa: E731
TPQ = 480


def _filtered(score: Score, keep, start_bar: int, bars: int, bpm: float) -> Score:
    """Bars [start_bar, start_bar + bars) of a drum score, only the pitches `keep` accepts."""
    keep_fn = keep if callable(keep) else (lambda p: p in keep)
    lo, hi = start_bar * 4 * TPQ, (start_bar + bars) * 4 * TPQ
    tr = Track("Drums", 0, True)
    for t in score.tracks:
        for n in t.notes:
            if lo <= n.time < hi and keep_fn(n.pitch):
                tr.notes.append(Note(n.time - lo, n.duration, n.pitch, n.velocity))
    out = Score(TPQ)
    out.tempos.append(Tempo(0, float(bpm)))
    out.tracks.append(tr)
    return out


def slice_points(points, t0: float, t1: float):
    """The part of a curve between t0 and t1, shifted to start at 0, with interpolated ends."""
    def value_at(t):
        if t <= points[0][0]:
            return points[0][1]
        for (a, va), (b, vb) in zip(points, points[1:]):
            if a <= t <= b:
                return va if b == a else va + (vb - va) * (t - a) / (b - a)
        return points[-1][1]
    inner = [(t - t0, v) for t, v in points if t0 < t < t1]
    return [(0.0, value_at(t0))] + inner + [(t1 - t0, value_at(t1))]


def build_up(score: Score, bars: int, roll_bars: int = 2) -> Score:
    """Add a snare roll over the last `roll_bars` bars: 8ths, then 16ths, then 32nds, louder and louder."""
    tr = score.tracks[0]
    start = (bars - roll_bars) * 4 * TPQ
    end = bars * 4 * TPQ
    t = start
    while t < end:
        x = (t - start) / (end - start)
        step = TPQ // 2 if x < 0.5 else TPQ // 4 if x < 0.85 else TPQ // 8
        tr.notes.append(Note(t, step // 2, SNARE, round(45 + 75 * x)))
        t += step
    tr.notes.sort(key=lambda n: (n.time, n.pitch))
    return score


def make_song(style, key, seed, bpm=None, rules_only=False, scale=None, models=None, log=print, form="classic",
              harmony=None, need=PARTS):
    """section -> part -> Score, and the tempo."""
    takes = {}
    for i, take in enumerate(sorted({t for _, _, t, _, _ in FORMS[form]})):
        takes[take], bpm = make_parts(style, key, 32, seed + i, bpm, rules_only, log, scale, models, harmony,
                                      follow=False, need=need)
    song = {}
    first_groove = next(n for n, _, _, _, k in FORMS[form] if k == "groove")
    for i, (name, bars, take, first, kind) in enumerate(FORMS[form]):
        parts = takes[take]
        pad_part = pad(style, key, bars, bpm, seed + i, scale, harmony=harmony)
        if kind == "groove":
            song[name] = {"drums": _filtered(parts["drums"], lambda p: True, first, bars, bpm),
                          "bass": follow_chords(parts["bass"], pad_part, key), "pad": pad_part,
                          # the stab enters after 8 bars of the first groove, then plays throughout
                          "stab": stab(style, key, pad_part, bars, bpm, seed + i + 7, scale,
                                       rest_bars=8 if name == first_groove else 0)}
        elif kind == "breakdown":
            song[name] = {"drums": build_up(_filtered(parts["drums"], NO_KICK_SNARE, first, bars, bpm), bars),
                          "pad": pad_part,
                          # a teaser of the stab in the last 4 bars, under the still-closed filter
                          "stab": stab(style, key, pad_part, bars, bpm, seed + i + 7, scale,
                                       rest_bars=max(0, bars - 4))}
        elif kind == "drums":
            song[name] = {"drums": _filtered(parts["drums"], lambda p: True, first, bars, bpm)}
        else:  # intro / outro
            song[name] = {"drums": _filtered(parts["drums"], KICK_AND_HATS, first, bars, bpm), "pad": pad_part}
    return song, bpm


def song_script(style, key, bpm, files: dict, energy, seed, kit="", profile=None, form="classic") -> list:
    """Session-language statements for the whole song. files: section -> part -> file name."""
    SECTIONS = sections(form)
    total_bars = sum(b for _, b in SECTIONS)
    lanes = automation_for(style, energy, seed, profile)
    # whole-song fades for the pad replace the per-arrangement one
    lanes["pad"] = [ln for ln in lanes["pad"] if ln[:2] != ("mixer", "volume")]
    lanes["pad"].append(("mixer", "volume", volume_fade(total_bars, fade_in_bars=8, fade_out_bars=8, level=0.75)))
    ops = [L.Tempo(bpm)]
    scene_handles = {}
    for i, (name, _) in enumerate(SECTIONS):
        handle = f"s{i}"
        scene_handles[name] = handle
        ops.append(L.SceneOp(handle, f"AI {name}"))
    for part in (p for p in PARTS if any(p in f for f in files.values())):
        ops.append(L.TrackOp(part, f"AI {part} ({style}, {key})"))
        if part == "drums":
            ops.append(L.KitOp(part, kit or KITS.get(style, "")))
            ops.extend(L.DeviceOp(part, d) for d in DRUM_CHAIN)
        else:
            ops.extend(L.DeviceOp(part, d) for d in CHAINS[part][style])
        start = 0
        for name, bars in SECTIONS:
            if part in files[name]:
                length = float(bars * BEATS_PER_BAR)
                ops.append(L.ClipOp(part, length, f"{name} {part}", scene_handles[name]))
                ops.append(L.NotesFileOp(part, files[name][part]))
                t0 = start * BEATS_PER_BAR
                for device, control, points in lanes[part]:
                    cut = slice_points(points, t0, t0 + length)
                    ops.append(L.AutomateOp(part, device, control, [(round(t, 3), round(v, 4)) for t, v in cut]))
            start += bars
    return ops


def as_arrangement(ops: list) -> list:
    """The same song laid out in the Arrangement instead of scenes: each scene becomes a stretch of
    the timeline as long as its longest clip, one after another from bar 1 (Live 12.1+)."""
    order = [op.handle for op in ops if isinstance(op, L.SceneOp)]
    length = {h: 0.0 for h in order}
    for op in ops:
        if isinstance(op, L.ClipOp) and op.scene:
            length[op.scene] = max(length[op.scene], op.length)
    start, t = {}, 0.0
    for h in order:
        start[h], t = t, t + length[h]
    out = []
    for op in ops:
        if isinstance(op, L.SceneOp):
            continue
        if isinstance(op, L.ClipOp) and op.scene:
            op = L.ClipOp(op.handle, op.length, op.name, None, start[op.scene])
        out.append(op)
    return out


def send_song(live, script: Path, arrangement: bool = False, log=print) -> dict:
    """Build a song.txt in Live, as scenes (default) or straight into the Arrangement."""
    from session.decoder import Decoder
    ops = L.parse(Path(script).read_text(encoding="utf-8"))
    if arrangement:
        ops = as_arrangement(ops)
    dec = Decoder(live, base_dir=Path(script).parent, strict=False, log=log)
    return {"tracks": dec.run(ops), "warnings": dec.warnings}


def render_full(song: dict, bpm: float, form: str = "classic") -> Score:
    """All sections one after another in a single multi-track MIDI file (to listen without Live)."""
    SECTIONS = sections(form)
    tracks = {"drums": Track("Drums", 0, True), "bass": Track("Bass", 38, False), "pad": Track("Pad", 89, False),
              "stab": Track("Stab", 81, False)}
    offset = 0
    for name, bars in SECTIONS:
        for part, score in song[name].items():
            scale = TPQ / score.ticks_per_quarter
            for t in score.tracks:
                for n in t.notes:
                    tracks[part].notes.append(Note(offset + round(n.time * scale), max(1, round(n.duration * scale)),
                                                   n.pitch, n.velocity))
        offset += bars * 4 * TPQ
    out = Score(TPQ)
    out.tempos.append(Tempo(0, float(bpm)))
    for t in tracks.values():
        t.notes.sort(key=lambda n: (n.time, n.pitch))
        out.tracks.append(t)
    return out


def write_song(style, key, seed, out_root: Path, bpm=None, rules_only=False, scale=None, kit="",
               models=None, log=print, profile=None, groove=None, form="classic", harmony=None, parts=None) -> dict:
    """parts: which parts to keep (default all); the drums still shape the automation when left out."""
    keep = check_parts(parts)
    if form not in FORMS:
        raise ValueError(f"form must be one of {sorted(FORMS)}")
    SECTIONS = sections(form)
    song, bpm = make_song(style, key, seed, bpm, rules_only, scale, models, log, form, harmony, need=keep)
    if groove:
        from analysis.groove import apply
        for section in song.values():
            apply(section["drums"], groove, skip_pitches=(35, 36))
    scale = scale or STYLE_SCALE[style]
    out = out_root / (f"{style}_{key.replace('#', 's')}_{scale}_{bpm}bpm_{seed:03d}"
                      + ("" if form == "classic" else f"_{form}"))
    out.mkdir(parents=True, exist_ok=True)
    files, all_drums, offset = {}, [], 0.0
    for name, bars in SECTIONS:
        files[name] = {}
        all_drums += [{**n, "start": n["start"] + offset} for n in score_notes(song[name]["drums"])]
        song[name] = {p: sc for p, sc in song[name].items() if p in keep}
        for part, score in song[name].items():
            path = out / f"{name.replace(' ', '_')}_{part}.mid"
            score.dump_midi(path)
            files[name][part] = path.name
        offset += bars * BEATS_PER_BAR
    full = render_full(song, bpm, form)
    full.dump_midi(out / "full_song.mid")
    from render_audio import render, write_wav
    write_wav(render([full]), out / "full_song.wav")
    energy = energy_per_bar(all_drums, sum(b for _, b in SECTIONS))
    ops = song_script(style, key, bpm, files, energy, seed, kit, profile, form)
    script = out / "song.txt"
    header = (f"# {style} in {key} {scale}, {bpm} BPM, song of {len(SECTIONS)} sections, seed {seed}, form {form}\n"
              f"# parts: {', '.join(keep)}\n")
    script.write_text(header + L.to_text(ops), encoding="utf-8")
    return {"dir": str(out), "script": str(script), "bpm": bpm, "scale": scale,
            "sections": [n for n, _ in SECTIONS], "bars": sum(b for _, b in SECTIONS),
            "preview": str(out / "full_song.wav"), "form": form, "parts": list(keep)}


SONG_HEADER = re.compile(r"# (\w+) in ([A-G]#?) (\w+), (\d+) BPM, song of \d+ sections, seed (\d+)(?:, form (\w+))?")


def resong(folder: Path, kit: str = "", profile=None, groove=None) -> Path:
    """Rewrite song.txt and full_song.mid of an earlier song from its section MIDI files
    (e.g. with a learned automation profile or a groove), without running the models again."""
    folder = Path(folder)
    script = folder / "song.txt"
    lines = script.read_text(encoding="utf-8").splitlines()
    m = SONG_HEADER.match(lines[0])
    if not m:
        raise ValueError(f"{script} has no song header")
    # the parts chosen when the song was made (older songs: all of them)
    keep = PARTS
    if len(lines) > 1 and lines[1].startswith("# parts:"):
        keep = tuple(p.strip() for p in lines[1][len("# parts:"):].split(","))
    style, key, scale, bpm, seed, form = m.groups()
    bpm, seed, form = int(bpm), int(seed), form or "classic"
    SECTIONS = sections(form)
    kinds = {n: k for n, _, _, _, k in FORMS[form]}
    first_groove = next(n for n, k in kinds.items() if k == "groove")
    song, files, all_drums, offset = {}, {}, [], 0.0
    for i, (name, bars) in enumerate(SECTIONS):
        song[name], files[name] = {}, {}
        for part in PARTS:
            path = folder / f"{name.replace(' ', '_')}_{part}.mid"
            if path.exists():
                song[name][part] = Score(str(path))
                files[name][part] = path.name
        if kinds[name] == "groove" and "bass" in song[name] and "pad" in song[name]:
            # the bass follows the section's chords (idempotent; older songs did not)
            song[name]["bass"] = follow_chords(song[name]["bass"], song[name]["pad"], key)
            song[name]["bass"].dump_midi(folder / files[name]["bass"])
        if kinds[name] == "groove" and "stab" in keep and "stab" not in song[name] and "pad" in song[name]:
            # songs made before the stab part: add it from the section's pad
            s = stab(style, key, song[name]["pad"], bars, bpm, seed + i + 7, scale,
                     rest_bars=8 if name == first_groove else 0)
            path = folder / f"{name.replace(' ', '_')}_stab.mid"
            s.dump_midi(path)
            song[name]["stab"], files[name]["stab"] = s, path.name
        if groove and "drums" in song[name]:
            from analysis.groove import apply
            apply(song[name]["drums"], groove, skip_pitches=(35, 36))
            song[name]["drums"].dump_midi(folder / files[name]["drums"])
        if "drums" in song[name]:
            all_drums += [{**n, "start": n["start"] + offset} for n in score_notes(song[name]["drums"])]
        else:                 # a song made without drums: a kick per beat where the drums would be loud
            loud = kinds[name] in ("groove", "drums")
            all_drums += [{"pitch": 36, "start": offset + b, "duration": 0.25, "velocity": 100}
                          for b in range(bars * BEATS_PER_BAR) if loud]
        offset += bars * BEATS_PER_BAR
    full = render_full(song, bpm, form)
    full.dump_midi(folder / "full_song.mid")
    from render_audio import render, write_wav
    write_wav(render([full]), folder / "full_song.wav")
    energy = energy_per_bar(all_drums, sum(b for _, b in SECTIONS))
    ops = song_script(style, key, bpm, files, energy, seed, kit, profile, form)
    header = (f"# {style} in {key} {scale}, {bpm} BPM, song of {len(SECTIONS)} sections, seed {seed}, form {form}\n"
              f"# parts: {', '.join(keep)}\n")
    script.write_text(header + L.to_text(ops), encoding="utf-8")
    return script


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--style", choices=list(STYLE_SCALE), default="hypnotic")
    ap.add_argument("--key", default=None, help="default F, or from --match")
    ap.add_argument("--match", default=None, help='take key, scale and tempo from a set: "live" (the open set) '
                    'or a .als file (only read); --key/--scale/--bpm still win')
    ap.add_argument("--scale", choices=["minor", "dorian", "phrygian"], default=None)
    ap.add_argument("--bpm", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--form", choices=list(FORMS), default="classic")
    ap.add_argument("--rules-only", action="store_true", help="no model (seconds instead of ~8 minutes)")
    ap.add_argument("--kit", default="", help="Drum Rack kit whose name contains this (default: one per style)")
    ap.add_argument("--profile", type=Path, default=None,
                    help="automation habits learned from your sets (python -m automation.learn your.als ...)")
    ap.add_argument("--groove", type=Path, default=None,
                    help="groove template for the drums (python -m analysis.groove --als your.als / --midi beat.mid)")
    ap.add_argument("--harmony", type=Path, default=None,
                    help="your chord habits for the pad (python -m analysis.harmony --als your.als)")
    ap.add_argument("--out-dir", type=Path, default=Path("generated/songs"))
    ap.add_argument("--ableton", action="store_true", help="build it in the open Live set (new scenes and tracks)")
    ap.add_argument("--ableton-dry-run", action="store_true")
    ap.add_argument("--arrangement", action="store_true",
                    help="with --ableton: lay the song out in the Arrangement instead of scenes (Live 12.1+)")
    ap.add_argument("--from-dir", type=Path, help="reuse the MIDI files of an earlier song folder "
                    "(rewrites song.txt and full_song.mid; no generation)")
    args = ap.parse_args(argv)
    from analysis.report import apply_match
    apply_match(args)
    profile = None
    if args.profile:
        from automation.learn import load
        profile = load(args.profile)
    import json
    groove = json.loads(args.groove.read_text(encoding="utf-8")) if args.groove else None
    if args.from_dir:
        script = resong(args.from_dir, args.kit, profile, groove)
        print(f"rewrote {script} (and full_song.mid / .wav) from its MIDI files")
        info = {"script": str(script)}
    else:
        info = write_song(args.style, args.key, args.seed, args.out_dir, args.bpm, args.rules_only, args.scale,
                          args.kit, profile=profile, groove=groove, form=args.form,
                          harmony=json.loads(args.harmony.read_text(encoding="utf-8")) if args.harmony else None)
        print(f"wrote {info['script']}: {info['bars']} bars at {info['bpm']} BPM ({', '.join(info['sections'])})")
    if args.ableton or args.ableton_dry_run:
        from ableton.client import AbletonClient
        with AbletonClient(dry_run=args.ableton_dry_run) as live:
            r = send_song(live, Path(info["script"]), args.arrangement)
        print("Live:", ", ".join(f"{h} -> track {x['track_index']}" for h, x in r["tracks"].items()))
        if r["warnings"]:
            print(f"{len(r['warnings'])} warnings (run dump_devices.py to check parameter names)")


if __name__ == "__main__":
    main()
