"""Continue, vary or infill an existing drum clip from the open Live set (or a MIDI file).

Chord, bass and lead clips can be continued or varied too (continue_pitched, used by the server
on the selected clip): the base model, limited to the clip's own pitch classes and range.

  continue  the clip is the prompt; the model writes what comes next
            (e.g. 4 bars in -> 12 new bars out), into a NEW clip
  vary      the model plays the clip's length again after hearing it, so the
            result is a variation of the same loop, into a NEW clip
  fill      a copy of the clip whose last bar is regenerated (a fill leading
            back to the start), into a NEW clip
  infill    a copy with bars --from-bar..--to-bar regenerated, hearing what
            comes before and after them (AMT anticipation), into a NEW clip

The original clip is only read, never changed. The clip is looped to at least
`--context-bars` bars before prompting, so a 1-bar loop still gives the model
some context.

Usage:
    python continue_clip.py --track 2 --clip 0 --mode vary
    python continue_clip.py --track 2 --clip 0 --mode continue --bars 8 --lock-kick
    python continue_clip.py --midi my_loop.mid --bpm 132 --mode vary      # offline, no Live
"""

import argparse
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "data"))

from anticipation.config import TIME_RESOLUTION  # noqa: E402
from anticipation.vocab import DUR_OFFSET, NOTE_OFFSET, TIME_OFFSET  # noqa: E402
from symusic import Note, Score, Tempo, Track  # noqa: E402

from amt_dataset import score_to_events  # noqa: E402
from generate_techno import DEFAULT_MODEL, events_to_score  # noqa: E402
from model.amt import SamplingConfig, continue_events, load_model  # noqa: E402
from model.velocity import VelocityModel  # noqa: E402

TPQ = 480
KICK = 36


# General MIDI program the base model is told it is continuing, per role of a pitched clip
ROLE_PROGRAM = {"bass": 38, "chords": 4, "lead": 81}
MAX_PITCH = 128


def notes_to_score(notes: list[dict], bpm: float, program: int | None = None) -> Score:
    """Live clip notes -> Score: a drum track, or a pitched track with `program`."""
    tr = Track("Drums", 0, True) if program is None else Track("Clip", program, False)
    for n in notes:
        if n.get("mute"):
            continue
        tr.notes.append(Note(round(n["start"] * TPQ), max(1, round(n["duration"] * TPQ)),
                             int(n["pitch"]), int(round(n["velocity"]))))
    tr.notes.sort(key=lambda x: (x.time, x.pitch))
    s = Score(TPQ)
    s.tempos.append(Tempo(0, float(bpm)))
    s.tracks.append(tr)
    return s


def loop_to(score: Score, loop_beats: float, min_beats: float) -> Score:
    """Repeat the loop until it lasts at least `min_beats` beats."""
    reps = max(1, math.ceil(min_beats / loop_beats))
    out = Score(TPQ)
    out.tempos.append(Tempo(0, score.tempos[0].qpm))
    src = score.tracks[0]
    tr = Track(src.name, src.program, src.is_drum)
    span = round(loop_beats * TPQ)
    for r in range(reps):
        for n in score.tracks[0].notes:
            if n.time < span:
                tr.notes.append(Note(n.time + r * span, n.duration, n.pitch, n.velocity))
    out.tracks.append(tr)
    return out


def continue_loop(model, velocity: VelocityModel, loop: Score, loop_beats: float, mode: str, bars: int,
                  context_bars: int = 4, lock_kick: bool = False, seed: int = 0, top_p: float = 0.95,
                  temperature: float = 1.0, quantize: float = 0.5) -> Score:
    """The new material only (starting at beat 0), `bars` bars long."""
    bpm = loop.tempos[0].qpm
    prompt = loop_to(loop, loop_beats, context_bars * 4)
    prompt_beats = max(1, math.ceil(context_bars * 4 / loop_beats)) * loop_beats   # whole loops
    out_beats = loop_beats if mode == "vary" else bars * 4
    sec_per_beat = 60 / bpm
    events, _ = score_to_events(prompt)
    controls = None
    locked = ()
    if lock_kick:
        # The loop's own kick, repeated over the new section, as anticipated controls.
        ahead = loop_to(loop, loop_beats, prompt_beats + out_beats)
        ev, _ = score_to_events(ahead)
        start_tick = TIME_OFFSET + round(prompt_beats * sec_per_beat * TIME_RESOLUTION)
        controls = [t for i in range(0, len(ev), 3)
                    if ev[i] >= start_tick and (ev[i + 2] - NOTE_OFFSET) % 128 == KICK for t in ev[i:i + 3]]
        locked = (KICK,)
    cfg = SamplingConfig(top_p=top_p, temperature=temperature, exclude_pitches=locked)
    result = continue_events(model, events, prompt_beats * sec_per_beat, (prompt_beats + out_beats) * sec_per_beat,
                             cfg, seed=seed, controls=controls)
    full = events_to_score(result, round(bpm), quantize, velocity, random.Random(seed))
    start = round(prompt_beats * TPQ)
    new = full.clip(start, start + round(out_beats * TPQ), clip_end=False).shift_time(-start)
    new.tempos.clear()
    new.tempos.append(Tempo(0, float(bpm)))
    return new


def pitched_role(notes: list[dict], length_beats: float) -> str | None:
    """"bass", "chords" or "lead" for a pitched clip, None for drums (analysis.notes.describe_clip)."""
    from analysis.notes import describe_clip
    role = describe_clip([n for n in notes if not n.get("mute")], length_beats)["role"]
    return role if role in ROLE_PROGRAM else None


def continue_pitched(model, loop: Score, loop_beats: float, mode: str, bars: int, context_bars: int = 4,
                     seed: int = 0, top_p: float = 0.95, temperature: float = 1.0, quantize: float = 0.5) -> Score:
    """continue / vary for a pitched clip (bass, chords, lead) with the base model.

    The model may only use the pitch classes the clip already uses, within its range (a fifth of
    margin), so the result stays in the clip's harmony. Velocities follow the clip's own.
    """
    src = loop.tracks[0]
    program = src.program
    bpm = loop.tempos[0].qpm
    prompt = loop_to(loop, loop_beats, context_bars * 4)
    prompt_beats = max(1, math.ceil(context_bars * 4 / loop_beats)) * loop_beats
    out_beats = loop_beats if mode == "vary" else bars * 4
    sec_per_beat = 60 / bpm
    events, _ = score_to_events(prompt, pitched=True)
    pcs = {n.pitch % 12 for n in src.notes}
    lo, hi = min(n.pitch for n in src.notes) - 7, max(n.pitch for n in src.notes) + 7
    allowed = tuple(p for p in range(max(0, lo), min(127, hi) + 1) if p % 12 in pcs)
    # polyphonic when notes overlap (strummed chords never start together)
    ordered = sorted(src.notes, key=lambda n: n.time)
    polyphonic = any(b.time < a.time + a.duration - TPQ // 16 for a, b in zip(ordered, ordered[1:]))
    cfg = SamplingConfig(top_p=top_p, temperature=temperature, instrument=program, allowed_pitches=allowed,
                         min_gap=0 if polyphonic else round(TIME_RESOLUTION * sec_per_beat / 8))
    result = continue_events(model, events, prompt_beats * sec_per_beat, (prompt_beats + out_beats) * sec_per_beat,
                             cfg, seed=seed)
    rng = random.Random(seed)
    vels = [n.velocity for n in src.notes] or [100]
    ticks_per_sec = bpm / 60 * TPQ
    step = TPQ // 4
    start = round(prompt_beats * TPQ)
    end = start + round(out_beats * TPQ)
    tr = Track(src.name, program, False)
    for t, d, n in zip(result[0::3], result[1::3], result[2::3]):
        note = n - NOTE_OFFSET
        if note // MAX_PITCH != program:
            continue
        tick = (t - TIME_OFFSET) / TIME_RESOLUTION * ticks_per_sec
        grid = round(tick / step) * step
        tick = round(tick + quantize * (grid - tick))
        if not start <= tick < end:
            continue
        dur = max(step // 2, round((d - DUR_OFFSET) / TIME_RESOLUTION * ticks_per_sec))
        tr.notes.append(Note(tick - start, min(dur, end - tick), note % MAX_PITCH,
                             max(1, min(127, rng.choice(vels) + rng.randint(-5, 5)))))
    tr.notes.sort(key=lambda x: (x.time, x.pitch))
    out = Score(TPQ)
    out.tempos.append(Tempo(0, float(bpm)))
    out.tracks.append(tr)
    return out


def infill(model, velocity: VelocityModel, clip: Score, start_beat: float, end_beat: float,
           lock_kick: bool = False, seed: int = 0, top_p: float = 0.95, temperature: float = 1.0,
           quantize: float = 0.5, lookahead_beats: float = 8.0) -> Score:
    """Regenerate [start_beat, end_beat) of a clip, hearing what comes before AND after.

    The material after the gap is given to the model as anticipated controls
    (AMT's infilling mode), so the new bars lead back into it. Notes outside
    the gap are copied unchanged from the original.
    """
    if not 0 <= start_beat < end_beat:
        raise ValueError("need 0 <= start_beat < end_beat")
    bpm = clip.tempos[0].qpm
    tpq = clip.ticks_per_quarter
    sec_per_beat = 60 / bpm
    events, _ = score_to_events(clip)
    triples = [events[i:i + 3] for i in range(0, len(events), 3)]
    gap_start = TIME_OFFSET + round(start_beat * sec_per_beat * TIME_RESOLUTION)
    gap_end = TIME_OFFSET + round(end_beat * sec_per_beat * TIME_RESOLUTION)
    clip_end_beat = max((n.end for t in clip.tracks for n in t.notes), default=0) / tpq
    stop_beat = min(max(end_beat, clip_end_beat), end_beat + lookahead_beats)
    after = [t for tr in triples if tr[0] >= gap_end for t in tr]
    locked = ()
    inside_kick = []
    if lock_kick:
        inside_kick = [t for tr in triples if gap_start <= tr[0] < gap_end
                       and (tr[2] - NOTE_OFFSET) % 128 == KICK for t in tr]
        locked = (KICK,)
    cfg = SamplingConfig(top_p=top_p, temperature=temperature, exclude_pitches=locked)
    result = continue_events(model, events, start_beat * sec_per_beat,
                             max(stop_beat, end_beat + 0.25) * sec_per_beat, cfg, seed=seed,
                             controls=inside_kick + after)
    generated = events_to_score(result, round(bpm), quantize, velocity, random.Random(seed))
    lo, hi = round(start_beat * tpq), round(end_beat * tpq)
    scale = tpq / generated.ticks_per_quarter
    out = Score(tpq)
    out.tempos.append(Tempo(0, float(bpm)))
    tr = Track("Drums", 0, True)
    for t in clip.tracks:
        tr.notes.extend(Note(n.time, n.duration, n.pitch, n.velocity) for n in t.notes if not lo <= n.time < hi)
    for t in generated.tracks:
        for n in t.notes:
            time = round(n.time * scale)
            if lo <= time < hi:
                tr.notes.append(Note(time, max(1, min(round(n.duration * scale), hi - time)), n.pitch, n.velocity))
    tr.notes.sort(key=lambda n: (n.time, n.pitch))
    out.tracks.append(tr)
    return out


def fill_loop(model, velocity: VelocityModel, loop: Score, loop_beats: float, fill_beats: float | None = None,
              lock_kick: bool = False, seed: int = 0, top_p: float = 0.95, temperature: float = 1.1,
              quantize: float = 0.5) -> Score:
    """The loop with its last bar (half a bar for 1-bar loops) replaced by a fill.

    The loop is played twice so the model hears where the fill must lead back
    to; only the first pass is returned.
    """
    if fill_beats is None:
        fill_beats = 4.0 if loop_beats >= 8 else 2.0
    twice = loop_to(loop, loop_beats, 2 * loop_beats)
    filled = infill(model, velocity, twice, loop_beats - fill_beats, loop_beats, lock_kick, seed, top_p,
                    temperature, quantize)
    return filled.clip(0, round(loop_beats * filled.ticks_per_quarter), clip_end=True)


def len_beats(score: Score) -> float:
    return max((n.end for n in score.tracks[0].notes), default=0) / TPQ


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--track", type=int, help="track index in Live (0 = first track)")
    src.add_argument("--midi", help="offline: a drum MIDI file instead of a Live clip")
    p.add_argument("--clip", type=int, default=0, help="clip slot index in Live")
    p.add_argument("--bpm", type=float, default=None, help="offline mode: tempo (default: from the file)")
    p.add_argument("--loop-beats", type=float, default=None, help="loop length (default: clip/file length)")
    p.add_argument("--mode", choices=["continue", "vary", "fill", "infill"], default="vary",
                   help="fill = regenerate the last bar; infill = regenerate --from-bar .. --to-bar")
    p.add_argument("--from-bar", type=int, default=None, help="infill: first bar to regenerate (0-based)")
    p.add_argument("--to-bar", type=int, default=None, help="infill: bar where the original resumes")
    p.add_argument("--bars", type=int, default=8, help="continue mode: bars to write")
    p.add_argument("--context-bars", type=int, default=4)
    p.add_argument("--lock-kick", action="store_true", help="keep the loop's kick pattern in the new part")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--quantize", type=float, default=0.5)
    p.add_argument("--out-dir", default="generated/continued")
    p.add_argument("--dry-run", action="store_true", help="Live mode: print the commands instead of writing")
    p.add_argument("--kind", choices=["auto", "drums", "bass", "chords", "lead"], default="auto",
                   help="what the clip is (auto: detected; a Drum Rack on the track means drums). Pitched clips "
                        "use the base model and only vary / continue")
    args = p.parse_args()

    velocity = VelocityModel.load()
    live = None
    if args.midi:
        loop = Score(args.midi)
        if args.bpm:
            loop.tempos.clear()
            loop.tempos.append(Tempo(0, args.bpm))
        elif not len(loop.tempos):
            loop.tempos.append(Tempo(0, 120.0))
        loop = loop.resample(TPQ) if loop.ticks_per_quarter != TPQ else loop
        loop_beats = args.loop_beats or math.ceil(len_beats(loop) / 4) * 4
        name = Path(args.midi).stem
        role = None if args.kind in ("auto", "drums") else args.kind
        if args.kind == "auto" and not loop.tracks[0].is_drum:
            notes = [{"pitch": n.pitch, "start": n.time / TPQ, "duration": n.duration / TPQ, "velocity": n.velocity}
                     for n in loop.tracks[0].notes]
            role = pitched_role(notes, loop_beats)
        if role:
            loop = notes_to_score([{"pitch": n.pitch, "start": n.time / TPQ, "duration": n.duration / TPQ,
                                    "velocity": n.velocity} for n in loop.tracks[0].notes],
                                  loop.tempos[0].qpm, ROLE_PROGRAM[role])
    else:
        from ableton.client import AbletonClient
        live = AbletonClient()
        live.__enter__()
        clip = live.call("get_clip_notes", track_index=args.track, clip_index=args.clip)
        bpm = live.call("get_session")["tempo"]
        role = None if args.kind in ("auto", "drums") else args.kind
        if args.kind == "auto":
            role = pitched_role(clip["notes"], clip["length"])
            devices = live.call("get_track_details", track_index=args.track)["devices"]
            if any(d.get("drum_rack") for d in devices):
                role = None
        loop = notes_to_score(clip["notes"], bpm, ROLE_PROGRAM[role] if role else None)
        loop_beats = args.loop_beats or (clip["loop_end"] - clip["loop_start"]) or clip["length"]
        name = clip["name"] or f"track{args.track}_clip{args.clip}"
        print(f"Read '{name}' from track {args.track}: {len(clip['notes'])} notes, {loop_beats:g} beats at {bpm:g} BPM")

    if role:
        if args.mode not in ("vary", "continue"):
            p.error(f"this clip looks like {role}: pitched clips can only be varied or continued")
        from generate_bass import BASE_MODEL
        print(f"pitched clip ({role}): the base model, the clip's own notes")
        new = continue_pitched(load_model(BASE_MODEL), loop, loop_beats, args.mode, args.bars, args.context_bars,
                               args.seed, args.top_p, args.temperature, args.quantize)
    elif args.mode in ("fill", "infill"):
        model = load_model(args.model)
        if args.mode == "fill":
            new = fill_loop(model, velocity, loop, loop_beats, lock_kick=args.lock_kick, seed=args.seed,
                            top_p=args.top_p, temperature=args.temperature, quantize=args.quantize)
        else:
            if args.from_bar is None or args.to_bar is None:
                p.error("--mode infill needs --from-bar and --to-bar")
            new = infill(model, velocity, loop, args.from_bar * 4.0, args.to_bar * 4.0, args.lock_kick,
                         args.seed, args.top_p, args.temperature, args.quantize)
    else:
        model = load_model(args.model)
        new = continue_loop(model, velocity, loop, loop_beats, args.mode, args.bars, args.context_bars,
                            args.lock_kick, args.seed, args.top_p, args.temperature, args.quantize)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}_{args.mode}_{args.seed:03d}.mid"
    new.dump_midi(path)
    print(f"{path}: {len(new.tracks[0].notes)} notes")

    if live is not None:
        from ableton.client import AbletonClient, score_to_clip_notes
        notes, length = score_to_clip_notes(new)
        if args.mode != "continue":
            length = loop_beats
        target = AbletonClient(dry_run=True) if args.dry_run else live
        c = target.call("create_clip", track_index=args.track, length_beats=length,
                        name=f"{name} AI {args.mode}")
        target.call("add_notes", track_index=args.track, clip_index=c["clip_index"], notes=notes)
        print(f"  -> Live: new clip in track {args.track}, slot {c['clip_index']}")
        live.__exit__(None, None, None)


if __name__ == "__main__":
    main()
