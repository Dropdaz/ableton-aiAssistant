"""Continue or vary an existing drum clip from the open Live set (or a MIDI file).

  continue  the clip is the prompt; the model writes what comes next
            (e.g. 4 bars in -> 12 new bars out), into a NEW clip
  vary      the model plays the clip's length again after hearing it, so the
            result is a variation of the same loop, into a NEW clip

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
from anticipation.vocab import NOTE_OFFSET, TIME_OFFSET  # noqa: E402
from symusic import Note, Score, Tempo, Track  # noqa: E402

from amt_dataset import score_to_events  # noqa: E402
from generate_techno import DEFAULT_MODEL, events_to_score  # noqa: E402
from model.amt import SamplingConfig, continue_events, load_model  # noqa: E402
from model.velocity import VelocityModel  # noqa: E402

TPQ = 480
KICK = 36


def notes_to_score(notes: list[dict], bpm: float) -> Score:
    tr = Track("Drums", 0, True)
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
    tr = Track("Drums", 0, True)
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
    p.add_argument("--mode", choices=["continue", "vary"], default="vary")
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
    else:
        from ableton.client import AbletonClient
        live = AbletonClient()
        live.__enter__()
        clip = live.call("get_clip_notes", track_index=args.track, clip_index=args.clip)
        bpm = live.call("get_session")["tempo"]
        loop = notes_to_score(clip["notes"], bpm)
        loop_beats = args.loop_beats or (clip["loop_end"] - clip["loop_start"]) or clip["length"]
        name = clip["name"] or f"track{args.track}_clip{args.clip}"
        print(f"Read '{name}' from track {args.track}: {len(clip['notes'])} notes, {loop_beats:g} beats at {bpm:g} BPM")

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
        if args.mode == "vary":
            length = loop_beats
        target = AbletonClient(dry_run=True) if args.dry_run else live
        c = target.call("create_clip", track_index=args.track, length_beats=length,
                        name=f"{name} AI {args.mode}")
        target.call("add_notes", track_index=args.track, clip_index=c["clip_index"], notes=notes)
        print(f"  -> Live: new clip in track {args.track}, slot {c['clip_index']}")
        live.__exit__(None, None, None)


if __name__ == "__main__":
    main()
