# First run in Live: checklist

Nothing has been tested inside Live yet: every Live command was tested only
against fake Live objects. This is the order to try things, from safest to
most involved, with what should happen at each step. Use a **new, empty Live
set** for all of it. MusicAI only adds tracks, clips and scenes, but a
throwaway set keeps your songs out of the way.

## 0. Before opening Live

```
python musicai.py install      # copies the Remote Script to the User Library
python musicai.py doctor       # everything "ok" except Live (not open yet)
```

## 1. Connect

1. Open Live 12 with a new set.
2. Settings → Link, Tempo & MIDI → Control Surface: choose **MusicAI**.
   Leave Input and Output on None.
3. Live's status bar should say *MusicAI ready*.
4. `python musicai.py doctor` should show `Live: connected` and `protocol: version 5`.

If it says "not reachable", restart Live. The script is only loaded at startup or
when the control surface is chosen. `doctor` also prints the last MusicAI lines of
Live's log, which is where Python errors inside Live end up.

## 2. Read only (cannot change anything)

```
python musicai.py say "analyze"
```

You should get a report of the set (tempo, tracks).

## 3. One clip

```
python musicai.py drums --style hypnotic --bars 8 --ableton --drum-kit "909 Core"
```

This creates a new MIDI track with an 8-bar drum clip and the *909 Core Kit*
(the model takes about a minute). If the kit is not found, the clip is still
there; it just plays nothing until you drop a Drum Rack on the track.

## 4. Device names (important)

```
python musicai.py dump-devices
```

This creates a track called "MusicAI device dump", loads each native device
used by the arrangements, reads its parameter names, removes the device and
finally removes the track. It writes `experiments/device_dump.json` and lists
the controls that the dictionary in `session/devices.py` could not match. If
any are listed, send them to Claude so the dictionary can be fixed.
Automation on those controls is skipped until then; nothing breaks.

## 5. A full track

```
python musicai.py arrange --style hypnotic --key F --rules-only --ableton
```

You should get:

- four new tracks: drums with the *909 Core Kit* and an Auto Filter, bass on
  *Drift / Dub Techno Bass* followed by Auto Filter and Saturator, the pad on
  *Wavetable / Drifting Ambient Pad* followed by Auto Filter, Hybrid Reverb and
  Utility, and chord stabs on *Wavetable / A Soft Chord* followed by Auto
  Filter, Echo and Hybrid Reverb (the stabs start at bar 9);
- one 32-bar clip on each track;
- clip envelopes: filter cutoff, reverb mix and others. Open a clip and look at
  its Envelopes box.

Warnings at the end (unknown parameter, missing return track…) are listed,
not fatal.

## 6. A whole song in scenes

```
python musicai.py song --style industrial --key E --rules-only --ableton
```

This adds five new scenes at the bottom (AI intro … AI outro) and four tracks.
Fire the scenes one after another, or record them into the Arrangement.
With `--arrangement` the song goes straight into the Arrangement (bar 1 onwards) instead of scenes. That
needs Live 12.1 or later; otherwise the error says so.

## 7. With the models

Steps 5 and 6 without `--rules-only` take about 3–8 minutes on the CPU.

## 8. The web page and the selected clip

```
python musicai.py serve        # then open http://127.0.0.1:8765
```

Select a clip in Session View and use the *Selected clip* tab: vary,
continue, fill, infill, bass, pad, stabs, transpose. The result always goes to a new
clip or a new track.

Try it on one of your own clips (on a copy of the set, to be safe):

- a **drum clip**: *vary*, *fill*, *infill bars 2-3*, and *bass* (the model plays
  around your drums);
- a **chord clip** (e.g. Strum or Coffee Leaf in Tmardocompai): *vary* or
  *continue* (the base model, with the clip's own notes), and *bass* or *stabs*,
  which follow the clip's chords.

Without Live, the same on a clip of a saved set:

```
python musicai.py accompany --als "..\Tmardocompai Project\Tmardocompai.als" --track Strum --part bass --style hypnotic
```

## If something fails

- `python musicai.py doctor` shows the Live log lines.
- The full log is `%APPDATA%\Ableton\Live 12.2\Preferences\Log.txt`.
  Search it for `MusicAI`.
- Every command reports which Live call failed and why. Copy that message.
