"""Read the set that is open in Live, through the MusicAI Remote Script.

Builds the same plain dict as `analysis.als_parser.read_als`, so the report
code does not care where the set came from. Read-only: only `get_*` commands
are sent.
"""

from analysis.als_parser import DEVICE_NAMES


def read_live(live, include_arrangement: bool = True) -> dict:
    """`live` is an open `ableton.client.AbletonClient`."""
    session = live.call("get_session")
    tracks = []
    for t in session["tracks"]:
        details = live.call("get_track_details", track_index=t["index"])
        clips = []
        for c in details["session_clips"]:
            if not c["is_midi"]:
                continue
            notes = live.call("get_clip_notes", track_index=t["index"], clip_index=c["slot"])["notes"]
            clips.append({"name": c["name"], "where": "session", "slot": c["slot"],
                          "length": c["loop_end"] - c["loop_start"], "loop": [c["loop_start"], c["loop_end"]],
                          "disabled": False, "notes": notes, "clip_envelopes": 0})
        if include_arrangement:
            for c in details["arrangement_clips"]:
                if not c["is_midi"]:
                    continue
                notes = live.call("get_arrangement_clip_notes", track_index=t["index"],
                                  clip_index=c["index"])["notes"]
                clips.append({"name": c["name"], "where": "arrangement", "time": c["start"],
                              "length": c["length"], "loop": None, "disabled": False,
                              "notes": notes, "clip_envelopes": 0})
        devices = [{"name": d["name"], "type": DEVICE_NAMES.get(d["class_name"], d["class_name"]), "on": True, "index": d["index"],
                    "kind": d["type"], "parameters": d["parameters"]} for d in details["devices"]]
        tracks.append({
            "index": t["index"], "name": t["name"], "kind": "midi" if t["midi"] else "audio",
            "devices": devices, "nested_devices": [],
            "drum_rack": any(d["drum_rack"] for d in details["devices"]),
            "clips": clips, "audio_clips": 0 if t["midi"] else len(details["session_clips"]),
            "automation": [],  # not exposed by the Remote Script yet
        })
    return {"source": "live", "creator": "Ableton Live (open set)", "tempo": session["tempo"],
            "signature_numerator": session["signature"][0], "scale": None, "tracks": tracks}
