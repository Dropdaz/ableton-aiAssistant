"""Dump every parameter of Live's native devices, and check the device dictionary.

Needs Live open with the MusicAI control surface. Use a throwaway set: the
tool creates ONE new MIDI track ("MusicAI device dump"), loads each device on
it, reads its parameters, removes the device again and finally deletes the
track. Nothing else in the set is touched.

Output (JSON): device -> list of {name, min, max, default, quantized, items}.
It also prints, for each device of session/devices.py, which friendly
controls resolve to a real parameter and which do not.

Usage:
    python dump_devices.py                          # all devices in the dictionary
    python dump_devices.py --devices Wavetable "Auto Filter"
    python dump_devices.py --out experiments/device_dump.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

from ableton.client import AbletonClient, LiveError
from session.devices import CONTROLS, CORE_DEVICES, MAX_DEVICES, control_names, resolve


def dump(live, names, log=print) -> dict:
    track = live.call("create_midi_track", name="MusicAI device dump")["track_index"]
    out, missing = {}, []
    try:
        for name in names:
            try:
                r = live.call("load_device", track_index=track, name=name)
            except LiveError as e:
                log(f"  {name}: not found ({e})")
                missing.append(name)
                continue
            idx = r.get("device_index")
            for _ in range(20):            # wait for Live to list the new device
                if idx is not None:
                    break
                time.sleep(0.1)
                devices = live.call("get_track_details", track_index=track)["devices"]
                idx = len(devices) - 1 if devices else None
            info = live.call("get_device_parameters", track_index=track, device_index=idx)
            out[name] = {"class_name": info["class_name"], "type": info["type"], "loaded": r["loaded"],
                         "parameters": [{k: p[k] for k in ("name", "min", "max", "default", "quantized", "items")
                                         if k in p} for p in info["parameters"]]}
            log(f"  {name}: {len(info['parameters'])} parameters")
            live.call("delete_device", track_index=track, device_index=idx)
    finally:
        live.call("delete_track", track_index=track)
    return {"devices": out, "missing": missing}


def check(result: dict, log=print) -> dict:
    """Which friendly controls resolve on the real parameter lists."""
    report = {}
    for name, info in result["devices"].items():
        params = [p["name"] for p in info["parameters"]]
        ok, bad = {}, []
        for control in control_names(name):
            found = resolve(name, control, params)
            if found:
                ok[control] = found
            elif control in CONTROLS.get(name, {}):
                bad.append(control)
        report[name] = {"resolved": ok, "unresolved": bad}
        status = "ok" if not bad else f"UNRESOLVED: {', '.join(bad)}"
        log(f"  {name:20} {len(ok)} controls {status}")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--devices", nargs="+", help="device names (default: every device in session/devices.py)")
    ap.add_argument("--out", type=Path, default=Path("experiments/device_dump.json"))
    args = ap.parse_args(argv)
    names = args.devices or [d for group in CORE_DEVICES.values() for d in group] + MAX_DEVICES
    print(f"Dumping {len(names)} devices on a temporary track...")
    try:
        with AbletonClient(timeout=30) as live:
            result = dump(live, names)
    except LiveError as e:
        sys.exit(str(e))
    print("Dictionary check:")
    result["check"] = check(result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {args.out} ({len(result['devices'])} devices, {len(result['missing'])} not found)")


if __name__ == "__main__":
    main()
