"""Check that everything MusicAI needs is in place, and say what to do when it is not.

    python musicai.py doctor

Checks (nothing is changed):
  - Python packages (torch, transformers, symusic, anticipation)
  - the fine-tuned drum model and the base model in the local cache
  - the Remote Script in Live's User Library, and whether it matches this repo
  - Live's control surface: reachable on 127.0.0.1:9878, same protocol version
  - Live's log (the last MusicAI lines), when it can be found
  - the personal profiles (automation, harmony, groove)
"""

import filecmp
import importlib
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data"))

OK, WARN, FAIL = "ok  ", "warn", "FAIL"


def _line(status, what, detail=""):
    print(f"[{status}] {what}" + (f": {detail}" if detail else ""))
    return status


def check_packages():
    out = []
    for name in ("torch", "transformers", "symusic", "anticipation", "numpy"):
        try:
            m = importlib.import_module(name)
            out.append(_line(OK, f"package {name}", getattr(m, "__version__", "")))
        except ImportError as e:
            out.append(_line(FAIL, f"package {name}", f"{e}; run: pip install -r requirements.txt"))
    return out


def check_models():
    from generate_techno import DEFAULT_MODEL
    out = []
    p = Path(DEFAULT_MODEL)
    if (p / "config.json").exists():
        out.append(_line(OK, "fine-tuned drum model", str(p)))
    else:
        out.append(_line(WARN, "fine-tuned drum model", f"not found at {p}: the base model is used, or --rules-only"))
    cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    base = list(cache.glob("models--stanford-crfm--music-small-800k"))
    out.append(_line(OK if base else WARN, "base model (bass)",
                     str(base[0]) if base else "not in the local cache yet: downloaded on first use"))
    return out


def check_remote_script(user_library: Path | None = None):
    from ableton.install import SOURCE, default_user_library
    target = (user_library or default_user_library()) / "Remote Scripts" / "MusicAI"
    if not target.is_dir():
        return [_line(FAIL, "Remote Script", f"not installed at {target}; run: python musicai.py install")]
    cmp = filecmp.dircmp(SOURCE, target, ignore=["__pycache__"])
    stale = cmp.diff_files + cmp.left_only
    if stale:
        return [_line(WARN, "Remote Script", f"installed copy differs from the repo ({', '.join(stale)}); "
                                             "run: python musicai.py install, then restart Live")]
    return [_line(OK, "Remote Script", str(target))]


def check_live():
    from ableton.client import AbletonClient, LiveError
    text = (ROOT / "ableton" / "remote_script" / "MusicAI" / "commands.py").read_text(encoding="utf-8")
    PROTOCOL_VERSION = int(re.search(r"^PROTOCOL_VERSION = (\d+)", text, re.M).group(1))
    try:
        with AbletonClient(timeout=5) as live:
            r = live.call("ping")
            s = live.call("get_session")
    except LiveError as e:
        return [_line(WARN, "Live", f"not reachable: {e}")]
    out = [_line(OK, "Live", f"connected: {s['tempo']} BPM, {len(s['tracks'])} tracks")]
    if r.get("protocol") != PROTOCOL_VERSION:
        out.append(_line(WARN, "protocol", f"Live runs version {r.get('protocol')}, this repo {PROTOCOL_VERSION}: "
                                           "run python musicai.py install and restart Live"))
    else:
        out.append(_line(OK, "protocol", f"version {PROTOCOL_VERSION}"))
    return out


def live_logs() -> list[Path]:
    base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "Ableton"
    return sorted(base.glob("Live */Preferences/Log.txt"), key=lambda p: p.stat().st_mtime, reverse=True)


def check_log():
    logs = live_logs()
    if not logs:
        return [_line(WARN, "Live log", "not found (it is in %APPDATA%\\Ableton\\Live <version>\\Preferences)")]
    lines = logs[0].read_text(encoding="utf-8", errors="replace").splitlines()
    ours = [ln for ln in lines if "MusicAI" in ln]
    errors = [ln for ln in ours if re.search(r"error|Traceback|cannot", ln, re.I)]
    if not ours:
        return [_line(WARN, "Live log", f"{logs[0]}: no MusicAI lines (the control surface was never loaded)")]
    out = [_line(OK if not errors else WARN, "Live log", f"{logs[0]}: {len(ours)} MusicAI lines, {len(errors)} errors")]
    for ln in errors[-3:]:
        print("       " + ln.strip()[:200])
    return out


def core_library() -> Path | None:
    """Core Library folder of the newest Live 12 install found under ProgramData (Windows)."""
    base = Path(os.environ.get("PROGRAMDATA", "C:/ProgramData")) / "Ableton"
    libs = sorted(base.glob("Live 12*/Resources/Core Library")) if base.exists() else []
    return libs[-1] if libs else None


def check_presets(lib: Path | None = None):
    """Every "Device/Preset" of the device chains and every drum kit exists in the Core Library."""
    sys.path[:0] = [str(ROOT), str(ROOT / "data")]
    from arrange import CHAINS, KITS
    lib = lib or core_library()
    if lib is None:
        return [_line(WARN, "presets", "Live 12's Core Library not found (checked under ProgramData)")]
    devices = {(p.parent.parent.name.lower() if p.parent.parent.name != "Instruments" else p.parent.name.lower(),
                p.stem.lower()) for p in (lib / "Devices").rglob("*.adv")}
    kits = {p.stem.lower() for p in lib.rglob("*.adg")}
    missing = sorted({d for styles in CHAINS.values() for chain in styles.values() for d in chain
                      if "/" in d and tuple(x.lower() for x in d.split("/", 1)) not in devices}
                     | {f"kit {k}" for k in KITS.values() if k.lower() not in kits})
    if missing:
        return [_line(WARN, "presets", f"not in {lib}: {', '.join(missing)} (the bare device is loaded instead)")]
    return [_line(OK, "presets", f"all device presets and kits found in {lib}")]


def check_profiles():
    out = []
    for name, how in (("automation_profile.json", "automation habits"), ("harmony.json", "chord habits"),
                      ("groove.json", "groove template")):
        p = ROOT / "generated" / name
        hint = "none yet: python musicai.py personalize your.als"
        if name == "groove.json" and (ROOT / "generated" / "harmony.json").exists():
            # personalize ran, but the drum clips were played freely (no grid to take a groove from)
            hint = ("none (your drum clips look played freely, not on a grid): "
                    "python musicai.py groove --als your.als --free, or skip it")
        out.append(_line(OK if p.exists() else WARN, how, str(p) if p.exists() else hint))
    return out


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    results = []
    for check in (check_packages, check_models, check_remote_script, check_presets, check_live, check_log,
                  check_profiles):
        try:
            results += check()
        except Exception as e:  # a broken check must not hide the others
            results.append(_line(FAIL, check.__name__, f"{type(e).__name__}: {e}"))
    fails, warns = results.count(FAIL), results.count(WARN)
    print(f"\n{fails} problems, {warns} warnings")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
