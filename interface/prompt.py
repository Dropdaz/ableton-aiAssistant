"""Text commands and keyword prompts -> actions (phase 8c and 8d). No ML.

Two kinds of input, in English or Spanish:

Commands (deterministic edits and tools):
    analyze                               analiza
    tempo 132
    vary [track 2 clip 0]                 varia la pista 2 clip 0
    continue track 2 clip 0 8 bars        continua ... 8 compases
    fill [track 2 clip 0]                 relleno         (last bar becomes a fill, NEW clip)
    infill bars 2-4                       regenera compases 2 a 4 (bars 2 and 3, NEW clip)
    bass in A for track 2 clip 0          bajo en La para la pista 2
    stabs in F minor                      arpegio en Fa menor   (chord stabs / arpeggio)
    pad in F minor                        pad en Fa menor
    transpose track 1 clip 0 +3           transpone ... -2     (into a NEW clip)

Descriptions (keywords -> generation parameters):
    "dark hypnotic track in F minor, 128 bpm, 32 bars"
    "tema industrial oscuro en Mi frigio a 140"
    "hard groove drums, loose and wild, 16 bars"
    "canción hipnótica en Fa menor"            (a whole song as scenes: intro ... outro)

Without track/clip, actions on clips use what is selected in Live.
"""

import re

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
SOLFEGE = {"do": "C", "re": "D", "mi": "E", "fa": "F", "sol": "G", "la": "A", "si": "B"}
FLATS = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}

STYLE_WORDS = {
    "hypnotic": ["hypnotic", "hipnotico", "hipnótico", "hipnótica", "hipnotica", "hypno", "deep", "profundo",
                 "profunda", "minimal", "dub"],
    "hard_groove": ["hard groove", "hardgroove", "groove", "groovy", "percussive", "percusivo", "percusiva",
                    "tribal", "bongo", "conga"],
    "experimental": ["experimental", "idm", "broken", "roto", "rota", "glitch", "glitchy", "polyrhythmic",
                     "polirritmico", "polirrítmico", "polirrítmica", "irregular", "abstract", "abstracto",
                     "abstracta"],
    "industrial": ["industrial", "dark", "oscuro", "oscura", "distorted", "distorsionado", "distorsionada",
                   "noise", "ruido", "harsh", "metal", "metálico", "metalico", "metálica", "rave", "duro", "dura",
                   "hard techno", "hardtechno"],
}
FAST = ["fast", "rápido", "rapido", "rápida", "rapida", "uptempo"]
SLOW = ["slow", "lento", "lenta", "downtempo"]
# leading words that only say "do it": "hazme un", "pon una", "make me a" ...
FILLER = re.compile(r"^(?:(?:please|por favor|hazme|haz|hacer|crea|créame|creame|crear|genera|genérame|generame|"
                    r"generar|quiero|i want|make|make me|give me|dame|pon|ponle|ponme|mete|métele|metele|añade|"
                    r"añádele|anade|add|create|generate|can you|puedes)\s+)+(?:(?:un|una|unos|unas|some|el|la|los|las|a|an|the|"
                    r"me|le|otro|otra|another)\s+)*")
SCALE_WORDS = {
    "minor": ["minor", "menor", "aeolian", "eolio", "m"],
    "dorian": ["dorian", "dorico", "dórico"],
    "phrygian": ["phrygian", "frigio"],
}
WILD = ["wild", "salvaje", "loco", "crazy", "chaotic", "caótico", "caotico", "weird", "raro"]
STEADY = ["steady", "estable", "tight", "simple", "straight", "recto", "sobrio", "minimal"]
LOOSE = ["loose", "suelto", "swing", "swingy", "shuffled", "human", "humano", "shuffle", "organic", "orgánico", "organico"]
QUANTIZED = ["quantized", "cuantizado", "robotic", "robótico", "robotico", "grid", "rígido", "rigido"]
DRUMS_WORDS = ["drums", "drum", "batería", "bateria", "beat", "ritmo", "percussion", "percusión"]
TRACK_WORDS = ["track", "tema", "full", "completo", "arrange", "arreglo"]
MATCH_WORDS = ["match my set", "matches my set", "fits my set", "for my set", "my set's key", "que encaje",
               "que pegue", "para mi set", "como mi set", "con mi set", "con mi proyecto", "same key as my set"]
TIMELINE_WORDS = ["arrangement view", "in the arrangement", "en el arrangement", "timeline", "línea de tiempo",
                  "linea de tiempo", "en la línea", "vista arrangement"]
FORM_WORDS = {
    "dj": ["dj", "dj tool", "para pinchar", "para mezclar", "mixable", "dj-friendly"],
    "extended": ["extended", "extendida", "extendido", "larga", "largo", "long version", "versión larga",
                 "version larga", "peak"],
}
PART_WORDS = {
    "drums": ["drums", "drum", "batería", "bateria", "beat", "percusión", "percusion", "percussion"],
    "bass": ["bass", "bajo", "bassline"],
    "pad": ["pad", "pads", "colchón", "colchon", "drone"],
    "stab": ["stab", "stabs", "acordes", "chords", "arpegio", "arpegios", "arp", "arpeggio"],
}
SONG_WORDS = ["song", "canción", "cancion", "tema entero", "estructura", "structure", "scenes", "escenas",
              "secciones", "sections", "with intro", "con intro"]


class PromptError(ValueError):
    pass


def _has(text: str, words) -> bool:
    return any(re.search(rf"(?<![\w#]){re.escape(w)}(?![\w#])", text) for w in words)


def parse_key(text: str):
    """Find a key like 'A', 'F#', 'Bb', 'La', 'F minor', 'Mi frigio', 'F#m' -> (tonic, scale or None)."""
    pattern = (r"(?:\bin|\ben|\bkey|\btonalidad|\bclave)\s+"
               r"(do|re|mi|fa|sol|la|si|[A-Ga-g])([#b]?)(?![a-z])(m\b)?(?:\s+(\w+))?")
    m = re.search(pattern, text, flags=re.IGNORECASE)
    if not m:
        m = re.search(r"(?<![\w#])([A-G][#b]?)\s+(minor|dorian|phrygian|menor|dórico|dorico|frigio)\b", text)
        if m:                                               # "F# minor track", no "in"
            word = m.group(2).lower()
            return _tonic(m.group(1)), next(s for s, ws in SCALE_WORDS.items() if word in ws)
        m = re.search(r"\b([A-G][#b]?)(m)\b", text)        # "F#m", "Am"
        if not m:
            return None, None
        return _tonic(m.group(1)), "minor"
    name, accidental, minor_suffix, word = m.group(1), m.group(2), m.group(3), (m.group(4) or "").lower()
    tonic = _tonic(name + accidental)
    scale = None
    if minor_suffix:
        scale = "minor"
    for s, words in SCALE_WORDS.items():
        if word in words and word != "m":
            scale = s
    if word in ("major", "mayor"):
        scale = "major"
    return tonic, scale


def _tonic(name: str) -> str:
    low = name.lower()
    acc = ""
    if low[-1:] in "#b" and low[:-1] in SOLFEGE:
        low, acc = low[:-1], name[-1]
    if low in SOLFEGE:
        name = SOLFEGE[low] + acc
    name = name[:1].upper() + name[1:]
    name = FLATS.get(name, name)
    if name not in NOTE_NAMES:
        raise PromptError(f"unknown key {name!r}")
    return name


def _int_after(text, words, lo, hi):
    for w in words:
        # "clip 8 compases" is a length, not clip 8
        m = re.search(rf"\b{w}\s*(-?\d+)(?!\d)(?!\s*(?:bars?|compases|compás|compas)\b)", text)
        if m:
            v = int(m.group(1))
            if not lo <= v <= hi:
                raise PromptError(f"{w} {v} out of range ({lo}..{hi})")
            return v
    return None


def _track_clip(text):
    return {"track": _int_after(text, ["track", "pista"], 0, 999),
            "clip": _int_after(text, ["clip", "slot"], 0, 999)}


def _bars(text):
    m = re.search(r"(\d+)\s*(?:bars?|compases?|compás|compas)\b", text)
    return int(m.group(1)) if m else None


def _bpm(text):
    m = re.search(r"(\d{2,3}(?:\.\d+)?)\s*bpm\b", text) or re.search(r"\b(?:a|at|tempo)\s+(\d{2,3})\b", text)
    if m:
        v = float(m.group(1))
        if not 60 <= v <= 200:
            raise PromptError(f"tempo {v:g} out of range (60..200)")
        return int(round(v))
    return None


def _parts(t: str) -> list | None:
    """"sin pad", "without stabs", "no bass" leave parts out; "solo batería y bajo", "only drums and pad" keep
    just those. None: all parts."""
    names = list(PART_WORDS)
    m = re.search(r"\b(?:solo|sólo|only|just|únicamente|unicamente)\s+(.+)", t)
    if m:
        keep = [p for p, words in PART_WORDS.items() if _has(m.group(1), words)]
        if len(keep) >= 2 or (keep and keep != ["drums"]):
            return keep
    out = []
    for m in re.finditer(r"\b(?:sin|without|no)\s+(?:el\s+|la\s+|los\s+|las\s+|the\s+|any\s+)?([\wáéíóú]+)", t):
        out += [p for p, words in PART_WORDS.items() if m.group(1) in words]
    if out:
        return [p for p in names if p not in out]
    return None


def parse_prompt(text: str) -> dict:
    """-> {"action": name, "params": {...}}"""
    raw = text.strip()
    # "fa sostenido" -> "fa#", "si bemol" -> "sib", "F sharp" -> "F#"
    raw = re.sub(r"\s+(?:sostenido|sharp)\b", "#", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s+(?:bemol|flat)\b", "b", raw, flags=re.IGNORECASE)
    t = raw.lower()
    if not t:
        raise PromptError("empty prompt")
    t = FILLER.sub("", t) or t
    first = t.split()[0]

    if first in ("analyze", "analyse", "analiza", "analizar", "analysis", "análisis"):
        return {"action": "analyze", "params": {}}
    m = re.fullmatch(r"(?:(?:sube|baja|cambia|set|change|put)\s+)?(?:el\s+|the\s+)?tempo\s+(?:a\s+|to\s+|at\s+)?"
                     r"(\d+(?:\.\d+)?)(?:\s*bpm)?", t)
    if m:
        bpm = float(m.group(1))
        if not 20 <= bpm <= 999:
            raise PromptError("tempo must be between 20 and 999")
        return {"action": "set_tempo", "params": {"bpm": bpm}}
    if first in ("vary", "varia", "varía", "variar", "variation", "variación", "variacion"):
        return {"action": "vary", "params": {**_track_clip(t), "mode": "vary",
                                             "lock_kick": _has(t, ["kick", "bombo"])}}
    if first in ("continue", "continua", "continúa", "continuar", "extend", "alarga"):
        return {"action": "vary", "params": {**_track_clip(t), "mode": "continue", "bars": _bars(t) or 8,
                                             "lock_kick": _has(t, ["kick", "bombo"])}}
    if first in ("fill", "relleno", "rellena", "redoble"):
        return {"action": "vary", "params": {**_track_clip(t), "mode": "fill",
                                             "lock_kick": _has(t, ["kick", "bombo"])}}
    if first in ("infill", "regenerate", "regenera", "rehaz", "redo"):
        m = re.search(r"(\d+)\s*(?:-|to|a|hasta)\s*(\d+)", t)
        if not m:
            raise PromptError("infill needs a bar range, e.g. 'infill bars 2-3' (0-based, end excluded)")
        return {"action": "vary", "params": {**_track_clip(t[:m.start()] + " " + t[m.end():]), "mode": "infill",
                                             "start_bar": int(m.group(1)), "end_bar": int(m.group(2)),
                                             "lock_kick": _has(t, ["kick", "bombo"])}}
    if first in ("transpose", "transpone", "transponer", "transporta", "transpón", "transpon", "transponlo",
                 "transpónlo"):
        m = re.search(r"([+-]\d+)\s*(?:semitones?|semitonos?|st)?\s*$", t)
        if not m:
            raise PromptError("transpose needs an amount like +3 or -2 at the end")
        semis = int(m.group(1))
        if not -48 <= semis <= 48:
            raise PromptError("transpose amount must be within ±48 semitones")
        return {"action": "transpose", "params": {**_track_clip(t[:m.start()]), "semitones": semis}}
    if first in ("bass", "bajo", "bassline", "pad", "drone", "colchón", "colchon", "accompany", "acompaña",
                 "stab", "stabs", "arp", "arpeggio", "arpegio", "acordes", "chords", "chord"):
        part = ("bass" if first in ("bass", "bajo", "bassline")
                else "stab" if first in ("stab", "stabs", "arp", "arpeggio", "arpegio", "acordes", "chords", "chord")
                else "pad")
        tonic, scale = parse_key(raw)
        style = next((s for s, words in STYLE_WORDS.items() if _has(t, words)), None)
        return {"action": "accompany", "params": {**_track_clip(t), "part": part, "key": tonic,
                                                  "scale": scale if scale != "major" else None, "style": style}}

    # A description: keywords -> generation parameters.
    params = {}
    # the style's own name weighs more than a mood word ("dark hypnotic" is hypnotic)
    style_scores = {s: sum((3 if i == 0 else 1) * _has(t, [w]) for i, w in enumerate(words))
                    for s, words in STYLE_WORDS.items()}
    if any(style_scores.values()):
        params["style"] = max(style_scores, key=style_scores.get)
    tonic, scale = parse_key(raw)
    if tonic:
        params["key"] = tonic
    if scale and scale != "major":
        params["scale"] = scale
    if (bpm := _bpm(t)) is not None:
        params["bpm"] = bpm
    elif _has(t, FAST):
        params["bpm"] = 145
    elif _has(t, SLOW):
        params["bpm"] = 124
    if (bars := _bars(t)) is not None:
        params["bars"] = bars
    if _has(t, WILD):
        params["temperature"] = 1.15
    elif _has(t, STEADY):
        params["temperature"] = 0.85
    if _has(t, LOOSE):
        params["quantize"] = 0.2
    elif _has(t, QUANTIZED):
        params["quantize"] = 1.0
    if m := re.search(r"\bseed\s+(\d+)", t):
        params["seed"] = int(m.group(1))
    if parts := _parts(t):
        params["parts"] = parts
    form = next((f for f, words in FORM_WORDS.items() if _has(t, words)), None)
    timeline = _has(t, TIMELINE_WORDS)
    if _has(t, MATCH_WORDS):
        params["match"] = "live"
    if _has(t, SONG_WORDS) or form or timeline:
        action = "song"
        if form:
            params["form"] = form
        if timeline:
            params["arrangement"] = True
    elif _has(t, DRUMS_WORDS) and not _has(t, TRACK_WORDS):
        action = "drums"
    else:
        action = "arrange"
    if not params and action == "arrange" and not _has(t, TRACK_WORDS):
        raise PromptError(f"did not understand {raw!r}; try e.g. 'dark hypnotic track in F minor, 128 bpm'")
    return {"action": action, "params": params}
