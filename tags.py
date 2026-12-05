"""Reading and writing the three tags this tool owns: genre (TCON), energy (TIT3) and the vibe comment (COMM).

Every other tag on the file is left exactly as it was. Text someone else put in the comment or
subtitle field is kept after ours (`PEAK | P: 0.82 | <their text>`), never thrown away.
"""
import re

from mutagen import File
from mutagen.id3 import COMM, ID3, TCON, TIT3

VIBES = "PEAK|HARD|FLOOR|HYPNOTIC|LATE|DRIVE"
REST = r"(?: \| (?P<rest>.*))?"
# Current comment format, e.g. "PEAK | P: 0.82".
COMMENT_VALID = re.compile(rf"^(?:{VIBES}) \| P: \d+\.\d{{2}}{REST}$", re.S)
# Any comment written by this tool, current or older (e.g. "PEAK | D: 0.55"): replaced, not kept.
COMMENT_OURS = re.compile(rf"^(?:{VIBES}) \| [A-Z]: \d+(?:\.\d+)?{REST}$", re.S)
# Energy: "E: 7" (current) or "E: 0.12" (older raw score; still valid, `repair --legacy` upgrades it).
ENERGY_VALID = re.compile(rf"^E: (?:[1-9]|10|\d+\.\d{{2}}){REST}$", re.S)
ENERGY_OURS = re.compile(rf"^E: \d+(?:\.\d+)?{REST}$", re.S)
ENERGY_LEGACY = re.compile(r"^E: \d+\.\d+")


def load(path):
    """Opens a track with mutagen. Returns None if it isn't a recognised audio file."""
    return File(path)


def _text(frame):
    return " / ".join(str(t).strip() for t in frame.text if str(t).strip())


def _user_comments(tags):
    """Comment frames with no description: the visible comment field. Ones with a description
    (iTunNORM and similar) are machine data and are never touched."""
    return [f for f in tags.getall("COMM") if not f.desc]


def read_genre(audio):
    if audio is None or not isinstance(audio.tags, ID3):
        return None
    frame = audio.tags.get("TCON")
    if frame is None:
        return None
    return _text(frame) or None


def tags_are_valid(audio):
    """True if the track already carries this tool's energy and vibe tags, i.e. needs no re-analysis."""
    if audio is None or not isinstance(audio.tags, ID3):
        return False
    tit3 = audio.tags.get("TIT3")
    if tit3 is None or not ENERGY_VALID.match(_text(tit3)):
        return False
    return any(COMMENT_VALID.match(_text(f)) for f in _user_comments(audio.tags))


def has_legacy_energy(audio):
    """True if energy is still in the old raw-score format (e.g. "E: 0.12") rather than 1-10."""
    if audio is None or not isinstance(audio.tags, ID3):
        return False
    tit3 = audio.tags.get("TIT3")
    return bool(tit3 and ENERGY_LEGACY.match(_text(tit3)))


def _strip_ours(text, pattern):
    """Returns whatever isn't ours: the trailing text after one of our values, or the whole text."""
    match = pattern.match(text)
    if match:
        return (match.group('rest') or "").strip()
    return text.strip()


def write_tags(path, energy, vibe, party, genre=None):
    """Writes energy, vibe comment and (if given) genre. Raises ValueError for unsupported files."""
    audio = File(path)
    if audio is None:
        raise ValueError("Not a supported audio file")
    new_tags = audio.tags is None
    if new_tags:
        audio.add_tags()
    if not isinstance(audio.tags, ID3):
        raise ValueError("File doesn't use ID3 tags")
    tags = audio.tags
    # Save in the version the file already uses; v2.4-only frames would be dropped by a v2.3 save.
    version = 4 if not new_tags and tags.version[1] == 4 else 3

    if genre is not None:
        tags.setall("TCON", [TCON(encoding=3, text=[genre])])

    tit3 = tags.get("TIT3")
    rest = _strip_ours(_text(tit3), ENERGY_OURS) if tit3 else ""
    tags.setall("TIT3", [TIT3(encoding=3, text=[" | ".join(filter(None, [f"E: {energy}", rest]))])])

    kept = []
    for frame in _user_comments(tags):
        for text in frame.text:
            rest = _strip_ours(str(text), COMMENT_OURS)
            if rest and rest not in kept:
                kept.append(rest)
        del tags[frame.HashKey]
    comment = " | ".join([f"{vibe} | P: {party:.2f}", *kept])
    tags.add(COMM(encoding=3, lang="eng", desc="", text=[comment]))

    audio.save(v2_version=version)
