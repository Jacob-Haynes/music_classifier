import os
import re
import subprocess
import urllib.request

import numpy as np
from mutagen import File
from mutagen.id3 import TCON, COMM, TIT3

VALID_COMM_PATTERN = re.compile(r'^(PEAK|HARD|FLOOR|HYPNOTIC|LATE|DRIVE) \| P: \d+\.\d{2}$')
VALID_TIT3_PATTERN = re.compile(r'^E: \d+\.\d{2}$')


def get_vibe(party, aggressive, relaxed):
    if party > 0.6 and aggressive > 0.5:
        return "PEAK"
    elif aggressive > 0.5:
        return "HARD"
    elif party > 0.6:
        return "FLOOR"
    elif relaxed > 0.5 and party > 0.3:
        return "HYPNOTIC"
    elif relaxed > 0.5:
        return "LATE"
    else:
        return "DRIVE"


def tags_are_valid(audio_file):
    """True if audio_file's COMM/TIT3 tags already match our own output format —
    i.e. this track was already tagged by one of these scripts, not by anything
    else (Beatport, Traxsource, a DAW, etc.), which would never match the pattern."""
    if audio_file is None or audio_file.tags is None:
        return False
    comm = audio_file.tags.get("COMM::eng")
    tit3 = audio_file.tags.get("TIT3")
    if comm is None or tit3 is None:
        return False
    return bool(
        VALID_COMM_PATTERN.match(str(comm.text[0]).strip()) and
        VALID_TIT3_PATTERN.match(str(tit3.text[0]).strip())
    )


def analyze_moods(mood_models, activations):
    """Runs the three mood classifier heads on shared EffNet embeddings.

    mood_models: dict with 'mood_party', 'mood_aggressive', 'mood_relaxed' keys
    holding Essentia TensorflowPredict2D instances.

    Returns (party, aggressive, relaxed, vibe).
    """
    # mood_party and mood_relaxed use class ordering [non_X, X] — index 1 is the
    # positive class. mood_aggressive uses the opposite ordering [aggressive,
    # not_aggressive] — index 0 is the positive class. Mixing these up inverts
    # the aggressive score (see commit d6cec1a).
    party = float(np.mean(mood_models['mood_party'](activations), axis=0)[1])
    aggressive = float(np.mean(mood_models['mood_aggressive'](activations), axis=0)[0])
    relaxed = float(np.mean(mood_models['mood_relaxed'](activations), axis=0)[1])
    vibe = get_vibe(party, aggressive, relaxed)
    return party, aggressive, relaxed, vibe


def write_audio_tags(file_path, genre, energy, vibe, party):
    """Handles WAV->AIFF conversion (if needed), tag clearing/writing, and save.

    Returns the final file path (post-conversion, if applicable) on success.
    Raises ValueError if the file isn't a supported audio format.
    """
    wav_to_delete = None
    current_file_path = file_path
    if file_path.lower().endswith('.wav'):
        converted = convert_wav_to_aiff(file_path)
        if converted != file_path:
            current_file_path = converted
            wav_to_delete = file_path

    audio_file = File(current_file_path)
    if audio_file is None:
        raise ValueError("Not a supported audio file")

    if audio_file.tags is None:
        audio_file.add_tags()

    for key in list(audio_file.tags.keys()):
        if key.startswith("TIT1") or key.startswith("TIT3") or key.startswith("COMM"):
            del audio_file.tags[key]

    audio_file.tags["TCON"] = TCON(encoding=3, text=[genre])
    audio_file.tags["TIT3"] = TIT3(encoding=3, text=[f"E: {energy:.2f}"])
    audio_file.tags["COMM::eng"] = COMM(encoding=3, lang='eng', desc='', text=[f"{vibe} | P: {party:.2f}"])
    audio_file.save(v2_version=3)

    if wav_to_delete:
        os.remove(wav_to_delete)

    return current_file_path


def sanitize_folder_name(name):
    clean = name.split('---')[-1]
    return "".join([c for c in clean if c.isalnum() or c in (' ', '-', '_')]).strip()


def read_genre_tag(file_path):
    """Reads the TCON (genre) tag directly off a file, no audio analysis.
    Returns None if the file has no tags or no genre set."""
    audio_file = File(file_path)
    if audio_file is None or audio_file.tags is None:
        return None
    tcon = audio_file.tags.get("TCON")
    if tcon is None or not tcon.text:
        return None
    return str(tcon.text[0]).strip()


def convert_wav_to_aiff(file_path):
    """
    Converts a WAV to AIFF using afconvert (macOS built-in).
    Returns the new file path on success, or the original path if conversion fails.
    Does NOT delete the source — caller is responsible for cleanup after a successful save.
    """
    aiff_path = file_path.rsplit('.', 1)[0] + '.aif'
    result = subprocess.run(
        ['afconvert', '-f', 'AIFF', '-d', 'BEI24', file_path, aiff_path],
        capture_output=True
    )
    if result.returncode == 0 and os.path.exists(aiff_path) and os.path.getsize(aiff_path) > 0:
        return aiff_path
    if os.path.exists(aiff_path) and os.path.getsize(aiff_path) == 0:
        os.remove(aiff_path)
    return file_path


def download_with_progress(url, filepath):
    """Downloads a file to a temp path, then atomically renames it on success."""
    filename = os.path.basename(filepath)
    tmp_path = filepath + '.tmp'

    def reporthook(block_num, block_size, total_size):
        if total_size > 0:
            mb_done = min(block_num * block_size, total_size) / 1_000_000
            mb_total = total_size / 1_000_000
            print(f"\r  {filename}: {mb_done:.1f} / {mb_total:.1f} MB", end='', flush=True)

    try:
        urllib.request.urlretrieve(url, tmp_path, reporthook)
        print()
        os.rename(tmp_path, filepath)
    except Exception as e:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise RuntimeError(f"Failed to download {filename}: {e}")
