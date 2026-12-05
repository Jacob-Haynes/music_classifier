"""File handling: scanning, collision-safe moves with a log, and WAV to AIFF conversion."""
import csv
import os
import shutil
import struct
import subprocess
from datetime import datetime

from mutagen import File
from mutagen.id3 import COMM, ID3, TALB, TCON, TDRC, TIT2, TPE1, TRCK

AUDIO_EXTENSIONS = ('.mp3', '.wav', '.aiff', '.aif')


def scan(root):
    """All audio files under root, sorted. Hidden files (including macOS `._` files) are skipped."""
    if not os.path.isdir(root):
        raise SystemExit(f"❌ Folder not found: {root}")
    return sorted(
        os.path.join(dirpath, name)
        for dirpath, _, names in os.walk(root)
        for name in names
        if not name.startswith('.') and name.lower().endswith(AUDIO_EXTENSIONS)
    )


def genre_folder(path, root):
    """The top-level folder under root that holds path (the genre folder), or None if the
    track sits directly in root."""
    parts = os.path.relpath(path, root).split(os.sep)
    return parts[0] if len(parts) > 1 else None


def sanitize_folder_name(name):
    clean = name.split('---')[-1]
    return "".join(c for c in clean if c.isalnum() or c in (' ', '-', '_')).strip()


class MoveLog:
    """Appends every move to logs/moves-<date>-<time>.csv, so moves can be undone or
    relocated in Rekordbox. The file is only created once something actually moves."""

    def __init__(self, log_dir):
        self.log_dir = log_dir
        self.path = None
        self._file = None
        self._writer = None

    def record(self, src, dest):
        if self._file is None:
            os.makedirs(self.log_dir, exist_ok=True)
            self.path = os.path.join(self.log_dir, f"moves-{datetime.now():%Y%m%d-%H%M%S}.csv")
            self._file = open(self.path, 'w', newline='')
            self._writer = csv.writer(self._file)
            self._writer.writerow(['from', 'to'])
        self._writer.writerow([src, dest])
        self._file.flush()

    def close(self):
        if self._file:
            self._file.close()


def safe_move(src, dest_dir, log):
    """Moves src into dest_dir without ever overwriting: a name clash gets " (2)", " (3)"...
    Returns the final path (src itself if it is already there)."""
    os.makedirs(dest_dir, exist_ok=True)
    base, ext = os.path.splitext(os.path.basename(src))
    dest = os.path.join(dest_dir, base + ext)
    n = 2
    while os.path.exists(dest):
        if os.path.samefile(src, dest):
            return src
        dest = os.path.join(dest_dir, f"{base} ({n}){ext}")
        n += 1
    shutil.move(src, dest)
    log.record(src, dest)
    return dest


# RIFF INFO fields some apps write to WAVs instead of ID3, mapped to their ID3 equivalents.
_INFO_TO_ID3 = {b'INAM': TIT2, b'IART': TPE1, b'IPRD': TALB, b'IGNR': TCON,
                b'ICRD': TDRC, b'ITRK': TRCK, b'ICMT': COMM}


def _riff_info(path):
    found = {}
    with open(path, 'rb') as f:
        header = f.read(12)
        if header[:4] != b'RIFF' or header[8:12] != b'WAVE':
            return found
        while True:
            chunk = f.read(8)
            if len(chunk) < 8:
                break
            chunk_id, size = chunk[:4], struct.unpack('<I', chunk[4:])[0]
            if chunk_id != b'LIST':
                f.seek(size + (size & 1), 1)
                continue
            body = f.read(size + (size & 1))
            if body[:4] != b'INFO':
                continue
            i = 4
            while i + 8 <= len(body):
                sub_id, sub_size = body[i:i + 4], struct.unpack('<I', body[i + 4:i + 8])[0]
                raw = body[i + 8:i + 8 + sub_size].split(b'\0')[0]
                try:
                    value = raw.decode('utf-8').strip()
                except UnicodeDecodeError:
                    value = raw.decode('latin-1').strip()
                if value:
                    found[sub_id] = value
                i += 8 + sub_size + (sub_size & 1)
    return found


def _copy_wav_tags(wav, aif):
    """afconvert copies audio only: carry the WAV's ID3 tags and RIFF INFO fields across."""
    src = File(wav)
    dst = File(aif)
    if dst.tags is None:
        dst.add_tags()
    version = 3
    if src is not None and isinstance(src.tags, ID3):
        version = 4 if src.tags.version[1] == 4 else 3
        for frame in src.tags.values():
            dst.tags.add(frame)
    for chunk_id, value in _riff_info(wav).items():
        frame_class = _INFO_TO_ID3.get(chunk_id)
        if frame_class is COMM:
            if not dst.tags.getall("COMM"):
                dst.tags.add(COMM(encoding=3, lang='eng', desc='', text=[value]))
        elif frame_class and frame_class.__name__ not in dst.tags:
            dst.tags.add(frame_class(encoding=3, text=[value]))
    dst.save(v2_version=version)


def convert_wav_to_aiff(wav):
    """Converts a WAV to an AIFF next to it, with its tags. Returns (aiff_path, None) on success or
    (None, reason) if it was skipped or failed; the WAV is never touched here."""
    aif = os.path.splitext(wav)[0] + '.aif'
    if os.path.exists(aif):
        return None, f"{os.path.basename(aif)} already exists"
    if shutil.which('afconvert') is None:
        return None, "afconvert not found (WAV conversion needs macOS)"
    info = getattr(File(wav), 'info', None)
    data_format = 'BEI16' if getattr(info, 'bits_per_sample', 24) == 16 else 'BEI24'
    result = subprocess.run(['afconvert', '-f', 'AIFF', '-d', data_format, wav, aif],
                            capture_output=True, text=True)
    if result.returncode != 0 or not os.path.exists(aif) or os.path.getsize(aif) == 0:
        if os.path.exists(aif):
            os.remove(aif)  # our own partial output
        return None, f"afconvert failed: {result.stderr.strip() or result.returncode}"
    try:
        _copy_wav_tags(wav, aif)
    except Exception as e:
        os.remove(aif)
        return None, f"couldn't copy tags to AIFF: {e}"
    return aif, None


def trash(path):
    """Moves a file to the Trash (recoverable). Returns an error message, or None on success."""
    try:
        from send2trash import send2trash
        send2trash(path)
        return None
    except Exception as e:
        return str(e)
