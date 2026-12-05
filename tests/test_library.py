import csv
import os
import shutil
import stat
import struct

import pytest
from mutagen import File
from mutagen.id3 import TPE1

import dj
import library
import tags


def test_safe_move_never_overwrites(tmp_path):
    src_dir, dest = tmp_path / "in", tmp_path / "Techno"
    src_dir.mkdir()
    dest.mkdir()
    (dest / "Original Mix.mp3").write_text("already in library")
    (src_dir / "Original Mix.mp3").write_text("new track")
    log = library.MoveLog(str(tmp_path / "logs"))

    final = library.safe_move(str(src_dir / "Original Mix.mp3"), str(dest), log)
    log.close()

    assert final == str(dest / "Original Mix (2).mp3")
    assert (dest / "Original Mix.mp3").read_text() == "already in library"
    assert (dest / "Original Mix (2).mp3").read_text() == "new track"
    with open(log.path) as f:
        assert list(csv.reader(f)) == [["from", "to"], [str(src_dir / "Original Mix.mp3"), final]]


def test_safe_move_onto_itself_is_a_no_op(tmp_path):
    (tmp_path / "Techno").mkdir()
    path = tmp_path / "Techno" / "a.mp3"
    path.write_text("x")
    log = library.MoveLog(str(tmp_path / "logs"))
    assert library.safe_move(str(path), str(tmp_path / "Techno"), log) == str(path)
    assert log.path is None  # nothing moved, no log file


def test_genre_folder(tmp_path):
    root = str(tmp_path)
    assert library.genre_folder(os.path.join(root, "Techno", "a.mp3"), root) == "Techno"
    assert library.genre_folder(os.path.join(root, "Techno", "Edits", "a.mp3"), root) == "Techno"
    assert library.genre_folder(os.path.join(root, "a.mp3"), root) is None


def test_sanitize_folder_name():
    assert library.sanitize_folder_name("Electronic---Drum n Bass") == "Drum n Bass"
    assert library.sanitize_folder_name("Psy-Trance") == "Psy-Trance"
    assert library.sanitize_folder_name("???") == ""


def test_scan_skips_hidden_and_non_audio(tmp_path):
    for name in ["a.mp3", "b.AIF", "._a.mp3", ".hidden.wav", "cover.jpg"]:
        (tmp_path / name).write_text("")
    assert [os.path.basename(p) for p in library.scan(str(tmp_path))] == ["a.mp3", "b.AIF"]


def add_riff_info(path, fields):
    body = b"INFO"
    for key, value in fields.items():
        data = value.encode() + b"\0"
        body += key + struct.pack("<I", len(data)) + data + (b"\0" if len(data) % 2 else b"")
    with open(path, "r+b") as f:
        f.seek(0, 2)
        f.write(b"LIST" + struct.pack("<I", len(body)) + body)
        size = f.tell() - 8
        f.seek(4)
        f.write(struct.pack("<I", size))


def test_riff_info_is_read(track):
    path = track("tone.wav")
    add_riff_info(path, {b"INAM": "Title", b"IART": "Artist"})
    assert library._riff_info(path) == {b"INAM": "Title", b"IART": "Artist"}


@pytest.fixture
def fake_afconvert(tmp_path, monkeypatch):
    """A stand-in for macOS afconvert that uses ffmpeg (and, like afconvert, copies no tags)."""
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "afconvert"
    script.write_text('#!/bin/sh\n# args: -f AIFF -d FORMAT in out\n'
                      'exec ffmpeg -loglevel error -i "$5" -map_metadata -1 -c:a pcm_s16be "$6"\n')
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")


def test_wav_conversion_carries_tags_and_trashes_wav(track, tmp_path, fake_afconvert, monkeypatch):
    wav = track("tone.wav", tmp_path / "inbox")
    add_riff_info(wav, {b"INAM": "Title From INFO"})
    audio = File(wav)
    audio.add_tags()
    audio.tags.add(TPE1(encoding=3, text=["Artist From ID3"]))
    audio.save()
    trashed = []
    monkeypatch.setattr(library, "trash", lambda p: trashed.append(p))

    result = {"energy": 6, "vibe": "DRIVE", "party": 0.5}
    final, warning = dj._write(wav, result, "Techno", dry_run=False)

    assert final.endswith("tone.aif") and warning is None
    assert trashed == [wav]
    t = File(final).tags
    assert str(t["TPE1"]) == "Artist From ID3"
    assert str(t["TIT2"]) == "Title From INFO"
    assert str(t["TCON"]) == "Techno"
    assert tags.tags_are_valid(File(final))


def test_wav_conversion_skips_when_aiff_exists(track, tmp_path, fake_afconvert, monkeypatch):
    wav = track("tone.wav", tmp_path / "inbox")
    existing = track("tone.aif", tmp_path / "inbox")
    before = open(existing, "rb").read()
    monkeypatch.setattr(library, "trash", lambda p: pytest.fail("must not trash"))

    final, warning = dj._write(wav, {"energy": 6, "vibe": "DRIVE", "party": 0.5}, None, dry_run=False)

    assert final == wav and "already exists" in warning
    assert open(existing, "rb").read() == before


def test_dry_run_writes_nothing(track):
    path = track("tone.mp3")
    before = open(path, "rb").read()
    assert dj._write(path, {"energy": 6, "vibe": "DRIVE", "party": 0.5}, "Techno", dry_run=True) == (path, None)
    assert open(path, "rb").read() == before
