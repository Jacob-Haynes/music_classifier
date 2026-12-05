import argparse
import os

import pytest
from mutagen import File
from mutagen.id3 import COMM, TCON, TIT3

import analysis
import dj


def tag(path, genre=None, ours=False):
    audio = File(path)
    if genre:
        audio.tags.add(TCON(encoding=3, text=[genre]))
    if ours:
        audio.tags.add(TIT3(encoding=3, text=["E: 7"]))
        audio.tags.add(COMM(encoding=3, lang="eng", desc="", text=["PEAK | P: 0.80"]))
    audio.save()
    return path


def files_under(root):
    return sorted(os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) for f in fs)


@pytest.fixture
def library_dir(tmp_path, track, monkeypatch):
    root = tmp_path / "Music"
    tag(track("tone.mp3", root / "Techno"), "Techno")                    # in place
    tag(track("tone.mp3", root / "Techno" / "Edits", "edit.mp3"), "techno")  # subfolder, other case: in place
    tag(track("tone.mp3", root / "Techno", "dnb.mp3"), "Drum n Bass")     # needs moving
    tag(track("tone.mp3", root / "Drum n Bass", "dnb.mp3"), "Drum n Bass")  # name clash at destination
    track("tone.mp3", root / "Techno", "untagged.mp3")                   # no genre: left alone
    monkeypatch.setattr(dj, "LOG_DIR", str(tmp_path / "logs"))
    return str(root)


def test_resort_dry_run_changes_nothing(library_dir, capsys):
    before = files_under(library_dir)
    dj.cmd_resort(argparse.Namespace(dry_run=True), {"library": library_dir})
    out = capsys.readouterr().out
    assert files_under(library_dir) == before
    assert "1 file(s) to move" in out and "dnb.mp3: Techno → Drum n Bass" in out
    assert "untagged.mp3" in out


def test_resort_moves_without_overwriting(library_dir, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "y")
    dj.cmd_resort(argparse.Namespace(dry_run=False), {"library": library_dir})
    assert files_under(library_dir) == [
        os.path.join("Drum n Bass", "dnb (2).mp3"),
        os.path.join("Drum n Bass", "dnb.mp3"),
        os.path.join("Techno", "Edits", "edit.mp3"),
        os.path.join("Techno", "tone.mp3"),
        os.path.join("Techno", "untagged.mp3"),
    ]


def test_organise_still_files_tracks_tagged_on_an_earlier_run(track):
    path = tag(track("tone.mp3"), "Psy-Trance", ours=True)
    res = dj.job_organise((path, False))
    assert res == {"status": "skipped", "path": path, "genre": "Psy-Trance"}


def test_retag_keeps_existing_genre_and_fills_missing_one_from_folder(tmp_path, track, monkeypatch):
    root = tmp_path / "Music"
    corrected = tag(track("tone.mp3", root / "Techno", "a.mp3"), "Hard Techno")
    untagged = track("tone.mp3", root / "Techno", "b.mp3")
    at_root = track("tone.mp3", root, "c.mp3")
    monkeypatch.setattr(analysis, "analyze", lambda p: {
        "genre": "Ambient", "confidence": 0.9, "party": 0.5, "aggressive": 0.5, "relaxed": 0.5,
        "vibe": "DRIVE", "energy": 6})

    for path in (corrected, untagged, at_root):
        assert dj.job_retag((path, str(root), False, False, False, False))["status"] == "tagged"

    genre = {p: File(p).tags.get("TCON") for p in (corrected, untagged, at_root)}
    assert str(genre[corrected]) == "Hard Techno"
    assert str(genre[untagged]) == "Techno"
    assert genre[at_root] is None

    # --genre-from-folder: the folder wins (for tracks fixed by moving them)
    dj.job_retag((corrected, str(root), False, False, False, True))
    assert str(File(corrected).tags["TCON"]) == "Techno"


def test_errors_say_which_step_failed(track, tmp_path, monkeypatch):
    missing = str(tmp_path / "gone.mp3")
    error = dj.job_organise((missing, False))["error"]
    assert error.startswith("reading the file failed — ") and "No such file" in error

    def broken(path):
        raise TimeoutError("[Errno 60] Operation timed out")
    monkeypatch.setattr(analysis, "analyze", broken)
    res = dj.job_retag((track("tone.mp3"), str(tmp_path), False, False, False, False))
    assert res["error"] == "analysing the audio failed — TimeoutError: [Errno 60] Operation timed out"


def test_repair_skips_tagged_tracks_unless_legacy(track, monkeypatch):
    path = track("tone.mp3")
    audio = File(path)
    audio.tags.add(TIT3(encoding=3, text=["E: 0.12"]))
    audio.tags.add(COMM(encoding=3, lang="eng", desc="", text=["PEAK | P: 0.80"]))
    audio.save()
    monkeypatch.setattr(analysis, "analyze", lambda p: {
        "genre": "Techno", "confidence": 0.9, "party": 0.8, "aggressive": 0.6, "relaxed": 0.1,
        "vibe": "PEAK", "energy": 8})

    assert dj.job_retag((path, "/", False, True, False, False))["status"] == "skipped"
    assert dj.job_retag((path, "/", False, True, True, False))["status"] == "tagged"
    assert str(File(path).tags["TIT3"]) == "E: 8"
