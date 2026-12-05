import pytest
from mutagen import File
from mutagen.id3 import (APIC, COMM, GEOB, POPM, PRIV, TALB, TBPM, TCON, TIT1, TIT2, TIT3, TKEY, TPE1,
                         TSOP, TXXX)

import tags

OURS = {"TCON", "TIT3", "COMM::eng"}


def add_rekordbox_style_tags(path, version):
    audio = File(path)
    if audio.tags is None:
        audio.add_tags()
    t = audio.tags
    t.delall("TSSE")
    t.add(TIT2(encoding=3, text=["Track"]))
    t.add(TPE1(encoding=3, text=["Artist"]))
    t.add(TALB(encoding=3, text=["Album"]))
    t.add(TCON(encoding=3, text=["Neurofunk"]))
    t.add(TBPM(encoding=3, text=["174"]))
    t.add(TKEY(encoding=3, text=["8A"]))
    t.add(TIT1(encoding=3, text=["My grouping"]))
    t.add(TIT3(encoding=3, text=["Extended Mix"]))
    t.add(POPM(email="rekordbox", rating=204, count=0))
    t.add(APIC(encoding=3, mime="image/jpeg", type=3, desc="", data=b"\xff\xd8fake"))
    t.add(TXXX(encoding=3, desc="ENERGY", text=["6"]))
    t.add(GEOB(encoding=3, mime="application/octet-stream", filename="", desc="Serato", data=b"x" * 50))
    t.add(PRIV(owner="TRAKTOR4", data=b"cues"))
    t.add(COMM(encoding=3, lang="eng", desc="iTunNORM", text=["0000 0001"]))
    t.add(COMM(encoding=3, lang="eng", desc="", text=["8A - Energy 6"]))
    if version == 4:
        t.add(TSOP(encoding=3, text=["Artist, The"]))  # v2.4-only frame
    audio.save(v2_version=version)


def others(path):
    tags_ = File(path).tags
    return {k: tags_[k] for k in tags_.keys() if k not in OURS}


@pytest.mark.parametrize("fixture", ["tone.mp3", "tone.aif", "tone.wav"])
@pytest.mark.parametrize("version", [3, 4])
def test_write_tags_leaves_every_other_frame_alone(track, fixture, version):
    path = track(fixture)
    add_rekordbox_style_tags(path, version)
    before = others(path)

    tags.write_tags(path, energy=7, vibe="PEAK", party=0.823)

    after = File(path).tags
    assert others(path) == before
    assert after.version[1] == version
    assert str(after["TCON"]) == "Neurofunk"  # genre untouched when not given
    assert str(after["TIT3"]) == "E: 7 | Extended Mix"
    assert str(after["COMM::eng"]) == "PEAK | P: 0.82 | 8A - Energy 6"
    assert str(after["COMM:iTunNORM:eng"]) == "0000 0001"


def test_rewriting_replaces_our_values_without_piling_up(track):
    path = track("tone.mp3")
    add_rekordbox_style_tags(path, 3)
    tags.write_tags(path, 7, "PEAK", 0.82)
    tags.write_tags(path, 3, "LATE", 0.1)
    t = File(path).tags
    assert str(t["TIT3"]) == "E: 3 | Extended Mix"
    assert str(t["COMM::eng"]) == "LATE | P: 0.10 | 8A - Energy 6"
    assert len([f for f in t.getall("COMM") if not f.desc]) == 1


def test_older_formats_are_replaced_not_kept(track):
    path = track("tone.mp3")
    audio = File(path)
    audio.tags.add(TIT3(encoding=3, text=["E: 0.12"]))
    audio.tags.add(COMM(encoding=3, lang="eng", desc="", text=["PEAK | D: 0.55"]))
    audio.tags.add(COMM(encoding=3, lang="XXX", desc="", text=["HARD | P: 0.70 | old note"]))
    audio.save(v2_version=3)
    tags.write_tags(path, 8, "HARD", 0.7, genre="Techno")
    t = File(path).tags
    assert str(t["TIT3"]) == "E: 8"
    assert [str(f) for f in t.getall("COMM")] == ["HARD | P: 0.70 | old note"]
    assert str(t["TCON"]) == "Techno"


def test_untagged_wav_gets_tags(track):
    path = track("tone.wav")
    tags.write_tags(path, 5, "DRIVE", 0.4, genre="Psy-Trance")
    audio = tags.load(path)
    assert tags.tags_are_valid(audio)
    assert tags.read_genre(audio) == "Psy-Trance"


@pytest.mark.parametrize("energy, comment, valid, legacy", [
    ("E: 7", "PEAK | P: 0.82", True, False),
    ("E: 10 | Extended Mix", "PEAK | P: 0.82 | 8A", True, False),
    ("E: 0.12", "PEAK | P: 0.82", True, True),     # older energy: still counts as tagged
    ("E: 0.12", "PEAK | D: 0.55", False, True),    # older comment: needs repair
    ("E: 11", "PEAK | P: 0.82", False, False),
    ("Extended Mix", "PEAK | P: 0.82", False, False),
    ("E: 7", "8A - Energy 6", False, False),
])
def test_validity(track, energy, comment, valid, legacy):
    path = track("tone.mp3")
    audio = File(path)
    audio.tags.add(TIT3(encoding=3, text=[energy]))
    audio.tags.add(COMM(encoding=3, lang="eng", desc="", text=[comment]))
    audio.save()
    audio = tags.load(path)
    assert tags.tags_are_valid(audio) is valid
    assert tags.has_legacy_energy(audio) is legacy


def test_no_tags_is_not_valid(track):
    assert not tags.tags_are_valid(tags.load(track("tone.wav")))
    assert tags.read_genre(tags.load(track("tone.wav"))) is None
