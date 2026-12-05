import os

import pytest

import analysis

MODELS_DIR = os.environ.get("MODELS_DIR", os.path.join(os.path.dirname(__file__), "..", "models"))


@pytest.mark.parametrize("party, aggressive, relaxed, vibe", [
    (0.9, 0.8, 0.1, "PEAK"),
    (0.4, 0.8, 0.1, "HARD"),
    (0.9, 0.2, 0.1, "FLOOR"),
    (0.5, 0.2, 0.8, "HYPNOTIC"),
    (0.1, 0.2, 0.8, "LATE"),
    (0.5, 0.4, 0.4, "DRIVE"),
])
def test_get_vibe(party, aggressive, relaxed, vibe):
    assert analysis.get_vibe(party, aggressive, relaxed) == vibe


def test_energy_score_range():
    assert analysis.energy_score(0, 0, 1) == 1
    assert analysis.energy_score(1, 1, 0) == 10
    assert analysis.energy_score(0.5, 0.5, 0.5) == 6
    assert analysis.energy_score(0.96, 0.76, 0.09) == 9


@pytest.mark.skipif(not os.path.exists(os.path.join(MODELS_DIR, "discogs-effnet-bs64-1.pb")),
                    reason="models not downloaded (run any analysis command once, or set MODELS_DIR)")
@pytest.mark.parametrize("electronic_only", [True, False])
def test_analyze_end_to_end(tmp_path, track, electronic_only):
    analysis._worker.clear()
    analysis.init_worker(MODELS_DIR, str(tmp_path / "cache"), electronic_only)
    path = track("noise_5s.mp3")

    first = analysis.analyze(path)
    again = analysis.analyze(path)  # served from cache

    assert first == again
    assert 1 <= first["energy"] <= 10
    assert first["vibe"] in ("PEAK", "HARD", "FLOOR", "HYPNOTIC", "LATE", "DRIVE")
    assert 0 <= first["confidence"] <= 1
    if electronic_only:
        assert "Electronic---" + first["genre"] in analysis._worker["labels"]

    with pytest.raises(ValueError, match="too short"):
        analysis.analyze(track("tone.mp3"))  # 0.2 s
