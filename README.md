# Music Classifier & DJ Organiser

Analyses electronic music with Essentia's Discogs-EffNet models, tags each track with a genre, an energy level (1–10) and a vibe, and files it into genre folders. Built around Rekordbox.

## Setup

macOS, Python 3.11–3.14 (`.python-version` pins 3.14; essentia-tensorflow has no builds for newer Pythons yet).

```bash
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
cp config.example.toml config.toml   # then set your inbox and library folders
```

The models (~25 MB) download to `models/` on first run.

## Commands

| Command | What it does |
|---|---|
| `python dj.py organise` | Analyses new tracks in the inbox, tags them, then moves them into `library/<genre>/` after you confirm. |
| `python dj.py tag` | Re-analyses the whole library and rewrites energy and vibe. |
| `python dj.py repair` | Same as `tag`, but only for tracks missing this tool's tags. `--legacy` also upgrades the old `E: 0.12` energy format. |
| `python dj.py resort` | Moves tracks whose genre tag no longer matches their folder, e.g. after fixing a genre in Rekordbox. No analysis. |

- Add `--dry-run` to any command to see what it would do without changing anything.
- `tag` and `repair` never change a genre that's already set. A track with no genre gets its genre folder's name. Add `--genre-from-folder` if you fix genres by moving files instead: the folder name then always wins.
- The old script names (`dj_organiser.py`, `tag_only.py`, `tag_repair.py`, `resort_by_tag.py`) still work.

After tagging, select the tracks in Rekordbox and choose **Reload Tags**.

## Tags

| Tag | Example |
|---|---|
| Genre (`TCON`) | `Drum n Bass`, the best-matching Discogs electronic style. Set `electronic_only = false` to allow all 400 styles. |
| Subtitle (`TIT3`) | `E: 7`, energy from 1 to 10 |
| Comment (`COMM`) | `PEAK \| P: 0.82`, vibe and party score |

Only these three tags are written. Everything else on the file is left alone, including ratings, artwork, key, grouping and other apps' data. If you already had text in the comment or subtitle, it's kept after ours: `PEAK | P: 0.82 | your note`.

Vibe and energy come from three mood models (party, aggressive, relaxed):

| Vibe | When |
|---|---|
| PEAK | party > 0.6 and aggressive > 0.5 |
| HARD | aggressive > 0.5 |
| FLOOR | party > 0.6 |
| HYPNOTIC | relaxed > 0.5 and party > 0.3 |
| LATE | relaxed > 0.5 |
| DRIVE | anything else |

Energy = 1 + 9 × average of (party, aggressive, 1 − relaxed).

## Safety

- A move never overwrites a file: a name clash becomes `Track (2).mp3`.
- Every move is logged to `logs/moves-<date>.csv`. Moving files breaks Rekordbox's link to them, so use the log to relocate tracks in Rekordbox.
- A WAV is converted to AIFF next to it, with its tags, because Rekordbox handles AIFF tags better. The WAV then goes to the Trash. A WAV is left as it is if an AIFF with the same name already exists.
- Analysis results are cached in `cache/`, keyed on the audio itself, so re-runs, renames and dry runs are cheap.

## Tests

```bash
uv pip install pytest && python -m pytest
```
