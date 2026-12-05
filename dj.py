"""Analyse, tag and sort a DJ library by genre, energy and vibe.

commands:
  organise   analyse new tracks in the inbox, tag them, then move them into genre folders
  tag        re-analyse every track in the library and rewrite its energy and vibe tags
  repair     like tag, but only for tracks missing this tool's tags (--legacy: also old-format energy)
  resort     move tracks whose genre tag no longer matches their folder (no analysis)

Add --dry-run to any command to see what it would do without changing anything.
"""
import argparse
import os
import tomllib
from collections import Counter
from multiprocessing import Pool

import analysis
import library
import tags

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(HERE, 'models')
CACHE_DIR = os.path.join(HERE, 'cache')
LOG_DIR = os.path.join(HERE, 'logs')


def load_config(args):
    path = args.config or os.path.join(HERE, 'config.toml')
    if not os.path.exists(path):
        raise SystemExit("❌ No config.toml found. Copy config.example.toml to config.toml and set your folders.")
    with open(path, 'rb') as f:
        cfg = tomllib.load(f)
    for key in ('inbox', 'library'):
        if cfg.get(key):
            cfg[key] = os.path.expanduser(cfg[key])
    cfg.setdefault('workers', os.cpu_count() or 4)
    cfg.setdefault('low_confidence', 0.25)
    cfg.setdefault('electronic_only', True)
    if args.workers:
        cfg['workers'] = args.workers
    return cfg


def require(cfg, *keys):
    for key in keys:
        if not cfg.get(key):
            raise SystemExit(f"❌ Set `{key}` in config.toml")


# --- Worker jobs (run in the process pool) ---

def _write(path, result, genre, dry_run):
    """Writes tags, converting a WAV to AIFF first. Returns (final_path, warning)."""
    if dry_run:
        return path, None
    target, warning = path, None
    if path.lower().endswith('.wav'):
        aif, reason = library.convert_wav_to_aiff(path)
        if aif:
            target = aif
        else:
            warning = f"kept as WAV: {reason}"
    try:
        tags.write_tags(target, result['energy'], result['vibe'], result['party'], genre=genre)
    except Exception:
        if target != path:
            os.remove(target)  # the AIFF we just made; the WAV is untouched
        raise
    if target != path:
        error = library.trash(path)
        if error:
            warning = f"converted to AIFF, but couldn't move the WAV to the Trash: {error}"
    return target, warning


def _error(path, step, e):
    """Error result naming the step that failed, e.g. 'reading the file failed — TimeoutError: ...'."""
    return {"status": "error", "path": path, "error": f"{step} failed — {type(e).__name__}: {e}"}


def job_organise(task):
    path, dry_run = task
    step = "reading the file"
    try:
        audio = tags.load(path)
        if tags.tags_are_valid(audio):
            return {"status": "skipped", "path": path, "genre": tags.read_genre(audio)}
        step = "analysing the audio"
        result = analysis.analyze(path)
        step = "writing tags"
        final, warning = _write(path, result, result['genre'], dry_run)
        return {**result, "status": "tagged", "path": final, "warning": warning}
    except Exception as e:
        return _error(path, step, e)


def job_retag(task):
    path, root, dry_run, only_invalid, legacy, genre_from_folder = task
    step = "reading the file"
    try:
        audio = tags.load(path)
        if only_invalid and tags.tags_are_valid(audio) and not (legacy and tags.has_legacy_energy(audio)):
            return {"status": "skipped", "path": path}
        step = "analysing the audio"
        result = analysis.analyze(path)
        # By default an existing genre is never overwritten: it may be a manual Rekordbox correction.
        # --genre-from-folder trusts the folder instead, for tracks fixed by moving them.
        existing = None if genre_from_folder else tags.read_genre(audio)
        genre = None if existing else library.genre_folder(path, root)
        step = "writing tags"
        final, warning = _write(path, result, genre, dry_run)
        return {**result, "status": "tagged", "path": final, "warning": warning,
                "genre": existing or genre or "(no genre)"}
    except Exception as e:
        return _error(path, step, e)


def run_pool(job, tasks, cfg):
    workers = max(1, min(cfg['workers'], len(tasks)))
    print(f"🚀 Found {len(tasks)} tracks. Analysing with {workers} workers...")
    init_args = (MODELS_DIR, CACHE_DIR, cfg['electronic_only'])
    with Pool(workers, initializer=analysis.init_worker, initargs=init_args) as pool:
        for i, res in enumerate(pool.imap_unordered(job, tasks), 1):
            prefix = f"[{i / len(tasks) * 100:.1f}%] ({i}/{len(tasks)})"
            name = os.path.basename(res['path'])
            if res['status'] == 'tagged':
                print(f"{prefix} ✅ {res['genre']} | {res['vibe']} | E: {res['energy']} | {name}")
                if res['warning']:
                    print(f"   ⚠️  {res['warning']}")
            elif res['status'] == 'error':
                print(f"{prefix} ❌ {name} — {res['error']}")
            yield prefix, res


def move_files(planned, root, dry_run):
    """planned: list of (path, folder, description). Lists them, asks, then moves without overwriting."""
    if not planned:
        return
    print(f"\n📦 {len(planned)} file(s) to move:")
    for path, folder, description in planned:
        print(f"   {os.path.basename(path)}: {description}")
    if dry_run:
        print("\n🔎 Dry run: nothing was changed.")
        return
    if input(f"\nMove {len(planned)} file(s)? (y/n): ").strip().lower() != 'y':
        return
    log = library.MoveLog(LOG_DIR)
    moved = failed = 0
    for path, folder, _ in planned:
        try:
            library.safe_move(path, os.path.join(root, folder), log)
            moved += 1
        except Exception as e:
            failed += 1
            print(f"❌ Move failed: {os.path.basename(path)} — {e}")
    log.close()
    print(f"\n✅ Moved: {moved} | Failed: {failed}")
    if log.path:
        print(f"📝 Move log: {log.path}")


def plan_move(path, genre, description=None):
    folder = library.sanitize_folder_name(genre)
    if not folder:
        print(f"⚠️  {os.path.basename(path)}: genre '{genre}' makes no usable folder name — left in place")
        return None
    return path, folder, description or f"→ {folder}/"


# --- Commands ---

def cmd_organise(args, cfg):
    require(cfg, 'inbox', 'library')
    analysis.ensure_models(MODELS_DIR)
    tracks = library.scan(cfg['inbox'])
    if not tracks:
        print("No tracks found in the inbox.")
        return

    planned, low_confidence, counts = [], [], Counter()
    for prefix, res in run_pool(job_organise, [(p, args.dry_run) for p in tracks], cfg):
        counts[res['status']] += 1
        if res['status'] == 'tagged':
            planned.append(plan_move(res['path'], res['genre']))
            if res['confidence'] < cfg['low_confidence']:
                low_confidence.append(res)
        elif res['status'] == 'skipped':
            name = os.path.basename(res['path'])
            if res['genre']:
                print(f"{prefix} ⏭️  Already tagged: {name}")
                planned.append(plan_move(res['path'], res['genre']))
            else:
                print(f"{prefix} ⏭️  Already tagged but has no genre — left in place: {name}")

    print(f"\nTagged: {counts['tagged']} | Already tagged: {counts['skipped']} | Errors: {counts['error']}")
    if low_confidence:
        print(f"\n⚠️  {len(low_confidence)} low-confidence genre prediction(s), worth a manual check:")
        for res in low_confidence:
            print(f"   {res['genre']} ({res['confidence']:.2f}) | {os.path.basename(res['path'])}")
    move_files([p for p in planned if p], cfg['library'], args.dry_run)


def cmd_retag(args, cfg, only_invalid):
    require(cfg, 'library')
    analysis.ensure_models(MODELS_DIR)
    root = cfg['library']
    tracks = library.scan(root)
    if not tracks:
        print("No tracks found in the library.")
        return
    legacy = getattr(args, 'legacy', False)
    tasks = [(p, root, args.dry_run, only_invalid, legacy, args.genre_from_folder) for p in tracks]
    counts = Counter()
    for _, res in run_pool(job_retag, tasks, cfg):
        counts[res['status']] += 1
    print(f"\n✅ Tagged: {counts['tagged']} | Already correct: {counts['skipped']} | Errors: {counts['error']}")
    if args.dry_run:
        print("🔎 Dry run: nothing was changed.")
    elif counts['tagged']:
        print("Select the tracks in Rekordbox and choose 'Reload Tags' to pick up the changes.")


def cmd_resort(args, cfg):
    require(cfg, 'library')
    root = cfg['library']
    tracks = library.scan(root)
    planned, no_genre = [], []
    for path in tracks:
        try:
            genre = tags.read_genre(tags.load(path))
        except Exception:
            genre = None
        if not genre:
            no_genre.append(path)
            continue
        current = library.genre_folder(path, root)
        target = library.sanitize_folder_name(genre)
        if current and current.casefold() == target.casefold():
            continue  # already in the right folder (any subfolder of it counts)
        planned.append(plan_move(path, genre, f"{current or '(library root)'} → {target}"))

    print(f"📋 Checked {len(tracks)} tracks.")
    if no_genre:
        print(f"\n⚠️  {len(no_genre)} track(s) have no genre tag — left in place:")
        for path in no_genre:
            print(f"   {os.path.relpath(path, root)}")
    planned = [p for p in planned if p]
    if not planned:
        print("\n✅ Everything's already in the right folder.")
        return
    move_files(planned, root, args.dry_run)


def main(argv=None):
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--dry-run', action='store_true', help="show what would change, change nothing")
    common.add_argument('--config', help="config file (default: config.toml next to this script)")
    common.add_argument('--workers', type=int, help="parallel worker processes (default: CPU cores)")

    parser = argparse.ArgumentParser(
        description="Analyse, tag and sort a DJ library by genre, energy and vibe.",
        epilog="Add --dry-run to any command to see what it would do without changing anything.")
    sub = parser.add_subparsers(dest='command', required=True, metavar='command')
    sub.add_parser('organise', parents=[common], help="analyse, tag and file new tracks from the inbox")
    tag = sub.add_parser('tag', parents=[common], help="re-analyse and re-tag the whole library")
    repair = sub.add_parser('repair', parents=[common], help="re-tag only tracks missing this tool's tags")
    repair.add_argument('--legacy', action='store_true',
                        help="also re-tag tracks whose energy is in the old 'E: 0.12' format")
    for retag in (tag, repair):
        retag.add_argument('--genre-from-folder', action='store_true',
                           help="set genre to the track's genre folder, even if it already has one")
    sub.add_parser('resort', parents=[common], help="move tracks to the folder matching their genre tag")

    args = parser.parse_args(argv)
    cfg = load_config(args)
    commands = {
        'organise': cmd_organise,
        'tag': lambda a, c: cmd_retag(a, c, only_invalid=False),
        'repair': lambda a, c: cmd_retag(a, c, only_invalid=True),
        'resort': cmd_resort,
    }
    commands[args.command](args, cfg)


if __name__ == "__main__":
    main()
