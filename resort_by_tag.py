"""
Re-sorts an already-tagged library by whatever's currently in each track's
TCON (genre) tag — no audio analysis, no AI re-classification. Use this after
manually correcting genres in Rekordbox, to move files into folders that match
what you actually set, without re-running the classifier.
"""
import os
import shutil
from utils import read_genre_tag, sanitize_folder_name

LIBRARY_PATH = '/Users/jacobhaynes/Library/CloudStorage/GoogleDrive-you@example.com/My Drive/Music'
MUSIC_EXTENSIONS = ('.mp3', '.aiff', '.aif', '.wav')


if __name__ == "__main__":
    print("🔍 Scanning library for genre/folder mismatches...")
    files = [
        os.path.join(r, f)
        for r, _, fs in os.walk(LIBRARY_PATH)
        for f in fs
        if not f.startswith('.') and f.lower().endswith(MUSIC_EXTENSIONS)
    ]

    total = len(files)
    if total == 0:
        print("No tracks found. Check your LIBRARY_PATH.")
        exit(0)

    move_queue = []
    no_tag = []
    for file_path in files:
        genre = read_genre_tag(file_path)
        if not genre:
            no_tag.append(os.path.basename(file_path))
            continue

        current_folder = os.path.basename(os.path.dirname(file_path))
        target_folder = sanitize_folder_name(genre)

        if current_folder != target_folder:
            move_queue.append({
                "path": file_path,
                "filename": os.path.basename(file_path),
                "from": current_folder,
                "to": target_folder,
            })

    print(f"📋 Checked {total} tracks.")

    if no_tag:
        print(f"\n⚠️  {len(no_tag)} track(s) have no genre tag — skipped:")
        for name in no_tag:
            print(f"   {name}")

    if not move_queue:
        print("\n✅ Everything's already in the right folder.")
        exit(0)

    print(f"\n📦 {len(move_queue)} track(s) don't match their genre tag:")
    for item in move_queue:
        print(f"   {item['filename']}: {item['from']} → {item['to']}")

    choice = input(f"\nMove {len(move_queue)} file(s) to match their genre tags? (y/n): ")
    if choice.lower() == 'y':
        moved = failed = 0
        for item in move_queue:
            try:
                target_dir = os.path.join(LIBRARY_PATH, item['to'])
                os.makedirs(target_dir, exist_ok=True)
                shutil.move(item['path'], os.path.join(target_dir, item['filename']))
                moved += 1
            except Exception as e:
                failed += 1
                print(f"❌ Move failed: {item['filename']} — {e}")
        print(f"\n✅ Moved: {moved} | Failed: {failed}")
