import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['GLOG_minloglevel'] = '3'
import json
import shutil
import numpy as np
import essentia
import essentia.standard as es
from mutagen import File
from multiprocessing import Pool
from utils import analyze_moods, tags_are_valid, write_audio_tags, download_with_progress

essentia.log.warningActive = False
essentia.log.infoActive = False

# --- CONFIGURATION ---
LIBRARY_PATH = '/Users/jacobhaynes/Library/CloudStorage/GoogleDrive-you@example.com/My Drive/Music to sort'
DESTINATION_PATH = '/Users/jacobhaynes/Library/CloudStorage/GoogleDrive-you@example.com/My Drive/Music'
MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')
NUM_WORKERS = 10
LOW_CONFIDENCE_THRESHOLD = 0.25

MODEL_URLS = {
    "embeddings_pb": "https://essentia.upf.edu/models/feature-extractors/discogs-effnet/discogs-effnet-bs64-1.pb",
    "genre_pb": "https://essentia.upf.edu/models/classification-heads/genre_discogs400/genre_discogs400-discogs-effnet-1.pb",
    "genre_json": "https://essentia.upf.edu/models/classification-heads/genre_discogs400/genre_discogs400-discogs-effnet-1.json",
    "mood_party_pb": "https://essentia.upf.edu/models/classification-heads/mood_party/mood_party-discogs-effnet-1.pb",
    "mood_aggressive_pb": "https://essentia.upf.edu/models/classification-heads/mood_aggressive/mood_aggressive-discogs-effnet-1.pb",
    "mood_relaxed_pb": "https://essentia.upf.edu/models/classification-heads/mood_relaxed/mood_relaxed-discogs-effnet-1.pb",
}

worker_models = {}


def init_worker():
    with open(os.path.join(MODELS_DIR, "genre_discogs400-discogs-effnet-1.json"), 'r') as f:
        metadata = json.load(f)
    worker_models['labels'] = metadata['classes']
    worker_models['loader'] = es.MonoLoader(sampleRate=16000)
    worker_models['extractor'] = es.MusicExtractor(lowlevelStats=['mean'], rhythmStats=['mean'])
    worker_models['embeddings'] = es.TensorflowPredictEffnetDiscogs(
        graphFilename=os.path.join(MODELS_DIR, "discogs-effnet-bs64-1.pb"), output="PartitionedCall:1")
    worker_models['genre'] = es.TensorflowPredict2D(
        graphFilename=os.path.join(MODELS_DIR, "genre_discogs400-discogs-effnet-1.pb"),
        input="serving_default_model_Placeholder", output="PartitionedCall:0")
    worker_models['mood_party'] = es.TensorflowPredict2D(
        graphFilename=os.path.join(MODELS_DIR, "mood_party-discogs-effnet-1.pb"),
        output="model/Softmax")
    worker_models['mood_aggressive'] = es.TensorflowPredict2D(
        graphFilename=os.path.join(MODELS_DIR, "mood_aggressive-discogs-effnet-1.pb"),
        output="model/Softmax")
    worker_models['mood_relaxed'] = es.TensorflowPredict2D(
        graphFilename=os.path.join(MODELS_DIR, "mood_relaxed-discogs-effnet-1.pb"),
        output="model/Softmax")


def analyze_track(file_path):
    filename = os.path.basename(file_path)
    try:
        existing = File(file_path)
        if tags_are_valid(existing):
            return {"filename": filename, "status": "skipped"}

        worker_models['loader'].configure(filename=file_path, sampleRate=16000)
        audio = worker_models['loader']()

        features, _ = worker_models['extractor'](file_path)
        energy = features['rhythm.beats_loudness.mean']

        # Shared EffNet embeddings — reused for genre and all three mood heads
        activations = worker_models['embeddings'](audio)

        # Genre
        genre_preds = np.mean(worker_models['genre'](activations), axis=0)
        genre_confidence = float(np.max(genre_preds))
        top_genre = worker_models['labels'][int(np.argmax(genre_preds))]
        if "---" in top_genre:
            top_genre = top_genre.split("---")[-1]

        party, aggressive, relaxed, vibe = analyze_moods(worker_models, activations)

        current_file_path = write_audio_tags(file_path, top_genre, energy, vibe, party)

        return {
            "original_path": current_file_path,
            "filename": os.path.basename(current_file_path),
            "genre": top_genre,
            "genre_confidence": genre_confidence,
            "status": "success",
        }
    except Exception as e:
        return {"filename": filename, "status": "error", "error": str(e)}


def ensure_models_exist():
    os.makedirs(MODELS_DIR, exist_ok=True)
    for url in MODEL_URLS.values():
        filepath = os.path.join(MODELS_DIR, url.split('/')[-1])
        if not os.path.exists(filepath):
            print(f"Downloading {os.path.basename(filepath)}...")
            download_with_progress(url, filepath)


def sanitize_folder_name(name):
    clean = name.split('---')[-1]
    return "".join([c for c in clean if c.isalnum() or c in (' ', '-', '_')]).strip()


if __name__ == "__main__":
    ensure_models_exist()

    print("📋 Scanning library...")
    all_tracks = [
        os.path.join(root, f)
        for root, _, files in os.walk(LIBRARY_PATH)
        for f in files
        if not f.startswith('.') and f.lower().endswith(('.mp3', '.wav', '.aiff', '.aif'))
    ]

    total = len(all_tracks)
    if total == 0:
        print("No tracks found. Check your LIBRARY_PATH.")
        exit(0)

    print(f"🚀 Found {total} tracks. Parallelizing across {NUM_WORKERS} cores...")

    move_queue = []
    low_confidence = []
    skipped = 0
    with Pool(processes=NUM_WORKERS, initializer=init_worker) as pool:
        for i, res in enumerate(pool.imap_unordered(analyze_track, all_tracks), 1):
            if res['status'] == "success":
                print(f"[{i / total * 100:.1f}%] ({i}/{total}) ✅ {res['genre']} | {res['filename']}")
                move_queue.append(res)
                if res['genre_confidence'] < LOW_CONFIDENCE_THRESHOLD:
                    low_confidence.append(res)
            elif res['status'] == "skipped":
                skipped += 1
                print(f"[{i / total * 100:.1f}%] ({i}/{total}) ⏭️  Already tagged: {res['filename']}")
            else:
                print(f"[{i / total * 100:.1f}%] ({i}/{total}) ❌ Failed: {res['filename']} - {res['error']}")

    if skipped:
        print(f"\n⏭️  Skipped {skipped} already-tagged tracks.")

    if low_confidence:
        print(f"\n⚠️  {len(low_confidence)} track(s) had low-confidence genre predictions — worth a manual check:")
        for item in low_confidence:
            print(f"   {item['genre']} ({item['genre_confidence']:.2f}) | {item['filename']}")

    if move_queue:
        choice = input(f"\nAnalysis complete. Move {len(move_queue)} files? (y/n): ")
        if choice.lower() == 'y':
            moved = failed = 0
            for item in move_queue:
                try:
                    target_dir = os.path.join(DESTINATION_PATH, sanitize_folder_name(item['genre']))
                    os.makedirs(target_dir, exist_ok=True)
                    shutil.move(item['original_path'], os.path.join(target_dir, item['filename']))
                    moved += 1
                except Exception as e:
                    failed += 1
                    print(f"❌ Move failed: {item['filename']} — {e}")
            print(f"\n✅ Moved: {moved} | Failed: {failed}")
