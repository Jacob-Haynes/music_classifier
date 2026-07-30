import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['GLOG_minloglevel'] = '3'
import sys
import essentia
import essentia.standard as es
from mutagen import File
from multiprocessing import Pool
from utils import analyze_moods, tags_are_valid, write_audio_tags

essentia.log.warningActive = False
essentia.log.infoActive = False

LIBRARY_PATH = '/Users/jacobhaynes/Library/CloudStorage/GoogleDrive-you@example.com/My Drive/Music'
MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')
NUM_WORKERS = 10
MUSIC_EXTENSIONS = ('.mp3', '.aiff', '.aif', '.wav')

REQUIRED_MODELS = [
    "discogs-effnet-bs64-1.pb",
    "mood_party-discogs-effnet-1.pb",
    "mood_aggressive-discogs-effnet-1.pb",
    "mood_relaxed-discogs-effnet-1.pb",
]

worker_models = {}


def init_worker():
    essentia.log.warningActive = False
    essentia.log.infoActive = False
    worker_models['loader'] = es.MonoLoader(sampleRate=16000)
    worker_models['extractor'] = es.MusicExtractor(lowlevelStats=['mean'], rhythmStats=['mean'])
    worker_models['embeddings'] = es.TensorflowPredictEffnetDiscogs(
        graphFilename=os.path.join(MODELS_DIR, "discogs-effnet-bs64-1.pb"), output="PartitionedCall:1")
    worker_models['mood_party'] = es.TensorflowPredict2D(
        graphFilename=os.path.join(MODELS_DIR, "mood_party-discogs-effnet-1.pb"),
        output="model/Softmax")
    worker_models['mood_aggressive'] = es.TensorflowPredict2D(
        graphFilename=os.path.join(MODELS_DIR, "mood_aggressive-discogs-effnet-1.pb"),
        output="model/Softmax")
    worker_models['mood_relaxed'] = es.TensorflowPredict2D(
        graphFilename=os.path.join(MODELS_DIR, "mood_relaxed-discogs-effnet-1.pb"),
        output="model/Softmax")


def repair_track(file_path):
    try:
        audio = File(file_path)
        if tags_are_valid(audio):
            return {"filename": os.path.basename(file_path), "status": "skipped"}

        worker_models['loader'].configure(filename=file_path, sampleRate=16000)
        audio_data = worker_models['loader']()

        features, _ = worker_models['extractor'](file_path)
        energy = features['rhythm.beats_loudness.mean']
        current_genre = os.path.basename(os.path.dirname(file_path))

        activations = worker_models['embeddings'](audio_data)
        party, aggressive, relaxed, vibe = analyze_moods(worker_models, activations)

        write_audio_tags(file_path, current_genre, energy, vibe, party)

        return {"filename": os.path.basename(file_path), "status": "repaired", "vibe": vibe, "energy": energy}
    except Exception as e:
        return {"filename": os.path.basename(file_path), "status": "error", "error": str(e)}


if __name__ == "__main__":
    missing = [m for m in REQUIRED_MODELS if not os.path.exists(os.path.join(MODELS_DIR, m))]
    if missing:
        print(f"❌ Missing models: {', '.join(missing)}")
        print("Run dj_organiser.py once to download all required models.")
        sys.exit(1)

    print("🔍 Scanning library for tracks with malformed tags...")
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

    print(f"📋 Found {total} tracks. Checking tags...")

    repaired = skipped = errors = 0
    with Pool(processes=NUM_WORKERS, initializer=init_worker) as pool:
        for i, res in enumerate(pool.imap_unordered(repair_track, files), 1):
            percent = (i / total) * 100
            if res['status'] == "repaired":
                repaired += 1
                print(f"[{percent:.1f}%] ({i}/{total}) 🔧 {res['vibe']} | E: {res['energy']:.2f} | {res['filename']}")
            elif res['status'] == "skipped":
                skipped += 1
            else:
                errors += 1
                print(f"[{percent:.1f}%] ({i}/{total}) ❌ {res['filename']} — {res['error']}")

    print(f"\n✅ Done. Repaired: {repaired} | Already correct: {skipped} | Errors: {errors}")
    if repaired:
        print("Run 'Reload Tags' in Rekordbox to pick up the changes.")
