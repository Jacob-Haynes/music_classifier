import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['GLOG_minloglevel'] = '3'
import sys
import essentia
import essentia.standard as es
from multiprocessing import Pool
from utils import analyze_moods, write_audio_tags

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


def patch_tags(file_path):
    try:
        worker_models['loader'].configure(filename=file_path, sampleRate=16000)
        audio = worker_models['loader']()

        features, _ = worker_models['extractor'](file_path)
        energy = features['rhythm.beats_loudness.mean']
        current_genre = os.path.basename(os.path.dirname(file_path))

        activations = worker_models['embeddings'](audio)
        party, aggressive, relaxed, vibe = analyze_moods(worker_models, activations)

        current_file_path = write_audio_tags(file_path, current_genre, energy, vibe, party)

        return {
            "filename": os.path.basename(current_file_path),
            "status": "success",
            "genre": current_genre,
            "energy": energy,
            "vibe": vibe,
            "party": party,
        }
    except Exception as e:
        return {"filename": os.path.basename(file_path), "status": "error", "error": str(e)}


if __name__ == "__main__":
    missing = [m for m in REQUIRED_MODELS if not os.path.exists(os.path.join(MODELS_DIR, m))]
    if missing:
        print(f"❌ Missing models: {', '.join(missing)}")
        print("Run dj_organiser.py once to download all required models.")
        sys.exit(1)

    print("🔍 Scanning library...")
    files_to_patch = [
        os.path.join(r, f)
        for r, _, fs in os.walk(LIBRARY_PATH)
        for f in fs
        if not f.startswith('.') and f.lower().endswith(MUSIC_EXTENSIONS)
    ]

    total = len(files_to_patch)
    if total == 0:
        print("No tracks found. Check your LIBRARY_PATH.")
        exit(0)

    print(f"🚀 Found {total} tracks. Tagging with mood-based vibes...")

    with Pool(processes=NUM_WORKERS, initializer=init_worker) as pool:
        for i, res in enumerate(pool.imap_unordered(patch_tags, files_to_patch), 1):
            percent = (i / total) * 100
            if res['status'] == "success":
                print(f"[{percent:.1f}%] ({i}/{total}) ✅ {res['genre']} | {res['vibe']} | E: {res['energy']:.2f} | {res['filename']}")
            else:
                print(f"[{percent:.1f}%] ({i}/{total}) ❌ Failed: {res['filename']}")

    print("\n🎉 Patching complete. Run 'Reload Tags' in Rekordbox!")
