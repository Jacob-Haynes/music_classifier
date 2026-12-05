"""Audio analysis: model download, per-worker model loading, and genre / mood / energy inference."""
import hashlib
import json
import os
import urllib.request

# Set before TensorFlow loads. One TF thread per worker process: the pool already uses every
# core, and letting each worker's TF spin up its own thread pool on top just oversubscribes.
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('GLOG_minloglevel', '3')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '1')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '1')

import numpy as np  # noqa: E402

MODELS_URL = "https://essentia.upf.edu/models/"
MOODS = ("party", "aggressive", "relaxed")
MODEL_FILES = {
    "discogs-effnet-bs64-1.pb": "feature-extractors/discogs-effnet/",
    "genre_discogs400-discogs-effnet-1.pb": "classification-heads/genre_discogs400/",
    "genre_discogs400-discogs-effnet-1.json": "classification-heads/genre_discogs400/",
    **{f"mood_{m}-discogs-effnet-1.{ext}": f"classification-heads/mood_{m}/"
       for m in MOODS for ext in ("pb", "json")},
}
# Bump when the models or the way scores are computed change, so stale cached results are ignored.
CACHE_VERSION = "1"


def get_vibe(party, aggressive, relaxed):
    if party > 0.6 and aggressive > 0.5:
        return "PEAK"
    elif aggressive > 0.5:
        return "HARD"
    elif party > 0.6:
        return "FLOOR"
    elif relaxed > 0.5 and party > 0.3:
        return "HYPNOTIC"
    elif relaxed > 0.5:
        return "LATE"
    else:
        return "DRIVE"


def energy_score(party, aggressive, relaxed):
    """1-10 energy from the three mood probabilities (each 0-1)."""
    raw = (party + aggressive + (1 - relaxed)) / 3
    return int(min(10, max(1, round(1 + 9 * raw))))


def ensure_models(models_dir):
    os.makedirs(models_dir, exist_ok=True)
    for name, folder in MODEL_FILES.items():
        path = os.path.join(models_dir, name)
        if not os.path.exists(path):
            print(f"Downloading {name}...")
            _download(MODELS_URL + folder + name, path)


def _download(url, path):
    """Downloads to a temp path, then renames on success so a broken download never looks complete."""
    name = os.path.basename(path)
    tmp = path + '.tmp'

    def progress(blocks, block_size, total):
        if total > 0:
            print(f"\r  {name}: {min(blocks * block_size, total) / 1e6:.1f} / {total / 1e6:.1f} MB",
                  end='', flush=True)

    try:
        urllib.request.urlretrieve(url, tmp, progress)
        print()
        os.replace(tmp, path)
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise RuntimeError(f"Failed to download {name}: {e}") from e


_worker = {}


def init_worker(models_dir, cache_dir, electronic_only=True):
    import essentia
    import essentia.standard as es
    essentia.log.warningActive = False
    essentia.log.infoActive = False

    def model(name):
        return os.path.join(models_dir, name)

    with open(model("genre_discogs400-discogs-effnet-1.json")) as f:
        _worker['labels'] = json.load(f)['classes']
    # Which of the 400 Discogs styles a track may be filed under. electronic_only keeps the
    # 106 "Electronic---" styles, so EDM never lands in e.g. "Funk / Soul---Disco".
    _worker['allowed'] = np.array([not electronic_only or label.startswith("Electronic---")
                                   for label in _worker['labels']])
    _worker['cache_dir'] = cache_dir
    _worker['loader'] = es.MonoLoader(sampleRate=16000)
    _worker['embeddings'] = es.TensorflowPredictEffnetDiscogs(
        graphFilename=model("discogs-effnet-bs64-1.pb"), output="PartitionedCall:1")
    _worker['genre'] = es.TensorflowPredict2D(
        graphFilename=model("genre_discogs400-discogs-effnet-1.pb"),
        input="serving_default_model_Placeholder", output="PartitionedCall:0")
    for m in MOODS:
        # Class order differs between heads (mood_aggressive is [aggressive, not_aggressive],
        # the others [non_X, X]), so look the positive class up by name.
        with open(model(f"mood_{m}-discogs-effnet-1.json")) as f:
            index = json.load(f)['classes'].index(m)
        head = es.TensorflowPredict2D(graphFilename=model(f"mood_{m}-discogs-effnet-1.pb"),
                                      output="model/Softmax")
        _worker[m] = (head, index)


def analyze(file_path):
    """Returns genre, confidence, mood scores, vibe and energy for one track. Writes nothing to the track."""
    loader = _worker['loader']
    loader.configure(filename=file_path, sampleRate=16000)
    audio = loader()

    # Cache keyed on the decoded audio, so re-tagging, renaming or moving a track still hits.
    key = hashlib.sha1(CACHE_VERSION.encode() + audio.tobytes()).hexdigest()
    scores = _cache_load(key)
    if scores is None:
        activations = _worker['embeddings'](audio)
        if len(activations) == 0:
            raise ValueError("too short to analyse (the models need a few seconds of audio)")
        scores = {
            'genre': np.mean(_worker['genre'](activations), axis=0),
            'embedding': np.mean(activations, axis=0),
        }
        for m in MOODS:
            head, index = _worker[m]
            scores[m] = float(np.mean(head(activations), axis=0)[index])
        _cache_save(key, scores)

    preds = np.where(_worker['allowed'], scores['genre'], -np.inf)
    best = int(np.argmax(preds))
    party, aggressive, relaxed = (float(scores[m]) for m in MOODS)
    return {
        "genre": _worker['labels'][best].split('---')[-1],
        "confidence": float(preds[best]),
        "party": party,
        "aggressive": aggressive,
        "relaxed": relaxed,
        "vibe": get_vibe(party, aggressive, relaxed),
        "energy": energy_score(party, aggressive, relaxed),
    }


def _cache_path(key):
    return os.path.join(_worker['cache_dir'], key[:2], key + '.npz')


def _cache_load(key):
    path = _cache_path(key)
    if not os.path.exists(path):
        return None
    try:
        with np.load(path) as data:
            return {k: data[k] for k in data.files}
    except Exception:
        return None  # unreadable cache entry: recompute


def _cache_save(key, scores):
    path = _cache_path(key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        np.savez(f, **scores)
    os.replace(tmp, path)
