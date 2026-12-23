"""Collect labelled X-rays from one or more dataset folders, remove duplicates, split, cache.

Supported layouts (labels come from folder names anywhere in the path):
  * Kaggle "Chest X-Ray Images (Pneumonia)" (Kermany / Mooney):
        chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}/*.jpeg
  * Kaggle "COVID-19 Radiography Database":
        COVID-19_Radiography_Dataset/{Normal,Viral Pneumonia}/images/*.png
    (COVID and Lung_Opacity folders are ignored: this is a normal-vs-pneumonia model.)
  * Anything else with NORMAL / PNEUMONIA style folder names.

Splitting rules
  * Images under a folder called "test" stay in the test set (keeps results comparable with
    the official Kaggle test split).
  * Everything else is split by patient (person123_... -> patient "person123") so the same
    patient never appears in both train and validation/test.
  * Duplicate images (same perceptual hash, e.g. the COVID database re-uses Kermany images,
    and the Kaggle download contains a nested copy of itself) are kept once. If any copy is
    in the test set, the image is test-only, so nothing leaks from train into test.
"""
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from .preprocess import ALLOWED_EXT, dhash, preprocess

NORMAL_NAMES = {"normal"}
PNEUMONIA_NAMES = {"pneumonia", "viral pneumonia", "bacterial pneumonia", "virus", "bacteria"}
SKIP_DIRS = {"masks", "__macosx"}


def label_from_path(path):
    parts = [p.lower() for p in os.path.normpath(path).split(os.sep)]
    if any(p in SKIP_DIRS for p in parts):
        return None
    for p in reversed(parts[:-1]):
        if p in NORMAL_NAMES:
            return 0
        if p in PNEUMONIA_NAMES:
            return 1
    return None


def patient_id(path):
    name = os.path.basename(path)
    m = re.match(r"(person\d+)_", name, re.I)
    if m:
        return m.group(1).lower()
    m = re.search(r"(NORMAL2-)?(IM-\d+)-", name, re.I)
    if m:
        return ((m.group(1) or "") + m.group(2)).upper()
    return os.path.splitext(name)[0]


def scan(roots):
    """Return list of dicts: path, label, source, in_test_dir."""
    items = []
    for root in roots:
        source = os.path.basename(os.path.normpath(root))
        for d, _, files in os.walk(root):
            for f in files:
                if f.startswith("._") or os.path.splitext(f)[1].lower() not in ALLOWED_EXT:
                    continue
                p = os.path.join(d, f)
                y = label_from_path(os.path.relpath(p, root))
                if y is None:
                    continue
                rel_parts = [x.lower() for x in os.path.relpath(p, root).split(os.sep)]
                items.append({"path": p, "label": y, "source": source,
                              "in_test_dir": "test" in rel_parts})
    return items


def _hash(p):
    try:
        return dhash(p)
    except Exception:
        return None


def _popcount(x):
    if hasattr(np, "bitwise_count"):  # NumPy >= 2.0
        return np.bitwise_count(x)
    return np.unpackbits(x.view(np.uint8), axis=-1).reshape(*x.shape, 64).sum(-1)


def _near_duplicate_groups(hashes, max_dist):
    """Group images whose 256-bit hashes differ in <= max_dist bits (union-find).

    Resized / re-encoded copies differ by a few bits; different X-rays by ~40+."""
    n = len(hashes)
    words = np.array([[(h >> (64 * k)) & (2**64 - 1) for k in range(4)] for h in hashes],
                     dtype=np.uint64)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    block = 256
    for s in range(0, n, block):
        x = words[s:s + block, None, :] ^ words[None, :, :]
        dist = _popcount(x).sum(-1)
        for bi, j in zip(*np.nonzero(dist <= max_dist)):
            i = s + bi
            if i < j:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def dedupe(items, workers=None, max_dist=16):
    with ProcessPoolExecutor(workers) as ex:
        hashes = list(ex.map(_hash, [it["path"] for it in items], chunksize=64))
    items = [it for it, h in zip(items, hashes) if h is not None]
    hashes = [h for h in hashes if h is not None]
    kept, n_conflict = [], 0
    for idx in _near_duplicate_groups(hashes, max_dist):
        copies = [items[i] for i in idx]
        labels = {c["label"] for c in copies}
        if len(labels) > 1:  # same image with two different labels: drop it
            n_conflict += 1
            continue
        best = next((c for c in copies if c["in_test_dir"]), copies[0])
        best = dict(best, n_copies=len(copies))
        kept.append(best)
    kept.sort(key=lambda c: c["path"])
    return kept, {"scanned": len(items), "unique": len(kept),
                  "duplicates_removed": len(items) - len(kept) - n_conflict,
                  "label_conflicts_dropped": n_conflict}


def split(items, val_frac=0.15, test_frac=0.15, seed=42):
    """Assign 'train' / 'val' / 'test' to each item (patient-level, see module docstring)."""
    test = [it for it in items if it["in_test_dir"]]
    rest = [it for it in items if not it["in_test_dir"]]
    sources_with_test = {it["source"] for it in test}

    # Sources with no official test folder get their own patient-level test split.
    extra_test_pool = [it for it in rest if it["source"] not in sources_with_test]
    rest = [it for it in rest if it["source"] in sources_with_test]
    if extra_test_pool:
        g = [patient_id(it["path"]) for it in extra_test_pool]
        tr, te = next(GroupShuffleSplit(1, test_size=test_frac, random_state=seed)
                      .split(extra_test_pool, groups=g))
        test += [extra_test_pool[i] for i in te]
        rest += [extra_test_pool[i] for i in tr]

    g = [patient_id(it["path"]) for it in rest]
    tr, va = next(GroupShuffleSplit(1, test_size=val_frac, random_state=seed).split(rest, groups=g))
    for i in tr:
        rest[i]["split"] = "train"
    for i in va:
        rest[i]["split"] = "val"
    for it in test:
        it["split"] = "test"
    return rest + test


def _prep(args):
    path, size = args
    return preprocess(path, size)


def build_cache(roots, size, cache_dir, workers=None, seed=42):
    """Scan, dedupe, split and preprocess everything once into .npy files in cache_dir."""
    os.makedirs(cache_dir, exist_ok=True)
    manifest_path = os.path.join(cache_dir, "manifest.json")
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            m = json.load(f)
        if m.get("size") == size and sorted(m.get("roots", [])) == sorted(roots):
            print(f"Using cached data in {cache_dir}")
            return m

    items = scan(roots)
    if not items:
        raise SystemExit(f"No labelled images found under {roots}")
    items, stats = dedupe(items, workers)
    items = split(items, seed=seed)

    manifest = {"size": size, "roots": roots, "dedupe": stats, "splits": {}}
    for s in ("train", "val", "test"):
        sub = [it for it in items if it["split"] == s]
        with ProcessPoolExecutor(workers) as ex:
            X = np.stack(list(ex.map(_prep, [(it["path"], size) for it in sub], chunksize=32)))
        y = np.array([it["label"] for it in sub], dtype=np.uint8)
        np.save(os.path.join(cache_dir, f"{s}_X.npy"), X)
        np.save(os.path.join(cache_dir, f"{s}_y.npy"), y)
        with open(os.path.join(cache_dir, f"{s}_files.json"), "w") as f:
            json.dump([{"path": it["path"], "source": it["source"]} for it in sub], f)
        manifest["splits"][s] = {
            "n": len(sub), "normal": int((y == 0).sum()), "pneumonia": int((y == 1).sum()),
            "by_source": {src: sum(1 for it in sub if it["source"] == src)
                          for src in sorted({it["source"] for it in sub})},
        }
        print(f"{s:5s}: {manifest['splits'][s]}")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print("Dedupe:", stats)
    return manifest


def load_split(cache_dir, split_name):
    X = np.load(os.path.join(cache_dir, f"{split_name}_X.npy"))
    y = np.load(os.path.join(cache_dir, f"{split_name}_y.npy"))
    with open(os.path.join(cache_dir, f"{split_name}_files.json")) as f:
        files = json.load(f)
    return X, y, files
