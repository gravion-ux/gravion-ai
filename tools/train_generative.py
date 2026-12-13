#!/usr/bin/env python3
"""Train Gravion's tiny local generative models (image + music).

Small-first by design: both models train on CPU in minutes from
Gravion-owned synthetic data only — procedural scenes rendered by
the bundled image generator, and scale/chord melody patterns
composed by the rules below. No external dataset, no third-party
weights. Training uses numpy when available; the shipped inference
path (gravion_ai.generative) is pure standard library.

Shipped artifacts (quantized int8 matrices + float biases):
  data/gravion-canvas-weights.json  conditional latent decoder
  data/gravion-melody-weights.json  recurrent melody model

Parameter counts are counted from the stored artifacts, never
claimed from the training shapes.

Author: Priyanshu Kumar Thakur
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DATA = ROOT / "src" / "gravion_ai" / "data"
PALETTES = ["sunset", "ocean", "forest", "night",
            "desert", "neon", "snow", "meadow"]
IMG = 16                 # generated thumbnail edge (pixels)
LATENT = 16
DEC_HIDDEN = 128
VOCAB = 15               # rest, sustain, 13 diatonic degrees
EMB = 16
GRU_HIDDEN = 48


def _quantize(matrix):
    """float matrix -> (int8 rows, scale)."""
    peak = max(1e-8, max(abs(v) for row in matrix for v in row))
    scale = peak / 127.0
    rows = [[max(-127, min(127, round(v / scale))) for v in row]
            for row in matrix]
    return rows, round(scale, 8)


def _artifact(model_id, architecture, weights, meta):
    import hashlib

    from gravion_ai.core_model import _weights_sha256, count_parameters

    # The training data is generated deterministically from the meta
    # block + fixed seeds in this file, so its identity is the hash
    # of that recipe.
    recipe = json.dumps({"model_id": model_id, "meta": meta,
                         "seed": 20261213}, sort_keys=True)
    artifact = {
        "format": "gravion-generative-v1",
        "model_id": model_id,
        "architecture": architecture,
        "weights": weights,
        "meta": meta,
        "trained_from": {
            "source": "Gravion-owned synthetic data (tools/train_generative.py)",
            "dataset_sha256": hashlib.sha256(recipe.encode()).hexdigest(),
            "examples": meta.get("training_examples", 0),
        },
        "author": "Priyanshu Kumar Thakur",
    }
    artifact["parameter_count"] = count_parameters(artifact)
    artifact["weights_sha256"] = _weights_sha256(artifact)
    return artifact


# ---------------------------------------------------------------- image

def _image_dataset(np, per_palette=300):
    from gravion_ai.modules.image.generator import generate_image

    subjects = ["mountains", "valley", "pine forest", "lake shore",
                "dunes", "meadow hills", "coast cliffs", "snow peaks"]
    xs, cs = [], []
    for pi, palette in enumerate(PALETTES):
        for i in range(per_palette):
            prompt = f"{palette} {subjects[i % len(subjects)]}"
            img = generate_image(prompt, width=96, height=96,
                                 quality="draft", seed=1000 * pi + i)
            small = img.image.resize((IMG, IMG))
            xs.append(np.asarray(small, dtype=np.float32).reshape(-1) / 255.0)
            one = np.zeros(len(PALETTES), dtype=np.float32)
            one[pi] = 1.0
            cs.append(one)
    return np.stack(xs), np.stack(cs)


def train_image(np, epochs=140):
    rng = np.random.default_rng(20261213)
    x, c = _image_dataset(np)
    n, dim = x.shape
    cond = len(PALETTES)
    enc_h = 192

    def init(a, b):
        return (rng.standard_normal((a, b)) * math.sqrt(2.0 / a)).astype(np.float32)

    p = {
        "we1": init(dim + cond, enc_h), "be1": np.zeros(enc_h, np.float32),
        "wmu": init(enc_h, LATENT) * 0.1, "bmu": np.zeros(LATENT, np.float32),
        "wlv": init(enc_h, LATENT) * 0.1, "blv": np.zeros(LATENT, np.float32),
        "wd1": init(LATENT + cond, DEC_HIDDEN),
        "bd1": np.zeros(DEC_HIDDEN, np.float32),
        "wd2": init(DEC_HIDDEN, dim) * 0.5, "bd2": np.zeros(dim, np.float32),
    }
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(v) for k, v in p.items()}
    step = 0
    batch = 128
    for epoch in range(epochs):
        order = rng.permutation(n)
        total = 0.0
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb, cb = x[idx], c[idx]
            bs = len(idx)
            inp = np.concatenate([xb, cb], axis=1)
            h_pre = inp @ p["we1"] + p["be1"]
            h = np.maximum(h_pre, 0)
            mu = h @ p["wmu"] + p["bmu"]
            lv = np.clip(h @ p["wlv"] + p["blv"], -6, 2)
            eps = rng.standard_normal(mu.shape).astype(np.float32)
            z = mu + eps * np.exp(0.5 * lv)
            zin = np.concatenate([z, cb], axis=1)
            d_pre = zin @ p["wd1"] + p["bd1"]
            d = np.maximum(d_pre, 0)
            out = 1.0 / (1.0 + np.exp(-(d @ p["wd2"] + p["bd2"])))
            beta = min(1.0, epoch / 40.0) * 0.5
            recon = float(((out - xb) ** 2).mean())
            kl = float((-0.5 * (1 + lv - mu ** 2 - np.exp(lv))).mean())
            total += recon + beta * kl / dim

            dout = 2.0 * (out - xb) / (bs * dim) * out * (1 - out)
            g = {}
            g["wd2"] = d.T @ dout
            g["bd2"] = dout.sum(0)
            dd = (dout @ p["wd2"].T) * (d_pre > 0)
            g["wd1"] = zin.T @ dd
            g["bd1"] = dd.sum(0)
            dz = (dd @ p["wd1"].T)[:, :LATENT]
            dmu = dz + beta * mu / (bs * LATENT)
            dlv = dz * eps * 0.5 * np.exp(0.5 * lv) \
                + beta * 0.5 * (np.exp(lv) - 1) / (bs * LATENT)
            g["wmu"] = h.T @ dmu
            g["bmu"] = dmu.sum(0)
            g["wlv"] = h.T @ dlv
            g["blv"] = dlv.sum(0)
            dh = (dmu @ p["wmu"].T + dlv @ p["wlv"].T) * (h_pre > 0)
            g["we1"] = inp.T @ dh
            g["be1"] = dh.sum(0)

            step += 1
            lr = 2e-3 * (0.5 ** (epoch // 60))
            for k in p:
                m[k] = 0.9 * m[k] + 0.1 * g[k]
                v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
                mh = m[k] / (1 - 0.9 ** step)
                vh = v[k] / (1 - 0.999 ** step)
                p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
        if epoch % 20 == 0 or epoch == epochs - 1:
            print(f"image epoch {epoch} loss {total / (n / batch):.5f}")
    # Ship the decoder only: sampling needs no encoder.
    wd1, s1 = _quantize(p["wd1"].tolist())
    wd2, s2 = _quantize(p["wd2"].tolist())
    weights = {
        "decoder_in": wd1, "decoder_in_scale": s1,
        "decoder_in_bias": [round(float(v), 6) for v in p["bd1"]],
        "decoder_out": wd2, "decoder_out_scale": s2,
        "decoder_out_bias": [round(float(v), 6) for v in p["bd2"]],
    }
    meta = {"image_edge": IMG, "latent": LATENT, "hidden": DEC_HIDDEN,
            "palettes": PALETTES, "training_examples": int(n),
            "epochs": epochs}
    return _artifact("gravion-canvas",
                     "conditional latent decoder (tiny, CPU-trained)",
                     weights, meta)


# ---------------------------------------------------------------- music

# Diatonic degrees across two octaves (token = degree + 2).
_DEGREES = list(range(13))
# Chord roots (degree) for a I-V-vi-IV style loop in degree space.
_PROGRESSION = [0, 4, 5, 3]


def _melody(rng: random.Random, bars: int = 8) -> list[int]:
    """One synthetic melody: motif + variation + cadence, eighth notes."""
    steps_per_bar = 8
    motif_len = 8
    degree = rng.choice([0, 2, 4, 7])
    motif: list[int] = []
    for _ in range(motif_len):
        r = rng.random()
        if r < 0.12:
            motif.append(0)                      # rest
        elif r < 0.30 and motif and motif[-1] > 1:
            motif.append(1)                      # sustain
        else:
            degree = max(0, min(12, degree + rng.choice(
                [-2, -1, -1, 0, 1, 1, 2, 3, -3])))
            motif.append(degree + 2)
    seq: list[int] = []
    for bar in range(bars):
        chord = _PROGRESSION[bar % len(_PROGRESSION)]
        if bar == bars - 1:                      # cadence to tonic
            seq.extend([4 + 2, 1, 2 + 2, 1, 0 + 2, 1, 1, 0])
            break
        for i, tok in enumerate(motif):
            t = tok
            if tok > 1 and rng.random() < 0.35:
                # Pull strong beats toward chord tones.
                chord_tones = [chord, chord + 2, chord + 4]
                if i % 2 == 0:
                    nearest = min(chord_tones, key=lambda d: abs(d - (tok - 2)))
                    t = max(0, min(12, nearest)) + 2
                elif rng.random() < 0.5:
                    t = max(2, min(14, tok + rng.choice([-1, 1])))
            seq.append(t)
    return seq


def train_music(np, epochs=60, melodies=600):
    rng_py = random.Random(20261213)
    seqs = [_melody(rng_py) for _ in range(melodies)]
    length = len(seqs[0])
    data = np.array(seqs, dtype=np.int64)
    rng = np.random.default_rng(7)
    H, E = GRU_HIDDEN, EMB

    def init(a, b, s=None):
        return (rng.standard_normal((a, b)) *
                (s or math.sqrt(1.0 / a))).astype(np.float32)

    p = {
        "emb": init(VOCAB, E, 0.3),
        "wz": init(E + H, H), "wr": init(E + H, H), "wn": init(E + H, H),
        "bz": np.zeros(H, np.float32), "br": np.zeros(H, np.float32),
        "bn": np.zeros(H, np.float32),
        "wo": init(H, VOCAB), "bo": np.zeros(VOCAB, np.float32),
    }
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(v) for k, v in p.items()}
    step = 0
    batch = 64
    sig = lambda a: 1.0 / (1.0 + np.exp(-a))
    for epoch in range(epochs):
        order = rng.permutation(len(data))
        total, count = 0.0, 0
        for s in range(0, len(data), batch):
            idx = order[s:s + batch]
            xb = data[idx]                       # (B, T)
            bs = len(idx)
            h = np.zeros((bs, H), np.float32)
            cache = []
            loss = 0.0
            for t in range(length - 1):
                e = p["emb"][xb[:, t]]
                xh = np.concatenate([e, h], axis=1)
                z = sig(xh @ p["wz"] + p["bz"])
                r = sig(xh @ p["wr"] + p["br"])
                xh_r = np.concatenate([e, r * h], axis=1)
                nn = np.tanh(xh_r @ p["wn"] + p["bn"])
                h_new = (1 - z) * nn + z * h
                logits = h_new @ p["wo"] + p["bo"]
                logits -= logits.max(axis=1, keepdims=True)
                probs = np.exp(logits)
                probs /= probs.sum(axis=1, keepdims=True)
                target = xb[:, t + 1]
                loss -= float(np.log(probs[np.arange(bs), target] + 1e-9).mean())
                cache.append((e, h, z, r, nn, h_new, probs, target))
                h = h_new
            total += loss
            count += 1
            g = {k: np.zeros_like(v) for k, v in p.items()}
            dh_next = np.zeros((bs, H), np.float32)
            for t in reversed(range(length - 1)):
                e, h_prev, z, r, nn, h_new, probs, target = cache[t]
                dlogits = probs.copy()
                dlogits[np.arange(bs), target] -= 1.0
                dlogits /= bs
                g["wo"] += h_new.T @ dlogits
                g["bo"] += dlogits.sum(0)
                dh = dlogits @ p["wo"].T + dh_next
                dz = dh * (h_prev - nn)
                dnn = dh * (1 - z)
                dh_prev = dh * z
                dn_pre = dnn * (1 - nn ** 2)
                xh_r = np.concatenate([e, r * h_prev], axis=1)
                g["wn"] += xh_r.T @ dn_pre
                g["bn"] += dn_pre.sum(0)
                dxh_r = dn_pre @ p["wn"].T
                de = dxh_r[:, :E]
                drh = dxh_r[:, E:]
                dr = drh * h_prev
                dh_prev = dh_prev + drh * r
                dr_pre = dr * r * (1 - r)
                dz_pre = dz * z * (1 - z)
                xh = np.concatenate([e, h_prev], axis=1)
                g["wr"] += xh.T @ dr_pre
                g["br"] += dr_pre.sum(0)
                g["wz"] += xh.T @ dz_pre
                g["bz"] += dz_pre.sum(0)
                dxh = dr_pre @ p["wr"].T + dz_pre @ p["wz"].T
                de = de + dxh[:, :E]
                dh_prev = dh_prev + dxh[:, E:]
                np.add.at(g["emb"], xb[:, t], de)
                dh_next = dh_prev
            step += 1
            lr = 3e-3 * (0.5 ** (epoch // 25))
            for k in p:
                grad = np.clip(g[k], -5, 5)
                m[k] = 0.9 * m[k] + 0.1 * grad
                v[k] = 0.999 * v[k] + 0.001 * grad ** 2
                mh = m[k] / (1 - 0.9 ** step)
                vh = v[k] / (1 - 0.999 ** step)
                p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"music epoch {epoch} loss {total / count:.4f}")
    weights = {}
    for name in ("emb", "wz", "wr", "wn", "wo"):
        rows, scale = _quantize(p[name].tolist())
        weights[name] = rows
        weights[f"{name}_scale"] = scale
    for name in ("bz", "br", "bn", "bo"):
        weights[name] = [round(float(v), 6) for v in p[name]]
    meta = {"vocab": VOCAB, "embedding": EMB, "hidden": H,
            "training_examples": melodies, "epochs": epochs,
            "steps_per_bar": 8}
    return _artifact("gravion-melody",
                     "recurrent melody model (tiny, CPU-trained)",
                     weights, meta)


def main() -> int:
    try:
        import numpy as np
    except ImportError:
        print("numpy is required for training only (inference is stdlib)")
        return 1
    started = time.time()
    for artifact in (train_image(np), train_music(np)):
        path = DATA / f"{artifact['model_id']}-weights.json"
        path.write_text(json.dumps(artifact, separators=(",", ":")) + "\n",
                        encoding="utf-8")
        print(f"{artifact['model_id']}: {artifact['parameter_count']:,} "
              f"stored parameters -> {path.name} "
              f"({path.stat().st_size:,} bytes)")
    print(f"done in {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
