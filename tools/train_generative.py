#!/usr/bin/env python3
"""Train Gravion's tiny local generative models (image + music).

Small-first by design: both models train on CPU in minutes.
Canvas uses Gravion-owned procedural scenes. Melody mixes
Gravion-owned scale/chord patterns with real traditional folk
melodies when a local Nottingham Music Database MIDI folder is
passed via --folk-dir (cleaned dataset by Jukedeck, GPL-3.0;
the tunes are traditional, the dataset itself is never shipped
or committed — only the trained weights are). No third-party
weights, and no sample-library audio: DAW stock sounds/loops
whose terms ban model training are never used as data.
Training uses numpy when available; the shipped inference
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
            "desert", "neon", "snow", "meadow",
            "aurora", "autumn", "coral", "glacier",
            "lavender", "rose", "teal", "amber"]
IMG = 64                 # generated scene edge (pixels)
LATENT = 48
DEC_HIDDEN = 320
DEC_HIDDEN2 = 320
DEC_RANK = 64            # spatial basis head: rank 24 was visibly blurry
PER_PALETTE = 750        # 16 palettes x 750 = 12,000 scenes
VOCAB = 15               # rest, sustain, 13 diatonic degrees
EMB = 48
GRU_HIDDEN = 128


def _quantize(matrix):
    """float matrix -> (int8 rows, scale)."""
    peak = max(1e-8, max(abs(v) for row in matrix for v in row))
    scale = peak / 127.0
    rows = [[max(-127, min(127, round(v / scale))) for v in row]
            for row in matrix]
    return rows, round(scale, 8)


def _quantize_rows(matrix):
    """float matrix -> (int8 rows, per-row scales).

    The spatial basis head spans very different magnitudes per
    basis image; one shared scale would crush the quiet rows.
    """
    rows, scales = [], []
    for row in matrix:
        peak = max(1e-8, max(abs(v) for v in row))
        scale = peak / 127.0
        scales.append(round(scale, 8))
        rows.append([max(-127, min(127, round(v / scale))) for v in row])
    return rows, scales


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

def _image_dataset(np, per_palette=PER_PALETTE):
    """Procedural scenes as uint8 (RAM-tight: 9,600 x 64 x 64 x 3
    is ~118 MB as uint8, ~472 MB as float32)."""
    from gravion_ai.modules.image.generator import generate_image

    subjects = ["mountains", "valley", "pine forest", "lake shore",
                "dunes", "meadow hills", "coast cliffs", "snow peaks",
                "river bend", "highland ridge", "island shore",
                "canyon walls", "rolling hills", "misty peaks",
                "quiet bay", "pine valley"]
    xs = np.empty((len(PALETTES) * per_palette, IMG * IMG * 3),
                  dtype=np.uint8)
    cs = np.zeros((len(PALETTES) * per_palette, len(PALETTES)),
                  dtype=np.float32)
    row = 0
    for pi, palette in enumerate(PALETTES):
        for i in range(per_palette):
            prompt = f"{palette} {subjects[i % len(subjects)]}"
            img = generate_image(prompt, width=128, height=128,
                                 quality="draft", seed=1000 * pi + i)
            from PIL import Image as _Im
            small = img.image.resize((IMG, IMG), _Im.LANCZOS)
            xs[row] = np.asarray(small, dtype=np.uint8).reshape(-1)
            cs[row, pi] = 1.0
            row += 1
    return xs, cs


def train_image(np, epochs=70, per_palette=PER_PALETTE):
    """Conditional VAE; only the decoder ships.

    Decoder: (latent 32 + palette 16) -> 256 -> 256 -> rank-24
    spatial basis coefficients -> 64x64x3 pixels. A direct
    256 -> 12,288 head would be 3.1M parameters; the low-rank
    basis head keeps the shipped model ~3.8x the first
    generation while painting natively at 64x64, and inference
    stays a few hundred thousand multiply-adds in pure Python.
    The training-only encoder reads a 16x16 pooled copy, so CPU
    training stays in minutes on 4 cores.
    """
    rng = np.random.default_rng(20261214)
    x, c = _image_dataset(np, per_palette=per_palette)
    n, dim = x.shape
    cond = len(PALETTES)
    enc_edge = 16
    enc_dim = enc_edge * enc_edge * 3
    enc_h = 256

    def init(a, b, gain=2.0):
        return (rng.standard_normal((a, b))
                * math.sqrt(gain / a)).astype(np.float32)

    # Output bias starts at the dataset mean image (in logit
    # space): the basis only has to learn scene variation.
    mean = np.zeros(dim, np.float64)
    for s0 in range(0, n, 512):
        mean += x[s0:s0 + 512].astype(np.float64).sum(0)
    mean = np.clip(mean / n / 255.0, 0.01, 0.99)
    mean_logit = np.log(mean / (1.0 - mean)).astype(np.float32)

    p = {
        "we1": init(enc_dim + cond, enc_h), "be1": np.zeros(enc_h, np.float32),
        "wmu": init(enc_h, LATENT, 0.02), "bmu": np.zeros(LATENT, np.float32),
        "wlv": init(enc_h, LATENT, 0.02), "blv": np.zeros(LATENT, np.float32),
        "wd1": init(LATENT + cond, DEC_HIDDEN),
        "bd1": np.zeros(DEC_HIDDEN, np.float32),
        "wd2": init(DEC_HIDDEN, DEC_HIDDEN2),
        "bd2": np.zeros(DEC_HIDDEN2, np.float32),
        "wdr": init(DEC_HIDDEN2, DEC_RANK, 0.02),
        "bdr": np.zeros(DEC_RANK, np.float32),
        "wdo": init(DEC_RANK, dim, 0.5), "bdo": mean_logit.copy(),
    }
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(v) for k, v in p.items()}
    step = 0
    batch = 1024
    pool = IMG // enc_edge
    for epoch in range(epochs):
        order = rng.permutation(n)
        total = 0.0
        for s0 in range(0, n, batch):
            idx = order[s0:s0 + batch]
            xb_u8 = x[idx].reshape(-1, IMG, IMG, 3)
            # Horizontal-flip augmentation: scenes have no handedness.
            flip = rng.random(len(idx)) < 0.5
            if flip.any():
                xb_u8 = xb_u8.copy()
                xb_u8[flip] = xb_u8[flip][:, :, ::-1, :]
            xb = (xb_u8.reshape(len(idx), -1).astype(np.float32)
                  / 255.0)
            cb = c[idx]
            bs = len(idx)
            pooled = xb_u8.reshape(bs, enc_edge, pool, enc_edge,
                                   pool, 3).mean(axis=(2, 4),
                                                  dtype=np.float32)
            enc_in = np.concatenate(
                [pooled.reshape(bs, -1).astype(np.float32) / 255.0, cb],
                axis=1)
            h_pre = enc_in @ p["we1"] + p["be1"]
            h = np.maximum(h_pre, 0)
            mu = h @ p["wmu"] + p["bmu"]
            lv = np.clip(h @ p["wlv"] + p["blv"], -6, 2)
            eps = rng.standard_normal(mu.shape).astype(np.float32)
            z = mu + eps * np.exp(0.5 * lv)
            zin = np.concatenate([z, cb], axis=1)
            d1_pre = zin @ p["wd1"] + p["bd1"]
            d1 = np.maximum(d1_pre, 0)
            d2_pre = d1 @ p["wd2"] + p["bd2"]
            d2 = np.maximum(d2_pre, 0)
            coeff = d2 @ p["wdr"] + p["bdr"]
            logits = coeff @ p["wdo"] + p["bdo"]
            out = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
            beta = min(1.0, epoch / 16.0) * 0.25  # lower KL = less posterior blur
            recon = float(((out - xb) ** 2).mean())
            kl = float((-0.5 * (1 + lv - mu ** 2 - np.exp(lv))).mean())
            total += recon + beta * kl / dim

            # MSE + horizontal/vertical gradient (edge) loss, so
            # ridge lines and the sun disc stay crisp at 64x64.
            dout = 2.0 * (out - xb) / (bs * dim)
            edge_w = 4.0  # stronger edge/detail loss for sharpness
            o_img = out.reshape(bs, IMG, IMG, 3)
            x_img = xb.reshape(bs, IMG, IMG, 3)
            d_img = np.zeros_like(o_img)
            for axis in (1, 2):
                d_out = np.diff(o_img, axis=axis)
                d_tgt = np.diff(x_img, axis=axis)
                d_grad = (2.0 * edge_w * (d_out - d_tgt)
                          / (bs * dim))
                lo = [slice(None)] * 4
                hi = [slice(None)] * 4
                lo[axis] = slice(0, -1)
                hi[axis] = slice(1, None)
                d_img[tuple(lo)] -= d_grad
                d_img[tuple(hi)] += d_grad
            dout = (dout + d_img.reshape(bs, dim)) * out * (1 - out)
            g = {}
            g["wdo"] = coeff.T @ dout
            g["bdo"] = dout.sum(0)
            dcoeff = dout @ p["wdo"].T
            g["wdr"] = d2.T @ dcoeff
            g["bdr"] = dcoeff.sum(0)
            dd2 = (dcoeff @ p["wdr"].T) * (d2_pre > 0)
            g["wd2"] = d1.T @ dd2
            g["bd2"] = dd2.sum(0)
            dd1 = (dd2 @ p["wd2"].T) * (d1_pre > 0)
            g["wd1"] = zin.T @ dd1
            g["bd1"] = dd1.sum(0)
            dz = (dd1 @ p["wd1"].T)[:, :LATENT]
            dmu = dz + beta * mu / (bs * LATENT)
            dlv = dz * eps * 0.5 * np.exp(0.5 * lv) \
                + beta * 0.5 * (np.exp(lv) - 1) / (bs * LATENT)
            g["wmu"] = h.T @ dmu
            g["bmu"] = dmu.sum(0)
            g["wlv"] = h.T @ dlv
            g["blv"] = dlv.sum(0)
            dh = (dmu @ p["wmu"].T + dlv @ p["wlv"].T) * (h_pre > 0)
            g["we1"] = enc_in.T @ dh
            g["be1"] = dh.sum(0)

            step += 1
            lr = 3e-3 * (0.5 ** (epoch // 36))
            for k in p:
                m[k] *= 0.9
                m[k] += 0.1 * g[k]
                v[k] *= 0.999
                v[k] += 0.001 * g[k] ** 2
                mh = m[k] / (1 - 0.9 ** step)
                vh = v[k] / (1 - 0.999 ** step)
                p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
        if True:
            print(f"image epoch {epoch} loss {total / (n / batch):.5f}",
                  flush=True)
    # Ship the decoder only: sampling needs no encoder.
    wd1, s1 = _quantize(p["wd1"].tolist())
    wd2, s2 = _quantize(p["wd2"].tolist())
    wdr, sr = _quantize(p["wdr"].tolist())
    wdo, so = _quantize_rows(p["wdo"].tolist())
    weights = {
        "decoder_in": wd1, "decoder_in_scale": s1,
        "decoder_in_bias": [round(float(v), 6) for v in p["bd1"]],
        "decoder_mid": wd2, "decoder_mid_scale": s2,
        "decoder_mid_bias": [round(float(v), 6) for v in p["bd2"]],
        "decoder_rank": wdr, "decoder_rank_scale": sr,
        "decoder_rank_bias": [round(float(v), 6) for v in p["bdr"]],
        "decoder_out": wdo, "decoder_out_scales": so,
        "decoder_out_bias": [round(float(v), 6) for v in p["bdo"]],
    }
    meta = {"image_edge": IMG, "latent": LATENT, "hidden": DEC_HIDDEN,
            "hidden2": DEC_HIDDEN2, "rank": DEC_RANK,
            "palettes": PALETTES, "training_examples": int(n),
            "epochs": epochs}
    return _artifact("gravion-canvas",
                     "conditional latent decoder, low-rank spatial "
                     "basis head (CPU-trained)",
                     weights, meta)


# ---------------------------------------------------------------- music

# Diatonic degrees across two octaves (token = degree + 2).
_DEGREES = list(range(13))
# Chord roots (degree) for a I-V-vi-IV style loop in degree space.
_PROGRESSION = [0, 4, 5, 3]


def _melody(rng: random.Random, bars: int = 8) -> list[int]:
    """One synthetic melody: motif + variation + cadence, eighth notes."""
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



def _midi_melody_notes(path):
    """Minimal SMF reader: (division, [(start, end, pitch)]) for
    the first track that carries notes (the melody track)."""
    import struct as _struct
    data = Path(path).read_bytes()
    if data[:4] != b"MThd":
        return None
    _fmt, ntrk, division = _struct.unpack(">HHH", data[8:14])
    if division & 0x8000 or division == 0:
        return None
    pos = 14

    def vlq(p):
        value = 0
        while True:
            byte = data[p]
            p += 1
            value = (value << 7) | (byte & 0x7F)
            if not byte & 0x80:
                return value, p

    for _track in range(ntrk):
        if data[pos:pos + 4] != b"MTrk":
            return None
        length = _struct.unpack(">I", data[pos + 4:pos + 8])[0]
        pos += 8
        end = pos + length
        tick, status, notes, active = 0, 0, [], {}
        while pos < end:
            delta, pos = vlq(pos)
            tick += delta
            if data[pos] & 0x80:
                status = data[pos]
                pos += 1
            if status == 0xFF or status in (0xF0, 0xF7):
                if status == 0xFF:
                    pos += 1
                skip, pos = vlq(pos)
                pos += skip
                continue
            kind = status & 0xF0
            if kind in (0xC0, 0xD0):
                pos += 1
                continue
            pitch, velocity = data[pos], data[pos + 1]
            pos += 2
            if kind == 0x90 and velocity > 0:
                active.setdefault(pitch, []).append(tick)
            elif kind in (0x80, 0x90) and active.get(pitch):
                notes.append((active[pitch].pop(0), tick, pitch))
        pos = end
        if len(notes) >= 16:
            return division, sorted(notes)
    return None


_SCALE_PC = {0: 0, 2: 1, 4: 2, 5: 3, 7: 4, 9: 5, 11: 6}


def _folk_sequences(folk_dir, bars=8, per_tune=4):
    """Real traditional melodies -> 64-step diatonic token windows.

    Each tune is transposed to its best-fitting major key, the
    melody is quantized to eighth notes, and pitches map onto
    the 13 diatonic degrees the model speaks. Tunes that do not
    fit a major scale cleanly are skipped, never forced. The
    same loader accepts your own DAW MIDI exports.
    """
    steps = bars * 8
    sequences = []
    for path in sorted(Path(folk_dir).glob("*.mid")):
        parsed = _midi_melody_notes(path)
        if not parsed:
            continue
        division, notes = parsed
        best = None
        for root in range(12):
            inside = sum(1 for _s, _e, p in notes
                         if (p - root) % 12 in _SCALE_PC)
            if best is None or inside > best[0]:
                best = (inside, root)
        if best[0] < 0.92 * len(notes):
            continue
        root = best[1]
        eighth = division // 2
        if eighth <= 0:
            continue
        pitches = sorted(p for _s, _e, p in notes)
        median = pitches[len(pitches) // 2]
        base = median - ((median - root) % 12) - 12
        total = max(e for _s, e, _p in notes) // eighth + 1
        if total < steps:
            continue
        grid = [0] * total
        for start, stop, pitch in notes:
            pc = (pitch - root) % 12
            if pc not in _SCALE_PC:
                continue
            degree = _SCALE_PC[pc] + 7 * ((pitch - base) // 12)
            if not 0 <= degree <= 12:
                continue
            first = round(start / eighth)
            last = max(first + 1, round(stop / eighth))
            for step in range(first, min(last, total)):
                grid[step] = degree + 2 if step == first else 1
        windows = 0
        for start in range(0, total - steps + 1, 32):
            window = grid[start:start + steps]
            if sum(1 for t in window if t > 1) >= 20:
                sequences.append(window)
                windows += 1
                if windows >= per_tune:
                    break
    return sequences


def train_music(np, epochs=30, melodies=800, folk_dir=None,
                patterns_json=None):
    rng_py = random.Random(20261213)
    seqs = [_melody(rng_py, bars=6) for _ in range(melodies)]
    folk = _folk_sequences(folk_dir, bars=6) if folk_dir else []
    if folk:
        rng_py.shuffle(folk)
        seqs.extend(folk[:2000])
        rng_py.shuffle(seqs)
    track_windows = []
    if patterns_json:
        # Melody/chord/rhythm patterns extracted locally from the
        # owner's own tracks; originals never enter the repo.
        track_windows = json.loads(
            Path(patterns_json).read_text())["sequences"]
        seqs.extend(track_windows * 2)
        rng_py.shuffle(seqs)
    print(f"music data: {len(seqs)} sequences "
          f"({min(len(folk), 2000)} real folk windows, "
          f"{len(track_windows)} own-track windows x2, "
          f"{melodies} procedural)", flush=True)
    melodies = len(seqs)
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
    batch = 1024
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
            lr = 3e-3 * (0.5 ** (epoch // 12))
            for k in p:
                grad = np.clip(g[k], -5, 5)
                m[k] = 0.9 * m[k] + 0.1 * grad
                v[k] = 0.999 * v[k] + 0.001 * grad ** 2
                mh = m[k] / (1 - 0.9 ** step)
                vh = v[k] / (1 - 0.999 ** step)
                p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
        if True:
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
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    folk_dir = None
    if "--folk-dir" in sys.argv:
        folk_dir = sys.argv[sys.argv.index("--folk-dir") + 1]
    patterns_json = None
    if "--patterns-json" in sys.argv:
        patterns_json = sys.argv[
            sys.argv.index("--patterns-json") + 1]
    if which not in ("all", "canvas", "melody"):
        print("usage: train_generative.py [all|canvas|melody] "
              "[--folk-dir DIR]")
        return 2
    started = time.time()
    jobs = []
    if which in ("all", "canvas"):
        jobs.append(train_image(np))
    if which in ("all", "melody"):
        jobs.append(train_music(np, folk_dir=folk_dir, patterns_json=patterns_json))
    for artifact in jobs:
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
