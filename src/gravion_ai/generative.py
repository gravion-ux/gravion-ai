"""Tiny local generative models: image thumbnails and melodies.

Two small models trained on CPU from Gravion-owned synthetic data
(see tools/train_generative.py), shipped as quantized weights in
data/. Inference is pure standard library — no network, no API key,
no heavy dependency — and every loop is hard-bounded: fixed latent
size, fixed step cap, validated inputs, deterministic per seed.
That boundedness is deliberate: generation can never run away on
time, memory, or output size.

Honest scope: the image model paints small abstract palette scenes
(upscaled smoothly), not photographs. The music model composes
short diatonic melodies over a chord loop, rendered to WAV/MIDI.

Author: Priyanshu Kumar Thakur
"""
from __future__ import annotations

import json
import math
import random
import struct
import wave
from functools import lru_cache
from importlib import resources
from pathlib import Path

MAX_IMAGE_EDGE = 1024
MAX_MELODY_STEPS = 256
MIN_MELODY_STEPS = 8
_SAMPLE_RATE = 22050

# Diatonic scale (semitone offsets) the melody degrees walk on.
_SCALE = (0, 2, 4, 5, 7, 9, 11)
# Chord loop roots in degrees, matching the training patterns.
_PROGRESSION = (0, 4, 5, 3)


def _load_artifact(model_id: str) -> dict:
    ref = resources.files("gravion_ai").joinpath(
        "data", f"{model_id}-weights.json")
    artifact = json.loads(ref.read_text(encoding="utf-8"))
    if artifact.get("format") != "gravion-generative-v1":
        raise ValueError(f"{model_id}: unexpected weights format")
    if artifact.get("model_id") != model_id:
        raise ValueError(f"{model_id}: weights belong to another model")
    return artifact


def _dequantize(rows: list, scale: float) -> list[list[float]]:
    if not isinstance(scale, (int, float)) or not math.isfinite(scale) \
            or scale <= 0:
        raise ValueError("invalid quantization scale in stored weights")
    return [[value * scale for value in row] for row in rows]


def _matvec(matrix: list[list[float]], vector: list[float],
            bias: list[float]) -> list[float]:
    if len(matrix) != len(vector) or len(bias) != len(matrix[0]):
        raise ValueError("stored weights shape mismatch")
    out = list(bias)
    for i, value in enumerate(vector):
        if value == 0.0:
            continue
        row = matrix[i]
        for j in range(len(out)):
            out[j] += value * row[j]
    return out


# ------------------------------------------------------------------ image

def _dequantize_rows(rows: list, scales: list) -> list[list[float]]:
    """Per-row int8 dequantization (the spatial basis head)."""
    if len(rows) != len(scales):
        raise ValueError("stored weights shape mismatch")
    return [[value * scale for value in row]
            for row, scale in zip(rows, scales)]


def _conv_image_weights(artifact: dict) -> tuple[dict, dict]:
    """Decode the convolutional (depthwise-separable) Canvas weights."""
    w = artifact["weights"]
    meta = artifact["meta"]
    # conv_fc / conv_film are stored [out][in]; _matvec wants [in][out].
    fc_rows = _dequantize_rows(w["conv_fc"], w["conv_fc_scales"])
    decoded = {"arch": "conv-separable-v1",
               "fc": [list(col) for col in zip(*fc_rows)],
               "fc_bias": [float(v) for v in w["conv_fc_bias"]],
               "stages": []}
    for i in range(len(meta["channels"]) - 1):
        decoded["stages"].append((
            _dequantize_rows(w[f"conv_dw{i}"], w[f"conv_dw{i}_scales"]),
            [float(v) for v in w[f"conv_dw{i}_bias"]],
            _dequantize_rows(w[f"conv_pw{i}"], w[f"conv_pw{i}_scales"]),
            [float(v) for v in w[f"conv_pw{i}_bias"]]))
    film_rows = _dequantize_rows(w["conv_film"], w["conv_film_scales"])
    decoded["film"] = [list(col) for col in zip(*film_rows)]
    decoded["film_bias"] = [float(v) for v in w["conv_film_bias"]]
    decoded["out"] = (
        _dequantize_rows(w["conv_dw_out"], w["conv_dw_out_scales"]),
        [float(v) for v in w["conv_dw_out_bias"]],
        _dequantize_rows(w["conv_pw_out"], w["conv_pw_out_scales"]),
        [float(v) for v in w["conv_pw_out_bias"]])
    return meta, decoded


def _depthwise(planes, kernels, bias, size):
    """3x3 depthwise conv, zero padding; planes are flat lists."""
    out = []
    for plane, kernel, b in zip(planes, kernels, bias):
        acc = [b] * (size * size)
        for tap in range(9):
            dy, dx = tap // 3 - 1, tap % 3 - 1
            weight = kernel[tap]
            if weight == 0.0:
                continue
            for y in range(size):
                sy = y + dy
                if sy < 0 or sy >= size:
                    continue
                src = plane[sy * size:(sy + 1) * size]
                base = y * size
                if dx == 0:
                    seg = acc[base:base + size]
                    acc[base:base + size] = [
                        a + weight * s for a, s in zip(seg, src)]
                elif dx == 1:
                    seg = acc[base:base + size - 1]
                    acc[base:base + size - 1] = [
                        a + weight * s for a, s in zip(seg, src[1:])]
                else:
                    seg = acc[base + 1:base + size]
                    acc[base + 1:base + size] = [
                        a + weight * s for a, s in zip(seg, src[:-1])]
        out.append(acc)
    return out


def _pointwise(planes, matrix, bias):
    """1x1 conv: per-pixel channel mixing via scaled plane adds."""
    out = []
    for row, b in zip(matrix, bias):
        acc = [b] * len(planes[0])
        for weight, plane in zip(row, planes):
            if weight != 0.0:
                acc = [a + weight * p for a, p in zip(acc, plane)]
        out.append(acc)
    return out


def _relu_planes(planes):
    return [[v if v > 0.0 else 0.0 for v in plane] for plane in planes]


def _upsample2(planes, size):
    out = []
    for plane in planes:
        big = [0.0] * (size * 2 * size * 2)
        for y in range(size):
            row = plane[y * size:(y + 1) * size]
            wide = [v for v in row for _ in (0, 1)]
            base = y * 2 * size * 2
            big[base:base + size * 2] = wide
            big[base + size * 2:base + size * 4] = wide
        out.append(big)
    return out


def _conv_decode(meta, w, latent, cond):
    channels = meta["channels"]
    flat = _matvec(w["fc"], latent + cond, w["fc_bias"])
    # Base grid: every stage except the last upsamples x2, so the
    # start size is edge / 2^(stages-1) (64px/4 stages -> 8,
    # 128px/5 stages -> 8). Older artifacts keep decoding.
    size = meta["image_edge"] // (2 ** (len(w["stages"]) - 1))
    per = size * size
    planes = _relu_planes(
        [flat[i * per:(i + 1) * per] for i in range(channels[0])])
    film = _matvec(w["film"], cond, w["film_bias"])
    pos = 0
    for i, (dw, dw_bias, pw, pw_bias) in enumerate(w["stages"]):
        if i < len(w["stages"]) - 1:
            planes = _upsample2(planes, size)
            size *= 2
        planes = _relu_planes(_depthwise(planes, dw, dw_bias, size))
        planes = _pointwise(planes, pw, pw_bias)
        ch = channels[i + 1]
        planes = [[max(0.0, v * (1 + 0.5 * math.tanh(film[pos + j]))
                        + film[pos + ch + j]) for v in plane]
                  for j, plane in enumerate(planes)]
        pos += 2 * ch
    dw, dw_bias, pw, pw_bias = w["out"]
    planes = _relu_planes(_depthwise(planes, dw, dw_bias, size))
    planes = _pointwise(planes, pw, pw_bias)
    if size != meta["image_edge"] or len(planes) != 3:
        raise ValueError("stored image weights shape mismatch")
    pixels = bytearray(size * size * 3)
    for ch in range(3):
        for i, v in enumerate(planes[ch]):
            pixels[i * 3 + ch] = max(
                0, min(255, round(255.0 / (1.0 + math.exp(-v)))))
    return bytes(pixels), size


@lru_cache(maxsize=1)
def _image_weights() -> tuple[dict, dict]:
    artifact = _load_artifact("gravion-canvas")
    if artifact["meta"].get("arch") == "conv-separable-v1":
        return _conv_image_weights(artifact)
    w = artifact["weights"]
    decoded = {
        "in": _dequantize(w["decoder_in"], w["decoder_in_scale"]),
        "in_bias": [float(v) for v in w["decoder_in_bias"]],
        "out_bias": [float(v) for v in w["decoder_out_bias"]],
    }
    if "decoder_mid" in w:
        # Current decoder: latent+palette -> hidden -> hidden ->
        # low-rank spatial basis coefficients -> pixels. The basis
        # matrix is stored with one int8 scale per row.
        decoded["mid"] = _dequantize(w["decoder_mid"],
                                      w["decoder_mid_scale"])
        decoded["mid_bias"] = [float(v) for v in w["decoder_mid_bias"]]
        decoded["rank"] = _dequantize(w["decoder_rank"],
                                       w["decoder_rank_scale"])
        decoded["rank_bias"] = [float(v) for v in w["decoder_rank_bias"]]
        decoded["out"] = _dequantize_rows(w["decoder_out"],
                                           w["decoder_out_scales"])
    else:
        # First-generation decoder: one hidden layer straight to
        # pixels, single output scale. Old artifacts stay loadable.
        decoded["out"] = _dequantize(w["decoder_out"],
                                      w["decoder_out_scale"])
    return artifact["meta"], decoded


def image_palettes() -> tuple[str, ...]:
    meta, _ = _image_weights()
    return tuple(meta["palettes"])


def generate_thumbnail(palette: str = "sunset", seed: int | None = None,
                       size: int = 512):
    """Sample one abstract palette scene from the tiny image model.

    Returns a PIL Image of ``size`` x ``size``. Deterministic for a
    given palette + seed. ``size`` is bounded to keep memory sane.
    """
    from PIL import Image, ImageFilter

    if not isinstance(size, int) or not 16 <= size <= MAX_IMAGE_EDGE:
        raise ValueError(f"size must be an int in [16, {MAX_IMAGE_EDGE}]")
    meta, w = _image_weights()
    palettes = meta["palettes"]
    if palette not in palettes:
        raise ValueError(
            f"unknown palette {palette!r}; expected one of {palettes}")
    rng = random.Random(0 if seed is None else int(seed))
    # 0.75 sampling temperature: full-variance samples read
    # blurrier (measured gradient energy drops ~12% at 1.0).
    latent = [rng.gauss(0.0, 0.65 if w.get("arch") else 0.75)
              for _ in range(meta["latent"])]
    cond = [1.0 if name == palette else 0.0 for name in palettes]
    if w.get("arch") == "conv-separable-v1":
        pixels, edge = _conv_decode(meta, w, latent, cond)
        thumb = Image.frombytes("RGB", (edge, edge), pixels)
        if size == edge:
            return thumb
        return thumb.resize((size, size), Image.LANCZOS).filter(
            ImageFilter.UnsharpMask(radius=2, percent=85, threshold=2))
    hidden = [max(0.0, v) for v in _matvec(w["in"], latent + cond,
                                           w["in_bias"])]
    if "mid" in w:
        hidden = [max(0.0, v) for v in _matvec(w["mid"], hidden,
                                               w["mid_bias"])]
        hidden = _matvec(w["rank"], hidden, w["rank_bias"])
    raw = _matvec(w["out"], hidden, w["out_bias"])
    edge = meta["image_edge"]
    if len(raw) != edge * edge * 3:
        raise ValueError("stored image weights shape mismatch")
    pixels = bytes(
        max(0, min(255, round(255.0 / (1.0 + math.exp(-v)))))
        for v in raw)
    thumb = Image.frombytes("RGB", (edge, edge), pixels)
    if size == edge:
        return thumb
    # Lanczos + mild unsharp: the old bicubic + Gaussian blur
    # upscale was visibly soft. Unsharp only crisps existing
    # edges; it does not invent detail the model did not paint.
    return thumb.resize((size, size), Image.LANCZOS).filter(
        ImageFilter.UnsharpMask(radius=2, percent=85, threshold=2))


# ------------------------------------------------------------------ music

@lru_cache(maxsize=1)
def _music_weights() -> tuple[dict, dict]:
    artifact = _load_artifact("gravion-melody")
    w = artifact["weights"]
    decoded = {name: _dequantize(w[name], w[f"{name}_scale"])
               for name in ("emb", "wz", "wr", "wn", "wo")}
    for name in ("bz", "br", "bn", "bo"):
        decoded[name] = [float(v) for v in w[name]]
    return artifact["meta"], decoded


def _sigmoid(value: float) -> float:
    if value < -30.0:
        return 0.0
    if value > 30.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-value))


def compose_melody(steps: int = 64, seed: int | None = None,
                   temperature: float = 0.9) -> list[int]:
    """Sample a melody token sequence from the tiny music model.

    Tokens: 0 = rest, 1 = sustain, 2..14 = diatonic degrees.
    ``steps`` is hard-capped; sampling is deterministic per seed.
    """
    if not isinstance(steps, int) \
            or not MIN_MELODY_STEPS <= steps <= MAX_MELODY_STEPS:
        raise ValueError(
            f"steps must be an int in [{MIN_MELODY_STEPS}, "
            f"{MAX_MELODY_STEPS}]")
    if not isinstance(temperature, (int, float)) \
            or not 0.1 <= temperature <= 2.0:
        raise ValueError("temperature must be in [0.1, 2.0]")
    meta, w = _music_weights()
    hidden_size = meta["hidden"]
    rng = random.Random(0 if seed is None else int(seed))
    h = [0.0] * hidden_size
    token = 2 + 4  # start on the fifth degree
    melody = [token]
    for _ in range(steps - 1):
        e = w["emb"][token]
        xh = e + h
        z = [_sigmoid(v) for v in _matvec(w["wz"], xh, w["bz"])]
        r = [_sigmoid(v) for v in _matvec(w["wr"], xh, w["br"])]
        xh_r = e + [r[i] * h[i] for i in range(hidden_size)]
        n = [math.tanh(v) for v in _matvec(w["wn"], xh_r, w["bn"])]
        h = [(1.0 - z[i]) * n[i] + z[i] * h[i]
             for i in range(hidden_size)]
        logits = _matvec(w["wo"], h, w["bo"])
        peak = max(logits)
        weights = [math.exp((v - peak) / temperature) for v in logits]
        total = sum(weights)
        pick = rng.random() * total
        token = len(weights) - 1
        for i, weight in enumerate(weights):
            pick -= weight
            if pick <= 0:
                token = i
                break
        melody.append(token)
    return melody


def _degree_to_midi(degree: int, root: int) -> int:
    octave, step = divmod(degree, len(_SCALE))
    return root + 12 * octave + _SCALE[step]


def melody_notes(melody: list[int], root: int = 60) -> list[tuple[int, int, int]]:
    """Tokens -> (start_step, midi_note, length_steps) note list."""
    if not 36 <= root <= 84:
        raise ValueError("root must be a MIDI note in [36, 84]")
    notes: list[tuple[int, int, int]] = []
    for i, token in enumerate(melody):
        if token == 0:
            continue
        if token == 1:
            if notes and notes[-1][0] + notes[-1][2] == i:
                start, note, length = notes[-1]
                notes[-1] = (start, note, length + 1)
            continue
        if not 2 <= token <= 14:
            raise ValueError(f"invalid melody token {token!r}")
        notes.append((i, _degree_to_midi(token - 2, root), 1))
    return notes


def render_wav(melody: list[int], path: str | Path, tempo: int = 112,
               root: int = 60) -> Path:
    """Render a melody with full arrangement (chord pad, bass, drums)
    to a 16-bit mono WAV file."""
    if not isinstance(tempo, int) or not 40 <= tempo <= 220:
        raise ValueError("tempo must be an int in [40, 220]")
    notes = melody_notes(melody, root=root)
    step_seconds = 60.0 / tempo / 2.0  # eighth notes
    total_steps = max(len(melody), 1)
    frames = int(total_steps * step_seconds * _SAMPLE_RATE)
    if frames > _SAMPLE_RATE * 120:  # hard two-minute memory bound
        raise ValueError("melody too long to render")
    mix = [0.0] * frames

    def add_tone(midi: int, start: float, duration: float, gain: float):
        freq = 440.0 * 2.0 ** ((midi - 69) / 12.0)
        begin = int(start * _SAMPLE_RATE)
        count = int(duration * _SAMPLE_RATE)
        for i in range(count):
            pos = begin + i
            if pos >= frames:
                break
            t = i / _SAMPLE_RATE
            envelope = min(1.0, t / 0.01) * math.exp(-2.2 * t / duration)
            mix[pos] += gain * envelope * (
                math.sin(2 * math.pi * freq * t)
                + 0.35 * math.sin(4 * math.pi * freq * t)
                + 0.12 * math.sin(6 * math.pi * freq * t))

    for start, note, length in notes:
        add_tone(note, start * step_seconds,
                 length * step_seconds * 1.05, 0.5)
    # Soft pad: one chord per bar from the progression.
    steps_per_bar = 8
    for bar_start in range(0, total_steps, steps_per_bar):
        chord_root = _PROGRESSION[(bar_start // steps_per_bar)
                                   % len(_PROGRESSION)]
        for offset in (0, 2, 4):
            midi = _degree_to_midi(chord_root + offset, root - 12)
            add_tone(midi, bar_start * step_seconds,
                     steps_per_bar * step_seconds, 0.10)
    # Bass: root/fifth pattern per bar, one octave below the pad.
    for bar_start in range(0, total_steps, steps_per_bar):
        chord_root = _PROGRESSION[(bar_start // steps_per_bar)
                                   % len(_PROGRESSION)]
        for beat, degree in ((0, chord_root), (4, chord_root + 4)):
            midi = _degree_to_midi(degree, root - 24)
            add_tone(midi, (bar_start + beat) * step_seconds,
                     4 * step_seconds, 0.30)
    # Drums: kick on beats, snare on off-beats, hat on every step.
    rng = random.Random(7)
    def add_drum(start, duration, gain, kind):
        begin = int(start * _SAMPLE_RATE)
        count = int(duration * _SAMPLE_RATE)
        for i in range(count):
            pos = begin + i
            if pos >= frames:
                break
            t = i / _SAMPLE_RATE
            if kind == 'kick':
                freq = 120.0 * math.exp(-18.0 * t) + 45.0
                mix[pos] += gain * math.exp(-14.0 * t) * math.sin(
                    2 * math.pi * freq * t)
            elif kind == 'snare':
                mix[pos] += gain * math.exp(-22.0 * t) * (
                    rng.uniform(-1, 1) * 0.7
                    + 0.3 * math.sin(2 * math.pi * 190 * t))
            else:
                mix[pos] += gain * math.exp(-60.0 * t) * rng.uniform(-1, 1)
    for step in range(total_steps):
        at = step * step_seconds
        if step % 4 == 0:
            add_drum(at, 0.18, 0.55, 'kick')
        if step % 8 in (2, 6):
            add_drum(at, 0.14, 0.32, 'snare')
        add_drum(at, 0.05, 0.10 if step % 2 else 0.16, 'hat')
    peak = max(1e-6, max(abs(v) for v in mix))
    scale = 0.85 / peak if peak > 0.85 else 1.0
    pcm = b"".join(
        struct.pack("<h", max(-32767, min(32767, int(v * scale * 32767))))
        for v in mix)
    out = Path(path)
    with wave.open(str(out), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(_SAMPLE_RATE)
        handle.writeframes(pcm)
    return out


def _varlen(value: int) -> bytes:
    chunks = [value & 0x7F]
    value >>= 7
    while value:
        chunks.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(chunks))


def write_midi(melody: list[int], path: str | Path, tempo: int = 112,
               root: int = 60) -> Path:
    """Write a melody as a standard MIDI file (format 0)."""
    if not isinstance(tempo, int) or not 40 <= tempo <= 220:
        raise ValueError("tempo must be an int in [40, 220]")
    notes = melody_notes(melody, root=root)
    ticks_per_step = 240  # eighth note at 480 ticks per quarter
    events: list[tuple[int, bytes]] = []
    micros = int(60_000_000 / tempo)
    events.append((0, b"\xff\x51\x03" + micros.to_bytes(3, "big")))
    for start, note, length in notes:
        events.append((start * ticks_per_step,
                       bytes([0x90, note, 92])))
        events.append(((start + length) * ticks_per_step,
                       bytes([0x80, note, 0])))
    events.sort(key=lambda item: item[0])
    track = bytearray()
    last = 0
    for tick, payload in events:
        track += _varlen(tick - last)
        track += payload
        last = tick
    track += _varlen(0) + b"\xff\x2f\x00"
    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480)
    out = Path(path)
    out.write_bytes(header + b"MTrk" + struct.pack(">I", len(track))
                    + bytes(track))
    return out
