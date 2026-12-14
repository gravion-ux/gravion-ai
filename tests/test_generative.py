"""Tests for the tiny local generative models (image + music)."""

import hashlib
import io
import json
import wave
from importlib import resources

import pytest

from gravion_ai.catalog import ModelCatalog
from gravion_ai.core_model import _weights_sha256, count_parameters
from gravion_ai.generative import (
    compose_melody,
    generate_thumbnail,
    image_palettes,
    melody_notes,
    render_wav,
    write_midi,
)
from gravion_ai.registry import default_registry


def _artifact(model_id):
    ref = resources.files("gravion_ai").joinpath(
        "data", f"{model_id}-weights.json")
    return json.loads(ref.read_text(encoding="utf-8"))


@pytest.mark.parametrize("model_id,capability", [
    ("gravion-canvas", "image"),
    ("gravion-melody", "music"),
])
def test_generative_catalog_entry_matches_stored_weights(model_id, capability):
    entry = ModelCatalog.load().get(model_id)
    assert entry is not None
    assert entry.serves(capability)
    assert entry.weights_status == "included"
    artifact = _artifact(model_id)
    assert entry.parameter_count == count_parameters(artifact)
    assert entry.parameter_count == artifact["parameter_count"]
    assert entry.parameter_count > 0
    assert entry.weights_sha256 == _weights_sha256(artifact)


def test_thumbnail_is_deterministic_and_sized():
    a = generate_thumbnail("sunset", seed=7, size=256)
    b = generate_thumbnail("sunset", seed=7, size=256)
    assert a.size == (256, 256)
    buf_a, buf_b = io.BytesIO(), io.BytesIO()
    a.save(buf_a, format="PNG")
    b.save(buf_b, format="PNG")
    assert hashlib.sha256(buf_a.getvalue()).digest() == \
        hashlib.sha256(buf_b.getvalue()).digest()
    c = generate_thumbnail("sunset", seed=8, size=256)
    buf_c = io.BytesIO()
    c.save(buf_c, format="PNG")
    assert buf_a.getvalue() != buf_c.getvalue()


def test_thumbnail_palettes_differ_and_are_not_blank():
    assert "sunset" in image_palettes()
    sunset = generate_thumbnail("sunset", seed=3, size=128)
    ocean = generate_thumbnail("ocean", seed=3, size=128)
    assert sunset.tobytes() != ocean.tobytes()
    colours = sunset.getcolors(maxcolors=1_000_000)
    assert colours is not None and len(colours) > 50


@pytest.mark.parametrize("kwargs", [
    {"palette": "nope"},
    {"palette": "sunset", "size": 8},
    {"palette": "sunset", "size": 4096},
])
def test_thumbnail_rejects_bad_input(kwargs):
    with pytest.raises(ValueError):
        generate_thumbnail(**kwargs)


def test_melody_is_deterministic_bounded_and_in_scale():
    a = compose_melody(steps=64, seed=11)
    b = compose_melody(steps=64, seed=11)
    assert a == b
    assert len(a) == 64
    assert all(0 <= token <= 14 for token in a)
    notes = melody_notes(a)
    assert notes  # a composed melody has notes, not only rests
    for start, note, length in notes:
        assert 0 <= start < 64
        assert 60 <= note <= 84
        assert length >= 1


@pytest.mark.parametrize("kwargs", [
    {"steps": 4},
    {"steps": 10000},
    {"temperature": 0.0},
    {"temperature": 9.0},
])
def test_melody_rejects_bad_input(kwargs):
    with pytest.raises(ValueError):
        compose_melody(**kwargs)


def test_render_wav_and_midi(tmp_path):
    melody = compose_melody(steps=32, seed=5)
    wav_path = render_wav(melody, tmp_path / "melody.wav", tempo=112)
    with wave.open(str(wav_path), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2
        assert handle.getnframes() > 22050  # over a second of audio
    midi_path = write_midi(melody, tmp_path / "melody.mid", tempo=112)
    data = midi_path.read_bytes()
    assert data.startswith(b"MThd")
    assert b"MTrk" in data


def test_image_module_generate_neural(tmp_path):
    module = default_registry().instantiate("image")
    out = tmp_path / "neural.png"
    image = module.generate_neural("sunset over the valley", seed=7,
                                   size=256, output_path=out)
    assert image.size == (256, 256)
    assert out.exists() and out.stat().st_size > 0
    with pytest.raises(ValueError):
        module.generate_neural("   ")


def test_music_module_compose_local(tmp_path):
    module = default_registry().instantiate("music")
    result = module.compose_local(
        "a calm background score", seed=7, steps=32,
        output_path=tmp_path / "score.wav",
        midi_path=tmp_path / "score.mid")
    assert len(result["melody"]) == 32
    assert result["notes"]
    assert (tmp_path / "score.wav").stat().st_size > 0
    assert (tmp_path / "score.mid").read_bytes().startswith(b"MThd")
    with pytest.raises(ValueError):
        module.compose_local("")


def test_canvas_scale_up_shape_and_palettes():
    """Canvas conv: native 128x128, 16 palettes, separable decoder."""
    artifact = _artifact("gravion-canvas")
    meta = artifact["meta"]
    assert meta["image_edge"] == 128
    assert meta["latent"] == 24
    assert meta["arch"] == "conv-separable-v1"
    assert meta["channels"] == [64, 48, 32, 24, 16, 16]
    assert len(meta["palettes"]) == 16
    assert "aurora" in meta["palettes"]
    assert meta["training_examples"] >= 12000
    # Separable conv is compact: far fewer stored parameters than
    # the old rank-64 basis head (942,851) for sharper texture.
    assert 150000 <= artifact["parameter_count"] <= 220000
    weights = artifact["weights"]
    assert len(weights["conv_fc"]) == 64 * 8 * 8
    assert len(weights["conv_fc"][0]) == meta["latent"] + 16
    assert len(weights["conv_film"]) == sum(meta["channels"][1:]) * 2
    assert len(weights["conv_pw_out"]) == 3


def test_canvas_native_64_and_every_palette_paints():
    seen = set()
    for palette in image_palettes():
        img = generate_thumbnail(palette, seed=5, size=64)
        assert img.size == (64, 64)
        colours = img.getcolors(maxcolors=1_000_000)
        assert colours is not None and len(colours) > 100
        seen.add(img.tobytes())
    # Every palette paints a visibly different scene.
    assert len(seen) == len(image_palettes())
