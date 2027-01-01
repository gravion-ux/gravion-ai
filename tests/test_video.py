import json
import shutil
import subprocess

import pytest

from gravion_ai.errors import ModuleError, ModuleTamperError, ProviderError
from gravion_ai.licensing.modules_sig import (
    build_manifest,
    sign_manifest,
    verify_module,
    write_signed_manifest,
)
from gravion_ai.modules.video.module import (
    MODE_EDIT,
    MODE_GENERATE,
    build_brief,
    detect_mode,
    parse_aspect,
    parse_duration,
    parse_reference_frames,
)
from gravion_ai.modules.video.pipeline import (
    LocalVideoProvider,
    job_from_prompt,
    render_video,
)
from gravion_ai.providers import GravionCoreProvider
from gravion_ai.registry import ModuleContext, default_registry
from gravion_ai.runtime import GravionRuntime

requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH"
)


class RecordingProvider:
    name = "recording"

    def __init__(self):
        self.calls = []

    def complete(self, messages, model=None):
        self.calls.append((list(messages), model))
        return "recorded reply"


def _ctx(provider, model="gravion-video"):
    return ModuleContext("You are Gravion, an AI assistant for Acme.", provider, model=model)


def _assert_real_mp4(path):
    assert path.exists()
    data = path.read_bytes()
    assert len(data) > 0
    assert data[4:8] == b"ftyp"  # MP4 box header — a real container


def _probe(path):
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return None
    out = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries",
         "stream=codec_type,width,height:format=duration",
         "-of", "json", str(path)],
        capture_output=True, text=True,
    )
    return json.loads(out.stdout)


def test_video_instantiates_and_answers():
    module = default_registry().instantiate("video")
    out = module.run(_ctx(GravionCoreProvider()), "a teaser for our app launch")
    assert "a teaser for our app launch" in out


@pytest.mark.parametrize(
    "prompt,expected",
    [
        ("edit: trim the intro", MODE_EDIT),
        ("Edit this video to remove the watermark", MODE_EDIT),
        ("please edit the product demo", MODE_EDIT),
        ("modify: swap the ending for the new logo", MODE_EDIT),
        ("Modify the launch video to be shorter", MODE_EDIT),
        ("a teaser for our app launch", MODE_GENERATE),
        ("make a vertical video for the launch", MODE_GENERATE),
        ("generate a product demo", MODE_GENERATE),
        # Regression: an edit verb aimed at a video anywhere in
        # the request fell through to generation, so an edit
        # request was answered with a new video.
        ("can you edit this video please", MODE_EDIT),
        ("edit my video to remove the watermark", MODE_EDIT),
        ("cut this clip shorter please", MODE_EDIT),
        ("please trim the intro", MODE_EDIT),
        ("shorten this video a little", MODE_EDIT),
        # "Cut" without a determiner is a noun, not an edit verb.
        ("make a director's cut video for the launch", MODE_GENERATE),
        # A negated edit verb asks for a new video instead.
        ("do not edit this video, make a new one", MODE_GENERATE),
        # Regression: change/adjust/fix/crop/rotate aimed at an
        # existing video, and adding something to it, fell
        # through to generation.
        ("change my video's ending", MODE_EDIT),
        ("fix this video please", MODE_EDIT),
        ("crop this video to vertical", MODE_EDIT),
        ("rotate this video", MODE_EDIT),
        ("adjust the brightness of this clip", MODE_EDIT),
        ("add subtitles to this video", MODE_EDIT),
        ("can you fix it please", MODE_EDIT),
        # The same verbs describing new content stay generation:
        # no determiner-governed video noun, no edit.
        ("make a video about changing seasons", MODE_GENERATE),
        ("make a video to fix my posture", MODE_GENERATE),
        ("add this video to my playlist", MODE_GENERATE),
        ("do not change this video, make a new one", MODE_GENERATE),
        # Regression: subtitling, captioning or dubbing an
        # existing video fell through to generation.
        ("subtitle this video", MODE_EDIT),
        ("caption this clip please", MODE_EDIT),
        ("dub this video in hindi", MODE_EDIT),
        ("make a video with subtitles", MODE_GENERATE),
    ],
)
def test_detect_mode(prompt, expected):
    assert detect_mode(prompt) == expected


@pytest.mark.parametrize(
    "prompt,expected",
    [
        ("a 30 second teaser", 30),
        ("a 45-second sting", 45),
        ("a 2 minute product video", 120),
        ("a 3-minute explainer", 180),
        # Regression: compound durations kept only their first
        # part and fractional minutes were misread.
        ("a 1 minute 30 seconds explainer", 90),
        ("a 1.5 minutes teaser", 90),
        # Clock and compact forms count; a 9:16 aspect in the
        # same request is not a duration.
        ("a 1:30 explainer", 90),
        ("a 30s teaser", 30),
        ("a 9:16 video, 30 seconds", 30),
        # Word-form durations count through the shared parser.
        ("a thirty second teaser", 30),
        ("a two minute explainer", 120),
        ("a teaser for our app", None),
        ("a video for the launch", None),
    ],
)
def test_parse_duration(prompt, expected):
    assert parse_duration(prompt) == expected


@pytest.mark.parametrize(
    "prompt,expected",
    [
        ("a teaser at 1920x1080 for the site", "1920x1080"),
        ("a clip, 512 x 512", "512x512"),
        ("a clip, 800 by 600", "800x600"),
        ("a square video for the feed", "1:1"),
        ("a vertical video for the launch", "9:16"),
        ("a portrait video of the founder", "9:16"),
        ("a landscape video of the office", "16:9"),
        # "Horizontal" names the landscape shape in its
        # other word.
        ("a horizontal video of the office", "16:9"),
        ("a wide banner video for the homepage", "21:9"),
        # An explicit size beats a named shape.
        ("a vertical video at 1200x628", "1200x628"),
        # Explicit ratios are the canonical aspect form; they
        # beat named shapes but not explicit pixel sizes.
        ("a 9:16 video for the launch", "9:16"),
        # Regression: the x-written ratio fell through to the
        # named shape / model default, as in the image module.
        ("a landscape 9x16 video", "9:16"),
        ("a 16:9 video for the site", "16:9"),
        ("a 4:5 clip for the feed", "4:5"),
        ("a vertical video at 16:9", "16:9"),
        ("a 9:16 video at 1200x628", "1200x628"),
        # Clock readings and durations are not aspects.
        ("schedule a video at 10:30", None),
        ("a video for 9:16 pm", None),
        ("a 1:30 explainer", None),
        ("a 0:16 video", None),
        ("a teaser for our app", None),
        # Regression: a negated shape is the shape the request
        # rules out; the first non-negated shape governs.
        ("not vertical, landscape please", "16:9"),
        ("a landscape clip, not a square", "16:9"),
        ("not vertical at all", None),
    ],
)
def test_parse_aspect(prompt, expected):
    assert parse_aspect(prompt) == expected


@pytest.mark.parametrize(
    "prompt,expected",
    [
        ("animate frames/intro.png into a teaser", ["frames/intro.png"]),
        (
            "build a video from frames/a.png and frames/b.jpg",
            ["frames/a.png", "frames/b.jpg"],
        ),
        ("use cover.webp as the opening frame", ["cover.webp"]),
        ("edit this video: replace the frame shot.jpeg", ["shot.jpeg"]),
        # A repeated frame is recorded once.
        ("animate logo.png and logo.png again", ["logo.png"]),
        ("a teaser for our app", []),
    ],
)
def test_parse_reference_frames(prompt, expected):
    assert parse_reference_frames(prompt) == expected


def test_brief_records_mode_duration_aspect_frames_and_request():
    brief = build_brief("edit: trim the intro of this 30 second vertical video")
    assert "Mode: edit" in brief
    assert "Duration: 30 seconds" in brief
    assert "Aspect: 9:16" in brief
    assert "Reference frames: none" in brief
    assert "Request: edit: trim the intro of this 30 second vertical video" in brief
    brief = build_brief("animate frames/intro.png into a teaser")
    assert "Mode: generate" in brief
    assert "Duration: model default" in brief
    assert "Aspect: model default" in brief
    assert "Reference frames: frames/intro.png" in brief


@pytest.mark.parametrize(
    "prompt,marker",
    [
        ("a teaser for our app", "Video mode: generate"),
        ("edit: trim the intro", "Video mode: edit"),
    ],
)
def test_video_guidance_and_brief_reach_the_provider(prompt, marker):
    provider = RecordingProvider()
    module = default_registry().instantiate("video")
    out = module.run(_ctx(provider), prompt)
    assert out == "recorded reply"
    (messages, model), = provider.calls
    assert model == "gravion-video"
    assert messages[0]["role"] == "system"
    assert messages[0]["content"].startswith("You are Gravion")
    assert marker in messages[0]["content"]
    assert "# Video brief" in messages[0]["content"]
    assert messages[1] == {"role": "user", "content": prompt}


def test_video_runtime_dev_end_to_end_with_gravion_video(make_config):
    runtime = GravionRuntime(make_config(mode="development", model="gravion-video"))
    assert runtime.resolve_model("video") == "gravion-video"
    out = runtime.video("a 30 second teaser for our app")
    assert "a 30 second teaser for our app" in out


def test_video_runtime_rejects_model_without_video_capability(make_config):
    # Gravion Core serves chat + support, not video: the registry
    # check must refuse rather than answer with the wrong model.
    runtime = GravionRuntime(make_config(mode="development", model="gravion-core"))
    with pytest.raises(ModuleError, match="does not serve"):
        runtime.video("a 30 second teaser for our app")


def test_video_manifest_signs_and_verifies(issuer, video_module_copy):
    payload = build_manifest(
        video_module_copy,
        name="video",
        module_type="video",
        version="0.1.0",
        entrypoint="gravion_ai.modules.video.module:VideoModule",
    )
    write_signed_manifest(video_module_copy, sign_manifest(payload, issuer))
    verified = verify_module(video_module_copy, issuer)
    assert verified["name"] == "video"
    assert verified["type"] == "video"
    assert "module.py" in verified["files"]
    assert "pipeline.py" in verified["files"]


def test_bundled_video_manifest_is_unsigned(issuer):
    import gravion_ai.modules.video as video_pkg
    from pathlib import Path

    with pytest.raises(ModuleTamperError):
        verify_module(Path(video_pkg.__file__).parent, issuer)


# ---------------------------------------------------------------------------
# the render pipeline
# ---------------------------------------------------------------------------

def test_job_from_prompt_defaults():
    job = job_from_prompt("a teaser for our app")
    assert job.mode == MODE_GENERATE
    assert job.duration_seconds == 4
    assert job.aspect == "16:9"
    assert (job.width, job.height) == (1280, 720)
    assert job.reference_frames == ()
    assert job.fps == 24


def test_job_from_prompt_derives_the_full_spec():
    job = job_from_prompt("edit: extend frames/opening.png into a 6 second vertical video")
    assert job.mode == MODE_EDIT
    assert job.duration_seconds == 6
    assert job.aspect == "9:16"
    assert (job.width, job.height) == (720, 1280)
    assert job.reference_frames == ("frames/opening.png",)


def test_job_from_prompt_explicit_size_is_capped_for_the_local_renderer():
    job = job_from_prompt("a 10 second video at 1920x1080")
    assert job.aspect == "1920x1080"
    assert (job.width, job.height) == (1280, 720)


def test_job_from_prompt_explicit_ratio_resolves_to_dimensions():
    job = job_from_prompt("a 10 second video at 4:5")
    assert job.aspect == "4:5"
    assert (job.width, job.height) == (1024, 1280)


def test_job_derivation_is_deterministic():
    prompt = "a 5 second square video from frames/a.png"
    assert job_from_prompt(prompt) == job_from_prompt(prompt)


@requires_ffmpeg
def test_local_render_produces_a_real_mp4(tmp_path):
    out = tmp_path / "teaser.mp4"
    result = LocalVideoProvider().render(
        job_from_prompt("a 2 second teaser for our app"), out
    )
    _assert_real_mp4(out)
    assert result.path == out
    assert result.provider == "gravion-local-renderer"
    assert result.duration_seconds == 2
    assert (result.width, result.height) == (1280, 720)
    probe = _probe(out)
    if probe is not None:
        (stream,) = probe["streams"]
        assert stream["codec_type"] == "video"
        assert (stream["width"], stream["height"]) == (1280, 720)
        assert float(probe["format"]["duration"]) == pytest.approx(2.0, abs=0.6)


@requires_ffmpeg
def test_reference_frame_render(tmp_path):
    frame = tmp_path / "opening.png"
    subprocess.run(
        [shutil.which("ffmpeg"), "-y", "-f", "lavfi",
         "-i", "color=c=red:s=320x240", "-frames:v", "1", str(frame)],
        capture_output=True, text=True, check=True,
    )
    out = tmp_path / "from-frame.mp4"
    result = render_video(f"animate {frame} into a 2 second video", out)
    _assert_real_mp4(out)
    assert result.provider == "gravion-local-renderer"
    probe = _probe(out)
    if probe is not None:
        assert float(probe["format"]["duration"]) == pytest.approx(2.0, abs=0.6)


def test_missing_reference_frame_fails(tmp_path):
    job = job_from_prompt("animate frames/nope.png into a video")
    with pytest.raises(ProviderError, match="reference frame not found"):
        LocalVideoProvider().render(job, tmp_path / "clip.mp4")


def test_over_cap_duration_fails(tmp_path):
    # Long-form is the trained bundle's stitching pipeline, not the
    # local renderer's job — it must refuse, not truncate.
    job = job_from_prompt("a 2 minute product video")
    assert job.duration_seconds == 120
    with pytest.raises(ProviderError, match="long-form"):
        LocalVideoProvider().render(job, tmp_path / "clip.mp4")


@requires_ffmpeg
def test_module_render_delegates_to_the_pipeline(tmp_path):
    module = default_registry().instantiate("video")
    out = tmp_path / "clip.mp4"
    result = module.render("a 2 second teaser for our app", out)
    _assert_real_mp4(out)
    assert result.provider == "gravion-local-renderer"


@requires_ffmpeg
def test_runtime_render_video_goes_through_the_gate_path(make_config, tmp_path):
    runtime = GravionRuntime(make_config(mode="development", model="gravion-video"))
    out = tmp_path / "clip.mp4"
    result = runtime.render_video("a 2 second teaser for our app", out)
    _assert_real_mp4(out)
    assert result.provider == "gravion-local-renderer"
    assert (result.width, result.height) == (1280, 720)


def test_retime_mute_remove_edits_and_widescreen():
    # Regression: retiming, muting and removing something
    # from the video work on the existing footage the same
    # way trimming does.
    assert detect_mode("speed up this video") == MODE_EDIT
    assert detect_mode("slow down this clip") == MODE_EDIT
    assert detect_mode("mute this video") == MODE_EDIT
    assert detect_mode("remove audio from this video") == MODE_EDIT
    assert detect_mode("a video about speeding trains") == MODE_GENERATE
    # Widescreen is the landscape shape's own name.
    assert parse_aspect("widescreen video") == "16:9"


def test_local_renderer_times_out_ffmpeg(monkeypatch, tmp_path):
    import gravion_ai.modules.video.pipeline as pipeline

    monkeypatch.setattr(pipeline.shutil, "which", lambda _name: "ffmpeg")
    captured = {}

    def fake_run(command, **kwargs):
        captured.update(kwargs)
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(pipeline.subprocess, "run", fake_run)
    with pytest.raises(ProviderError, match="ffmpeg timed out"):
        LocalVideoProvider().render(
            job_from_prompt("a 2 second teaser"), tmp_path / "clip.mp4"
        )
    assert captured["timeout"] == 30


def test_local_renderer_reports_ffmpeg_failure(monkeypatch, tmp_path):
    import gravion_ai.modules.video.pipeline as pipeline

    monkeypatch.setattr(pipeline.shutil, "which", lambda _name: "ffmpeg")

    def fake_run(command, **_kwargs):
        return subprocess.CompletedProcess(
            command, 1, stdout="", stderr="encoder exploded"
        )

    monkeypatch.setattr(pipeline.subprocess, "run", fake_run)
    with pytest.raises(ProviderError, match="encoder exploded"):
        LocalVideoProvider().render(
            job_from_prompt("a 2 second teaser"), tmp_path / "clip.mp4"
        )


class EchoProvider:
    name = "echo"

    def complete(self, messages, model=None):
        return f"[gravion-core] You said: {messages[-1]['content']}"


def test_echo_fallback_returns_structured_video_plan():
    # Regression (8 Dec 2026 cycle, 11:01 run): unmatched video
    # requests surfaced the bare provider echo; the module now
    # returns the structured plan from the parsed brief, as the
    # music module already does.
    from gravion_ai.modules.video.module import video_plan

    module = default_registry().instantiate("video")
    prompt = "a 30 second vertical teaser for our app from intro.png"
    out = module.run(_ctx(EchoProvider()), prompt)
    assert out == video_plan(prompt)
    assert out.startswith("Video plan: generate, 30 seconds, aspect 9:16.")
    assert prompt in out
    assert "reference frames: intro.png" in out
    assert "You said:" not in out
    edit = module.run(_ctx(EchoProvider()), "edit: trim the intro")
    assert edit.startswith("Video edit plan:")
    assert "Preserve the footage" in edit
    # A confident model answer passes through untouched.
    assert module.run(_ctx(RecordingProvider()), "a teaser") == "recorded reply"


def test_reverse_loop_stabilize_blur_replace_merge_are_edits():
    # Regression (24 Dec 2026 cycle): reversing, looping,
    # stabilising, watermarking, blurring/replacing inside, or
    # merging existing footage fell through to generation and
    # was answered with a brand-new video, while generation
    # descriptions and negated verbs stay generation.
    for prompt in (
        "reverse this video",
        "loop this clip please",
        "stabilize this video",
        "stabilise the footage",
        "watermark this video",
        "blur the faces in this video",
        "replace the audio in this video",
        "merge these clips into one",
        "join my videos",
    ):
        assert detect_mode(prompt) == MODE_EDIT, prompt
    for prompt in (
        "make a video of a cat reversing",
        "loop a waves video",
        "do not reverse this video, make a new one",
        "a video with a blurred background",
        "a video about merging companies",
        "create a vertical video of a sunrise",
    ):
        assert detect_mode(prompt) == MODE_GENERATE, prompt


def test_post_production_verbs_are_edits_and_resolution_shorthand_parses():
    # Regression (1 Jan 2027 cycle): post-production verbs on
    # existing footage ("color grade this video", "convert
    # this video to mp4") fell through to generation, and
    # resolution shorthand ("1080p", "4K") recorded the model
    # default instead of its pixel size.
    for prompt in (
        "color grade this video",
        "convert this video to mp4",
        "compress this clip",
        "resize this video",
        "transcribe this video",
        "split this video into parts",
        "fade out this clip",
        "zoom into this video",
        "extract audio from this video",
    ):
        assert detect_mode(prompt) == MODE_EDIT, prompt
    for prompt in (
        "do not compress this clip, make a new one",
        "a video about converting files",
        "make a video of a sunrise",
    ):
        assert detect_mode(prompt) == MODE_GENERATE, prompt
    assert parse_aspect("make a 1080p video") == "1920x1080"
    assert parse_aspect("make a 4K video") == "3840x2160"
    assert parse_aspect("720p teaser") == "1280x720"
    assert parse_aspect("not 1080p, 720p please") == "1280x720"
    assert parse_aspect("1920x1080 video") == "1920x1080"
