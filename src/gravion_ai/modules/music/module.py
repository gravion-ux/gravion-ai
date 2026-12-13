"""MusicModule — tracks, jingles and background scores (Piece 3).

The music module turns a plain-language request into a structured
**music brief** for Gravion Audio, following the same shape as the
other modules (manifest in, `run(ctx, prompt)` out) and adding two
pieces of deterministic logic of its own:

1. **Kind detection.** A request is one of three kinds — a *jingle*
   (a short brand sting), a *score* (background music that sits
   under other content) or a *track* (a standalone piece, the
   default). Detection is keyword-based and deliberately simple,
   mirroring the coder module's task detection: "jingle" means
   jingle; background phrasing ("background music", "underscore",
   "soundtrack", "bgm") means score; anything else is a track.

2. **Brief parsing.** Duration intent ("30 seconds", "2 minutes")
   is extracted into seconds, and mood words from a small fixed
   vocabulary are collected in request order. Anything not stated
   is recorded in the brief as the model default rather than
   invented.

The brief is appended to the deployment's system context together
with the kind guidance. The module is served by **Gravion Audio**,
whose first trained bundle ships at Tier 2 in this piece (see
data/models.json); the runtime's registry check refuses a model
that does not serve the music capability instead of silently
answering with the wrong model.
"""

from __future__ import annotations

import re

from ...registry import ModuleContext, ModuleManifest

KIND_TRACK = "track"
KIND_JINGLE = "jingle"
KIND_SCORE = "score"

KIND_GUIDANCE = {
    KIND_TRACK: """

# Music mode: track
Compose the standalone track described in the brief below. Follow
the deployment's brand and policy context above. Honour the brief's
duration and mood where recorded; where the brief records the model
default, choose what fits the request.""",
    KIND_JINGLE: """

# Music mode: jingle
Compose a short, memorable brand jingle from the brief below:
a simple hook that carries the deployment's name or slogan from
the context above and can be recognised in the first seconds.
Keep it to the brief's duration; a jingle that overruns stops
being a jingle.""",
    KIND_SCORE: """

# Music mode: score
Compose background music from the brief below. It sits under
other content — speech or video — so keep it even and unobtrusive:
no sudden peaks, no hooks competing for attention, and a clean
loop point where the duration allows one.""",
}

_SCORE_PHRASES = (
    "background music",
    "background score",
    "underscore",
    "soundtrack",
    "bgm",
)

# Kind phrases match on word boundaries, like the moods: "bgm"
# buried inside a longer word is not a score request. A negated
# kind ("not a jingle, a full track") is the kind the request
# rules out, so a negator governing the phrase in its clause
# cancels it — the same guard the agentic module gives tools.
# The guard is shared with the moods below: a negated mood
# ("not calm, make it upbeat") is likewise the mood the request
# rules out, not one it asks for.
_SCORE_RES = tuple(
    re.compile(rf"\b{re.escape(phrase)}\b") for phrase in _SCORE_PHRASES
)
_JINGLE_RE = re.compile(r"\bjingle\b")
# "Without" rules a kind or mood out just as "not" does ("a
# track without dark tones" asks for no dark), the same negator
# the image, video and coder modules already carry; music was
# the one module missing it, so a ruled-out mood was recorded
# in the brief as a requested one.
_NEGATOR_RE = re.compile(r"(?:\bno\b|\bnot\b|\bnever\b|\bwithout\b|n't\b)")
_CLAUSE_BREAKS = ".!?;,"


def _negated_before(text: str, match_start: int) -> bool:
    clause_start = (
        max(text.rfind(break_char, 0, match_start) for break_char in _CLAUSE_BREAKS)
        + 1
    )
    words = text[clause_start:match_start].split()
    tail = " ".join(words[-3:])
    return bool(tail) and _NEGATOR_RE.search(tail) is not None


def _kind_named(pattern: re.Pattern[str], text: str) -> bool:
    # A "-free" suffix rules the kind out just as a negator does:
    # "a jingle-free track" names the jingle only to exclude it.
    return any(
        not _negated_before(text, match.start())
        and not text[match.end():].startswith("-free")
        for match in pattern.finditer(text)
    )

# The mood vocabulary the brief understands. Collected in the order
# they appear in the request; anything outside this list is left
# for the model to read from the request itself. Matching is on
# word boundaries: a mood word embedded in a longer word is not a
# mood ("swarm" is not "warm", "epicentre" is not "epic"). A
# negated mood is skipped under the same clause guard as the
# kinds, so "no dark tones, warm and playful" records warm and
# playful only; a mood named again without a negator still counts,
# positioned at that later mention.
MOODS = (
    "upbeat",
    "calm",
    "corporate",
    "epic",
    "lofi",
    "lo-fi",
    "cinematic",
    "playful",
    "dark",
    "warm",
    # The plain feeling words a request states first ("a
    # sad piano melody", "a cheerful jingle") recorded no
    # mood at all, so the brief handed the model a default
    # where the request had stated one.
    "sad",
    "happy",
    "cheerful",
    # The same plain feeling words in their other common
    # forms ("energetic workout music", "romantic song",
    # "peaceful piano", "relaxing tune", "angry metal song")
    # recorded no mood at all.
    "energetic",
    "romantic",
    "peaceful",
    "relaxing",
    "angry",
    # Rain-ballad and production briefs state these moods
    # ("a dreamy nostalgic ballad", "a soulful groovy
    # track", "mellow melancholic strings"); none recorded.
    "dreamy",
    "nostalgic",
    "melancholic",
    "soulful",
    "groovy",
    "mellow",
)

# Genre, instrument and production vocabularies the brief
# understands, collected like the moods (request order, word
# boundaries, negation guard) so a brief such as "a Hindi
# rain ballad, bansuri and piano arpeggio, soft reverb"
# records its shape instead of handing the model defaults.
GENRES = (
    "ballad", "ghazal", "qawwali", "sufi", "bhangra",
    "hip hop", "trap", "house", "techno", "ambient",
    "metal", "country", "jazz", "blues", "reggae",
    "funk", "folk", "pop", "rock", "synthwave",
    "orchestral", "classical", "raga",
)

INSTRUMENTS = (
    "piano", "guitar", "tabla", "sitar", "harmonium",
    "bansuri", "violin", "cello", "saxophone", "trumpet",
    "flute", "drums", "bass", "harmonica", "ukulele",
    "harp", "dhol", "fiddle", "strings", "choir",
)

PRODUCTION_TERMS = (
    "arpeggio", "half-time", "piano roll", "step sequencer",
    "oscillator", "filter", "lfo", "reverb", "delay",
    "mixer", "sidechain", "automation", "quantize",
    "swing", "mastering", "sampler", "synth", "midi",
    "tempo", "eq", "compression",
)

_DURATION_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*-?\s*"
    r"(hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)(?![a-z])",
    re.IGNORECASE,
)
_UNIT_SECONDS = {
    "hour": 3600, "hr": 3600, "h": 3600,
    "minute": 60, "min": 60, "m": 60,
    "second": 1, "sec": 1, "s": 1,
}

# Clock-form durations ("1:30", "1:02:30") state the same length
# as the unit forms. A two-part clock is read as a duration only
# when it cannot be an aspect ratio: the image/video ratio
# parsers accept parts up to 21 with a value between 1:3 and
# 3:1, so "9:16" stays an aspect while "1:30" (30 > 21) and
# "0:45" are durations. A three-part clock is never a ratio.
_CLOCK3_RE = re.compile(r"(?<![0-9:])(\d+):([0-5]\d):([0-5]\d)(?![0-9:])")
_CLOCK2_RE = re.compile(r"(?<![0-9:])(\d+):([0-5]\d)(?![0-9:])")

# Word-form durations ("thirty seconds", "two minutes") state
# the same lengths as the digit forms and are how a request is
# usually spoken; the digit scan alone left them at the model
# default. The article forms count for minutes and hours only:
# "a minute long" is a duration, but "a second version" is an
# ordinal, not one second. "Half a minute" is thirty seconds,
# counted once — the article inside it is not a second minute.
_WORD_ONES = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19,
}
_WORD_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_WORD_NUM_RE = re.compile(
    r"\b((?:"
    + "|".join(_WORD_TENS)
    + r")(?:[-\s](?:one|two|three|four|five|six|seven|eight|nine))?|"
    + "|".join(_WORD_ONES)
    + r")\s*-?\s*(hours?|minutes?|seconds?)\b",
    re.IGNORECASE,
)
_ARTICLE_DURATION_RE = re.compile(
    r"\b(?:a|an)\s+(hours?|minutes?)\b", re.IGNORECASE
)
_HALF_DURATION_RE = re.compile(
    r"\bhalf\s+(?:an?\s+)?(hours?|minutes?)\b", re.IGNORECASE
)


def _word_number_value(text: str) -> int:
    parts = text.lower().replace("-", " ").split()
    return sum(
        _WORD_TENS.get(part, 0) + _WORD_ONES.get(part, 0) for part in parts
    )


def _word_duration_seconds(prompt: str) -> float:
    total = 0.0
    half_spans = []
    for match in _HALF_DURATION_RE.finditer(prompt):
        half_spans.append(match.span())
        total += 0.5 * _UNIT_SECONDS[match.group(1).lower().rstrip("s")]
    for match in _WORD_NUM_RE.finditer(prompt):
        total += _word_number_value(match.group(1)) * _UNIT_SECONDS[
            match.group(2).lower().rstrip("s")
        ]
    for match in _ARTICLE_DURATION_RE.finditer(prompt):
        if any(start <= match.start() < end for start, end in half_spans):
            continue  # the "a minute" inside "half a minute"
        total += _UNIT_SECONDS[match.group(1).lower().rstrip("s")]
    return total


def _clock_seconds(prompt: str) -> int | None:
    total = 0
    found = False
    for match in _CLOCK3_RE.finditer(prompt):
        hours, minutes, seconds = (int(part) for part in match.groups())
        total += hours * 3600 + minutes * 60 + seconds
        found = True
    for match in _CLOCK2_RE.finditer(prompt):
        minutes, seconds = int(match.group(1)), int(match.group(2))
        if 1 <= minutes <= 21 and 1 <= seconds <= 21 and 1 / 3 <= minutes / seconds <= 3:
            continue  # an aspect ratio, not a duration
        total += minutes * 60 + seconds
        found = True
    return total if found else None


def detect_kind(prompt: str) -> str:
    """Classify a music prompt as jingle / score / track."""
    text = prompt.lower()
    if _kind_named(_JINGLE_RE, text):
        return KIND_JINGLE
    if any(_kind_named(pattern, text) for pattern in _SCORE_RES):
        return KIND_SCORE
    return KIND_TRACK


def parse_duration(prompt: str) -> int | None:
    """Extract a requested duration in seconds, or None.

    Compound durations add up ("2 minutes 30 seconds" is 150),
    fractional values count ("1.5 minutes" is 90, not the 300 a
    whole-number scan reads from the "5"), hours are a unit, and
    the compact forms count too ("30s", "1m 30s", "1m30s").
    Clock forms ("1:30", "1:02:30") state the length precisely,
    so a clock reading wins over unit forms in the same request
    rather than adding to them. Word forms ("thirty seconds",
    "a minute long", "half a minute") count alongside the digit
    forms and add up the same way. The video module reuses this
    parser instead of carrying a second copy that could drift
    from it.
    """
    clock = _clock_seconds(prompt)
    if clock is not None:
        return clock
    total = _word_duration_seconds(prompt)
    matches = _DURATION_RE.findall(prompt)
    if not matches and not total:
        return None
    for value, unit in matches:
        key = unit.lower()
        if key not in _UNIT_SECONDS:
            key = key.rstrip("s")
        total += float(value) * _UNIT_SECONDS[key]
    return round(total)


_MOOD_RES = tuple(
    (mood, re.compile(r"\b" + re.escape(mood) + r"\b")) for mood in MOODS
)


def parse_moods(prompt: str) -> list[str]:
    """Collect the brief's mood words, in request order.

    A negated mention ("not calm", "no dark tones") is the mood
    the request rules out, so it is skipped; the mood still counts
    when a later mention carries no negator.
    """
    text = prompt.lower()
    found = []
    for mood, pattern in _MOOD_RES:
        for match in pattern.finditer(text):
            if not _negated_before(text, match.start()):
                found.append((match.start(), mood))
                break
    return [mood for _start, mood in sorted(found)]


def _parse_terms(prompt: str, terms: tuple[str, ...]) -> list[str]:
    text = prompt.lower()
    found = []
    for term in terms:
        for match in re.finditer(r"\b" + re.escape(term) + r"\b", text):
            if not _negated_before(text, match.start()):
                found.append((match.start(), term))
                break
    return [term for _start, term in sorted(found)]


def parse_genres(prompt: str) -> list[str]:
    """Collect the brief's genre words, in request order."""
    return _parse_terms(prompt, GENRES)


def parse_instruments(prompt: str) -> list[str]:
    """Collect the brief's instrument words, in request order."""
    return _parse_terms(prompt, INSTRUMENTS)


def parse_production(prompt: str) -> list[str]:
    """Collect production/synth terms, in request order."""
    return _parse_terms(prompt, PRODUCTION_TERMS)


# Instrument profiles: the natural-sound parameters a brief
# hands to whoever (or whatever) renders the audio. This is a
# planning/classifier brain, not audio synthesis: the profile
# states how an instrument should behave -- attack, decay,
# harmonic content, velocity layers, humanization and space --
# while sampled instruments remain a separate rendering layer.
# (attack, decay, harmonics, velocity, humanization, space)
INSTRUMENT_PROFILES = {
    "piano": ("fast hammer attack", "long natural decay, pedal resonance", "rich harmonics that darken as the note decays", "wide velocity layers, soft notes mellow and loud notes bright", "timing +/-8ms, velocity +/-10, slight chord spread", "medium hall reverb, pre-delay so the attack stays clear"),
    "strings": ("slow bowed attack, faster for short notes", "sustained with gentle release", "warm upper harmonics, vibrato widening on long notes", "bow pressure follows velocity, swells instead of steps", "timing +/-15ms per desk, vibrato rate varies", "large hall reverb, ensemble width"),
    "guitar": ("plucked attack with pick or fingertip noise", "medium decay, muted notes much shorter", "bright harmonics on pluck, mellowing quickly", "velocity changes brightness more than volume", "timing +/-10ms, strums spread across strings", "small room reverb, close and dry for rhythm"),
    "tabla": ("sharp finger attack, resonant bayan bend", "short decay, ringing dayan edge tones", "pitched harmonic overtones tuned to the tonic", "accent strokes much louder than filler strokes", "timing +/-6ms, accents lean into the beat", "dry close sound, very light room"),
    "dhol": ("heavy stick attack on the bass skin", "punchy decay with skin resonance", "deep fundamental with bright rim clicks", "strong accents drive the groove", "timing +/-8ms, swing on offbeats", "outdoor space, short bright reverb"),
    "flute": ("breathy soft attack", "sustained, ends with breath release", "mostly fundamental, gentle second harmonic, breath noise", "velocity adds breath and brightness", "timing +/-12ms, ornament slides between notes", "medium hall, airy tail"),
    "bansuri": ("breathy soft attack with finger slides", "sustained, gamak ornaments between notes", "pure fundamental with breath noise", "soft dynamics, phrases breathe", "timing +/-12ms, slides and grace notes", "medium hall, airy tail"),
    "bass": ("round fingered attack", "sustained low decay", "strong fundamental, harmonics kept low", "even velocity, accents on downbeats", "timing +/-5ms locked to kick", "dry and centred, no reverb"),
    "drums": ("instant stick attack", "kick and snare short, cymbals long", "noise burst plus body resonance", "ghost notes far softer than backbeats", "timing +/-7ms, hats swing, velocity accents", "room reverb on snare, dry kick"),
    "harmonium": ("reed attack with bellows swell", "sustained while bellows pump", "reedy harmonics, slight chorus from paired reeds", "dynamics follow bellows pressure", "timing +/-15ms, chords breathe", "small hall, warm tail"),
    "sitar": ("plucked attack with buzzing bridge", "long shimmering decay, sympathetic strings ring", "bright harmonics plus sympathetic resonance", "velocity brightens the buzz", "timing +/-10ms, meend bends between notes", "medium hall, spacious tail"),
    "violin": ("bowed attack, bite on accents", "sustained, vibrato release", "singing upper harmonics", "bow speed follows phrasing", "timing +/-12ms, vibrato varies", "large hall reverb"),
    "cello": ("bowed attack, slower in low register", "sustained warm release", "deep fundamental, warm harmonics", "swells under the melody", "timing +/-12ms", "large hall reverb"),
    "saxophone": ("tongued attack with breath", "sustained, fall-offs at phrase ends", "rich harmonics, growl at high velocity", "velocity adds edge and vibrato", "timing +/-10ms, scoops into notes", "medium hall, plate-style tail"),
    "trumpet": ("bright tongued attack", "sustained, clean release", "brassy harmonics rising with velocity", "loud notes much brighter", "timing +/-8ms", "large hall reverb"),
    "harmonica": ("breathy reed attack, bends", "sustained with vibrato", "reedy harmonics, cupped-hand wah", "velocity adds grit", "timing +/-12ms, bends into notes", "small room, slap delay"),
    "ukulele": ("bright strummed attack", "short cheerful decay", "light harmonics, little low end", "strum accents pattern the groove", "strums spread, timing +/-10ms", "small bright room"),
    "harp": ("soft plucked attack", "long flowing decay", "glassy harmonics, glissando shimmer", "gentle velocity range", "arpeggios ripple, timing +/-15ms", "large hall, long tail"),
    "fiddle": ("bowed attack with folk bite", "sustained, droning double stops", "bright harmonics, open-string ring", "accent bowing patterns", "timing +/-10ms, ornaments and slides", "small hall, lively room"),
    "choir": ("soft consonant attack", "sustained vowel release", "blended harmonics, no single voice stands out", "swells rather than steps", "entries spread +/-25ms per voice", "cathedral-style long reverb"),
}


def instrument_profiles(prompt: str) -> list[tuple[str, tuple[str, ...]]]:
    """Natural-sound profiles for instruments named in a prompt."""
    return [
        (name, INSTRUMENT_PROFILES[name])
        for name in parse_instruments(prompt)
        if name in INSTRUMENT_PROFILES
    ]


def profile_lines(prompt: str) -> list[str]:
    """One compact natural-sound line per named instrument."""
    labels = ("attack", "decay", "harmonics", "velocity", "humanize", "space")
    return [
        f"- {name}: " + "; ".join(
            f"{label} {value}" for label, value in zip(labels, profile)
        )
        for name, profile in instrument_profiles(prompt)
    ]


def build_brief(prompt: str) -> str:
    """Render the structured music brief for a request."""
    duration = parse_duration(prompt)
    moods = parse_moods(prompt)
    lines = [
        "",
        "",
        "# Music brief",
        f"Kind: {detect_kind(prompt)}",
        f"Duration: {f'{duration} seconds' if duration else 'model default'}",
        f"Mood: {', '.join(moods) if moods else 'model default'}",
    ]
    # Genre/instrument/production lines appear only when the
    # request states them; unstated shape stays unstated
    # rather than recorded as an invented default.
    for label, terms in (
        ("Genre", parse_genres(prompt)),
        ("Instruments", parse_instruments(prompt)),
        ("Production", parse_production(prompt)),
    ):
        if terms:
            lines.append(f"{label}: {', '.join(terms)}")
    profiles = profile_lines(prompt)
    if profiles:
        lines.append("Instrument profiles (natural-sound parameters):")
        lines.extend(profiles)
    lines.append(f"Request: {prompt.strip()}")
    return "\n".join(lines)


# The echo the provider returns when no model has a confident
# match (providers.py), mirrored by the all-in-one module: the
# music module treats it as "the model could not answer", not
# as an answer.
_ECHO_PREFIX = "[gravion-core] You said: "

# Playlist-creation requests ("make a playlist for running").
# The audio seed carries no playlist rows, so these fell through
# to chat and echoed; the module now answers them directly with
# a structured plan. Detection is narrow on purpose: the word
# "playlist" alone is not a creation request ("bgm for the
# lobby playlist" is background music for an existing playlist),
# so a creation verb must govern it or it must be followed by
# "for"/"of" naming what the playlist is for.
_PLAYLIST_RE = re.compile(r"\bplaylist\b")
_PLAYLIST_CREATION_RES = tuple(
    re.compile(rf"\b{re.escape(verb)}\b")
    for verb in ("make", "create", "build", "curate", "generate")
) + (re.compile(r"\bput\s+together\b"),)
_PLAYLIST_FOR_OF_RE = re.compile(r"\bplaylist\s+(?:for|of)\b")

# Activities a playlist is built for, in the order they are
# recognised; the display word heads the plan. High-energy
# activities get a warm-up/peak/cool-down arc, low-energy ones
# a gentle arc, anything else (or none) a neutral arc.
_ACTIVITIES = (
    ("running", "Running", "high"),
    ("run", "Running", "high"),
    ("workout", "Workout", "high"),
    ("gym", "Gym", "high"),
    ("party", "Party", "high"),
    ("driving", "Driving", "high"),
    ("drive", "Driving", "high"),
    ("cycling", "Cycling", "high"),
    ("cycle", "Cycling", "high"),
    ("sleep", "Sleep", "low"),
    ("sleeping", "Sleep", "low"),
    ("study", "Study", "low"),
    ("studying", "Study", "low"),
    ("focus", "Focus", "low"),
    ("reading", "Reading", "low"),
    ("yoga", "Yoga", "low"),
    ("meditation", "Meditation", "low"),
    ("morning", "Morning", "neutral"),
    ("cooking", "Cooking", "neutral"),
    ("walking", "Walking", "neutral"),
    ("walk", "Walking", "neutral"),
)
_ACTIVITY_RES = tuple(
    (word, display, energy, re.compile(rf"\b{re.escape(word)}\b"))
    for word, display, energy in _ACTIVITIES
)

_PLAYLIST_PARTS = {
    "high": (
        "a steady warm-up",
        "a driving middle",
        "a peak track for the hardest stretch",
        "a slower cool-down",
    ),
    "low": (
        "a gentle opener",
        "a steady middle",
        "a warm high point",
        "a quiet closer",
    ),
    "neutral": (
        "an easy opener",
        "a steady middle",
        "a brighter high point",
        "a gentle closer",
    ),
}


def _playlist_named(text: str, match: re.Match[str]) -> bool:
    # A negated or "-free" mention names the playlist only to
    # rule it out, the same guard the kinds carry.
    return not _negated_before(text, match.start()) and not text[
        match.end():
    ].startswith("-free")


def is_playlist_request(prompt: str) -> bool:
    """True when the prompt asks the module to create a playlist."""
    text = prompt.lower()
    for match in _PLAYLIST_RE.finditer(text):
        if not _playlist_named(text, match):
            continue
        before = text[max(0, match.start() - 60):match.start()]
        if any(pattern.search(before) for pattern in _PLAYLIST_CREATION_RES):
            return True
        if _PLAYLIST_FOR_OF_RE.search(text, match.start()):
            return True
    return False


def parse_activity(prompt: str) -> tuple[str | None, str]:
    """The playlist activity, plus its energy.

    Activities win in listed order, not request order: in "my
    morning run" the run is the activity and morning is only
    when it happens, so running beats morning.
    """
    text = prompt.lower()
    for word, display, energy, pattern in _ACTIVITY_RES:
        for match in pattern.finditer(text):
            if not _negated_before(text, match.start()):
                return display, energy
    return None, "neutral"


def playlist_response(prompt: str) -> str | None:
    """Deterministic four-part playlist plan, or None.

    Built from the parsed brief — activity, moods, duration —
    so a playlist request gets a structured plan even though
    the audio model has no playlist training. Track slots are
    described by mood and shape only; no song titles or artists
    are invented.
    """
    if not is_playlist_request(prompt):
        return None
    activity, energy = parse_activity(prompt)
    parts = _PLAYLIST_PARTS[energy]
    duration = parse_duration(prompt)
    if duration is None:
        total = "About 25 minutes"
    elif duration < 60:
        total = f"About {duration} seconds"
    else:
        total = f"About {round(duration / 60)} minutes"
    moods = parse_moods(prompt)
    mood_suffix = f", {', '.join(moods)} throughout" if moods else ""
    head = f"{activity} playlist" if activity else "Playlist"
    return (
        f"{head} in four parts: {parts[0]}, {parts[1]}, {parts[2]}, "
        f"and {parts[3]}. {total}, 5 tracks{mood_suffix}."
    )


def track_plan(prompt: str) -> str:
    """Deterministic track/jingle/score plan for an echoed request.

    When the audio model has no confident match for a music
    request, the module returns the structured plan from the
    parsed brief instead of surfacing the bare echo — in the
    same "plan" voice the audio seed's own completions use.
    """
    kind = detect_kind(prompt)
    moods = parse_moods(prompt)
    mood_text = ", ".join(moods) if moods else "steady"
    duration = parse_duration(prompt)
    dur_text = f"{duration} seconds" if duration else "model default length"
    if kind == KIND_JINGLE:
        plan = (
            f"Jingle plan: {mood_text}, {dur_text}. A short memorable "
            "hook carrying the name or slogan, recognisable in the "
            "first seconds."
        )
    elif kind == KIND_SCORE:
        plan = (
            f"Score plan: {mood_text}, {dur_text}. Even and unobtrusive "
            "background music with a clean loop point."
        )
    else:
        plan = (
            f"Track plan: {mood_text}, {dur_text}. A standalone track "
            "with a clear opening, a steady middle, and a clean ending."
        )
    # Named instruments carry their natural-sound profile, so
    # the plan states how each should behave when rendered.
    profiles = profile_lines(prompt)
    if profiles:
        plan += "\nInstrument profiles:\n" + "\n".join(profiles)
    return plan


class MusicModule:
    def __init__(self, manifest: ModuleManifest):
        self.manifest = manifest

    def compose_local(self, prompt: str, seed: int | None = None,
                      steps: int = 64, tempo: int = 112,
                      output_path=None, midi_path=None) -> dict:
        """Compose a short melody with the tiny trained music model.

        Mood words in the prompt pick the root note; the model
        samples a diatonic melody over a chord loop. Deterministic
        for a given prompt + seed. Returns the token melody and
        note list; WAV/MIDI files are written when paths are given.
        """
        from ...generative import compose_melody, melody_notes
        from ...generative import render_wav, write_midi

        if not prompt or not prompt.strip():
            raise ValueError("prompt must not be empty")
        moods = parse_moods(prompt)
        root = 57 if any(m in ("sad", "dark", "calm") for m in moods) else 60
        melody = compose_melody(steps=steps, seed=seed)
        result = {
            "melody": melody,
            "notes": melody_notes(melody, root=root),
            "root": root,
            "tempo": tempo,
            "moods": moods,
        }
        if output_path is not None:
            result["wav"] = str(render_wav(melody, output_path,
                                           tempo=tempo, root=root))
        if midi_path is not None:
            result["midi"] = str(write_midi(melody, midi_path,
                                            tempo=tempo, root=root))
        return result

    def run(self, ctx: ModuleContext, prompt: str) -> str:
        planned = playlist_response(prompt)
        if planned is not None:
            return planned
        guidance = KIND_GUIDANCE[detect_kind(prompt)]
        messages = [
            {
                "role": "system",
                "content": ctx.system_context + guidance + build_brief(prompt),
            },
            {"role": "user", "content": prompt},
        ]
        out = ctx.provider.complete(messages, model=ctx.model)
        if out.startswith(_ECHO_PREFIX):
            return track_plan(prompt)
        return out
