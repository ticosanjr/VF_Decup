from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vf_decup import aligner, asr, models, phonetics


def _raw_word(
    text: str,
    start_sample: int,
    end_sample: int,
    *,
    probability: float | None = 0.9,
) -> asr.RawAsrWord:
    return asr.RawAsrWord(
        text=text,
        start_sample=start_sample,
        end_sample=end_sample,
        probability=probability,
        no_speech_prob=0.01,
        vad_prob=1.0,
    )


class _FakeModel:
    def __init__(self, segments: list[SimpleNamespace]) -> None:
        self.segments = segments
        self.calls: list[tuple[int, dict[str, object]]] = []

    def transcribe(
        self,
        audio: np.ndarray,
        **kwargs: object,
    ) -> tuple[list[SimpleNamespace], SimpleNamespace]:
        self.calls.append((int(np.asarray(audio).size), dict(kwargs)))
        info = SimpleNamespace(language="pt", language_probability=0.95)
        return list(self.segments), info


class _FakePipeline:
    instances: list[_FakePipeline] = []

    def __init__(self, model: object) -> None:
        self.model = model
        self.calls: list[tuple[int, dict[str, object]]] = []
        _FakePipeline.instances.append(self)

    def transcribe(
        self,
        audio: np.ndarray,
        **kwargs: object,
    ) -> tuple[list[SimpleNamespace], SimpleNamespace]:
        self.calls.append((int(np.asarray(audio).size), dict(kwargs)))
        info = SimpleNamespace(language="pt", language_probability=0.9)
        return [], info


def test_build_macro_chunks_45s_continuous_speech_uses_overlap() -> None:
    sample_rate = asr.ASR_SAMPLE_RATE
    audio = np.zeros(sample_rate * 45, dtype=np.float32)
    bins = 45 * 100
    vad = np.ones(bins, dtype=np.float64)
    rms = np.full(bins, -20.0, dtype=np.float64)
    chunks, non_speech = asr.build_macro_chunks(
        audio,
        vad,
        rms,
        noise_floor_db=-60.0,
    )
    assert non_speech == []
    assert len(chunks) == 2
    assert all(isinstance(chunk, asr.MacroChunk) for chunk in chunks)
    max_samples = int(asr.MACRO_CHUNK_MAX_SEC * sample_rate)
    for chunk in chunks:
        assert chunk.end_sample_16k > chunk.start_sample_16k
        assert chunk.end_sample_16k - chunk.start_sample_16k <= max_samples
    assert chunks[0].start_sample_16k == 0
    assert chunks[-1].end_sample_16k == audio.size
    overlap_expected = int(round(asr.MACRO_CHUNK_OVERLAP_SEC * sample_rate))
    assert chunks[0].overlap_right_samples == overlap_expected
    assert chunks[1].overlap_left_samples == overlap_expected
    assert (
        chunks[0].end_sample_16k - chunks[1].start_sample_16k
        == overlap_expected
    )


def test_build_macro_chunks_45s_continuous_speech_prefers_breath_pause() -> None:
    sample_rate = asr.ASR_SAMPLE_RATE
    audio = np.zeros(sample_rate * 45, dtype=np.float32)
    bins = 45 * 100
    vad = np.ones(bins, dtype=np.float64)
    rms = np.full(bins, -20.0, dtype=np.float64)
    vad[2000:2020] = 0.05
    chunks, non_speech = asr.build_macro_chunks(
        audio,
        vad,
        rms,
        noise_floor_db=-60.0,
    )
    assert non_speech == []
    assert len(chunks) == 2
    split_sample = ((2000 + 2020) // 2) * asr.BIN_SAMPLES_16K
    assert chunks[0].end_sample_16k == split_sample
    assert chunks[1].start_sample_16k == split_sample
    assert chunks[0].overlap_right_samples == 0
    assert chunks[1].overlap_left_samples == 0
    assert chunks[0].start_sample_16k == 0
    assert chunks[-1].end_sample_16k == audio.size
    max_samples = int(asr.MACRO_CHUNK_MAX_SEC * sample_rate)
    assert all(
        chunk.end_sample_16k - chunk.start_sample_16k <= max_samples
        for chunk in chunks
    )


def test_build_macro_chunks_splits_70s_continuous_speech() -> None:
    sample_rate = asr.ASR_SAMPLE_RATE
    audio = np.zeros(sample_rate * 70, dtype=np.float32)
    bins = 70 * 100
    vad = np.ones(bins, dtype=np.float64)
    rms = np.full(bins, -20.0, dtype=np.float64)
    chunks, non_speech = asr.build_macro_chunks(
        audio,
        vad,
        rms,
        noise_floor_db=-60.0,
    )
    assert non_speech == []
    assert len(chunks) >= 3
    max_samples = int(asr.MACRO_CHUNK_MAX_SEC * sample_rate)
    for chunk in chunks:
        assert chunk.end_sample_16k > chunk.start_sample_16k
        assert chunk.end_sample_16k - chunk.start_sample_16k <= max_samples
    assert chunks[0].start_sample_16k == 0
    assert chunks[-1].end_sample_16k == audio.size


def test_deduplicate_overlap_words_keeps_higher_context_occurrence() -> None:
    sample_rate_16k = asr.ASR_SAMPLE_RATE
    sample_rate_48k = models.SAMPLE_RATE
    left_chunk = asr.MacroChunk(
        start_sample_16k=0,
        end_sample_16k=30 * sample_rate_16k,
        overlap_right_samples=8000,
    )
    right_chunk = asr.MacroChunk(
        start_sample_16k=int(29.5 * sample_rate_16k),
        end_sample_16k=45 * sample_rate_16k,
        overlap_left_samples=8000,
    )
    midpoint = int(29.75 * sample_rate_48k)
    duplicate_left = _raw_word(
        "fronteira",
        midpoint - 2400,
        midpoint + 2400,
    )
    duplicate_right = _raw_word(
        "fronteira",
        midpoint - 2400,
        midpoint + 2400,
    )
    unique_left = _raw_word(
        "esquerda",
        int(29.6 * sample_rate_48k) - 2400,
        int(29.6 * sample_rate_48k) + 2400,
    )
    unique_right = _raw_word(
        "direita",
        int(29.8 * sample_rate_48k) - 2400,
        int(29.8 * sample_rate_48k) + 2400,
    )
    deduped = asr.deduplicate_overlap_words(
        [
            (left_chunk, [unique_left, duplicate_left]),
            (right_chunk, [duplicate_right, unique_right]),
        ]
    )
    assert deduped == [unique_left, duplicate_left, unique_right]


def test_build_macro_chunks_breaks_at_long_silence_and_flags_loud_noise() -> None:
    bins = 1000
    audio = np.zeros(bins * 160, dtype=np.float32)
    rms = np.full(bins, -60.0, dtype=np.float64)
    vad = np.ones(bins, dtype=np.float64)
    # Speech 0..6s, loud non-speech 8..9.5s, speech 9.5..12s, quiet 12..13.5s.
    vad[300:450] = 0.05
    rms[300:450] = -12.0
    vad[600:800] = 0.05
    rms[600:800] = -15.0
    vad[800:950] = 1.0
    vad[700:800] = 0.05
    rms[700:800] = -40.0
    chunks, non_speech = asr.build_macro_chunks(
        audio,
        vad,
        rms,
        noise_floor_db=-60.0,
    )
    assert len(non_speech) == 1
    start, end, peak = non_speech[0]
    assert start == 300 * 480
    assert end == 450 * 480
    assert peak == pytest.approx(-12.0)
    assert len(chunks) >= 2


def test_build_macro_chunks_splits_speech_on_one_point_two_second_silence() -> None:
    bins = 1400
    audio = np.zeros(bins * 160, dtype=np.float32)
    vad = np.zeros(bins, dtype=np.float64)
    rms = np.full(bins, -20.0, dtype=np.float64)
    vad[0:600] = 1.0
    vad[800:1400] = 1.0
    chunks, _non_speech = asr.build_macro_chunks(
        audio,
        vad,
        rms,
        noise_floor_db=-60.0,
    )
    assert len(chunks) == 2
    assert chunks[0].end_sample_16k <= 620 * 160
    assert chunks[1].start_sample_16k >= 780 * 160
    assert chunks[0].end_sample_16k < chunks[1].start_sample_16k


def test_compute_vad_probs_10ms_maps_fake_outputs() -> None:
    audio = np.zeros(16000, dtype=np.float32)
    direct = asr.compute_vad_probs_10ms(
        audio,
        vad_probs_fn=lambda _audio: np.linspace(-1.0, 2.0, 100),
    )
    assert direct.shape == (100,)
    assert float(np.min(direct)) == 0.0
    assert float(np.max(direct)) == 1.0

    windowed = asr.compute_vad_probs_10ms(
        audio,
        vad_probs_fn=lambda _audio: np.full((32, 1), 0.75),
    )
    assert windowed.shape == (100,)
    assert np.allclose(windowed, 0.75)

    empty = asr.compute_vad_probs_10ms(
        np.zeros(100, dtype=np.float32),
        vad_probs_fn=lambda _audio: pytest.fail("must not call VAD for <10ms"),
    )
    assert empty.shape == (0,)


def test_compute_vad_probs_10ms_uses_silero_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeVad:
        def __call__(self, padded: np.ndarray) -> np.ndarray:
            assert padded.size % 512 == 0
            return np.full((padded.size // 512, 1), 0.9)

    import faster_whisper.vad as vad_module

    monkeypatch.setattr(vad_module, "get_vad_model", lambda: _FakeVad())
    probs = asr.compute_vad_probs_10ms(np.zeros(2000, dtype=np.float32))
    assert probs.shape == (12,)
    assert np.allclose(probs, 0.9)


def test_transcribe_audio_batched_filters_hallucinations_and_passes_kwargs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(asr, "detect_cuda_available", lambda: False)
    valid_words = [
        SimpleNamespace(word="ola", start=0.10, end=0.30, probability=0.9),
        SimpleNamespace(word="mundo", start=0.35, end=0.55, probability=0.85),
        SimpleNamespace(word="teste", start=0.60, end=0.80, probability=0.8),
    ]
    hallucinated_rate_words = [
        SimpleNamespace(word=f"w{index}", start=1.0 + index * 0.05, end=1.05 + index * 0.05)
        for index in range(6)
    ]
    segments = [
        SimpleNamespace(
            start=0.0,
            end=1.0,
            text="ola mundo teste",
            words=valid_words,
            compression_ratio=1.2,
            no_speech_prob=0.01,
        ),
        SimpleNamespace(
            start=0.0,
            end=1.0,
            text="alucinacao",
            words=valid_words[:2],
            compression_ratio=3.0,
            no_speech_prob=0.01,
        ),
        SimpleNamespace(
            start=1.0,
            end=1.3,
            text="muita coisa rapida",
            words=hallucinated_rate_words,
            compression_ratio=1.1,
            no_speech_prob=0.01,
        ),
    ]
    fake_model = _FakeModel(segments)
    factory_calls: list[tuple[str, str]] = []

    def factory(
        model_size: str,
        *,
        device: str,
        compute_type: str,
    ) -> _FakeModel:
        assert model_size == "large-v3"
        factory_calls.append((device, compute_type))
        return fake_model

    audio = np.zeros(asr.ASR_SAMPLE_RATE * 5, dtype=np.float32)
    rms = np.full(500, -20.0, dtype=np.float64)
    result = asr.transcribe_audio_batched(
        audio,
        rms,
        language="pt",
        glossary=["OpenCode"],
        topic="decupagem",
        initial_prompt="prompt inicial",
        vad_probs_fn=lambda _audio: np.ones(500),
        model_factory=factory,
    )
    assert factory_calls == [("cpu", "int8")]
    assert [word.text for word in result.words] == ["ola", "mundo", "teste"]
    assert result.words[0].start_sample == pytest.approx(0.10 * models.SAMPLE_RATE, abs=2)
    assert result.words[0].vad_prob == pytest.approx(1.0)
    assert result.language == "pt"
    assert result.language_probability == pytest.approx(0.95)
    assert result.duration_sec == pytest.approx(5.0)
    assert result.chunk_count == 1
    assert result.device_requested == "cpu"
    assert result.device_used == "cpu"
    assert result.compute_type == "int8"
    assert result.cuda_fallback_reason is None
    assert result.vad_probs_10ms.shape == (500,)
    _size, kwargs = fake_model.calls[0]
    assert kwargs["word_timestamps"] is True
    assert kwargs["condition_on_previous_text"] is False
    assert "vad_filter" not in kwargs
    assert "beam_size" not in kwargs
    assert "OpenCode" in str(kwargs["hotwords"])
    assert kwargs["initial_prompt"] == "prompt inicial"


def test_transcribe_audio_batched_uses_batched_pipeline_without_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(asr, "detect_cuda_available", lambda: False)
    _FakePipeline.instances.clear()

    class _FakeWhisperModel:
        def __init__(self, model_size: str, *, device: str, compute_type: str) -> None:
            self.model_size = model_size
            self.device = device
            self.compute_type = compute_type

    monkeypatch.setattr(asr, "WhisperModel", _FakeWhisperModel)
    monkeypatch.setattr(asr, "BatchedInferencePipeline", _FakePipeline)
    audio = np.zeros(asr.ASR_SAMPLE_RATE * 2, dtype=np.float32)
    rms = np.full(200, -20.0, dtype=np.float64)
    result = asr.transcribe_audio_batched(
        audio,
        rms,
        vad_probs_fn=lambda _audio: np.ones(200),
    )
    assert result.chunk_count == 1
    assert len(_FakePipeline.instances) == 1
    pipeline = _FakePipeline.instances[0]
    assert isinstance(pipeline.model, _FakeWhisperModel)
    _size, kwargs = pipeline.calls[0]
    assert kwargs["batch_size"] == asr.DEFAULT_CPU_BATCH_SIZE
    assert kwargs["word_timestamps"] is True
    assert kwargs["condition_on_previous_text"] is False
    assert "vad_filter" not in kwargs


def test_transcribe_audio_batched_filters_kwargs_to_installed_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(asr, "detect_cuda_available", lambda: False)

    class _StrictPipeline:
        instances: list[_StrictPipeline] = []

        def __init__(self, model: object) -> None:
            self.model = model
            self.calls: list[dict[str, object]] = []
            _StrictPipeline.instances.append(self)

        def transcribe(
            self,
            audio: np.ndarray,
            *,
            language: str | None = None,
            word_timestamps: bool = False,
            batch_size: int = 8,
        ) -> tuple[list[SimpleNamespace], SimpleNamespace]:
            del audio
            self.calls.append(
                {
                    "language": language,
                    "word_timestamps": word_timestamps,
                    "batch_size": batch_size,
                }
            )
            info = SimpleNamespace(language="pt", language_probability=1.0)
            return [], info

    class _FakeWhisperModel:
        def __init__(self, model_size: str, *, device: str, compute_type: str) -> None:
            del model_size, device, compute_type

    monkeypatch.setattr(asr, "WhisperModel", _FakeWhisperModel)
    monkeypatch.setattr(asr, "BatchedInferencePipeline", _StrictPipeline)
    audio = np.zeros(asr.ASR_SAMPLE_RATE * 2, dtype=np.float32)
    rms = np.full(200, -20.0, dtype=np.float64)
    result = asr.transcribe_audio_batched(
        audio,
        rms,
        glossary=["OpenCode"],
        initial_prompt="prompt inicial",
        vad_probs_fn=lambda _audio: np.ones(200),
    )
    assert result.chunk_count == 1
    assert len(_StrictPipeline.instances) == 1
    assert _StrictPipeline.instances[0].calls == [
        {
            "language": "pt",
            "word_timestamps": True,
            "batch_size": asr.DEFAULT_CPU_BATCH_SIZE,
        }
    ]


def test_transcribe_audio_batched_uses_model_when_pipeline_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(asr, "detect_cuda_available", lambda: False)
    monkeypatch.setattr(asr, "BatchedInferencePipeline", None)
    segments = [
        SimpleNamespace(
            start=0.0,
            end=1.0,
            text="ok",
            words=[SimpleNamespace(word="ok", start=0.2, end=0.4, probability=0.9)],
            compression_ratio=1.0,
            no_speech_prob=0.0,
        )
    ]
    fake_model = _FakeModel(segments)

    class _FakeWhisperModel:
        def __init__(self, model_size: str, *, device: str, compute_type: str) -> None:
            del model_size, device, compute_type
            self._model = fake_model

        def transcribe(self, audio: np.ndarray, **kwargs: object) -> tuple[
            list[SimpleNamespace], SimpleNamespace
        ]:
            return self._model.transcribe(audio, **kwargs)

    monkeypatch.setattr(asr, "WhisperModel", _FakeWhisperModel)
    audio = np.zeros(asr.ASR_SAMPLE_RATE * 2, dtype=np.float32)
    rms = np.full(200, -20.0, dtype=np.float64)
    result = asr.transcribe_audio_batched(
        audio,
        rms,
        vad_probs_fn=lambda _audio: np.ones(200),
    )
    assert result.chunk_count == 1
    assert [word.text for word in result.words] == ["ok"]
    assert len(fake_model.calls) == 1
    _size, kwargs = fake_model.calls[0]
    assert kwargs["word_timestamps"] is True
    assert "batch_size" not in kwargs


def test_transcribe_audio_batched_falls_back_cuda_to_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(asr, "detect_cuda_available", lambda: True)
    segments = [
        SimpleNamespace(
            start=0.0,
            end=1.0,
            text="ok",
            words=[SimpleNamespace(word="ok", start=0.2, end=0.4, probability=0.9)],
            compression_ratio=1.0,
            no_speech_prob=0.0,
        )
    ]
    fake_model = _FakeModel(segments)
    calls: list[tuple[str, str]] = []

    def factory(
        _model_size: str,
        *,
        device: str,
        compute_type: str,
    ) -> _FakeModel:
        calls.append((device, compute_type))
        if device == "cuda":
            raise RuntimeError("cuda boom")
        return fake_model

    audio = np.zeros(asr.ASR_SAMPLE_RATE * 2, dtype=np.float32)
    rms = np.full(200, -20.0, dtype=np.float64)
    result = asr.transcribe_audio_batched(
        audio,
        rms,
        vad_probs_fn=lambda _audio: np.ones(200),
        model_factory=factory,
    )
    assert calls == [("cuda", "float16"), ("cpu", "int8")]
    assert result.device_requested == "cuda"
    assert result.device_used == "cpu"
    assert result.compute_type == "int8"
    assert result.cuda_fallback_reason is not None
    assert "cuda boom" in result.cuda_fallback_reason
    assert [word.text for word in result.words] == ["ok"]


def test_transcribe_audio_batched_without_speech_returns_empty_without_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(asr, "detect_cuda_available", lambda: False)

    def factory(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("model must not be built without speech")

    audio = np.zeros(asr.ASR_SAMPLE_RATE * 2, dtype=np.float32)
    rms = np.full(200, -80.0, dtype=np.float64)
    result = asr.transcribe_audio_batched(
        audio,
        rms,
        vad_probs_fn=lambda _audio: np.zeros(200),
        model_factory=factory,
    )
    assert result.words == []
    assert result.chunk_count == 0
    assert result.vad_probs_10ms.shape == (200,)
    assert result.non_speech_spans == []


def test_alignment_helpers_normalize_numbers_pt_en_it() -> None:
    assert aligner.normalize_token_for_mms("Ação, 21!", "pt") == "acaovinteeum"
    assert aligner.normalize_token_for_mms("123", "pt") == "centoevinteetres"
    assert aligner.normalize_token_for_mms("100", "pt") == "cem"
    assert aligner.normalize_token_for_mms("999", "pt") == "novecentosenoventaenove"
    assert aligner.normalize_token_for_mms("21", "en") == "twentyone"
    assert aligner.normalize_token_for_mms("105", "en") == "onehundredfive"
    assert aligner.normalize_token_for_mms("21", "it") == "ventuno"
    assert aligner.normalize_token_for_mms("28", "it") == "ventotto"
    assert aligner.normalize_token_for_mms("123", "it") == "centoventitre"
    assert aligner.normalize_token_for_mms("perché 7", "it") == "perchesette"
    result = aligner.normalize_token_for_mms("Olá, d'água! 42", "pt")
    assert set(result) <= set("abcdefghijklmnopqrstuvwxyz'*")
    assert result == "olad'aguaquarentaedois"


def test_phonetics_normalize_word_for_mms_technical_terms() -> None:
    normalize = phonetics.normalize_word_for_mms
    assert normalize("2026") == "dois mil e vinte e seis"
    assert normalize("3060") == "tres mil e sessenta"
    assert normalize("v5.5") == "ve cinco ponto cinco"
    assert normalize("4.1") == "quatro ponto um"
    assert normalize("R$ 500") == "quinhentos reais"
    assert normalize("€ 60") == "sessenta euros"
    assert normalize("$ 20") == "vinte dolares"
    assert normalize("80%") == "oitenta por cento"
    expected_acronyms = {
        "MCP": "eme ce pe",
        "API": "a pe i",
        "LLM": "ele ele eme",
        "OBS": "o be esse",
        "SQL": "esse que ele",
        "CPU": "ce pe u",
        "GPU": "ge pe u",
        "CLI": "ce ele i",
        "SDK": "esse de ca",
        "FPS": "efe pe esse",
        "CSV": "ce esse ve",
        "PDF": "pe de efe",
        "HTML": "aga te eme ele",
        "CSS": "ce esse esse",
        "IA": "i a",
        "AI": "ei ai",
        "URL": "u erre ele",
        "VRAM": "ve ram",
        "JSON": "djeison",
        "CUDA": "cuda",
        "NLE": "ene ele e",
        "XML": "xis eme ele",
        "MP4": "eme pe quatro",
        "WAV": "dabliu a ve",
    }
    for acronym, expected in expected_acronyms.items():
        assert normalize(acronym) == expected
    assert normalize("GPT-4o") == "ge pe te quatro o"
    assert normalize("...") == ""
    assert normalize("Olá, d'água! 42") == "ola d'agua quarenta e dois"
    assert normalize("Ação, 21!") == "acao vinte e um"


class _RecordingModel:
    def __init__(self, logits: np.ndarray) -> None:
        self.logits = logits
        self.calls: list[np.ndarray] = []
        self.device = "cpu"

    def __call__(self, waveform: np.ndarray) -> np.ndarray:
        self.calls.append(np.asarray(waveform))
        return self.logits


class _FakeBundle:
    def __init__(self, model: _RecordingModel, tokenizer: dict[str, int]) -> None:
        self._model = model
        self._tokenizer = tokenizer

    def get_model(self) -> _RecordingModel:
        return self._model

    def get_tokenizer(self) -> dict[str, int]:
        return self._tokenizer

    def get_aligner(self) -> None:
        return None


def _strong_logits(
    *,
    token_frames: tuple[int, int, int],
    frames: int = 20,
    vocab_size: int = 4,
) -> np.ndarray:
    logits = np.zeros((frames, vocab_size), dtype=np.float64)
    logits[:, 0] = 8.0
    for frame, token_id in zip(token_frames, (1, 2, 3), strict=True):
        logits[frame, :] = 0.0
        logits[frame, token_id] = 8.0
    return logits


def test_align_words_global_aligns_with_mms_and_is_monotonic() -> None:
    vocab = {"*": 0, "a": 1, "b": 2, "c": 3}
    model = _RecordingModel(_strong_logits(token_frames=(8, 9, 10)))
    bundle = _FakeBundle(model, vocab)
    audio = np.zeros(aligner.ALIGNER_SAMPLE_RATE * 2, dtype=np.float32)
    nodes, error = aligner.align_words_global(
        [_raw_word("abc", 24000, 38400)],
        audio,
        language="pt",
        device="cpu",
        bundle_loader=lambda _device: bundle,
    )
    assert error is None
    assert len(nodes) == 1
    node = nodes[0]
    assert node.text == "abc"
    assert node.norm_text == "abc"
    assert node.align_source == "mms"
    assert node.align_score >= aligner.MIN_ALIGN_CONFIDENCE
    assert node.phonetic_start_sample < node.phonetic_end_sample
    assert node.acoustic_start_sample == node.phonetic_start_sample
    assert node.acoustic_end_sample == node.phonetic_end_sample
    assert node.phonetic_start_sample == 27360
    assert node.phonetic_end_sample == 33120
    assert len(model.calls) == 1


def test_align_words_global_falls_back_on_low_confidence() -> None:
    vocab = {"*": 0, "a": 1, "b": 2, "c": 3}
    model = _RecordingModel(np.zeros((20, 8), dtype=np.float64))
    bundle = _FakeBundle(model, vocab)
    audio = np.zeros(aligner.ALIGNER_SAMPLE_RATE * 2, dtype=np.float32)
    nodes, error = aligner.align_words_global(
        [_raw_word("abc", 24000, 38400)],
        audio,
        language="pt",
        device="cpu",
        bundle_loader=lambda _device: bundle,
    )
    assert error is None
    assert len(nodes) == 1
    node = nodes[0]
    assert node.align_source == "whisper_fallback"
    assert node.align_score == 0.0
    assert node.phonetic_start_sample == 24000
    assert node.phonetic_end_sample == 38400


def test_align_words_global_tokenless_words_and_monotonic_overlap() -> None:
    vocab = {"*": 0, "a": 1, "b": 2, "c": 3}
    model = _RecordingModel(np.ones((10, 4), dtype=np.float64))
    bundle = _FakeBundle(model, vocab)
    audio = np.zeros(aligner.ALIGNER_SAMPLE_RATE * 3, dtype=np.float32)
    words = [
        _raw_word("...", 10000, 20000),
        _raw_word("###", 15000, 16000),
    ]
    nodes, error = aligner.align_words_global(
        words,
        audio,
        language="pt",
        device="cpu",
        bundle_loader=lambda _device: bundle,
    )
    assert error is None
    assert model.calls == []
    assert len(nodes) == 2
    assert all(node.align_source == "whisper_fallback" for node in nodes)
    assert all(node.phonetic_start_sample < node.phonetic_end_sample for node in nodes)
    assert nodes[0].phonetic_end_sample <= nodes[1].phonetic_start_sample


def test_align_words_global_writes_v6_and_compat_caches(tmp_path: Path) -> None:
    vocab = {"*": 0, "a": 1, "b": 2, "c": 3}
    model = _RecordingModel(_strong_logits(token_frames=(8, 9, 10)))
    bundle = _FakeBundle(model, vocab)
    audio = np.zeros(aligner.ALIGNER_SAMPLE_RATE * 2, dtype=np.float32)
    words = [_raw_word("abc", 24000, 38400)]
    nodes, error = aligner.align_words_global(
        words,
        audio,
        work_dir=tmp_path,
        language="pt",
        device="cpu",
        bundle_loader=lambda _device: bundle,
    )
    assert error is None
    cache_path = tmp_path / "mms_aligned_words.json"
    compat_path = tmp_path / "aligned_words.json"
    assert cache_path.is_file()
    assert compat_path.is_file()
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    assert payload["version"] == "6.0"
    assert payload["backend"] == "mms_fa"
    assert len(payload["words"]) == 1
    compat = json.loads(compat_path.read_text(encoding="utf-8"))
    assert compat["version"] == "6.0"
    entries = compat["entries"]
    assert isinstance(entries, dict) and entries
    compat_words = [item for items in entries.values() for item in items]
    assert len(compat_words) == 1
    assert compat_words[0]["text"] == "abc"
    assert compat_words[0]["start_sample"] == nodes[0].phonetic_start_sample
    assert compat_words[0]["end_sample"] == nodes[0].phonetic_end_sample
    assert len(model.calls) == 1

    cached_nodes, cached_error = aligner.align_words_global(
        words,
        audio,
        work_dir=tmp_path,
        language="pt",
        device="cpu",
        bundle_loader=lambda _device: (_ for _ in ()).throw(
            AssertionError("cache hit must not load bundle")
        ),
    )
    assert cached_error is None
    assert [node.model_dump() for node in cached_nodes] == [
        node.model_dump() for node in nodes
    ]
    assert len(model.calls) == 1


def test_align_words_global_subdivides_windows_over_60s() -> None:
    vocab = {"*": 0, "a": 1, "b": 2, "c": 3}
    model = _RecordingModel(_strong_logits(token_frames=(2, 3, 4), frames=10))
    bundle = _FakeBundle(model, vocab)
    audio = np.zeros(aligner.ALIGNER_SAMPLE_RATE * 80, dtype=np.float32)
    words = [
        _raw_word("abc", seconds * models.SAMPLE_RATE, (seconds + 1) * models.SAMPLE_RATE)
        for seconds in range(0, 71, 10)
    ]
    nodes, error = aligner.align_words_global(
        words,
        audio,
        language="pt",
        device="cpu",
        bundle_loader=lambda _device: bundle,
    )
    assert error is None
    assert len(nodes) == len(words)
    assert len(model.calls) >= 2
    for call in model.calls:
        assert call.size <= int(aligner.ALIGN_WINDOW_MAX_SEC * aligner.ALIGNER_SAMPLE_RATE)
    assert all(
        nodes[index].phonetic_end_sample
        <= nodes[index + 1].phonetic_start_sample
        for index in range(len(nodes) - 1)
    )


def test_align_words_global_drift_over_1_5s_falls_back_to_whisper() -> None:
    vocab = {"*": 0, "a": 1, "b": 2, "c": 3}
    model = _RecordingModel(_strong_logits(token_frames=(1, 2, 3), frames=20))
    bundle = _FakeBundle(model, vocab)
    audio = np.zeros(aligner.ALIGNER_SAMPLE_RATE * 8, dtype=np.float32)
    word = _raw_word("abc", 48000, 288000)
    nodes, error = aligner.align_words_global(
        [word],
        audio,
        language="pt",
        device="cpu",
        bundle_loader=lambda _device: bundle,
    )
    assert error is None
    assert aligner.MAX_ALIGN_DRIFT_SEC == 1.5
    node = nodes[0]
    assert node.align_source == "whisper_fallback"
    assert node.align_score == 0.0
    assert node.phonetic_start_sample == 48000
    assert node.phonetic_end_sample == 288000


def test_align_words_global_tokenless_middle_word_preserves_neighbors() -> None:
    vocab = {"*": 0, "a": 1, "b": 2, "c": 3}
    logits = np.zeros((30, 4), dtype=np.float64)
    logits[:, 0] = 8.0
    for frame, token_id in zip(
        (5, 6, 7, 12, 13, 14), (1, 2, 3, 1, 2, 3), strict=True
    ):
        logits[frame, :] = 0.0
        logits[frame, token_id] = 8.0
    model = _RecordingModel(logits)
    bundle = _FakeBundle(model, vocab)
    audio = np.zeros(aligner.ALIGNER_SAMPLE_RATE * 2, dtype=np.float32)
    words = [
        _raw_word("abc", 24000, 48000),
        _raw_word("...", 48000, 60000),
        _raw_word("abc", 60000, 84000),
    ]
    nodes, error = aligner.align_words_global(
        words,
        audio,
        language="pt",
        device="cpu",
        bundle_loader=lambda _device: bundle,
    )
    assert error is None
    assert [node.align_source for node in nodes] == [
        "mms",
        "whisper_fallback",
        "mms",
    ]
    assert all(node.phonetic_start_sample < node.phonetic_end_sample for node in nodes)
    assert nodes[0].phonetic_end_sample <= nodes[1].phonetic_start_sample
    assert nodes[1].phonetic_end_sample <= nodes[2].phonetic_start_sample


def test_align_words_global_retries_cuda_oom_on_cpu_and_clears_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vocab = {"*": 0, "a": 1, "b": 2, "c": 3}
    model = _RecordingModel(np.zeros((1, 4), dtype=np.float64))
    bundle = _FakeBundle(model, vocab)
    audio = np.zeros(aligner.ALIGNER_SAMPLE_RATE * 2, dtype=np.float32)
    calls: list[str] = []
    cleared: list[str] = []

    def fake_forward(model_arg: object, waveform: np.ndarray, device: str) -> np.ndarray:
        del model_arg, waveform
        calls.append(device)
        if device.startswith("cuda"):
            raise RuntimeError("CUDA out of memory")
        return _strong_logits(token_frames=(8, 9, 10))

    monkeypatch.setattr(aligner, "_forward_emissions", fake_forward)
    monkeypatch.setattr(aligner, "_empty_cuda_cache", lambda: cleared.append("clear"))
    nodes, error = aligner.align_words_global(
        [_raw_word("abc", 24000, 38400)],
        audio,
        language="pt",
        device="cuda",
        bundle_loader=lambda _device: bundle,
    )
    assert error is None
    assert calls == ["cuda", "cpu"]
    assert cleared
    assert nodes[0].align_source == "mms"


def test_align_words_global_clears_cuda_cache_per_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vocab = {"*": 0, "a": 1, "b": 2, "c": 3}
    model = _RecordingModel(np.zeros((1, 4), dtype=np.float64))
    bundle = _FakeBundle(model, vocab)
    audio = np.zeros(aligner.ALIGNER_SAMPLE_RATE * 80, dtype=np.float32)
    words = [
        _raw_word("abc", seconds * models.SAMPLE_RATE, (seconds + 1) * models.SAMPLE_RATE)
        for seconds in range(0, 71, 10)
    ]
    forward_calls: list[int] = []
    cleared: list[int] = []

    def fake_forward(model_arg: object, waveform: np.ndarray, device: str) -> np.ndarray:
        del model_arg, device
        forward_calls.append(int(np.asarray(waveform).size))
        return _strong_logits(token_frames=(2, 3, 4), frames=10)

    monkeypatch.setattr(aligner, "_forward_emissions", fake_forward)
    monkeypatch.setattr(aligner, "_empty_cuda_cache", lambda: cleared.append(1))
    nodes, error = aligner.align_words_global(
        words,
        audio,
        language="pt",
        device="cuda",
        bundle_loader=lambda _device: bundle,
    )
    assert error is None
    assert len(nodes) == len(words)
    assert len(forward_calls) >= 2
    assert len(cleared) == len(forward_calls)


def test_align_words_global_empty_and_missing_aligner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert aligner.align_words_global([], np.zeros(16000, dtype=np.float32)) == ([], None)
    monkeypatch.setattr(
        aligner,
        "aligner_status",
        lambda: {"ok": False, "reason": "optional_extra_align_not_installed"},
    )
    nodes, error = aligner.align_words_global(
        [_raw_word("abc", 24000, 38400)],
        np.zeros(16000, dtype=np.float32),
    )
    assert nodes == []
    assert error == "optional_extra_align_not_installed"


def test_aligner_status_probe_and_unload() -> None:
    status = aligner.aligner_status()
    assert status["backend"] == "mms_fa"
    assert status["cache_version"] == "6.0"
    if not status["ok"]:
        assert status["reason"] == "optional_extra_align_not_installed"
    assert aligner.unload_aligner_models() is None

    vocab = {"*": 0, "a": 1, "b": 2, "c": 3}
    model = _RecordingModel(np.zeros((5, 4), dtype=np.float64))
    bundle = _FakeBundle(model, vocab)
    probe = aligner.probe_aligner(
        device="cpu",
        bundle_loader=lambda _device: bundle,
    )
    assert probe["attempted"] is True
    assert probe["ok"] is True
    assert probe["backend"] == "mms_fa"
    assert probe["device_used"] == "cpu"
    assert probe["error"] is None
    assert isinstance(probe["elapsed_ms"], float)
    assert len(model.calls) == 1
    assert len(model.calls[0]) == 8000

    missing = aligner.probe_aligner(device="cpu")
    assert missing["backend"] == "mms_fa"
    if not missing["attempted"]:
        assert missing["reason"] == "optional_extra_align_not_installed"


def test_asr_helpers_build_hotwords_and_glossary_candidates() -> None:
    assert asr.build_hotwords([], "") is None
    assert asr.build_hotwords(["OpenCode", "vf-core"], "decupagem") == (
        "decupagem, OpenCode, vf-core"
    )
    assert asr.build_initial_prompt("pt", ["OpenCode"], "decupagem").startswith(
        "Assunto e termos deste vídeo:"
    )
    clips = [
        models.AtomicClip(
            clip_id=1,
            start_sample=0,
            end_sample=1000,
            text="Eu uso OpenCode aqui. O MCP ajuda muito.",
        )
    ]
    candidates = asr.extract_post_transcript_glossary_candidates(clips)
    assert "OpenCode" in candidates
    assert "MCP" in candidates
