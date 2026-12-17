from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from vf_cut import acoustic, media, models


def _word(
    start: int,
    end: int,
    *,
    word_id: int = 0,
    clip_id: int = 0,
    index_in_clip: int = 0,
    text: str = "palavra",
) -> models.WordNode:
    return models.WordNode(
        word_id=word_id,
        clip_id=clip_id,
        index_in_clip=index_in_clip,
        text=text,
        norm_text=text,
        phonetic_start_sample=start,
        phonetic_end_sample=end,
        acoustic_start_sample=start,
        acoustic_end_sample=end,
    )


def test_compute_rms_and_hf_10ms_silence_and_short_audio() -> None:
    rms, hf = acoustic.compute_rms_and_hf_10ms(np.zeros(16000, dtype=np.float32))
    assert rms.dtype == np.float64
    assert hf.dtype == np.float64
    assert len(rms) == 100
    assert len(hf) == 100
    assert np.all(rms == -80.0)
    assert np.all(hf == -80.0)

    short_rms, short_hf = acoustic.compute_rms_and_hf_10ms(np.ones(159))
    assert short_rms.shape == (0,)
    assert short_hf.shape == (0,)
    assert short_rms.dtype == np.float64
    assert short_hf.dtype == np.float64
    with pytest.raises(ValueError):
        acoustic.compute_rms_and_hf_10ms(np.zeros((2, 160)))


def test_compute_hf_emphasizes_4khz_over_low_tone() -> None:
    sample_rate = 16000
    timestamps = np.arange(sample_rate, dtype=np.float64) / sample_rate
    low_tone = 0.2 * np.sin(2.0 * np.pi * 120.0 * timestamps)
    high_tone = 0.2 * np.sin(2.0 * np.pi * 4000.0 * timestamps)
    _low_rms, low_hf = acoustic.compute_rms_and_hf_10ms(low_tone)
    high_rms, high_hf = acoustic.compute_rms_and_hf_10ms(high_tone)
    assert float(np.mean(high_hf)) > float(np.mean(low_hf)) + 10.0
    assert float(np.mean(high_rms)) > -25.0


def test_noise_floor_estimators_clamp_and_handle_silence() -> None:
    assert acoustic.estimate_noise_floor_db(np.full(50, -80.0)) == -65.0
    assert acoustic.estimate_hf_noise_floor_db(np.full(50, -80.0)) == -75.0
    assert acoustic.estimate_noise_floor_db(np.full(50, -30.0)) == -45.0
    assert acoustic.estimate_hf_noise_floor_db(np.full(50, -30.0)) == -52.0


def test_expand_word_acoustic_bounds_preserves_weak_fricative_on_right_edge() -> None:
    word = _word(4800, 9600)
    rms = np.full(50, -60.0, dtype=np.float64)
    hf = np.full(50, -75.0, dtype=np.float64)
    rms[10:20] = -20.0
    # Bins 20..24 are 4 kHz fricative energy: below broadband cut margin but
    # above the fricative floor margin (+9 dB).
    rms[20:25] = -58.0
    hf[20:25] = -55.0

    expanded = acoustic.expand_word_acoustic_bounds(
        [word],
        rms,
        hf,
        noise_floor_db=-60.0,
        hf_noise_floor_db=-70.0,
        media_samples=48000,
    )
    assert len(expanded) == 1
    assert expanded[0].phonetic_start_sample == 4800
    assert expanded[0].phonetic_end_sample == 25 * acoustic.BIN_SAMPLES_48K
    assert expanded[0].acoustic_start_sample == word.acoustic_start_sample
    assert expanded[0].acoustic_end_sample == word.acoustic_end_sample
    assert expanded[0] is not word


def test_expand_word_acoustic_bounds_respects_neighbor_and_limits() -> None:
    rms = np.full(100, -10.0, dtype=np.float64)
    hf = np.full(100, -30.0, dtype=np.float64)

    touching = [_word(0, 4800, word_id=0), _word(4800, 9600, word_id=1)]
    expanded_touching = acoustic.expand_word_acoustic_bounds(
        touching,
        rms,
        hf,
        noise_floor_db=-60.0,
        hf_noise_floor_db=-70.0,
        media_samples=48000,
    )
    assert expanded_touching[0].phonetic_end_sample == 4800
    assert expanded_touching[1].phonetic_start_sample == 4800
    assert (
        expanded_touching[0].phonetic_end_sample
        <= expanded_touching[1].phonetic_start_sample
    )

    separated = [_word(0, 4800, word_id=0), _word(9600, 14400, word_id=1)]
    expanded_separated = acoustic.expand_word_acoustic_bounds(
        separated,
        rms,
        hf,
        noise_floor_db=-60.0,
        hf_noise_floor_db=-70.0,
        media_samples=48000,
    )
    assert expanded_separated[0].phonetic_end_sample == 7200
    assert expanded_separated[1].phonetic_start_sample == 7200

    single = _word(4800, 9600)
    expanded_single = acoustic.expand_word_acoustic_bounds(
        [single],
        rms,
        hf,
        noise_floor_db=-60.0,
        hf_noise_floor_db=-70.0,
        media_samples=48000,
    )[0]
    assert expanded_single.phonetic_start_sample == 4800 - 8 * acoustic.BIN_SAMPLES_48K
    assert expanded_single.phonetic_end_sample == 9600 + 16 * acoustic.BIN_SAMPLES_48K


def test_expand_word_acoustic_bounds_with_empty_envelopes_is_noop() -> None:
    word = _word(4800, 9600)
    empty = np.empty(0, dtype=np.float64)
    expanded = acoustic.expand_word_acoustic_bounds(
        [word],
        empty,
        empty,
        noise_floor_db=-60.0,
        hf_noise_floor_db=-70.0,
        media_samples=48000,
    )
    assert expanded[0].phonetic_start_sample == 4800
    assert expanded[0].phonetic_end_sample == 9600


def test_snap_coarticulation_cut_picks_lowest_energy_bin() -> None:
    rms = np.full(40, -20.0, dtype=np.float64)
    rms[10] = -62.0
    target = 10 * acoustic.BIN_SAMPLES_48K + 100
    snapped = acoustic.snap_coarticulation_cut(
        target,
        rms,
        window_ms=25,
        min_sample=0,
        max_sample=40 * acoustic.BIN_SAMPLES_48K,
    )
    assert snapped // acoustic.BIN_SAMPLES_48K == 10
    assert snapped == 10 * acoustic.BIN_SAMPLES_48K + acoustic.BIN_SAMPLES_48K // 2

    clamped = acoustic.snap_coarticulation_cut(
        -100,
        np.empty(0, dtype=np.float64),
        window_ms=25,
        min_sample=480,
        max_sample=960,
    )
    assert clamped == 480
    with pytest.raises(ValueError):
        acoustic.snap_coarticulation_cut(
            100,
            rms,
            window_ms=-1,
            min_sample=0,
            max_sample=100,
        )


def test_normalize_audio_linear_mem_silence_and_low_signal() -> None:
    silent, input_db, gain_db, output_db = media.normalize_audio_linear_mem(
        np.zeros(1600, dtype=np.float32)
    )
    assert silent.dtype == np.float32
    assert np.all(silent == 0.0)
    assert input_db == -80.0
    assert gain_db == 0.0
    assert output_db == -80.0
    assert all(np.isfinite([input_db, gain_db, output_db]))

    sample_rate = 16000
    timestamps = np.arange(sample_rate, dtype=np.float64) / sample_rate
    low = 0.01 * np.sin(2.0 * np.pi * 1000.0 * timestamps)
    normalized, input_db, gain_db, output_db = media.normalize_audio_linear_mem(low)
    assert normalized.dtype == np.float32
    assert -44.0 < input_db < -42.5
    assert gain_db == 20.0
    assert output_db == pytest.approx(input_db + gain_db, abs=0.05)
    assert float(np.max(np.abs(normalized))) == pytest.approx(0.1, abs=0.002)


def test_normalize_audio_linear_mem_soft_limits_peaks_and_lower_clamp() -> None:
    impulses = np.zeros(160 * 100, dtype=np.float64)
    impulses[::160] = 0.2
    normalized, input_db, gain_db, output_db = media.normalize_audio_linear_mem(impulses)
    assert normalized.dtype == np.float32
    assert gain_db == pytest.approx(-18.0 - input_db, abs=0.01)
    assert 17.0 < gain_db < 19.0
    assert float(np.max(np.abs(normalized))) <= 1.0
    assert float(np.max(np.abs(normalized))) > 0.85
    assert all(np.isfinite([input_db, gain_db, output_db]))

    loud = np.full(1600, 2.0, dtype=np.float64)
    _normalized_loud, loud_input_db, loud_gain_db, loud_output_db = (
        media.normalize_audio_linear_mem(loud)
    )
    assert loud_gain_db == -12.0
    assert loud_input_db == pytest.approx(6.0206, abs=0.01)
    assert loud_output_db == pytest.approx(loud_input_db + loud_gain_db, abs=0.01)


def test_ensure_analysis_assets_cache_hit_miss_force_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_wav_16k: Callable[..., Path],
) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"fake media payload")
    work = tmp_path / "work"
    media_info = models.MediaInfo(
        path=str(source.resolve()),
        duration_sec=0.5,
        width=1280,
        height=720,
        fps_num=30,
        fps_den=1,
        total_frames=15,
        has_audio=True,
    )
    probe_calls: list[Path] = []
    extract_calls: list[Path] = []

    def fake_probe(path: str | Path) -> models.MediaInfo:
        probe_calls.append(Path(path))
        return media_info

    def fake_extract(
        video_path: str | Path,
        output_path: str | Path,
        *,
        duration_sec: float | None = None,
    ) -> Path:
        del video_path, duration_sec
        extract_calls.append(Path(output_path))
        make_wav_16k(output_path, seconds=0.5, tone_hz=440.0, amplitude=0.01)
        return Path(output_path)

    def forbidden_loudness(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("FFmpeg loudness must not run during analysis")

    monkeypatch.setattr(media, "probe_media", fake_probe)
    monkeypatch.setattr(media, "extract_analysis_wav", fake_extract)
    monkeypatch.setattr(media, "measure_loudness_details", forbidden_loudness)

    assets = media.ensure_analysis_assets(source, work)
    assert assets.cached is False
    assert len(probe_calls) == 1
    assert len(extract_calls) == 1
    assert assets.norm_version == media.NORM_VERSION == "v6_mem_linear_16lufs"
    assert assets.wav_path == work / "analysis_16k.wav"
    assert assets.rms_path == work / "rms_10ms.npy"
    assert assets.hf_rms_path == work / "hf_rms_10ms.npy"
    for path in (
        assets.wav_path,
        assets.rms_path,
        assets.hf_rms_path,
        assets.analysis_json,
        work / "media.json",
    ):
        assert path.is_file()
        assert path.stat().st_size > 0
    assert [path.name for path in work.iterdir() if path.name.startswith(".")] == []

    written = media.load_wav_16k_float32(assets.wav_path)
    expected_rms, expected_hf = acoustic.compute_rms_and_hf_10ms(written)
    np.testing.assert_allclose(np.load(assets.rms_path), expected_rms)
    np.testing.assert_allclose(np.load(assets.hf_rms_path), expected_hf)
    saved_media = models.MediaInfo.model_validate_json(
        (work / "media.json").read_text(encoding="utf-8")
    )
    assert saved_media.applied_gain_db == pytest.approx(assets.applied_gain_db)
    payload = json.loads(assets.analysis_json.read_text(encoding="utf-8"))
    assert payload["norm_version"] == media.NORM_VERSION
    assert payload["source_path"] == str(source.resolve())
    assert payload["applied_gain_db"] == pytest.approx(assets.applied_gain_db)

    hit = media.ensure_analysis_assets(source, work)
    assert hit.cached is True
    assert len(probe_calls) == 1
    assert len(extract_calls) == 1
    assert hit.applied_gain_db == pytest.approx(assets.applied_gain_db)

    forced = media.ensure_analysis_assets(source, work, force=True)
    assert forced.cached is False
    assert len(probe_calls) == 2
    assert len(extract_calls) == 2

    stat = source.stat()
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    invalidated = media.ensure_analysis_assets(source, work)
    assert invalidated.cached is False
    assert len(probe_calls) == 3
    assert len(extract_calls) == 3

    payload = json.loads((work / "analysis.json").read_text(encoding="utf-8"))
    payload["norm_version"] = "legacy"
    (work / "analysis.json").write_text(json.dumps(payload), encoding="utf-8")
    invalidated_norm = media.ensure_analysis_assets(source, work)
    assert invalidated_norm.cached is False
    assert len(probe_calls) == 4
    assert len(extract_calls) == 4


def test_ensure_analysis_assets_missing_file_fails_before_temp_files(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing.mp4"
    work = tmp_path / "work_should_not_exist"
    with pytest.raises(media.MediaError):
        media.ensure_analysis_assets(missing, work)
    assert not work.exists()
