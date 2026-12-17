from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from vf_core.contracts import AudioEnvelope, EditedTranscript

from vf_cut import graph as graph_module
from vf_cut import models, planner, reports


def _media(
    tmp_path: Path,
    *,
    total_frames: int = 300,
    fps_num: int = 30,
    fps_den: int = 1,
) -> models.MediaInfo:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"vf-cut synthetic media")
    duration_sec = total_frames * fps_den / fps_num
    return models.MediaInfo(
        path=str(source),
        duration_sec=duration_sec,
        width=1920,
        height=1080,
        fps_num=fps_num,
        fps_den=fps_den,
        sample_rate=models.SAMPLE_RATE,
        channels=2,
        total_frames=total_frames,
        has_audio=True,
        audio_duration_samples=models.seconds_to_samples(duration_sec),
    )


def _node(
    word_id: int,
    text: str,
    start: int,
    end: int,
    *,
    clip_id: int | None = None,
    index_in_clip: int | None = None,
    align_score: float = 1.0,
    align_source: str = "mms",
    flags: list[str] | None = None,
) -> models.WordNode:
    return models.WordNode(
        word_id=word_id,
        clip_id=word_id if clip_id is None else clip_id,
        index_in_clip=word_id if index_in_clip is None else index_in_clip,
        text=text,
        norm_text="".join(ch for ch in text.lower() if ch.isalnum()),
        phonetic_start_sample=start,
        phonetic_end_sample=end,
        acoustic_start_sample=start,
        acoustic_end_sample=end,
        align_score=align_score,
        align_source=align_source,  # type: ignore[arg-type]
        flags=flags or [],  # type: ignore[arg-type]
    )


def _clip(
    clip_id: int,
    words: list[models.WordNode],
    *,
    kind: str = "speech",
    flags: list[str] | None = None,
    retake_group: int | None = None,
) -> models.AtomicClip:
    if not words:
        return models.AtomicClip(
            clip_id=clip_id,
            kind=kind,  # type: ignore[arg-type]
            start_sample=0,
            end_sample=1,
            flags=flags or [],  # type: ignore[arg-type]
            retake_group=retake_group,
        )
    return models.AtomicClip(
        clip_id=clip_id,
        kind=kind,  # type: ignore[arg-type]
        start_sample=min(word.acoustic_start_sample for word in words),
        end_sample=max(word.acoustic_end_sample for word in words),
        text=" ".join(word.text for word in words),
        flags=flags or [],  # type: ignore[arg-type]
        words=[
            models.Word(
                index=position,
                text=word.text,
                start_sample=word.acoustic_start_sample,
                end_sample=word.acoustic_end_sample,
                probability=word.asr_prob,
            )
            for position, word in enumerate(words)
        ],
        retake_group=retake_group,
    )


def _single_word_graph(
    tmp_path: Path,
    specs: list[tuple[str, int, int]],
    *,
    total_frames: int = 300,
    separate_clips: bool = False,
    sentence_ends: set[int] | None = None,
    rms_value: float = -60.0,
    nodes_overrides: dict[int, dict[str, Any]] | None = None,
) -> tuple[models.MediaInfo, models.WordGraph, Path]:
    media = _media(tmp_path, total_frames=total_frames)
    words: list[models.WordNode] = []
    clips: list[models.AtomicClip] = []
    for index, (text, start, end) in enumerate(specs):
        overrides = (nodes_overrides or {}).get(index, {})
        clip_id = index if separate_clips else 0
        word = _node(
            index,
            text,
            start,
            end,
            clip_id=clip_id,
            index_in_clip=0 if separate_clips else index,
            **overrides,
        )
        if sentence_ends and index in sentence_ends:
            word = word.model_copy(update={"is_sentence_end": True})
        words.append(word)
        if separate_clips:
            clips.append(_clip(index, [word]))
    if not separate_clips:
        clips.append(_clip(0, words))
    graph = models.WordGraph(
        duration_samples=models.seconds_to_samples(media.duration_sec),
        words=words,
        clips=clips,
    )
    work = tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    (work / "media.json").write_text(media.model_dump_json(), encoding="utf-8")
    (work / "word_graph.json").write_text(graph.model_dump_json(), encoding="utf-8")
    bins = max(1, graph.duration_samples // 480)
    np.save(work / "rms_10ms.npy", np.full(bins, rms_value, dtype=np.float64))
    np.save(work / "hf_rms_10ms.npy", np.full(bins, -80.0, dtype=np.float64))
    return media, graph, work


def _grouped_graph(
    tmp_path: Path,
    clip_specs: list[list[tuple[str, int, int]]],
    *,
    total_frames: int = 300,
    rms_value: float = -60.0,
) -> tuple[models.MediaInfo, models.WordGraph, Path]:
    media = _media(tmp_path, total_frames=total_frames)
    words: list[models.WordNode] = []
    clips: list[models.AtomicClip] = []
    word_id = 0
    for clip_id, specs in enumerate(clip_specs):
        clip_words: list[models.WordNode] = []
        for index_in_clip, (text, start, end) in enumerate(specs):
            word = _node(
                word_id,
                text,
                start,
                end,
                clip_id=clip_id,
                index_in_clip=index_in_clip,
            )
            words.append(word)
            clip_words.append(word)
            word_id += 1
        clips.append(_clip(clip_id, clip_words))
    graph = models.WordGraph(
        duration_samples=models.seconds_to_samples(media.duration_sec),
        words=words,
        clips=clips,
    )
    work = tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    (work / "media.json").write_text(media.model_dump_json(), encoding="utf-8")
    (work / "word_graph.json").write_text(graph.model_dump_json(), encoding="utf-8")
    bins = max(1, graph.duration_samples // 480)
    np.save(work / "rms_10ms.npy", np.full(bins, rms_value, dtype=np.float64))
    np.save(work / "hf_rms_10ms.npy", np.full(bins, -80.0, dtype=np.float64))
    return media, graph, work


def _shift_for(plan: models.CutPlan, sample: int) -> int:
    for segment in plan.segments:
        if (
            segment.audio_source_in_sample
            <= sample
            <= segment.audio_source_out_sample
        ):
            return (
                segment.audio_timeline_in_sample
                - segment.audio_source_in_sample
            )
    return 0


def _edited_gap_ms(
    plan: models.CutPlan,
    first_word_end: int,
    second_word_start: int,
) -> float:
    shift_left = _shift_for(plan, first_word_end)
    shift_right = _shift_for(plan, second_word_start)
    return (
        ((second_word_start + shift_right) - (first_word_end + shift_left))
        / models.SAMPLE_RATE
        * 1000.0
    )


def test_graph_builds_clips_flags_and_interleaves_non_speech(
    tmp_path: Path,
) -> None:
    media = _media(tmp_path)
    aligned = [
        _node(
            0,
            "Olá",
            0,
            4800,
            clip_id=0,
            index_in_clip=0,
        ),
        _node(
            1,
            "mundo.",
            9600,
            14400,
            clip_id=0,
            index_in_clip=1,
        ),
        _node(
            2,
            "Outra",
            30000,
            34800,
            clip_id=0,
            index_in_clip=2,
        ),
    ]
    rms = np.full(500, -20.0, dtype=np.float64)
    hf = np.full(500, -80.0, dtype=np.float64)
    built = graph_module.build_word_graph(
        aligned,
        [(18000, 24000, -15.0)],
        rms,
        hf,
        media_samples=media.duration_samples,
    )
    speech = [clip for clip in built.clips if clip.kind == "speech"]
    non_speech = [clip for clip in built.clips if clip.kind == "non_speech_audio"]
    assert len(speech) == 2
    assert len(non_speech) == 1
    assert "NON_SPEECH_AUDIO" in non_speech[0].flags
    assert speech[0].text == "Olá mundo."
    assert speech[1].text == "Outra"
    assert built.words[1].is_sentence_end is True
    assert built.words[2].is_sentence_end is False
    assert [clip.clip_id for clip in built.clips] == list(range(len(built.clips)))
    assert all(word.clip_id >= 0 for word in built.words)


def test_graph_max_25_words_and_av_offset_clamp(tmp_path: Path) -> None:
    media = _media(tmp_path, total_frames=900)
    words = [
        _node(index, f"p{index}", index * 480, index * 480 + 400)
        for index in range(27)
    ]
    rms = np.full(500, -60.0, dtype=np.float64)
    hf = np.full(500, -80.0, dtype=np.float64)
    built = graph_module.build_word_graph(
        words,
        [],
        rms,
        hf,
        media_samples=media.duration_samples,
    )
    speech_clips = [clip for clip in built.clips if clip.kind == "speech"]
    assert [len(clip.words) for clip in speech_clips] == [25, 2]

    shifted = graph_module.build_word_graph(
        words[:1],
        [],
        rms,
        hf,
        media_samples=media.duration_samples,
        av_start_offset_sec=2.0,
    )
    assert shifted.words[0].phonetic_start_sample == 480 * 0 + 24000
    assert shifted.words[0].phonetic_end_sample == 400 + 24000


def test_graph_layer1_flags_hallucinations_fillers_stutter_and_retakes(
    tmp_path: Path,
) -> None:
    media = _media(tmp_path, total_frames=900)
    rms = np.full(900, -20.0, dtype=np.float64)
    hf = np.full(900, -80.0, dtype=np.float64)

    credit = graph_module.build_word_graph(
        [_node(0, "legendas", 0, 2400), _node(1, "por", 2400, 4800)],
        [],
        rms,
        hf,
        media_samples=media.duration_samples,
    )
    assert "HALLUCINATION" in credit.clips[0].flags
    assert all("HALLUCINATION" in word.flags for word in credit.words)

    filler = graph_module.build_word_graph(
        [
            _node(0, "gente", 0, 2400),
            _node(1, "tipo", 2400, 4800),
            _node(2, "ok", 4800, 7200),
        ],
        [],
        rms,
        hf,
        media_samples=media.duration_samples,
    )
    assert "FILLER" in filler.clips[0].flags

    stutter = graph_module.build_word_graph(
        [
            _node(0, "muito", 0, 2400),
            _node(1, "muito", 2400, 4800),
            _node(2, "não", 4800, 7200),
            _node(3, "não", 7200, 9600),
            _node(4, "casa", 9600, 12000),
            _node(5, "casa", 12000, 14400),
        ],
        [],
        rms,
        hf,
        media_samples=media.duration_samples,
    )
    assert "INTERNAL_STUTTER" not in stutter.words[0].flags
    assert "INTERNAL_STUTTER" not in stutter.words[2].flags
    assert "INTERNAL_STUTTER" in stutter.words[4].flags
    assert "INTERNAL_STUTTER" in stutter.clips[0].flags

    cliche = graph_module.build_word_graph(
        [_node(0, "tchau", 0, 2400)],
        [],
        rms,
        hf,
        media_samples=media.duration_samples,
    )
    assert "HALLUCINATION" in cliche.words[0].flags

    echo = graph_module.build_word_graph(
        [_node(0, "OpenCode", 0, 2400), _node(1, "FastAPI", 2400, 4800)],
        [],
        rms,
        hf,
        media_samples=media.duration_samples,
        hotwords="OpenCode, FastAPI",
    )
    assert "HALLUCINATION" in echo.clips[0].flags

    retake_words = [
        _node(index, token, index * 4800, (index + 1) * 4800)
        for index, token in enumerate(
            "vamos fazer isso agora vamos fazer isso de novo".split()
        )
    ]
    retake = graph_module.build_word_graph(
        retake_words,
        [],
        rms,
        hf,
        media_samples=media.duration_samples,
    )
    assert retake.clips[0].retake_group is not None
    assert "RETAKE_CANDIDATE" in retake.clips[0].flags
    assert "INTERNAL_RESTART" in retake.clips[0].flags
    assert any("RETAKE_CANDIDATE" in word.flags for word in retake.words)

    enum_words = [
        _node(index, token, index * 4800, (index + 1) * 4800)
        for index, token in enumerate("não tem MP4 não tem áudio".split())
    ]
    enumeration = graph_module.build_word_graph(
        enum_words,
        [],
        rms,
        hf,
        media_samples=media.duration_samples,
    )
    assert "RETAKE_CANDIDATE" not in enumeration.clips[0].flags
    assert all("RETAKE_CANDIDATE" not in word.flags for word in enumeration.words)


def test_planner_word_and_sentence_spacing_and_no_jump_cut(
    tmp_path: Path,
) -> None:
    _media_info, _graph, work = _single_word_graph(
        tmp_path,
        [("alfa", 0, 48000), ("beta", 67200, 115200)],
        separate_clips=True,
    )
    plan = planner.build_cut_plan(
        work,
        word_gap_ms=30,
        sentence_gap_ms=100,
        min_cut_silence_ms=150,
        inspect_long_gaps=False,
    )
    assert len(plan.segments) == 2
    assert plan.aggressiveness == "tight"
    assert plan.repetition_gate_passed is True
    gap_ms = _edited_gap_ms(plan, 48000, 67200)
    assert 15.0 <= gap_ms <= 50.0
    assert plan.segments[-1].audio_timeline_out_sample == plan.total_timeline_samples

    sentence_dir = tmp_path / "sentence"
    sentence_dir.mkdir()
    _media_s, _graph_s, work_s = _single_word_graph(
        sentence_dir,
        [("alfa.", 0, 48000), ("beta", 67200, 115200)],
        separate_clips=True,
        sentence_ends={0},
    )
    sentence_plan = planner.build_cut_plan(
        work_s,
        word_gap_ms=30,
        sentence_gap_ms=100,
        min_cut_silence_ms=150,
        inspect_long_gaps=False,
    )
    sentence_gap_ms = _edited_gap_ms(sentence_plan, 48000, 67200)
    assert 75.0 <= sentence_gap_ms <= 125.0

    small_dir = tmp_path / "small"
    small_dir.mkdir()
    _media_small, _graph_small, work_small = _single_word_graph(
        small_dir,
        [("alfa", 0, 48000), ("beta", 53760, 101760)],
        separate_clips=True,
    )
    small_plan = planner.build_cut_plan(
        work_small,
        word_gap_ms=30,
        sentence_gap_ms=100,
        min_cut_silence_ms=150,
        inspect_long_gaps=False,
    )
    assert len(small_plan.segments) == 1
    assert _edited_gap_ms(small_plan, 48000, 53760) == pytest.approx(120.0, abs=1.0)


def test_planner_zero_spacing_edge_keeps_valid_spans(tmp_path: Path) -> None:
    _media_info, _graph, work = _single_word_graph(
        tmp_path,
        [("alfa", 0, 48000), ("beta", 67200, 115200)],
        separate_clips=True,
    )
    plan = planner.build_cut_plan(
        work,
        word_gap_ms=0,
        sentence_gap_ms=0,
        min_cut_silence_ms=0,
        inspect_long_gaps=False,
    )
    assert plan.segments
    for segment in plan.segments:
        assert segment.audio_source_out_sample > segment.audio_source_in_sample
        assert segment.audio_timeline_out_sample > segment.audio_timeline_in_sample
    for previous, following in zip(
        plan.segments,
        plan.segments[1:],
        strict=False,
    ):
        assert (
            previous.audio_timeline_out_sample
            == following.audio_timeline_in_sample
        )


def test_planner_excise_wrong_word_middle_and_validate_errors(
    tmp_path: Path,
) -> None:
    _media_info, _graph, work = _single_word_graph(
        tmp_path,
        [("um", 0, 9600), ("dois", 14400, 24000), ("tres", 28800, 38400), ("quatro", 43200, 52800)],
    )
    trim = models.ClipTrim(
        clip_id=0,
        excise_ranges=[
            models.ClipExcision(
                start_word_index=1,
                end_before_word_index=2,
                expected_start_word="dois",
                expected_end_before_word="tres",
            )
        ],
    )
    plan = planner.build_cut_plan(
        work,
        trim_clips=[trim],
        inspect_long_gaps=False,
    )
    transcript = EditedTranscript.model_validate_json(
        (work / "edited_transcript.json").read_text(encoding="utf-8")
    )
    words = [
        word.word
        for sentence in transcript.sentences
        for word in sentence.words
    ]
    assert "dois" not in words
    assert words == ["um", "tres", "quatro"]
    assert plan.applied_trims == [trim]
    assert any(
        removed.reason == "trim"
        for removed in plan.removed_segments
    )

    with pytest.raises(planner.PlannerError, match="trim_word_mismatch"):
        planner.build_cut_plan(
            work,
            trim_clips=[
                models.ClipTrim(
                    clip_id=0,
                    trim_start_at_word_index=1,
                    expected_start_word="errado",
                )
            ],
            inspect_long_gaps=False,
        )
    overlapping = models.ClipTrim(
        clip_id=0,
        excise_ranges=[
            models.ClipExcision(
                start_word_index=1,
                end_before_word_index=3,
            ),
            models.ClipExcision(
                start_word_index=2,
                end_before_word_index=4,
            ),
        ],
    )
    with pytest.raises(planner.PlannerError, match="overlapping_excisions"):
        planner.build_cut_plan(
            work,
            trim_clips=[overlapping],
            inspect_long_gaps=False,
        )


def test_planner_merge_preserves_previous_discards_and_trims(
    tmp_path: Path,
) -> None:
    _media_info, _graph, work = _grouped_graph(
        tmp_path,
        [
            [("um", 0, 9600), ("dois", 14400, 24000), ("tres", 28800, 38400)],
            [
                ("quatro", 43200, 52800),
                ("cinco", 57600, 67200),
                ("seis", 72000, 81600),
            ],
        ],
    )
    trim = models.ClipTrim(
        clip_id=0,
        trim_start_at_word_index=1,
        expected_start_word="dois",
    )
    first = planner.build_cut_plan(
        work,
        trim_clips=[trim],
        inspect_long_gaps=False,
    )
    assert any(item.clip_id == 0 for item in first.applied_trims)
    transcript = EditedTranscript.model_validate_json(
        (work / "edited_transcript.json").read_text(encoding="utf-8")
    )
    first_words = [
        word.word
        for sentence in transcript.sentences
        for word in sentence.words
    ]
    assert "um" not in first_words
    assert "dois" in first_words

    merged = planner.build_cut_plan(
        work,
        update_mode="merge",
        add_discard_clip_ids=[1],
        inspect_long_gaps=False,
    )
    assert 1 in merged.dropped_clip_ids
    assert any(item.clip_id == 0 and item == trim for item in merged.applied_trims)
    assert merged.confirmed_keep_clip_ids == first.confirmed_keep_clip_ids
    merged_transcript = EditedTranscript.model_validate_json(
        (work / "edited_transcript.json").read_text(encoding="utf-8")
    )
    merged_words = [
        word.word
        for sentence in merged_transcript.sentences
        for word in sentence.words
    ]
    assert "um" not in merged_words
    assert "dois" in merged_words
    assert "quatro" not in merged_words


def test_planner_destructive_drop_warning_and_confirmation(
    tmp_path: Path,
) -> None:
    _media_info, _graph, work = _grouped_graph(
        tmp_path,
        [
            [("alfa", 0, 9600), ("beta", 14400, 24000), ("gama", 28800, 38400)],
            [
                ("delta", 43200, 52800),
                ("epsilon", 57600, 67200),
                ("zeta", 72000, 81600),
            ],
        ],
    )
    plan = planner.build_cut_plan(
        work,
        discard_clip_ids=[1],
        inspect_long_gaps=False,
    )
    assert plan.destructive_drop_warnings
    warning = plan.destructive_drop_warnings[0]
    assert warning.clip_id == 1
    assert warning.unique_content_words >= 3
    assert 1 in plan.dropped_clip_ids

    confirmed = planner.build_cut_plan(
        work,
        discard_clip_ids=[1],
        confirm_drop_clip_ids=[1],
        inspect_long_gaps=False,
    )
    assert confirmed.destructive_drop_warnings == []
    assert confirmed.confirm_drop_clip_ids == [1]


def test_planner_coarticulation_snaps_and_sets_fade(
    tmp_path: Path,
) -> None:
    _media_info, _graph, work = _single_word_graph(
        tmp_path,
        [
            ("alfa", 0, 48000),
            ("lixo", 48960, 68160),
            ("beta", 90000, 138000),
        ],
        separate_clips=True,
    )
    rms = np.full(500, -30.0, dtype=np.float64)
    rms[100] = -70.0
    np.save(work / "rms_10ms.npy", rms)
    plan = planner.build_cut_plan(
        work,
        discard_clip_ids=[1],
        word_gap_ms=30,
        min_cut_silence_ms=150,
        inspect_long_gaps=False,
    )
    assert len(plan.segments) == 2
    assert plan.segments[0].fade_out_samples >= 480
    assert plan.segments[0].audio_source_out_sample <= 48960


def test_planner_retake_auto_apply_and_enumeration_no_false_positive(
    tmp_path: Path,
) -> None:
    media = _media(tmp_path, total_frames=900)
    retake_words = [
        _node(index, token, index * 4800, (index + 1) * 4800)
        for index, token in enumerate(
            "vamos fazer isso agora vamos fazer isso de novo".split()
        )
    ]
    retake_graph = models.WordGraph(
        duration_samples=models.seconds_to_samples(media.duration_sec),
        words=retake_words,
        clips=[_clip(0, retake_words)],
    )
    work = tmp_path / "retake"
    work.mkdir()
    (work / "media.json").write_text(media.model_dump_json(), encoding="utf-8")
    (work / "word_graph.json").write_text(
        retake_graph.model_dump_json(),
        encoding="utf-8",
    )
    np.save(work / "rms_10ms.npy", np.full(900, -20.0))
    np.save(work / "hf_rms_10ms.npy", np.full(900, -80.0))
    blocked = planner.build_cut_plan(work, inspect_long_gaps=False)
    assert blocked.repetition_gate_passed is False
    assert blocked.residual_repetitions
    fixed = planner.build_cut_plan(
        work,
        inspect_long_gaps=False,
        auto_apply_safe_actions=True,
    )
    assert fixed.repetition_gate_passed is True
    assert fixed.residual_repetitions == []
    assert fixed.auto_applied_actions

    enum_dir = tmp_path / "enum"
    enum_dir.mkdir()
    enum_media = _media(enum_dir, total_frames=900)
    enum_words = [
        _node(index, token, index * 4800, (index + 1) * 4800)
        for index, token in enumerate("não tem MP4 não tem áudio".split())
    ]
    enum_graph = models.WordGraph(
        duration_samples=models.seconds_to_samples(enum_media.duration_sec),
        words=enum_words,
        clips=[_clip(0, enum_words)],
    )
    enum_work = enum_dir / "work"
    enum_work.mkdir()
    (enum_work / "media.json").write_text(
        enum_media.model_dump_json(),
        encoding="utf-8",
    )
    (enum_work / "word_graph.json").write_text(
        enum_graph.model_dump_json(),
        encoding="utf-8",
    )
    np.save(enum_work / "rms_10ms.npy", np.full(900, -20.0))
    np.save(enum_work / "hf_rms_10ms.npy", np.full(900, -80.0))
    enum_plan = planner.build_cut_plan(enum_work, inspect_long_gaps=False)
    assert enum_plan.repetition_gate_passed is True
    assert enum_plan.residual_repetitions == []


def test_planner_j_l_cut_falls_back_to_hard_without_handle(
    tmp_path: Path,
) -> None:
    for mode in ("j_cut", "l_cut"):
        mode_dir = tmp_path / mode
        mode_dir.mkdir()
        _media_info, _graph, work = _single_word_graph(
            mode_dir,
            [("alfa", 0, 48000), ("beta", 67200, 115200)],
            separate_clips=True,
        )
        plan = planner.build_cut_plan(
            work,
            cut_mode=mode,  # type: ignore[arg-type]
            cut_offset_ms=120,
            handle_check=True,
            inspect_long_gaps=False,
        )
        assert plan.stats.skipped_offsets_count >= 1
        assert plan.stats.applied_offsets_count == 0
        assert all(
            segment.applied_join_in == "hard"
            for segment in plan.segments
        )


def test_reports_build_vf_core_bridge_and_write_all_artifacts(
    tmp_path: Path,
) -> None:
    _media_info, graph, work = _single_word_graph(
        tmp_path,
        [("alfa", 0, 48000), ("beta", 67200, 115200)],
        separate_clips=True,
    )
    plan = planner.build_cut_plan(
        work,
        word_gap_ms=30,
        sentence_gap_ms=100,
        min_cut_silence_ms=150,
        inspect_long_gaps=False,
    )
    edited = reports.build_edited_transcript(plan, graph)
    source = reports.build_source_transcript(plan, graph)
    assert isinstance(edited, EditedTranscript)
    assert isinstance(source, EditedTranscript)
    assert edited.edited_duration_sec == pytest.approx(plan.edited_duration_sec)
    assert [word.word for sentence in edited.sentences for word in sentence.words] == [
        "alfa",
        "beta",
    ]
    rms = np.full(500, -55.0, dtype=np.float64)
    np.save(work / "rms_10ms.npy", rms)
    envelope = reports.build_edited_audio_envelope(plan, rms)
    assert isinstance(envelope, AudioEnvelope)
    assert envelope.sample_rate == 16000
    assert envelope.hop_ms == 10

    reports.write_plan_reports(work, plan, graph, rms)
    for name in (
        "cut_plan.json",
        "cut_audit.md",
        "review_script.md",
        "cut_plan.csv",
        "dropped_clips_diff.md",
        "edited_transcript.json",
    ):
        path = work / name
        assert path.is_file()
        assert path.stat().st_size > 0
    assert models.CutPlan.model_validate_json(
        (work / "cut_plan.json").read_text(encoding="utf-8")
    ).version == "6.0"
    EditedTranscript.model_validate_json(
        (work / "edited_transcript.json").read_text(encoding="utf-8")
    )
    csv_text = (work / "cut_plan.csv").read_text(encoding="utf-8")
    assert "clip_id" in csv_text
    assert "Cortes Arriscados" in (work / "review_script.md").read_text(
        encoding="utf-8"
    )


def test_planner_dry_run_and_errors(tmp_path: Path) -> None:
    _media_info, _graph, work = _single_word_graph(
        tmp_path,
        [("alfa", 0, 48000), ("beta", 67200, 115200)],
        separate_clips=True,
    )
    dry_plan = planner.build_cut_plan(
        work,
        discard_clip_ids=[1],
        dry_run=True,
        inspect_long_gaps=False,
    )
    assert len(dry_plan.segments) == 1
    for name in (
        "cut_plan.json",
        "cut_audit.md",
        "review_script.md",
        "cut_plan.csv",
        "dropped_clips_diff.md",
        "edited_transcript.json",
    ):
        assert not (work / name).exists()
    with pytest.raises(planner.PlannerError, match="no kept words"):
        planner.build_cut_plan(
            work,
            discard_clip_ids=[0, 1],
            inspect_long_gaps=False,
        )
    with pytest.raises(planner.PlannerError, match="analysis_16k.wav"):
        planner.build_cut_plan(
            work,
            verify_audio=True,
            inspect_long_gaps=False,
        )
    with pytest.raises(planner.PlannerError, match="work_dir does not exist"):
        planner.build_cut_plan(tmp_path / "missing", inspect_long_gaps=False)
    json.loads(json.dumps(dry_plan.model_dump(mode="json")))
