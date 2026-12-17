from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from vf_core.contracts import EditedTranscript, JobState
from vf_core.envelope import BaseTimeline
from vf_core.kdenlive import validate_kdenlive_file

from vf_cut import asr, cli, mcp_server, models, setup_local, verify
from vf_cut.aligner import normalize_token_for_mms


@pytest.fixture(scope="session")
def synthetic_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("e2e_media")
    output = directory / "synthetic_video.mp4"
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x180:rate=30:duration=4",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=4",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        "-shortest",
        str(output),
    ]
    subprocess.run(command, check=True, capture_output=True)
    return output


def _fake_transcribe(
    audio: np.ndarray,
    rms: np.ndarray,
    *,
    language: str = "pt",
    model_size: str = "large-v3",
    glossary: object = (),
    topic: str = "",
    initial_prompt: str = "",
    vad_probs_fn: object = None,
    model_factory: object = None,
) -> asr.AsrTranscriptionResult:
    del glossary, topic, initial_prompt, vad_probs_fn, model_factory
    del rms
    words = [
        asr.RawAsrWord("abertura", 12000, 26400, 0.9, 0.0, 1.0),
        asr.RawAsrWord("primeira.", 28800, 43200, 0.9, 0.0, 1.0),
        asr.RawAsrWord("frase", 62400, 76800, 0.9, 0.0, 1.0),
        asr.RawAsrWord("secreta", 79200, 93600, 0.9, 0.0, 1.0),
        asr.RawAsrWord("unica", 96000, 110400, 0.9, 0.0, 1.0),
        asr.RawAsrWord("final.", 139200, 153600, 0.9, 0.0, 1.0),
    ]
    bins = max(0, int(audio.size // 160))
    return asr.AsrTranscriptionResult(
        words=words,
        vad_probs_10ms=np.ones(bins, dtype=np.float64),
        non_speech_spans=[],
        language=language,
        language_probability=0.98,
        duration_sec=audio.size / asr.ASR_SAMPLE_RATE,
        model_size=model_size,
        device_used="cpu",
        device_requested="cpu",
        compute_type="int8",
        cuda_fallback_reason=None,
        chunk_count=1,
    )


def _fake_align(
    words: list[asr.RawAsrWord],
    audio: np.ndarray,
    *,
    work_dir: Path | None = None,
    language: str = "pt",
    device: str = "auto",
    bundle_loader: object = None,
) -> tuple[list[models.WordNode], str | None]:
    del audio, work_dir, device, bundle_loader
    nodes: list[models.WordNode] = []
    for index, word in enumerate(words):
        nodes.append(
            models.WordNode(
                word_id=index,
                clip_id=0,
                index_in_clip=index,
                text=word.text,
                norm_text=normalize_token_for_mms(word.text, language),
                phonetic_start_sample=word.start_sample,
                phonetic_end_sample=word.end_sample,
                acoustic_start_sample=word.start_sample,
                acoustic_end_sample=word.end_sample,
                asr_prob=word.probability,
                align_score=0.95,
                align_source="mms",
            )
        )
    return nodes, None


def _fake_verify(
    plan: models.CutPlan,
    graph: models.WordGraph,
    audio_16k: np.ndarray,
    work_dir: Path,
    **kwargs: object,
) -> models.VerifySummary:
    del graph, audio_16k, kwargs
    signature = verify.compute_plan_signature(plan)
    report_path = work_dir / "verify_report.json"
    script_path = work_dir / "verify_script.md"
    summary = models.VerifySummary(
        dead_silences_count=0,
        dead_silences=[],
        heard_repetitions_count=0,
        heard_repetitions=[],
        elapsed_sec=0.01,
        verify_script_path=str(script_path),
        verify_report_path=str(report_path),
        plan_signature=signature,
        incremental_chunks_reused=0,
        incremental_chunks_transcribed=0,
    )
    report_path.write_text(
        json.dumps(summary.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    script_path.write_text(
        "# Verify Script\n\n## Problemas Ouvidos no Áudio Editado\n\n"
        "- Nenhuma repetição ouvida.\n",
        encoding="utf-8",
    )
    return summary


@pytest.fixture(autouse=True)
def _disable_shared_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mcp_server, "_shared_cache_enabled", lambda: False)


@pytest.fixture
def fake_models(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
    calls: dict[str, list[str]] = {
        "transcribe": [],
        "align": [],
        "unload_asr": [],
        "unload_aligner": [],
    }

    def transcribe(*args: object, **kwargs: object) -> asr.AsrTranscriptionResult:
        calls["transcribe"].append("called")
        return _fake_transcribe(*args, **kwargs)

    def align(*args: object, **kwargs: object) -> tuple[list[models.WordNode], str | None]:
        calls["align"].append("called")
        return _fake_align(*args, **kwargs)

    monkeypatch.setattr(mcp_server, "transcribe_audio_batched", transcribe)
    monkeypatch.setattr(mcp_server, "align_words_global", align)
    monkeypatch.setattr(
        mcp_server,
        "unload_asr_models",
        lambda: calls["unload_asr"].append("called"),
    )
    monkeypatch.setattr(
        mcp_server,
        "unload_aligner_models",
        lambda: calls["unload_aligner"].append("called"),
    )
    monkeypatch.setattr(verify, "run_read_only_verify", _fake_verify)
    monkeypatch.setattr(
        mcp_server.aligner,
        "aligner_status",
        lambda: {
            "ok": True,
            "torch": True,
            "torchaudio": True,
            "mms_fa": True,
            "cuda": False,
            "backend": "mms_fa",
            "cache_version": "6.0",
        },
    )
    monkeypatch.setattr(
        mcp_server.aligner,
        "probe_aligner",
        lambda **_kwargs: {
            "attempted": True,
            "ok": True,
            "device_used": "cpu",
            "backend": "mms_fa",
            "elapsed_ms": 1.0,
            "error": None,
        },
    )
    monkeypatch.setattr(
        mcp_server,
        "compute_vad_probs_10ms",
        lambda audio: np.ones(max(1, int(np.asarray(audio).size // 160))),
    )
    return calls


def test_e2e_mcp_flow_and_cli(
    synthetic_video: Path,
    tmp_path: Path,
    fake_models: dict[str, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    health = mcp_server._health_impl(str(tmp_path / "health_work"))
    assert health["ok"] is True
    assert health["vad_ok"] is True
    assert health["aligner"]["probe"]["ok"] is True
    assert health["package_version"] == "6.0.0"

    work = tmp_path / "work"
    analyzed = mcp_server._analyze_impl(
        str(synthetic_video),
        str(work),
        language="pt",
        model_size="large-v3",
        glossary=["OpenCode"],
        topic="decupagem",
    )
    assert analyzed["ok"] is True
    assert analyzed["clip_count"] >= 1
    assert fake_models["transcribe"] == ["called"]
    assert fake_models["align"] == ["called"]
    assert fake_models["unload_asr"] == ["called"]
    assert fake_models["unload_aligner"] == ["called"]
    for name in (
        "word_graph.json",
        "transcript.json",
        "clips.json",
        "analysis.json",
        "manifest.json",
        "hf_rms_10ms.npy",
    ):
        assert (work / name).is_file()
    graph = models.WordGraph.model_validate_json(
        (work / "word_graph.json").read_text(encoding="utf-8")
    )
    assert graph.version == "6.0"
    assert graph.words
    assert graph.clips

    cached = mcp_server._analyze_impl(
        str(synthetic_video),
        str(work),
        language="pt",
        model_size="large-v3",
        glossary=["OpenCode"],
        topic="decupagem",
    )
    assert cached["ok"] is True
    assert cached["cached"] is True
    assert fake_models["transcribe"] == ["called"]

    transcript_page = mcp_server._transcript_impl(
        str(work),
        0,
        40,
        include_words=True,
    )
    assert transcript_page["ok"] is True
    assert transcript_page["read_progress"]["complete"] is True
    assert transcript_page["clips"]

    located = mcp_server._locate_phrase_impl(str(work), "frase")
    assert located["ok"] is True
    assert located["count"] >= 1

    planned = mcp_server.cut_plan.fn(
        str(work),
        word_gap_ms=40,
        sentence_gap_ms=110,
        min_cut_silence_ms=160,
        edge_guard_ms=15,
        verify_audio=True,
        inspect_long_gaps=False,
    )
    assert planned["ok"] is True
    assert planned["verify_passed"] is True
    assert planned["repetition_gate_passed"] is True
    assert planned["stats"]["segment_count"] >= 1
    plan = models.CutPlan.model_validate_json(
        (work / "cut_plan.json").read_text(encoding="utf-8")
    )
    assert plan.version == "6.0"
    assert plan.spacing.word_gap_ms == 40
    assert plan.spacing.sentence_gap_ms == 110
    assert plan.spacing.min_cut_silence_ms == 160
    assert plan.verify_summary is not None

    output = tmp_path / "output"
    exported = mcp_server._export_impl(
        str(work),
        str(output),
        ["kdenlive"],
        require_verify=True,
    )
    assert exported["ok"] is True
    assert exported["outputs"]
    job_state = JobState.model_validate_json(
        Path(exported["job_state_path"]).read_text(encoding="utf-8")
    )
    assert job_state.layout_version == 2
    assert "cut" in job_state.completed_stages
    base_timeline = BaseTimeline.model_validate_json(
        Path(exported["base_timeline_path"]).read_text(encoding="utf-8")
    )
    assert base_timeline.tracks
    edited = EditedTranscript.model_validate_json(
        Path(exported["edited_transcript_path"]).read_text(encoding="utf-8")
    )
    assert edited.sentences
    assert Path(exported["source_transcript_path"]).is_file()
    EditedTranscript.model_validate_json(
        Path(exported["source_transcript_path"]).read_text(encoding="utf-8")
    )
    assert Path(exported["audio_envelope_path"]).is_file()
    assert Path(exported["edited_script_path"]).is_file()
    final_kdenlive = Path(exported["kdenlive_final_path"])
    assert final_kdenlive.is_file()
    assert final_kdenlive.name.endswith("_final.kdenlive")
    assert Path(exported["kdenlive_stage_path"]).is_file()
    assert validate_kdenlive_file(final_kdenlive)["video_clips"] >= 1

    reuse = mcp_server._reuse_or_status_impl(str(synthetic_video))
    assert "cache_dir" in reuse
    assert (
        reuse.get("ok") is True
        or reuse.get("reason") == "shared_cache_disabled"
    )

    cli_work = tmp_path / "cli_work"
    assert cli.main(["analyze", str(synthetic_video), str(cli_work)]) == 0
    capsys.readouterr()
    assert cli.main(["transcript", str(cli_work), "--limit", "40"]) == 0
    capsys.readouterr()
    assert (
        cli.main(
            [
                "plan",
                str(cli_work),
                "--word-gap-ms",
                "40",
                "--sentence-gap-ms",
                "110",
                "--min-cut-silence-ms",
                "160",
                "--edge-guard-ms",
                "15",
                "--verify-audio",
                "--no-inspect-long-gaps",
            ]
        )
        == 0
    )
    plan_payload = json.loads(capsys.readouterr().out)
    assert plan_payload["ok"] is True
    cli_output = tmp_path / "cli_output"
    assert (
        cli.main(
            [
                "export",
                str(cli_work),
                "--output-dir",
                str(cli_output),
            ]
        )
        == 0
    )
    export_payload = json.loads(capsys.readouterr().out)
    assert export_payload["ok"] is True
    assert Path(export_payload["kdenlive_final_path"]).is_file()
    assert cli.main(["health", "--no-probe-aligner"]) == 0
    capsys.readouterr()


def test_cut_analyze_aligner_error_does_not_write_manifest(
    synthetic_video: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mcp_server, "transcribe_audio_batched", _fake_transcribe)
    monkeypatch.setattr(
        mcp_server,
        "align_words_global",
        lambda *_args, **_kwargs: ([], "optional_extra_align_not_installed"),
    )
    monkeypatch.setattr(mcp_server, "unload_asr_models", lambda: None)
    monkeypatch.setattr(mcp_server, "unload_aligner_models", lambda: None)
    work = tmp_path / "aligner_fail"
    payload = mcp_server._analyze_impl(str(synthetic_video), str(work))
    assert payload["ok"] is False
    assert payload["error_code"] == "aligner_unavailable"
    assert payload["fix_hint"]
    assert not (work / "manifest.json").exists()
    assert not (work / "word_graph.json").exists()


def test_cut_analyze_sample_only_does_not_write_transcript_or_graph(
    synthetic_video: Path,
    tmp_path: Path,
    fake_models: dict[str, list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        mcp_server,
        "sample_audio_for_glossary",
        lambda *_args, **_kwargs: {
            "ok": True,
            "sample_only": True,
            "clip_count": 1,
            "sample_sec": 1.0,
            "sample_text": "Eu uso FastAPI aqui.",
            "cuda_fallback_reason": None,
            "next_step": "sample",
        },
    )
    work = tmp_path / "sample_only"
    payload = mcp_server._analyze_impl(
        str(synthetic_video),
        str(work),
        sample_only=True,
        glossary=["OpenCode"],
    )
    assert payload["ok"] is True
    assert payload["sample_only"] is True
    assert "FastAPI" in payload["sample_text"]
    assert "FastAPI" in payload["post_glossary_candidates"]
    assert not (work / "transcript.json").exists()
    assert not (work / "word_graph.json").exists()
    assert not (work / "manifest.json").exists()


def test_export_fail_closed_gates(
    synthetic_video: Path,
    tmp_path: Path,
    fake_models: dict[str, list[str]],
) -> None:
    work = tmp_path / "gates_work"
    analyzed = mcp_server._analyze_impl(str(synthetic_video), str(work))
    assert analyzed["ok"] is True

    incomplete = mcp_server.cut_plan.fn(str(work), require_full_read=True)
    assert incomplete["ok"] is False
    assert incomplete["error_code"] == "incomplete_transcript_read"

    mcp_server._transcript_impl(str(work), 0, 40)
    no_verify = mcp_server.cut_plan.fn(
        str(work),
        verify_audio=False,
        inspect_long_gaps=False,
        max_pause_ms=75,
        min_silence_ms=200,
    )
    assert no_verify["ok"] is True
    assert no_verify["verify_summary"] is None
    plan = models.CutPlan.model_validate_json(
        (work / "cut_plan.json").read_text(encoding="utf-8")
    )
    assert plan.spacing.word_gap_ms == 75
    assert plan.spacing.min_cut_silence_ms == 200
    verify_blocked = mcp_server._export_impl(
        str(work),
        str(tmp_path / "blocked_output"),
        ["kdenlive"],
        require_verify=True,
    )
    assert verify_blocked["ok"] is False
    assert verify_blocked["error_code"] == "verify_not_run"

    discarded = mcp_server.cut_plan.fn(
        str(work),
        discard_clip_ids=[1],
        verify_audio=False,
        inspect_long_gaps=False,
    )
    assert discarded["ok"] is True
    assert discarded["destructive_drop_warnings"]
    destructive = mcp_server._export_impl(
        str(work),
        str(tmp_path / "blocked_destructive"),
        ["kdenlive"],
        require_verify=False,
    )
    assert destructive["ok"] is False
    assert destructive["error_code"] == "destructive_drop_unconfirmed"


def test_setup_local_installs_mcp_and_testar_vfdecup_command(
    tmp_path: Path,
) -> None:
    target = tmp_path / "Projeto"
    summary = setup_local.run(target, create=True, self_check=False)
    assert summary["ok"] is True
    assert (target / "opencode.json").is_file()
    config = json.loads((target / "opencode.json").read_text(encoding="utf-8"))
    assert "vf-cut" in config["mcp"]
    command = target / ".opencode" / "commands" / "testarVFDecup.md"
    compat_command = target / ".opencode" / "command" / "testarVFDecup.md"
    assert command.is_file()
    assert compat_command.is_file()
    body = command.read_text(encoding="utf-8")
    assert "description:" in body
    for tool_name in (
        "cut_health",
        "cut_analyze",
        "cut_transcript",
        "cut_locate_phrase",
        "cut_plan",
        "cut_export",
        "cut_reuse_or_status",
    ):
        assert tool_name in body
    assert summary["test_command"] == str(command.resolve())
    repo_root = Path(__file__).resolve().parents[1]
    unified_bat = (repo_root / "vf-cut.bat").read_text(encoding="utf-8")
    for token in (
        "--extra align",
        "vf_cut.setup_local",
        "/testarVFDecup",
        "pytest -q",
        ":install",
        ":prepare",
        ":test",
    ):
        assert token in unified_bat
    assert "vf-cut.bat" in (
        repo_root / "instalar_vf_cut.bat"
    ).read_text(encoding="utf-8")
    assert "vf-cut.bat" in (
        repo_root / "preparar_pasta_vf_cut.bat"
    ).read_text(encoding="utf-8")


def test_repetition_gate_blocks_export(
    synthetic_video: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repeated = _fake_transcribe(np.zeros(16000, dtype=np.float32), np.zeros(100))

    def repeated_transcribe(*_args: object, **_kwargs: object) -> asr.AsrTranscriptionResult:
        result = repeated
        result.words = [
            asr.RawAsrWord("repete", 48000, 60000, 0.9, 0.0, 1.0),
            asr.RawAsrWord("repete", 62400, 74400, 0.9, 0.0, 1.0),
        ]
        return result

    monkeypatch.setattr(mcp_server, "transcribe_audio_batched", repeated_transcribe)
    monkeypatch.setattr(mcp_server, "align_words_global", _fake_align)
    monkeypatch.setattr(mcp_server, "unload_asr_models", lambda: None)
    monkeypatch.setattr(mcp_server, "unload_aligner_models", lambda: None)
    work = tmp_path / "repeat_work"
    assert mcp_server._analyze_impl(str(synthetic_video), str(work))["ok"] is True
    mcp_server._transcript_impl(str(work), 0, 40)
    planned = mcp_server.cut_plan.fn(
        str(work),
        verify_audio=False,
        inspect_long_gaps=False,
    )
    assert planned["ok"] is True
    assert planned["repetition_gate_passed"] is False
    blocked = mcp_server._export_impl(
        str(work),
        str(tmp_path / "repeat_output"),
        ["kdenlive"],
        require_verify=False,
    )
    assert blocked["ok"] is False
    assert blocked["error_code"] == "repetition_gate_blocked"
