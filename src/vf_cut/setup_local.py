"""Register vf-cut in a local OpenCode workspace, never in the global config.

The ``align`` extra installs ``torch``, ``torchaudio`` (MMS-300M) and
``transformers``; ``_mcp_command`` launches the server with that extra.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from vf_core.setup_local import SetupError as _CoreSetupError
from vf_core.setup_local import default_global_config_dirs, register_mcp_package
from vf_core.workspace import write_text_atomic

from . import __version__
from .mcp_server import run_self_check

ALIGN_EXTRA = "align"

_TESTAR_VFDECUP_DESCRIPTION = (
    "Teste completo do vf-cut v6.0.0 (Word-Atomic) na pasta atual"
)
_TESTAR_VFDECUP_BODY = """# /testarVFDecup — teste completo do vf-cut v6.0.0

Execute um teste ponta a ponta do motor `vf-cut` v6.0.0 usando o MCP
`vf-cut` registrado nesta pasta. Trabalhe dentro da pasta atual e
mostre um relatório PASS/FAIL claro ao final.

1. **Mídia de teste**: procure um vídeo/áudio na pasta atual ou em
   subpastas (`*.mp4`, `*.mkv`, `*.mov`, `*.webm`, `*.wav`, `*.mp3`,
   `*.m4a`). Se não houver, gere um MP4 sintético curto com FFmpeg
   (`testsrc2` + `sine`, 4 s) dentro de `.vf_decup_test/` e informe o
   caminho usado.
2. **Health**: rode `cut_health(work_dir=".vf_decup_test/work")` e
   confirme `ok`, `vad_ok`, `aligner.ok`, `aligner.probe.ok`,
   `aligner.probe.device_used` e `forward_ok`. Se falhar, pare e
   mostre `error_code` e `fix_hint`.
3. **Análise**: rode `cut_analyze(video_path=..., work_dir=".vf_decup_test/work",
   language="pt", glossary=[...], topic="...")`. Se precisar de glossário,
   rode antes `sample_only=True`, extraia 15–35 termos de `sample_text`
   e repita com `glossary=[...]`. Confirme `reused_from_shared_cache`,
   `clip_count`, `speech_clip_count`, `non_speech_clip_count` e
   `editorial_counts`.
4. **Transcript**: rode `cut_transcript(work_dir, offset=0, limit=40,
   overlap=5)` e leia 100% dos blocos até `next_offset == null` e
   `read_progress.complete == true`. Resuma as flags encontradas.
5. **Locate phrase**: rode `cut_locate_phrase` com uma palavra/frase do
   transcript e confirme `count >= 1` (ou reporte ausência sem falhar o
   teste se a mídia não tiver fala).
6. **Plano + micro-verify**: rode `cut_plan` com `dry_run=True` e depois
   `dry_run=False`, `verify_audio=True`, usando `word_gap_ms=35`,
   `sentence_gap_ms=95`, `min_cut_silence_ms=160`, `edge_guard_ms=15`
   (ou os parâmetros simples que o usuário pedir) e
   `auto_apply_safe_actions=True` se houver repetições residuais.
   Confira `profile_used`, `residual_repetitions`,
   `destructive_drop_warnings`, `broken_continuity_warnings`,
   `long_silent_gaps`, `risky_cuts_count`, `verify_passed` e
   `verify_summary`. Se houver pendências, tente corrigir com
   `update_mode="merge"`/`trim_clips`/`discard_ranges`; não exporte com
   `repetition_gate_passed == false` ou `verify_passed != true`.
7. **Export**: rode `cut_export(work_dir, output_dir=".vf_decup_test/output",
   targets=["kdenlive"], require_verify=True)`. Confirme `ok`, o
   `.kdenlive` final, a cópia de estágio e os artefatos em
   `_dados/state/` e `_relatorios/` (`job_state`, `base_timeline`,
   `edited_transcript`, `source_transcript`, `audio_envelope`,
   roteiro editado).
8. **Cache/status**: rode `cut_reuse_or_status` para a mídia testada e
   informe `hit`, `cache_dir` e `available_bases`.
9. **Relatório final**: mostre uma tabela PASS/FAIL por etapa, o
   `profile_used`, `verify_summary`, avisos, caminhos de saída e o
   comando para repetir. Não apague `.vf_decup_test/` sem pedido.
"""


class SetupError(RuntimeError):
    """Raised when local workspace registration cannot proceed safely."""


def _project_root() -> Path | None:
    """Return the source checkout root when vf-cut runs from a project."""
    for parent in Path(__file__).resolve().parents:
        pyproject = parent / "pyproject.toml"
        if not pyproject.is_file():
            continue
        try:
            text = pyproject.read_text(encoding="utf-8")
        except OSError:
            continue
        if re.search(r'^name\s*=\s*"vf-cut"', text, re.MULTILINE):
            return parent
    return None


def _uv_available() -> bool:
    return shutil.which("uv") is not None


def _mcp_command() -> list[str]:
    project_root = _project_root()
    if project_root is not None and _uv_available():
        return [
            "uv",
            "run",
            "--extra",
            ALIGN_EXTRA,
            "--project",
            str(project_root),
            "vf-cut-mcp",
        ]
    return [
        str(Path(sys.executable).resolve()),
        "-m",
        "vf_cut.mcp_server",
    ]


def _guide_source() -> Path:
    repository_guide = Path(__file__).resolve().parents[2] / "AGENTS.md"
    if repository_guide.is_file():
        return repository_guide
    packaged_guide = Path(__file__).resolve().parent / "AGENTS.md"
    if packaged_guide.is_file():
        return packaged_guide
    raise SetupError("AGENTS.md not found; reinstall vf-cut with its package data")


def _install_testar_command(target: Path) -> list[Path]:
    """Install the ``/testarVFDecup`` OpenCode command in the workspace."""
    text = (
        "---\n"
        f"description: {_TESTAR_VFDECUP_DESCRIPTION}\n"
        "---\n\n"
        f"{_TESTAR_VFDECUP_BODY}"
    )
    written: list[Path] = []
    for directory_name in ("commands", "command"):
        directory = target / ".opencode" / directory_name
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / "testarVFDecup.md"
        write_text_atomic(destination, text, encoding="utf-8")
        written.append(destination.resolve())
    return written


def run(
    target_dir: str | Path,
    *,
    create: bool = False,
    self_check: bool = True,
) -> dict[str, Any]:
    """Register the vf-cut MCP server in ``target_dir/opencode.json``.

    Delegates the shared registration mechanics to
    ``vf_core.setup_local.register_mcp_package`` (global-config
    refusal, backup, BOM preservation, guide handling), keeping
    the vf-cut public contract (``vf_cut_guide`` key, command and
    self-check) intact.
    """
    target = Path(target_dir).expanduser().resolve()
    if not create and not target.exists():
        raise SetupError(
            f"target directory does not exist: {target}; "
            "create it first or pass --create"
        )
    try:
        summary = register_mcp_package(
            target_dir,
            create=create,
            self_check=self_check,
            server_name="vf-cut",
            version=__version__,
            global_config_dirs_fn=default_global_config_dirs,
            mcp_command_fn=_mcp_command,
            guide_source_fn=_guide_source,
            run_self_check_fn=run_self_check,
            guide_filename="VF_CUT_GUIDE.md",
            preserve_bom=False,
        )
        command_paths = _install_testar_command(target)
        summary["test_command"] = str(command_paths[0])
        summary["test_commands"] = [str(path) for path in command_paths]
        return summary
    except _CoreSetupError as exc:
        raise SetupError(str(exc)) from exc

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vf-cut-setup-local")
    parser.add_argument("target_dir", help="local OpenCode project directory")
    parser.add_argument(
        "--create",
        action="store_true",
        help="create the target directory if it does not exist",
    )
    parser.add_argument(
        "--no-self-check",
        action="store_true",
        help="skip FFmpeg/CUDA/NVENC self-check",
    )
    args = parser.parse_args(argv)

    try:
        summary = run(
            args.target_dir,
            create=args.create,
            self_check=not args.no_self_check,
        )
    except Exception as exc:
        print(f"vf-cut setup failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for warning in summary["warnings"]:
        print(f"WARNING: {warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
