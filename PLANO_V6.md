## TL;DR

* **Objetivo:** Reescrever do zero o motor interno do `vf-cut` para arquitetura **Word-Atomic v6.0.0** (Whisper batched + alinhador fonético global MMS-300M + espaçamento parametrizável por palavra/frase + micro-verify cirúrgico), preservando 100% da interface MCP/CLI e dos protocolos de saída `vf_core`/Kdenlive.
* **Plano:** 6 fases em ordem sequencial (`Fase 1` -> `Fase 6`).
* **Critério global de pronto:** `uv run pytest` e `uv run ruff check src tests` verdes em `vf-cut/`, artefatos de saída `vf_core`/Kdenlive validados ponta a ponta, `repomix` atualizado e release `6.0.0` concluída com PASS.

## Protocolo de Execução (OpenCode | DeepSeek V4.1 Flash 1017)

* Execute 1 fase por sessão limpa, respeitando estritamente a ordem numérica (`Fase 1`, `Fase 2`, ...).
* Leia SOMENTE os arquivos listados em `LER` e `EDITAR` da fase atual antes de editar.
* **Proibido:** tocar arquivos fora da lista; truncar código (`...`, `TODO`, `pass`, placeholders); silenciar exceções; desativar, pular ou enfraquecer testes/linters; adicionar dependências não listadas; criar abstrações fora do especificado.
* **Qualidade obrigatória no escopo tocado:** funções curtas e coesas, *early returns*, DRY, tipagem estrita, remoção de código morto e imports não usados.
* **Circuit Breaker:** Execute a validação exata ao final da fase. Em falha, faça no máximo 2 tentativas de correção focada. Persistindo o erro, PARE imediatamente e retorne: arquivo, linha, causa provável e output bruto do erro.

## Fase 1: Modelos Word-Atomic, Versionamento e Limpeza de Testes Legados [P0]

### TL;DR

Define os modelos de dados v6.0.0 centrados em `WordNode` e `SpacingConfig` (3 parâmetros simples de espaçamento + compatibilidade com overrides legados), atualiza `pyproject.toml` para `6.0.0` com `torchaudio` no extra `align` e remove a suíte de testes legada. Validação via `uv run pytest tests/test_models.py` e `ruff`.

**Arquivos:**

| Ação | Caminho | Motivo / Delta |
| --- | --- | --- |
| LER | `vf-cut/pyproject.toml` | Conferir extras, scripts, Python target e configuração de lint/test |
| LER | `vf-cut/src/vf_cut/models.py` | Preservar nomes de tipos/campos exigidos por `mcp_server`, `nle` e `vf_core` |
| EDITAR | `vf-cut/pyproject.toml` | Atualizar `version = "6.0.0"`; garantir `torchaudio` em `optional-dependencies.align`; remover entrypoint `vf-cut-benchmark` se existir |
| EDITAR | `vf-cut/src/vf_cut/__init__.py` | Definir `__version__ = "6.0.0"` sem imports pesados |
| EDITAR | `vf-cut/src/vf_cut/models.py` | Reescrever do zero com `WordNode`, `WordGraph`, `SpacingConfig`, `AtomicClip`, `CutPlan` v6.0 e helpers racionais |
| REMOVER | `vf-cut/tests/test_*.py` | Remover todos os testes legados v1–v5 (manter/reescrever `conftest.py`) |
| EDITAR | `vf-cut/tests/conftest.py` | Fixtures mínimas compartilhadas (`synthetic_media`, `make_wav_16k`, `make_word_graph`) |
| CRIAR | `vf-cut/tests/test_models.py` | Testes unitários dos modelos, conversões racionais e mapeamento de presets/parâmetros |
| NÃO TOCAR | `vf-core/` | Biblioteca compartilhada fora do escopo |

**Contratos e Invariantes:**

* Constantes: `SAMPLE_RATE = 48000`, `ANALYSIS_SAMPLE_RATE = 16000`, `MIN_SEGMENT_MS = 120`, `PLAN_VERSION = "6.0"`.
* Helpers exatos (aritmética `Fraction`, arredondamento half-up, fail-closed em valores negativos ou zero):
* `frame_to_sample(frame: int, fps_num: int, fps_den: int, sample_rate: int = SAMPLE_RATE) -> int`
* `sample_to_frame(sample: int, fps_num: int, fps_den: int, sample_rate: int = SAMPLE_RATE) -> int`
* `seconds_to_samples(seconds: float, sample_rate: int = SAMPLE_RATE) -> int`
* `samples_to_seconds(sample: int, sample_rate: int = SAMPLE_RATE) -> float`


* `SpacingConfig(BaseModel)` (`extra="forbid"`, `frozen=True`):
* `word_gap_ms: int = Field(ge=0, le=2000)`
* `sentence_gap_ms: int = Field(ge=0, le=3000)`
* `min_cut_silence_ms: int = Field(ge=0, le=5000)`
* `edge_guard_ms: int = Field(default=15, ge=5, le=60)`
* `crossfade_ms: int = Field(default=6, ge=0, le=50)`
* Presets `SPACING_PRESETS: dict[Aggressiveness, SpacingConfig]`:
* `"tight"`: `word_gap_ms=35, sentence_gap_ms=95, min_cut_silence_ms=160, edge_guard_ms=15, crossfade_ms=6`
* `"balanced"`: `word_gap_ms=70, sentence_gap_ms=170, min_cut_silence_ms=260, edge_guard_ms=18, crossfade_ms=10`
* `"relaxed"`: `word_gap_ms=130, sentence_gap_ms=280, min_cut_silence_ms=400, edge_guard_ms=20, crossfade_ms=15`


* `resolve_spacing(aggressiveness, *, word_gap_ms=None, sentence_gap_ms=None, min_cut_silence_ms=None, edge_guard_ms=None, crossfade_ms=None, max_pause_ms=None, min_silence_ms=None, pad_before_ms=None, pad_after_ms=None) -> SpacingConfig`:
* Overrides diretos (`word_gap_ms`, `sentence_gap_ms`, `min_cut_silence_ms`, `edge_guard_ms`, `crossfade_ms`) prevalecem sobre os legados.
* Mapeamento legado quando os diretos forem `None`: `max_pause_ms -> word_gap_ms` (e `sentence_gap_ms = max(word_gap_ms, base.sentence_gap_ms)` se `max_pause_ms > base.sentence_gap_ms`), `min_silence_ms -> min_cut_silence_ms`, `pad_before_ms`/`pad_after_ms` -> `edge_guard_ms = min(60, max(5, min(pad_before_ms or 15, pad_after_ms or 15)))`.
* Invariante fail-closed: se `sentence_gap_ms < word_gap_ms`, ajustar para `sentence_gap_ms = word_gap_ms` apenas quando derivado de legado; se passado explicitamente `sentence_gap_ms < word_gap_ms`, levantar `ValueError`.




* `WordNode(BaseModel)` (`extra="forbid"`):
* `word_id: int = Field(ge=0)`
* `clip_id: int = Field(ge=0)`
* `index_in_clip: int = Field(ge=0)`
* `text: str`
* `norm_text: str`
* `phonetic_start_sample: int = Field(ge=0)`
* `phonetic_end_sample: int = Field(gt=0)`
* `acoustic_start_sample: int = Field(ge=0)`
* `acoustic_end_sample: int = Field(gt=0)`
* `asr_prob: float | None = Field(default=None, ge=0.0, le=1.0)`
* `align_score: float = Field(default=1.0, ge=0.0, le=1.0)`
* `align_source: Literal["mms", "whisper_fallback"] = "mms"`
* `is_sentence_end: bool = False`
* `flags: list[ClipFlag] = Field(default_factory=list)`
* `dropped: bool = False`
* `drop_reason: str | None = None`
* Validador: `phonetic_end_sample > phonetic_start_sample` e `acoustic_end_sample > acoustic_start_sample`.


* `WordGraph(BaseModel)` (`extra="forbid"`):
* `version: str = PLAN_VERSION`, `sample_rate: int = SAMPLE_RATE`, `duration_samples: int = Field(ge=0)`, `noise_floor_db: float = -60.0`, `hf_noise_floor_db: float = -70.0`, `words: list[WordNode]`, `clips: list[AtomicClip]`.


* Manter modelos públicos compatíveis com `mcp_server.py` e `nle.py`: `MediaInfo`, `Word`, `AtomicClip`, `ClipTrim`, `ClipExcision`, `DiscardRange`, `RemovedSegment`, `CutSegment`, `CutStats`, `RiskyCut`, `ReviewFlag`, `ResidualRepetition`, `LongSilentGap`, `DestructiveDropWarning`, `BrokenContinuityWarning`, `VerifySummary`, `CutPlan` (com `version: str = "6.0"`, `spacing: SpacingConfig`, preservando invariante de lip-sync `video_shift == audio_shift` e continuidade de timeline sem gaps/overlaps).

**Passos (ordem estrita):**

1. Ler `vf-cut/pyproject.toml` e `vf-cut/src/vf_cut/models.py`.
2. Atualizar `vf-cut/pyproject.toml` para `version = "6.0.0"`, adicionar `torchaudio` ao extra `align` (junto de `torch`) e remover qualquer script de benchmark obsoleto.
3. Atualizar `vf-cut/src/vf_cut/__init__.py` para expor apenas `__version__ = "6.0.0"`.
4. Reescrever `vf-cut/src/vf_cut/models.py` implementando todos os contratos acima com `ConfigDict(extra="forbid")` e validadores fail-closed.
5. Remover todos os arquivos `vf-cut/tests/test_*.py` legados.
6. Reescrever `vf-cut/tests/conftest.py` com helpers determinísticos (geração de WAV 16 kHz PCM16, `MediaInfo` sintético e construtor de `WordGraph`).
7. Criar `vf-cut/tests/test_models.py` testando: arredondamento racional 29.97/30/60 fps, `resolve_spacing` (presets, overrides diretos, overrides legados, conflito `sentence_gap_ms < word_gap_ms`), validadores de `WordNode`/`ClipTrim`/`DiscardRange`/`CutPlan` (incluindo lip-sync com micro-slip sub-frame).

**Edge Cases e Erros Previstos:**

* `frame_to_sample` ou `sample_to_frame` com `frame < 0` ou `fps_num <= 0` -> `ValueError`.
* `CutPlan` com `video_shift != audio_shift` ou gap/overlap entre segmentos consecutivos -> `ValidationError`.
* `resolve_spacing` recebendo `sentence_gap_ms < word_gap_ms` explicitamente -> `ValueError`.
* `ClipTrim` sem `trim_start_at_word_index`, `trim_end_before_word_index` nem `excise_ranges`, ou com `start >= end` -> `ValidationError`.

**Validação (PASS/FAIL):**

* **Comando:** `cd vf-cut && uv run ruff check src/vf_cut/__init__.py src/vf_cut/models.py tests/conftest.py tests/test_models.py && uv run pytest tests/test_models.py`
* **PASS:** exit code `0`, zero warnings de lint e 100% dos testes passando.

---

## Fase 2: Motor Acústico por Palavra e Pipeline de Mídia Single-Pass [P1]

### TL;DR

Substitui o pipeline de 5 chamadas FFmpeg por 1 única extração 16 kHz + normalização linear/RMS/HF-RMS em memória (NumPy) e implementa expansão acústica por palavra com proteção de fricativas (`/s, z, f, ʃ/`). Validação via `uv run pytest tests/test_media_acoustic.py`.

**Arquivos:**

| Ação | Caminho | Motivo / Delta |
| --- | --- | --- |
| LER | `vf-cut/src/vf_cut/media.py` | Confirmar funções delegadas a `vf_core` e metadados extraídos pelo `ffprobe` |
| LER | `vf-cut/src/vf_cut/acoustic.py` | Confirmar constantes de banda fricativa (2.5–7.5 kHz) e piso de ruído |
| EDITAR | `vf-cut/src/vf_cut/acoustic.py` | Reescrever motor acústico vetorizado + `expand_word_acoustic_bounds` e `snap_coarticulation_cut` |
| EDITAR | `vf-cut/src/vf_cut/media.py` | Reescrever `ensure_analysis_assets` para 1 única extração FFmpeg + ganho linear/RMS/HF em NumPy |
| CRIAR | `vf-cut/tests/test_media_acoustic.py` | Testes unitários de RMS, HF-RMS, proteção de fricativas, normalização em memória e cache de análise |
| NÃO TOCAR | `vf-cut/src/vf_cut/models.py` | Contratos fechados na Fase 1 |

**Contratos e Invariantes:**

* `acoustic.py`:
* `BIN_SECONDS = 0.01`, `BIN_SAMPLES_16K = 160`, `BIN_SAMPLES_48K = 480`.
* `compute_rms_and_hf_10ms(audio_16k: np.ndarray, *, low_hz: float = 2500.0, high_hz: float = 7500.0) -> tuple[np.ndarray, np.ndarray]`: calcula ambos os envelopes 10 ms em float64 em passada única (clamp inferior `-80.0` dBFS).
* `estimate_noise_floor_db(rms_db_10ms: np.ndarray) -> float`: percentil 8 sobre valores `> -75.0`, clamp `[-65.0, -45.0]`.
* `estimate_hf_noise_floor_db(hf_rms_db_10ms: np.ndarray) -> float`: percentil 10 sobre valores `> -75.0`, clamp `[-75.0, -52.0]`.
* `find_valley_midpoint(rms_db_10ms: np.ndarray, start_sec: float, end_sec: float) -> ValleyMidpoint`.
* `expand_word_acoustic_bounds(words: Sequence[WordNode], rms_db_10ms: np.ndarray, hf_rms_db_10ms: np.ndarray, *, noise_floor_db: float, hf_noise_floor_db: float, media_samples: int, max_expand_left_ms: int = 80, max_expand_right_ms: int = 160) -> list[WordNode]`:
* Expande `phonetic_start_sample` para a esquerda e `phonetic_end_sample` para a direita enquanto `rms > noise_floor_db + 4.5` OU `hf_rms > hf_noise_floor_db + 9.0`.
* Nunca invade a palavra vizinha: limita ao ponto médio (ou vale mínimo) entre `prev.phonetic_end_sample` e `curr.phonetic_start_sample`.


* `snap_coarticulation_cut(target_sample: int, rms_db_10ms: np.ndarray, *, window_ms: int = 25, min_sample: int, max_sample: int) -> int`: encontra o bin de menor energia em `±window_ms` para evitar estalos em cortes colados.


* `media.py`:
* `NORM_VERSION = "v6_mem_linear_16lufs"`.
* `normalize_audio_linear_mem(audio_16k: np.ndarray, *, target_dbfs: float = -18.0) -> tuple[np.ndarray, float, float, float]`: mede nível ativo (RMS sobre bins acima de `-45 dBFS`, fallback para RMS global), aplica ganho linear constante limitado a `[-12.0, +20.0] dB` e soft-clipping `tanh` acima de `0.85` (`-1.4 dBFS`), retornando `(normalized_f32, input_db, applied_gain_db, output_db)`. Zero chamadas extras de FFmpeg.
* `ensure_analysis_assets(video_path, work_dir, *, force=False) -> AnalysisAssets`:
* Valida cache por `(source_path, source_size, source_mtime_ns, NORM_VERSION)`.
* Em cache miss: 1 `probe_media`, 1 `extract_analysis_wav` (FFmpeg 16 kHz mono PCM16), carrega em NumPy, aplica `normalize_audio_linear_mem`, sobrescreve `analysis_16k.wav` atomicamente, salva `rms_10ms.npy`, `hf_rms_10ms.npy`, `media.json` e `analysis.json`.


* Preservar wrappers públicos delegados a `vf_core`: `MediaError`, `NvencProbe`, `AnalysisAssets`, `find_ffmpeg`, `find_ffprobe`, `run_ffmpeg_safe`, `probe_media`, `probe_nvenc`, `nvenc_args`, `load_wav_16k_float32`, `register_windows_cuda_dlls`, `probe_gap_visual_motion`, `measure_loudness_details`.



**Passos (ordem estrita):**

1. Ler `vf-cut/src/vf_cut/media.py` e `vf-cut/src/vf_cut/acoustic.py`.
2. Reescrever `vf-cut/src/vf_cut/acoustic.py` com implementação vetorizada limpa e zero código morto.
3. Reescrever `vf-cut/src/vf_cut/media.py` eliminando o pipeline multi-FFmpeg de loudness na análise e salvando também `hf_rms_10ms.npy` (evitando recomputação posterior).
4. Criar `vf-cut/tests/test_media_acoustic.py` cobrindo: silêncio digital (`-80 dBFS`), ruído de fundo + fricativa `/s/` fraca em 4 kHz preservada na borda direita de uma palavra, não-sobreposição de expansão entre palavras coladas, `snap_coarticulation_cut`, `normalize_audio_linear_mem` (sinal baixo, sinal alto com limiter, áudio mudo) e hit/miss de cache em `ensure_analysis_assets` (com `extract_analysis_wav` e `probe_media` mockados).

**Edge Cases e Erros Previstos:**

* Áudio 100% silencioso (`all zeros`) -> `normalize_audio_linear_mem` retorna ganho `0.0 dB` sem `NaN`/`Inf`; `estimate_noise_floor_db` retorna `-65.0`.
* Áudio menor que 160 samples (< 10 ms) -> arrays vazios `np.empty(0, dtype=np.float64)` sem crash.
* Palavra já colada à palavra vizinha (`gap == 0`) -> `expand_word_acoustic_bounds` não inverte `start >= end` nem cria overlap.
* Arquivo de mídia inexistente -> `MediaError` imediato antes de criar arquivos temporários.

**Validação (PASS/FAIL):**

* **Comando:** `cd vf-cut && uv run ruff check src/vf_cut/acoustic.py src/vf_cut/media.py tests/test_media_acoustic.py && uv run pytest tests/test_models.py tests/test_media_acoustic.py`
* **PASS:** exit code `0`, zero erros de lint e 100% dos testes passando.

---

## Fase 3: ASR Batched (Whisper + VAD) e Alinhador Fonético Global MMS-300M [P1]

### TL;DR

Substitui a transcrição isolada clipe-a-clipe por macro-chunks batched na GPU (Silero VAD + `BatchedInferencePipeline`) e substitui o alinhador `wav2vec2` sob demanda pelo alinhador multilíngue **MMS-300M** (`torchaudio.pipelines.MMS_FA`) rodando em batch sobre 100% das palavras no `cut_analyze`, com liberação determinística de VRAM entre etapas. Validação via `uv run pytest tests/test_asr_aligner.py`.

**Arquivos:**

| Ação | Caminho | Motivo / Delta |
| --- | --- | --- |
| LER | `vf-cut/src/vf_cut/asr.py` | Conferir `build_hotwords`, `sample_clips_for_glossary` e `extract_post_transcript_glossary_candidates` |
| LER | `vf-cut/src/vf_cut/aligner.py` | Conferir formato de `aligner_status`, `probe_aligner` e cache `aligned_words.json` |
| EDITAR | `vf-cut/src/vf_cut/asr.py` | Reescrever para macro-chunks VAD + `BatchedInferencePipeline` + unload explícito de VRAM |
| EDITAR | `vf-cut/src/vf_cut/aligner.py` | Reescrever para `torchaudio.pipelines.MMS_FA` batched em janelas ≤ 60 s + fallback por confiança |
| CRIAR | `vf-cut/tests/test_asr_aligner.py` | Testes unitários completos com modelos fake/determinísticos (sem download em CI) |
| NÃO TOCAR | `vf-cut/src/vf_cut/models.py`, `vf-cut/src/vf_cut/acoustic.py`, `vf-cut/src/vf_cut/media.py` | Camadas fechadas nas fases anteriores |

**Contratos e Invariantes:**

* `asr.py`:
* `MACRO_CHUNK_MAX_SEC = 28.0`, `VAD_SPLIT_SILENCE_SEC = 1.2`, `VAD_PAD_SEC = 0.20`, `DEFAULT_CUDA_BATCH_SIZE = 8`, `DEFAULT_CPU_BATCH_SIZE = 4`.
* `RawAsrWord(dataclass)`: `text: str`, `start_sample: int`, `end_sample: int`, `probability: float | None`, `no_speech_prob: float`, `vad_prob: float`.
* `AsrTranscriptionResult(dataclass)`: `words: list[RawAsrWord]`, `vad_probs_10ms: np.ndarray`, `non_speech_spans: list[tuple[int, int, float]]`, `language: str`, `language_probability: float`, `duration_sec: float`, `model_size: str`, `device_used: str`, `device_requested: str`, `compute_type: str`, `cuda_fallback_reason: str | None`, `chunk_count: int`.
* `compute_vad_probs_10ms(audio_16k: np.ndarray, *, vad_probs_fn=None) -> np.ndarray`: retorna probabilidade por bin de 10 ms em `[0.0, 1.0]` usando Silero VAD (`faster_whisper.vad.get_vad_model()`).
* `build_macro_chunks(audio_16k: np.ndarray, vad_probs_10ms: np.ndarray, rms_db_10ms: np.ndarray, *, noise_floor_db: float) -> tuple[list[tuple[int, int]], list[tuple[int, int, float]]]`:
* Agrupa fala contínua em macro-chunks de até `28.0 s` quebrando em silêncios `>= 1.2 s` (ou no vale mínimo entre `20 s` e `28 s` se fala contínua exceder 28 s).
* Detecta trechos altos sem fala (`vad_p90 < 0.25`, duração `>= 1.2 s`, pico `>= -24.0 dBFS`) retornando `non_speech_spans`.


* `transcribe_audio_batched(audio_16k: np.ndarray, rms_db_10ms: np.ndarray, *, language="pt", model_size="large-v3", glossary=(), topic="", initial_prompt="", vad_probs_fn=None, model_factory=None) -> AsrTranscriptionResult`:
* Usa `BatchedInferencePipeline(model)` quando `model_factory is None` (e `faster_whisper` suportar), passando `batch_size`, `hotwords`, `word_timestamps=True`, `condition_on_previous_text=False`, `vad_filter=False` (pois os chunks já vêm limpos do VAD).
* Filtra segmentos com `compression_ratio > 2.4` ou taxa impossível (`> 8.5 wps` com `>= 5` tokens).
* Em falha CUDA, faz fallback explícito para CPU `int8` registrando `cuda_fallback_reason`.
* Mantém `detect_cuda_available()`, `unload_asr_models()`, `build_hotwords()`, `sample_audio_for_glossary()`, `extract_post_transcript_glossary_candidates()`.




* `aligner.py`:
* `ALIGNER_BACKEND = "mms_fa"`, `ALIGNER_CACHE_VERSION = "6.0"`, `ALIGN_WINDOW_MAX_SEC = 60.0`, `MIN_ALIGN_CONFIDENCE = 0.25`.
* `aligner_status() -> dict[str, object]`: verifica `torch`, `torchaudio`, `hasattr(torchaudio.pipelines, "MMS_FA")`, `cuda` sem carregar pesos.
* `probe_aligner(*, device="auto", bundle_loader=None) -> dict[str, object]`: executa 1 forward real em `0.5 s` de áudio (ou fake injetado) e retorna `{attempted, ok, device_used, backend, elapsed_ms, error}`.
* `unload_aligner_models() -> None`: limpa cache e libera VRAM (`gc.collect()` + `torch.cuda.empty_cache()`).
* `normalize_token_for_mms(text: str, language: str = "pt") -> str`: remove pontuação, converte dígitos `0..999` para extenso no idioma (`pt`/`en`/`it`), dobra acentos para ASCII minúsculo compatível com o dicionário `MMS_FA` (`a-z`, `'`, `*`).
* `align_words_global(words: Sequence[RawAsrWord], audio_16k: np.ndarray, *, work_dir: Path | None = None, language: str = "pt", device: str = "auto", bundle_loader=None) -> tuple[list[WordNode], str | None]`:
* Agrupa `words` em janelas contíguas de no máximo `60.0 s` (com pad de `0.25 s` nas pontas).
* Para cada janela, roda emissão `model(waveform)` + `torchaudio.functional.forced_align` (Viterbi em C++/CUDA).
* Para cada palavra: se o token normalizado for vazio OU `align_score < MIN_ALIGN_CONFIDENCE` OU o span alinhado divergir `> 1.5 s` da âncora Whisper, aplica fallback seguro para `start_sample`/`end_sample` do Whisper com `align_source="whisper_fallback"`, garantindo ordem monotônica estrita (`start < end` e `prev.end <= next.start`).
* Persiste cache `aligned_words.json` atomicamente em `work_dir` quando fornecido.





**Passos (ordem estrita):**

1. Ler `vf-cut/src/vf_cut/asr.py` e `vf-cut/src/vf_cut/aligner.py`.
2. Reescrever `vf-cut/src/vf_cut/asr.py` implementando VAD 10 ms, empacotamento de macro-chunks ≤ 28 s, transcrição batched com fallback CPU, `sample_audio_for_glossary` (5 âncoras) e `extract_post_transcript_glossary_candidates`.
3. Reescrever `vf-cut/src/vf_cut/aligner.py` implementando `MMS_FA` em janelas ≤ 60 s, normalização multilíngue de dígitos/acentos, fallback de confiança por palavra, `probe_aligner`, `aligner_status` e `unload_aligner_models`.
4. Criar `vf-cut/tests/test_asr_aligner.py` testando: quebra de macro-chunks em fala longa (> 40 s), detecção de `non_speech_spans`, filtro de alucinação de taxa/compressão, fallback CUDA->CPU, normalização de números PT/EN/IT para MMS, fallback `whisper_fallback` para sigla/pontuação sem token ou baixa confiança, garantia de monotonicidade e cache `aligned_words.json`.

**Edge Cases e Erros Previstos:**

* Áudio sem nenhuma fala detectada pelo VAD -> `transcribe_audio_batched` retorna `words=[]` sem erro e `align_words_global` retorna `([], None)`.
* Palavra contendo apenas pontuação (`"..."`) ou símbolo não mapeável -> não derruba o alinhamento da janela inteira; palavra recebe `align_source="whisper_fallback"` e interpolação monotônica entre vizinhas.
* `torchaudio` ou `MMS_FA` ausente -> `aligner_status()["ok"] == False` com `reason="optional_extra_align_not_installed"`; `align_words_global` retorna erro explícito (`aligner_error`) sem crash silencioso.
* Janela > 60 s de fala ininterrupta -> subdividida automaticamente em sub-janelas ≤ 60 s para evitar OOM na GPU.

**Validação (PASS/FAIL):**

* **Comando:** `cd vf-cut && uv run ruff check src/vf_cut/asr.py src/vf_cut/aligner.py tests/test_asr_aligner.py && uv run pytest tests/test_models.py tests/test_media_acoustic.py tests/test_asr_aligner.py`
* **PASS:** exit code `0`, zero erros de lint e 100% dos testes passando.

---

## Fase 4: Grafo de Palavras, Detecção Estrutural de Erros, Planejador e Relatórios `vf_core` [P1]

### TL;DR

Cria o núcleo Word-Atomic (`graph.py`, `planner.py`, `reports.py`), remove os 6 módulos legados obsoletos (`clips.py`, `planner_*.py`, `benchmark.py`), implementa o motor de espaçamento simples (`word_gap_ms` / `sentence_gap_ms` / `min_cut_silence_ms`), detecção de retakes/gagueiras em nível de palavra e geração de todos os artefatos de ponte `vf_core`. Validação via `uv run pytest tests/test_graph_planner.py`.

**Arquivos:**

| Ação | Caminho | Motivo / Delta |
| --- | --- | --- |
| LER | `vf-cut/src/vf_cut/planner_reports.py` | Conferir schemas exatos de `build_edited_transcript`, `build_source_transcript` e `build_edited_audio_envelope` |
| CRIAR | `vf-cut/src/vf_cut/graph.py` | Construtor de `WordGraph`, agrupamento em `AtomicClip` e detector determinístico de erros/retakes em sequência de palavras |
| EDITAR | `vf-cut/src/vf_cut/planner.py` | Reescrever planejador Word-Atomic com motor de espaçamento simples, trims/excisões, J/L-cut, gates e `auto_apply_safe_actions` |
| CRIAR | `vf-cut/src/vf_cut/reports.py` | Geração de `cut_plan.json`, `cut_audit.md`, `review_script.md`, `cut_plan.csv`, `dropped_clips_diff.md` e artefatos `vf_core` |
| REMOVER | `vf-cut/src/vf_cut/clips.py` | Substituído por `graph.py` |
| REMOVER | `vf-cut/src/vf_cut/planner_build.py` | Substituído por `planner.py` |
| REMOVER | `vf-cut/src/vf_cut/planner_gates.py` | Substituído por `graph.py` + `planner.py` |
| REMOVER | `vf-cut/src/vf_cut/planner_reports.py` | Substituído por `reports.py` |
| REMOVER | `vf-cut/src/vf_cut/planner_trims.py` | Substituído por `planner.py` |
| REMOVER | `vf-cut/src/vf_cut/benchmark.py` | Legado removido |
| CRIAR | `vf-cut/tests/test_graph_planner.py` | Testes unitários do grafo, detecção de retakes/enumerações, espaçamento exato por palavra/frase, trims e ponte `vf_core` |
| NÃO TOCAR | `vf-cut/src/vf_cut/mcp_server.py`, `vf-cut/src/vf_cut/cli.py` | Atualizados na Fase 6 |

**Contratos e Invariantes:**

* `graph.py`:
* `build_word_graph(aligned_words: Sequence[WordNode], non_speech_spans: Sequence[tuple[int, int, float]], rms_db_10ms: np.ndarray, hf_rms_db_10ms: np.ndarray, *, media_samples: int, hotwords: str | None = None, av_start_offset_sec: float = 0.0) -> WordGraph`:
1. Aplica `av_start_offset_sec` (clamp `[-0.5, +0.5] s`) e executa `expand_word_acoustic_bounds` em todas as palavras.
2. Marca `is_sentence_end = True` em palavras terminadas por `.`, `!`, `?` (inclusive seguidas de aspas/parênteses).
3. Agrupa palavras em `AtomicClip`s de leitura quebrando em: pontuação terminal de frase, pausa acústica `>= 350 ms` ou máximo de `25` palavras por clipe; intercala `non_speech_spans` como `AtomicClip(kind="non_speech_audio", flags=["NON_SPEECH_AUDIO"])`.
4. Executa **Camada 1 determinística** sobre a lista plana de palavras:
* `HALLUCINATION`: créditos de legenda (`legendas por`, `inscreva-se`, `amara.org`), eco de hotwords (`>= 75%` tokens de hotwords sem gramática PT em `<= 2.2 s`), clichês isolados (`tchau`, `obrigado`, `teste`, `gravando`, `valendo`, `aham`, `cof`) com duração curta ou isolados por silêncio, ou palavra isolada com `align_score < 0.15` e baixa energia.
* `FILLER`: clipe composto 100% por tokens de preenchimento (`ne`, `gente`, `ta`, `entao`, `tipo`, `sabe`, `cara`, `ok`, `okay`).
* `INTERNAL_STUTTER`: palavra repetida consecutivamente (`w[i] == w[i+1]`), exceto stoplist de ênfase (`muito`, `bem`, `mais`, `já`, `devagar`, `pouco`) e palavras de sentido protegido (`não`, `sem`, `nem`, `nunca`).
* `RETAKE_CANDIDATE` / `INTERNAL_RESTART` / `ABORTED`: busca em janela deslizante de `80` palavras / `60 s` por prefixos repetidos (`>= 3` tokens ou `>= 2` tokens de conteúdo com `SequenceMatcher >= 0.80`) ou sentenças com similaridade `>= 0.72` (respeitando igualdade de números/ordinais e protegendo enumerações retóricas do tipo `"não tem X, não tem Y"` / `"outra guarda X, outra guarda Y"`). Atribui `retake_group` aos clipes envolvidos.






* `planner.py`:
* `PlannerError(RuntimeError)`.
* `build_cut_plan(work_dir: Path, *, aggressiveness="tight", cut_mode="hard", cut_offset_ms=120, handle_check=True, word_gap_ms=None, sentence_gap_ms=None, min_cut_silence_ms=None, edge_guard_ms=None, max_pause_ms=None, min_silence_ms=None, pad_before_ms=None, pad_after_ms=None, auto_drop_hallucinations=True, auto_drop_retakes=False, discard_ranges=None, discard_clip_ids=None, confirm_keep_clip_ids=None, update_mode="replace", add_discard_clip_ids=(), remove_discard_clip_ids=(), add_confirm_keep_clip_ids=(), confirm_drop_clip_ids=None, add_confirm_drop_clip_ids=(), confirm_verify_clip_ids=None, add_confirm_verify_clip_ids=(), trim_clips=None, add_trim_clips=(), remove_trim_clip_ids=(), inspect_long_gaps=True, dry_run=False, verify_audio=False, verify_model_factory=None, auto_apply_safe_actions=False, force_verify=False) -> CutPlan`.
* **Motor de Espaçamento Word-Atomic (regra exata):**
1. Resolve `spacing = resolve_spacing(...)` e marca `dropped=True` nos `WordNode`s afetados por `discard_clip_ids`, `auto_drop_hallucinations`, `auto_drop_retakes` (apenas similaridade `>= 0.94` com `>= 5` tokens), `trim_clips` (validando `expected_start_word`/`expected_end_before_word` contra o texto da palavra no índice informado, falhando com `trim_word_mismatch`, `trim_index_out_of_range`, `trim_bounds_conflict` ou `overlapping_excisions`) e `discard_ranges`.
2. Itera sobre os pares consecutivos de palavras mantidas `(prev, curr)`:
* `raw_gap = curr.acoustic_start_sample - prev.acoustic_end_sample`
* `has_dropped_between = any(w.dropped for w in words between prev and curr)`
* Se `not has_dropped_between` e `raw_gap < ms_to_samples(spacing.min_cut_silence_ms)`: mantém contínuo (sem corte).
* Caso contrário, quebra em novo span:
* `target_gap = ms_to_samples(spacing.sentence_gap_ms if prev.is_sentence_end else spacing.word_gap_ms)`
* `edge_guard = ms_to_samples(spacing.edge_guard_ms)`
* Divide `target_gap` simetricamente entre o fim do span esquerdo (`min(edge_guard + extra_left, available_right_room)`) e o início do span direito (`min(edge_guard + extra_right, available_left_room)`), sem jamais invadir a palavra descartada adjacente.
* **Guarda de coarticulação:** se `has_dropped_between` e a distância entre a palavra mantida e a palavra descartada adjacente for `< 30 ms`, aplica `snap_coarticulation_cut(..., window_ms=25)` e marca `fade = max(spacing.crossfade_ms, 10 ms)` na borda.




3. Quantiza cada span contínuo para frames inteiros (`src_in_frame`, `src_out_frame`), calcula `audio_source_in_sample` / `audio_source_out_sample` com micro-slip sub-frame preservando `video_shift == audio_shift` e continuidade exata `prev.audio_timeline_out_sample == next.audio_timeline_in_sample`, aplica J/L-cut quando `cut_mode != "hard"`, e gera `RemovedSegment` + `LongSilentGap` (`>= 30 s`).
4. Avalia gates editoriais sobre a sequência final de palavras mantidas: `residual_repetitions` (stutter consecutivo, n-gram repetido, sentença similar, restart interno — cada item com `suggested_action` determinístico), `destructive_drop_warnings` (clipe manualmente descartado com `>= 3` palavras de conteúdo únicas ausentes em janela de 90 s e não listado em `confirm_drop_clip_ids`), `broken_continuity_warnings` e `risky_cuts`.
5. Quando `auto_apply_safe_actions=True`, aplica até 3 passadas de `suggested_action` determinísticos com rollback automático se introduzir `destructive_drop_warnings`.




* `reports.py`:
* Preserva 100% dos schemas lidos do `planner_reports.py` antigo para:
* `build_edited_transcript(plan: CutPlan, graph: WordGraph) -> vf_core.contracts.EditedTranscript`
* `build_source_transcript(plan: CutPlan, graph: WordGraph) -> vf_core.contracts.EditedTranscript`
* `build_edited_audio_envelope(plan: CutPlan, rms_db_10ms: np.ndarray) -> dict[str, object]` (ou modelo `vf_core` exato usado no `planner_reports.py` atual)


* `write_plan_reports(work: Path, plan: CutPlan, graph: WordGraph, rms_db_10ms: np.ndarray) -> None`: grava atomicamente `cut_plan.json`, `cut_audit.md`, `review_script.md`, `cut_plan.csv`, `dropped_clips_diff.md` e `edited_transcript.json`.

**Passos (ordem estrita):**

1. Ler `vf-cut/src/vf_cut/planner_reports.py` integralmente para anotar os schemas e tipos exatos de `vf_core` retornados por `build_source_transcript`, `build_edited_audio_envelope` e `edited_transcript.json`.
2. Criar `vf-cut/src/vf_cut/graph.py` com construção de `WordGraph`, agrupamento em `AtomicClip` e detecção determinística Camada 1.
3. Criar `vf-cut/src/vf_cut/reports.py` preservando exatamente os contratos `vf_core` anotados no passo 1.
4. Reescrever `vf-cut/src/vf_cut/planner.py` com o motor de espaçamento Word-Atomic, suporte completo a `replace`/`merge`, validações fail-closed de trims/excisões, gates editoriais e `auto_apply_safe_actions`.
5. Remover os 6 arquivos legados: `clips.py`, `planner_build.py`, `planner_gates.py`, `planner_reports.py`, `planner_trims.py`, `benchmark.py`.
6. Criar `vf-cut/tests/test_graph_planner.py` cobrindo:
* Controle exato de `word_gap_ms` (ex.: `30 ms`), `sentence_gap_ms` (ex.: `100 ms`) e `min_cut_silence_ms` (ex.: `150 ms`), provando que silêncio interno de `400 ms` entre duas palavras é cortado para `~30 ms` (ou `~100 ms` após ponto final) enquanto silêncio de `120 ms` não gera jump-cut.
* Remoção de palavra errada no meio da frase (`excise_ranges`) e retomada de frase (`RETAKE_CANDIDATE` + `INTERNAL_RESTART`), sem falso positivo em enumeração (`"não tem MP4, não tem áudio"`).
* Coarticulação (< 30 ms) aplicando snap no vale + fade ≥ 10 ms.
* `update_mode="merge"` preservando descartes e trims anteriores.
* `destructive_drop_warnings` bloqueando descarte de conteúdo único até `confirm_drop_clip_ids`.
* `build_edited_transcript`, `build_source_transcript` e `build_edited_audio_envelope` válidos nos modelos `vf_core`.

**Edge Cases e Erros Previstos:**

* Todos os clipes/palavras descartados -> `PlannerError("no kept words after discards")`.
* `trim_clips` com `expected_start_word` divergente da palavra real -> `PlannerError("trim_word_mismatch: ...")`.
* `excise_ranges` sobrepostas no mesmo clipe -> `PlannerError("overlapping_excisions: ...")`.
* `word_gap_ms = 0` e `min_cut_silence_ms = 0` -> corta todos os silêncios respeitando `edge_guard_ms` sem gerar spans de duração <= 0 ou sobreposição.
* `cut_mode="j_cut"` ou `"l_cut"` sem handle suficiente e `handle_check=True` -> faz fallback para `"hard"` naquela emenda registrando em `stats.skipped_offsets_count`.

**Validação (PASS/FAIL):**

* **Comando:** `cd vf-cut && uv run ruff check src/vf_cut/graph.py src/vf_cut/planner.py src/vf_cut/reports.py tests/test_graph_planner.py && uv run pytest tests/test_models.py tests/test_media_acoustic.py tests/test_asr_aligner.py tests/test_graph_planner.py`

* **PASS:** exit code `0`, zero erros de lint e 100% dos testes passando.

---

## Fase 5: Micro-Verify Cirúrgico e Exportador Kdenlive [P1]

### TL;DR

Reescreve `verify.py` para auditoria acústica determinística em 100% da timeline (< 0,2 s) + ASR cirúrgico apenas nas janelas de 3 s em volta de emendas de risco (com opção `full_verify=True` opt-in), e valida `nle.py` contra `CutPlan` v6.0. Validação via `uv run pytest tests/test_verify_nle.py`.

**Arquivos:**

| Ação | Caminho | Motivo / Delta |
| --- | --- | --- |
| LER | `vf-cut/src/vf_cut/verify.py` | Conferir formato exato de `compute_plan_signature`, `verify_report.json` e `verify_script.md` |
| LER | `vf-cut/src/vf_cut/nle.py` | Confirmar geração `KdenliveProjectSpec`, `BaseTimeline` e validação XML |
| EDITAR | `vf-cut/src/vf_cut/verify.py` | Reescrever para auditoria acústica total + ASR cirúrgico batched nas emendas de risco |
| EDITAR | `vf-cut/src/vf_cut/nle.py` | Garantir compatibilidade limpa com `CutPlan` v6.0 e micro-slip sub-frame sem gaps/overlaps no MLT |
| EDITAR | `vf-cut/src/vf_cut/planner.py` | Conectar chamada de `verify.run_read_only_verify` quando `verify_audio=True` com cache por `plan_signature` |
| CRIAR | `vf-cut/tests/test_verify_nle.py` | Testes de auditoria acústica, ASR cirúrgico em emendas, cache de verify e exportação/validação `.kdenlive` |
| NÃO TOCAR | `vf-cut/src/vf_cut/mcp_server.py`, `vf-cut/src/vf_cut/cli.py` | Atualizados na Fase 6 |

**Contratos e Invariantes:**

* `verify.py`:
* `compute_plan_signature(plan: CutPlan) -> str`: SHA-256 determinístico dos `segments` (`source_in_frame`, `source_out_frame`, `audio_source_in_sample`, `audio_source_out_sample`, `fade_in_samples`, `fade_out_samples`) e `version`.
* `render_edited_audio_16k(plan: CutPlan, audio_16k: np.ndarray) -> tuple[np.ndarray, list[dict[str, object]]]`: concatena os segmentos de áudio em NumPy aplicando crossfades lineares exatos e retorna o mapa de emendas (`seam_edit_sec`, `left_clip_id`, `right_clip_id`, `risky: bool`).
* `detect_dead_silences(edited_audio_16k: np.ndarray, *, noise_floor_db: float, hf_floor_db: float, max_allowed_silence_ms: int) -> list[dict[str, object]]`: varre 100% do áudio editado em bins de 10 ms (banda larga + HF) e reporta silêncios contínuos `>= max_allowed_silence_ms` (`max(plan.spacing.sentence_gap_ms + 350, 750)`).
* `run_read_only_verify(plan: CutPlan, graph: WordGraph, audio_16k: np.ndarray, work_dir: Path, *, language="pt", model_size="large-v3", hotwords=None, force_verify=False, full_verify=False, model_factory=None) -> VerifySummary`:
* Reusa `verify_report.json` quando `not force_verify` e `plan_signature` bater.
* Seleciona janelas cirúrgicas de `3.0 s` (`±1.5 s`) ao redor de emendas onde houve: corte de palavra por trim/excise, borda com `risky_cuts`, ou descarte de `RETAKE_CANDIDATE` adjacente (ou timeline completa em chunks de 25 s se `full_verify=True`).
* Roda Whisper batched somente nas janelas selecionadas (descarregando modelo ao final), detectando repetições ouvidas (`heard_repetitions`) e autocorreções.
* Grava atomicamente `verify_report.json` e `verify_script.md`.



* `nle.py`:
* Mantém exatamente `build_kdenlive_spec(plan) -> KdenliveProjectSpec`, `build_base_timeline(plan) -> BaseTimeline`, `write_kdenlive(plan, output_path) -> Path`, `validate_nle_file(path, kind="kdenlive", expected_clips=None, expect_audio_offset=None) -> NleValidation`.
* Garante que `_kdenlive_audio_clips` e `_kdenlive_video_clips` nunca geram overlap nem duração `<= 0` mesmo com segmentos curtos ou sub-frame slip.

**Passos (ordem estrita):**

1. Ler `vf-cut/src/vf_cut/verify.py` e `vf-cut/src/vf_cut/nle.py`.
2. Reescrever `vf-cut/src/vf_cut/verify.py` implementando renderização em memória, detecção acústica de `dead_silences`, seleção de janelas cirúrgicas de 3 s, ASR batched das emendas, cache por `plan_signature` e escrita atômica de `verify_report.json` e `verify_script.md`.
3. Revisar e ajustar `vf-cut/src/vf_cut/nle.py` para `CutPlan` v6.0, mantendo assinatura e validação XML idênticas.
4. Conectar `verify.run_read_only_verify` no final de `planner.build_cut_plan` quando `verify_audio=True` e `not dry_run`.
5. Criar `vf-cut/tests/test_verify_nle.py` cobrindo: detecção de silêncio morto em áudio concatenado, execução cirúrgica chamando ASR apenas nas janelas de emenda (e não no vídeo inteiro), hit de cache por `plan_signature`, bypass com `force_verify=True`, escrita e validação de `.kdenlive` (modo `hard`, `j_cut` e `l_cut`) e validação de `BaseTimeline`.

**Edge Cases e Erros Previstos:**

* `verify_audio=True` sem `analysis_16k.wav` em `work_dir` -> `PlannerError("analysis_16k.wav required for verify_audio=True")`.
* Nenhuma emenda de risco selecionada em `full_verify=False` -> 0 chamadas ao Whisper, auditoria acústica concluída em < 0,2 s e `VerifySummary` válido gravado.
* Emendas de risco próximas (`< 3.0 s` entre si) -> janelas mescladas em 1 único span sem duplicar transcrição.
* `validate_nle_file` com `kind != "kdenlive"` ou XML corrompido -> `NleError` explícito.

**Validação (PASS/FAIL):**

* **Comando:** `cd vf-cut && uv run ruff check src/vf_cut/verify.py src/vf_cut/nle.py src/vf_cut/planner.py tests/test_verify_nle.py && uv run pytest tests/test_models.py tests/test_media_acoustic.py tests/test_asr_aligner.py tests/test_graph_planner.py tests/test_verify_nle.py`
* **PASS:** exit code `0`, zero erros de lint e 100% dos testes passando.

---

## Fase 6: Integração MCP/CLI, Compatibilidade Total, Documentação, Repomix e Release [P2]

### TL;DR

Integra o motor Word-Atomic v6.0.0 em `mcp_server.py` e `cli.py` preservando 100% das tools MCP, subcomandos CLI, cache compartilhado e artefatos `vf_core`/Kdenlive; expõe os 3 novos parâmetros de espaçamento; valida ponta a ponta; atualiza docs, executa `repomix` e conclui a release `6.0.0`.

**Arquivos:**

| Ação | Caminho | Motivo / Delta |
| --- | --- | --- |
| LER | `vf-cut/src/vf_cut/mcp_server.py` | Preservar 100% das assinaturas MCP, error codes, cache compartilhado e bridge `vf_core` |
| LER | `vf-cut/src/vf_cut/cli.py` | Preservar 100% dos subcomandos e flags CLI |
| LER | `vf-cut/src/vf_cut/setup_local.py` | Verificar instalação local de extras (`align`/CUDA) e compatibilidade com `torchaudio` |
| LER | `vf-cut/README.md`, `vf-cut/AGENTS.md` | Atualizar documentação para v6.0.0 e novos parâmetros de espaçamento |
| EDITAR | `vf-cut/src/vf_cut/mcp_server.py` | Conectar `_analyze_impl`, `_transcript_impl`, `_locate_phrase_impl`, `_plan_impl`, `_export_impl`, `_health_impl` ao motor v6.0.0 |
| EDITAR | `vf-cut/src/vf_cut/cli.py` | Adicionar `--word-gap-ms`, `--sentence-gap-ms`, `--min-cut-silence-ms`, `--edge-guard-ms`, `--full-verify` em `plan` |
| EDITAR | `vf-cut/src/vf_cut/setup_local.py` | Garantir verificação/instalação de `torchaudio` no extra `align` se necessário |
| EDITAR | `vf-cut/README.md`, `vf-cut/AGENTS.md` | Documentar motor Word-Atomic v6.0.0, parâmetros simples de espaçamento e fluxo de 1 passada |
| CRIAR | `vf-cut/tests/test_e2e_mcp_cli.py` | Testes E2E completos das 7 tools MCP, CLI e todos os artefatos `vf_core`/Kdenlive |
| NÃO TOCAR | `vf-core/` | Biblioteca compartilhada fora do escopo |

**Contratos e Invariantes:**

* **7 tools MCP preservadas com nomes exatos:** `cut_analyze`, `cut_transcript`, `cut_plan`, `cut_export`, `cut_locate_phrase`, `cut_reuse_or_status`, `cut_health`.
* **7 subcomandos CLI preservados com nomes exatos:** `analyze`, `transcript`, `plan`, `export`, `locate-phrase`, `reuse-or-status`, `health`.
* **Parâmetros novos adicionados com default `None`/`False` (100% retrocompatível):**
* Em `cut_plan` (MCP e CLI): `word_gap_ms: int | None = None`, `sentence_gap_ms: int | None = None`, `min_cut_silence_ms: int | None = None`, `edge_guard_ms: int | None = None`, `full_verify: bool = False`.
* Mantidos todos os parâmetros existentes (`aggressiveness`, `cut_mode`, `cut_offset_ms`, `max_pause_ms`, `min_silence_ms`, `pad_before_ms`, `pad_after_ms`, `discard_clip_ids`, `trim_clips`, `update_mode`, `verify_audio`, `auto_apply_safe_actions`, etc.).


* **Fluxo de `cut_analyze` v6.0.0:**
1. `ensure_analysis_assets` (1 FFmpeg + NumPy normalização/RMS/HF-RMS).
2. `transcribe_audio_batched` (Silero VAD + Whisper batched em GPU).
3. `unload_asr_models()` obrigatório antes do alinhamento.
4. `align_words_global` (MMS-300M em GPU sobre 100% das palavras) + `unload_aligner_models()`.
5. `build_word_graph` (expansão acústica por palavra + fricativas + Camada 1 determinística de erros/retakes).
6. Persiste atomicamente `word_graph.json`, `transcript.json` (com `clips` compatível com v5.5), `clips.json`, `analysis.json`, `manifest.json` e espelha no cache compartilhado `vf_core.video_cache` (incluindo `word_graph.json` e `hf_rms_10ms.npy`).


* **Protocolos de saída obrigatórios no `cut_export` (invioláveis para os demais MCPs):**
* `.kdenlive` em `canonical_final_kdenlive_path(output, stem)` + cópia de estágio em `_intermediarios/stages/{stem}_cut.kdenlive` + `preview`/`final` via `vf_core.melt` quando solicitados.
* `_dados/state/{stem}_job_state.json` (`vf_core.contracts.JobState`, `layout_version=2`, `completed_stages=["cut"]`).
* `_dados/state/{stem}_base_timeline.json` (`vf_core.envelope.BaseTimeline`).
* `_dados/state/{stem}_edited_transcript.json` (`vf_core.contracts.EditedTranscript`).
* `_dados/state/{stem}_source_transcript.json`.
* `_dados/state/{stem}_audio_envelope.json`.
* `_relatorios/{stem}_edited_script.txt`.
* Publicação no cache compartilhado (`_publish_shared_base`) e métrica (`record_stage_metric`).


* **`cut_health`:** valida FFmpeg, ffprobe, NVENC, Silero VAD (`compute_vad_probs_10ms`) e `aligner.probe_aligner()` (MMS-300M).

**Passos (ordem estrita):**

1. Ler `vf-cut/src/vf_cut/mcp_server.py`, `vf-cut/src/vf_cut/cli.py`, `vf-cut/src/vf_cut/setup_local.py`, `vf-cut/README.md` e `vf-cut/AGENTS.md`.
2. Atualizar `vf-cut/src/vf_cut/mcp_server.py` conectando todas as 7 tools ao motor v6.0.0 (`media`, `acoustic`, `asr`, `aligner`, `graph`, `planner`, `reports`, `verify`, `nle`), removendo imports mortos (`clips`, `planner_reports`) e garantindo descarregamento sequencial de VRAM (`unload_asr_models()` -> `align_words_global` -> `unload_aligner_models()`).
3. Atualizar `vf-cut/src/vf_cut/cli.py` com as novas flags opcionais de espaçamento e `--full-verify`, preservando todos os subcomandos e códigos de saída JSON.
4. Ajustar `vf-cut/src/vf_cut/setup_local.py` se referenciar dependências ou extras antigos do alinhador.
5. Criar `vf-cut/tests/test_e2e_mcp_cli.py` testando:
* Fluxo completo MCP (`cut_health` -> `cut_analyze` -> `cut_transcript` -> `cut_locate_phrase` -> `cut_plan(word_gap_ms=40, sentence_gap_ms=110, min_cut_silence_ms=160, verify_audio=True)` -> `cut_export` -> `cut_reuse_or_status`) com áudio real sintético + modelos ASR/MMS fake.
* Validação de todos os arquivos gerados em `_dados/state/`, `_relatorios/` e `.kdenlive` usando os validadores oficiais de `vf_core` (`JobState.model_validate_json`, `BaseTimeline.model_validate_json`, `EditedTranscript.model_validate_json`, `validate_kdenlive_file`).
* Fluxo CLI equivalente (`vf-cut analyze`, `vf-cut plan --word-gap-ms 40`, `vf-cut export`, `vf-cut health`).
* Retrocompatibilidade de overrides legados (`max_pause_ms`, `min_silence_ms`) e erro fail-closed (`verify_not_run`, `repetition_gate_blocked`, `destructive_drop_unconfirmed`, `incomplete_transcript_read`).


6. Atualizar `vf-cut/README.md` e `vf-cut/AGENTS.md` refletindo a v6.0.0 (arquitetura Word-Atomic, parâmetros `word_gap_ms`/`sentence_gap_ms`/`min_cut_silence_ms`, fluxo simplificado e requisitos do extra `align`).
7. Executar suíte completa de lint e testes: `cd vf-cut && uv run ruff check src tests && uv run pytest`.
8. Inspecionar a raiz do repositório (`repomix.config.*`, `Makefile`, scripts de release, `.github/workflows/`, `vf-cut/*.bat` e tags git recentes via `git tag --sort=-creatordate | head -n 10`) para identificar os comandos exatos de `repomix` e do fluxo de release configurados no projeto.
9. Executar o `repomix` conforme a configuração encontrada para gerar/atualizar o pacote atualizado do `vf-cut` (`v6.0.0`).
10. Executar o fluxo de release configurado no repositório para a versão `6.0.0` (build/empacotamento, atualização de arquivos de versão/changelog se aplicável, commit, tag e publicação conforme definido nos scripts/workflows do repositório; não inventar flags nem pular etapas).

**Edge Cases e Erros Previstos:**

* `cut_analyze` com `aligner_error` (extra `align` ausente) -> retorna `ok=False` com `error_code="aligner_unavailable"` e `fix_hint` explícito, sem gravar `manifest.json` parcial.
* `cut_export` chamado sem `verify_audio=True` prévio (quando `require_verify=True`) -> bloqueia com `error_code="verify_not_run"`.
* Concorrência em `cut_export` no mesmo `work_dir` -> serializado por `_work_dir_lock` sem corromper `job_state.json` nem `.kdenlive`.
* Entrada de áudio puro (`.wav`/`.mp3`/`.m4a`) -> encapsulada automaticamente em canvas preto via `wrap_audio_to_black_mkv` com `hide_v1=True` no `JobState`.
* `cut_analyze` com `sample_only=True` -> não grava `word_graph.json` nem `transcript.json` e retorna `sample_text` + `post_glossary_candidates`.

**Validação (PASS/FAIL):**

* **Comando:** `cd vf-cut && uv run ruff check src tests && uv run pytest -q && uv run vf-cut --version && uv run vf-cut-mcp --check` + verificação do arquivo gerado pelo `repomix` (existente e não vazio) + confirmação de conclusão sem erros do comando/script de release do repositório (`v6.0.0`).
* **PASS:** exit code `0` em todos os comandos, versão reportada `6.0.0`, 100% dos testes passando, artefato `repomix` atualizado em disco e release `v6.0.0` concluída.
