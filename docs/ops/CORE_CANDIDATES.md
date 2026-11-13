# Non-AD Candidate Entry Points

These are explicit experimental candidates. Existing tasks, text defaults, TXT-02's
64-permutation/8-band MinHash, model loading and formal acceptance configurations
are not replaced. No new performance numbers are claimed. Local validation is not
formal Ray/target-machine acceptance.

## Inventory

```bash
python -m runner.primary_review
```

`configs/pipelines/primary_review.json` separates the inspected fixtures from the
seven target datasets. It does not replace the formal matrix. `target_connected`
means the selected formal input is wired and verified, not that a tiny fixture
shares its dataset family. Actual team baseline SHAs remain unknown until recorded
by the team owners. AD implementation belongs to the separate AD workstream.

## Text Alignment

通用runner的原生选择、输出列真实物化、行数与数据近似比较，见[原生执行说明](NATIVE_EXECUTION.md)。新候选自己的`--native-expressions`开关仍可用。

```bash
python -m runner.text_alignment_candidate \
  --task tasks/text_dj_alignment_candidate.json \
  --input sample.jsonl --out candidate.lance --executor ray
```

Input rows contain unique `source_doc_id` and string `text`. Output retains
`source_doc_id`, `chunk_index`, `text`. Duplicate text keeps the first input row,
using DJ's hash. Chunking uses DJ's real `max_len`/`overlap_len`, not the ignored
legacy `chunk_size`. Empty-string chunks are preserved if DJ returns them.

`--native-expressions` replaces only the registered DJ-equivalent email,
punctuation and whitespace expressions; unsupported steps remain DJ-object UDFs.
`--executor local` is for debugging. This independent runner does not use the
legacy routing; the common runner's official/native selection conflict is also fixed as described in NATIVE_EXECUTION.md.

This candidate covers cleaning, exact dedup and chunking only. It is **not** a
complete TXT-01/TXT-02 pipeline: quality filters and MinHash are not included.
The changes alter computation and row counts relative to legacy stand-ins and
must not be mixed into existing baseline results.

Use an isolated environment with DJ 1.5.2, selectolax 0.4.10, ftfy 6.3.1 and wcwidth 0.9.4 for the
full task. The adapter refuses missing/mismatched parser/unicode dependencies
instead of allowing DJ to install them at runtime. This delivery does not install
global packages or change team dependency pins. The model-free whitespace/chunk/email/
punctuation paths are independently testable.

## Image and Audio Observations

```bash
python -m runner.media_quality_candidate --modality image --input images.jsonl --out image_quality.json
python -m runner.media_quality_candidate --modality audio --input audio.jsonl --out audio_quality.json
```

Rows contain `source_id` and `file_path`; images may instead use `data_base64`.
Every row produces a success or failure record. Any failure gives exit status 1.
Image output records the actual Laplacian variance, threshold and pass flag.
It does not silently turn the legacy blur passthrough into a filter. Binary image
inputs now survive native download, shape/aspect/size UDFs and Binary blur output.
Tests cover bytes, bytearray, memoryview, empty and corrupt binary data. Invalid
binary decoding raises ImageUnreadableError; null retains the old row/batch UDF
behavior and is not treated as a successfully decoded image.

Audio observes FFmpeg `astats` decode success/failure. The proxy pass condition is
labelled explicitly, **not** represented as real NMF SNR. Legacy audio filtering is
unchanged. This observer is a diagnostic candidate stage, not a replacement for
the complete Common Voice ASR-preparation chain.

## PDF

```bash
python scripts/pipelines/run_two_layer_pdf.py --manifest raw_pdfs.jsonl \
  --out-dir pdf_candidate --use-ray --document-batch-size 8 --bind-content \
  --metrics-json pdf_metrics.json --result-json pdf_result.json
```

The six outputs are media_objects, pdf_pages, pdf_blocks, pdf_tables, pdf_chunks
and pdf_failures. `--bind-content` adds source-ID/size/sha256 identity before the
timed processing window; its preflight time is reported separately. Default runs
retain the existing ID-only fingerprint.

`--document-batch-size` writes each batch before processing the next, bounding
accumulated derived rows by a batch. It does **not** bound a single enormous PDF,
the input manifest, model instances or Ray's overall memory. Extra appends and Ray
query windows change the workload: compare it as a candidate, not an invisible
change to old timings. Failure counts/status distributions remain explicit.
FinePDFs extracted text is not a substitute for the required raw PDF files.

## Source-Timeline Video

```bash
python -m runner.video_source_candidate --source sample.mp4 --out source_segments \
  --duration-filter-scope segment --max-duration-s 600 --segment-time-s 4
```

`source` scope filters the original video's duration; `segment` scope filters each
detected scene before fixed-duration subdivision. The scope must be explicit.
Source boundaries use input frame timestamps and detected scene times, never
cumulative durations of re-encoded clips. Both requested and frame-resolved
boundaries are recorded. Scene detection errors fail loudly in this candidate.

This is an experimental split stage, **not** the complete long-video preprocessing
and representative-frame pipeline, and unrelated to the discarded AD MP4 path.
It performs a source-frame probe and scene scan, and re-encodes clips; that extra
work is explicit. Nonzero source start_time, unavailable stream duration, duplicate
or missing timestamps are rejected rather than assigned invented positions.

## Generic Lance Candidate

```json
{
  "repo": "https://example.invalid/your-lance-fork",
  "commit": "0123456789abcdef0123456789abcdef01234567",
  "expected_version_prefix": "14.0.0",
  "features": ["IVF_RQ"]
}
```

The example is a schema, not an actual delivered build. Supply the real fork,
commit and capabilities in `opt.json`, together with each environment's matching
`BUILD_INFO.json` and installed native-library identity.

```bash
python scripts/pipelines/run_lance_vector_bench.py run \
  --task tasks/pipeline_lance_vector_search_smoke.json --work-dir work \
  --machine kunpeng950 --python V0=/env/baseline/bin/python \
  --python OPT=/env/candidate/bin/python --opt-build opt.json --out result
```

Both versions independently build/read indexes by default. Explicit
`"query_only_reuses": "V0"` is available only when the owner asserts compatible
index format for a query-only optimization. No V1, PCA or SVE is mandatory.
PCA matrices are omitted when OPT does not claim PCA. Existing fixed/dynamic
search, truth binding, resource/cache gates and build repeats remain in place.
The effective config is saved beside run metadata. Normal invocations without
`--opt-build` retain the historical matrix. Do not use `--dev` results as formal
acceptance. Real paired candidate-build/target-machine performance is still needed.

## Model Test Boundary

The vector-mapper-to-Lance test now isolates a model double to test the actual UDF
and fixed-size-list sink, asserting exact stored values. Separate tests retain
missing-model failure behavior. It does not prove real MiniLM embedding quality;
real inference still requires the offline model, and production loading is unchanged.

## Complete Media Candidate Wiring

The existing two-layer entry points now expose explicit, default-off modes. The
old task files/default routes are unchanged. The modes use separate versioned
result IDs and output directories and refuse overwrite. They are not DJ comparisons.

```bash
python scripts/pipelines/run_two_layer_audio.py \
  --task tasks/audio_asr_prep_canonical.json --objects-lance tiny_audio.lance \
  --segments-out audio_candidate.lance --seg-dir audio_candidate_files \
  --candidate-mode observed-v1 --candidate-executor local --skip-dj \
  --json-out audio_candidate.json

python scripts/pipelines/run_two_layer_video_segments.py \
  --task tasks/video_scene_split_etl.json --objects-lance tiny_video.lance \
  --segments-out video_candidate.lance \
  --candidate-mode source-v1 --candidate-executor local \
  --candidate-duration-filter-scope segment --json-out video_candidate.json
```

Inputs are Lance objects with unique `object_id` (or `sample_id`/`source_id`) and
`file_path`. Audio keeps all declared preparation steps, the explicit astats proxy,
and physical interval/whole slicing. Proxy decode errors are failures, not filters.
Video performs preprocessing, materializes scene clips, subdivides them using the
task's four-second setting, and decodes midpoint representative frames. It verifies
the scene re-encoding frame clock before asserting a source-coordinate mapping.
Candidate scene materialization uses separately timed per-scene FFmpeg windows;
its invocation/I/O cost is not identical to the old segment-muxer implementation.

`--candidate-duration-filter-scope source` applies the declared limits to the
original source exactly once, before preprocessing. The splitter records that this
check has already passed and does not apply the same bounds again to the processed
video. `segment` instead applies them to processed scenes before four-second
subdivision. Standalone source splitting still checks its own input by default.
The scope is mandatory. Split overrides via `--seg-spec`, metadata-only
audio mode, DJ comparison options and ambiguous executor options are rejected.
Candidate scheduling is per complete object, not the old separate fanout/frame
partition axes. `--object-partitions` is supported for Ray; separate fanout/frame
partition CLI overrides are rejected rather than ignored. Local always reports one
partition, irrespective of the task's old Ray settings.

Every input has an ok/filtered/failed record with original ID/path, step trace,
timings and errors in the final JSON. Final segment/frame Lance tables also carry
original source identity and nullable original time boundaries. Audio after
`silenceremove` has a valid processed-audio timeline, but original-time mapping is
explicitly unknown: original bounds stay null, not copied from processed bounds.
Original/processed duration probes and video source-frame probes are extra work,
reported separately; wall time includes them. Result schema is
`schemas/media_candidate_result.schema.json`.

Local commands above are functional debugging only (`formal=false`). Ray wiring
uses the configured Ray runner and complete-object UDFs but has not been verified
in this phase; PM schedules the serial Ray check. No Common Voice/Open-Sora-Plan
integration, throughput or target-machine acceptance is implied.

## Isolated Text Environment and Reproduction

Use a new directory outside the repository. The base must already supply Python
3.11 and DJ 1.5.2. System-site packages are inherited; only the three explicit
overrides are installed into the candidate environment. This is not a hermetic
replacement for the base environment.

```bash
BASE_PYTHON=/path/to/existing/python3.11 \
  bash scripts/env/prepare_text_candidate_env.sh /outside/repo/text-candidate-env

/outside/repo/text-candidate-env/bin/python \
  scripts/validation/validate_text_alignment_candidate.py --out new_text_evidence

python scripts/validation/validate_media_candidates.py --out new_media_evidence
```

The setup uses wheel-only HTTPS package retrieval, pins the known ftfy dependency
wcwidth explicitly, refuses existing environment paths and offers no certificate
bypass. Preserve any required base-runtime `LD_LIBRARY_PATH`. The text verifier
runs the complete delivered clean/dedup/chunk task in UDF/native modes and compares
Lance output to direct DJ objects. It covers dedup, internal newlines and chunk row
expansion without pretending to run TXT-02 MinHash or model quality filters.
The media verifier creates tiny actual WAV/video files and invokes both old CLI
entry points in opt-in local mode, checking positive and intentional-bad-input runs.
