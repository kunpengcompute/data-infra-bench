"""Opt-in image metrics/audio decode-proxy observations with explicit failures."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path


def observe_audio(path: str, *, min_snr: float = -100.0) -> dict:
    from ops.audio_ops import _find_ffmpeg, _resolve_media_input

    command = [_find_ffmpeg(), "-nostdin", "-v", "error", "-i", _resolve_media_input(path),
               "-af", "astats=metadata=1:reset=1", "-f", "null", "-"]
    from ops._ffmpeg_utils import limit_threads
    subprocess.run(limit_threads(command), check=True, capture_output=True, text=True)
    return {"proxy_pass": float(min_snr) <= 100.0, "implementation": "astats_decode_proxy_not_nmf_snr"}


def observe_rows(rows, modality: str, **params) -> dict:
    if modality not in {"image", "audio"}:
        raise ValueError("modality must be image or audio")
    output = []
    for index, row in enumerate(rows):
        result = {"input_index": index, "source_id": row.get("source_id"), "status": "ok"}
        try:
            if modality == "image":
                import base64
                from ops.image_ops import image_quality_record

                source = (base64.b64decode(row["data_base64"], validate=True)
                          if "data_base64" in row else row["file_path"])
                result.update(image_quality_record(source, **params))
            else:
                result.update(observe_audio(row["file_path"], **params))
        except Exception as exc:
            result.update(status="failed", error_type=type(exc).__name__, error=str(exc)[:2000])
        output.append(result)
    failures = sum(r["status"] == "failed" for r in output)
    return {"candidate": True, "formal": False, "modality": modality, "input_rows": len(output),
            "success_rows": len(output) - failures, "failed_rows": failures, "results": output}


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modality", required=True, choices=("image", "audio"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.0)
    args = parser.parse_args()
    rows = [json.loads(s) for s in args.input.read_text().splitlines() if s.strip()]
    params = {"threshold": args.threshold} if args.modality == "image" else {}
    result = observe_rows(rows, args.modality, **params)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "results"}))
    return 1 if result["failed_rows"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
