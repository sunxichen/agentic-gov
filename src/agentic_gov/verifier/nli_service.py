"""Micro-batched HTTP NLI service for Phase 6 reward throughput.

The existing ``HttpNliChecker`` contract is intentionally small: POST a single
``premise`` plus ``hypotheses`` and receive ``{"results": [...]}``.  This
service keeps that contract while batching concurrent HTTP requests over a short
window into one Transformers forward pass.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from agentic_gov.verifier.nli import (
    RUNTIME_HYPOTHESIS_TEXT_BY_ID,
    NliHit,
    ThresholdedHypothesis,
    _coerce_thresholded_hypothesis,
)


@dataclass(slots=True)
class _PendingRequest:
    premise: str
    hypotheses: list[ThresholdedHypothesis]
    event: threading.Event
    result: list[NliHit] | None = None
    error: BaseException | None = None


class MicroBatchingTransformersNliChecker:
    """Thread-safe NLI checker that batches concurrent ``check`` calls.

    A short queue lock/window coalesces requests.  Model execution is serialized
    only at the batched-forward granularity, never one premise at a time.
    """

    runner_kind = "real"

    def __init__(
        self,
        model_id: str = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
        *,
        max_length: int = 512,
        device: str = "cuda",
        micro_batch_window_ms: float = 5.0,
        max_batch_pairs: int = 128,
        allow_cpu_fallback: bool = False,
    ) -> None:
        self.model_id = model_id
        self.max_length = max_length
        self.device = device
        self.micro_batch_window_ms = max(0.0, micro_batch_window_ms)
        self.max_batch_pairs = max(1, max_batch_pairs)
        self.allow_cpu_fallback = allow_cpu_fallback
        self._queue: queue.Queue[_PendingRequest] = queue.Queue()
        self._loaded: tuple[Any, Any, int, str, str] | None = None
        self._load_lock = threading.Lock()
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def check(
        self,
        premise: str,
        hypotheses: Sequence[ThresholdedHypothesis | Mapping[str, Any]],
    ) -> Sequence[NliHit]:
        normalized = [_coerce_thresholded_hypothesis(hypothesis) for hypothesis in hypotheses]
        if not normalized:
            return []
        pending = _PendingRequest(
            premise=premise,
            hypotheses=normalized,
            event=threading.Event(),
        )
        self._queue.put(pending)
        pending.event.wait()
        if pending.error is not None:
            raise RuntimeError("micro-batched NLI request failed") from pending.error
        return list(pending.result or [])

    def _worker_loop(self) -> None:
        while True:
            first = self._queue.get()
            batch = [first]
            pair_count = len(first.hypotheses)
            deadline = time.monotonic() + self.micro_batch_window_ms / 1000.0
            while pair_count < self.max_batch_pairs:
                timeout = max(0.0, deadline - time.monotonic())
                try:
                    item = self._queue.get(timeout=timeout)
                except queue.Empty:
                    break
                batch.append(item)
                pair_count += len(item.hypotheses)
                if time.monotonic() >= deadline:
                    break
            self._run_batch(batch)

    def _run_batch(self, batch: list[_PendingRequest]) -> None:
        try:
            results_by_request = self._forward_batch(batch)
        except BaseException as exc:  # pragma: no cover - exercised through integration failures.
            for request in batch:
                request.error = exc
                request.event.set()
            return
        for request, result in zip(batch, results_by_request, strict=True):
            request.result = result
            request.event.set()

    def _forward_batch(self, batch: list[_PendingRequest]) -> list[list[NliHit]]:
        tokenizer, model, entailment_idx, _, _ = self._load()
        import torch

        premises: list[str] = []
        hypothesis_texts: list[str] = []
        flat_hypotheses: list[ThresholdedHypothesis] = []
        lengths: list[int] = []
        for request in batch:
            lengths.append(len(request.hypotheses))
            for hyp in request.hypotheses:
                premises.append(request.premise)
                hypothesis_texts.append(RUNTIME_HYPOTHESIS_TEXT_BY_ID.get(hyp.id, hyp.text))
                flat_hypotheses.append(hyp)

        encoded = tokenizer(
            premises,
            hypothesis_texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {
            key: value.to(model.device) if hasattr(value, "to") else value
            for key, value in encoded.items()
        }
        device_type = model.device.type
        with torch.no_grad(), torch.autocast(device_type, enabled=False):
            logits = model(**encoded).logits
            probs = torch.softmax(logits, dim=-1).detach().cpu()

        flat_results = [
            NliHit(
                id=hyp.id,
                score=float(probs[index, entailment_idx]),
                hit=float(probs[index, entailment_idx]) >= hyp.threshold,
            )
            for index, hyp in enumerate(flat_hypotheses)
        ]
        out: list[list[NliHit]] = []
        offset = 0
        for length in lengths:
            out.append(flat_results[offset : offset + length])
            offset += length
        return out

    def _load(self) -> tuple[Any, Any, int, str, str]:
        if self._loaded is not None:
            return self._loaded
        with self._load_lock:
            if self._loaded is not None:
                return self._loaded
            self._loaded = _load_transformers_nli_model(
                self.model_id,
                device=self.device,
                allow_cpu_fallback=self.allow_cpu_fallback,
            )
            return self._loaded


def _load_transformers_nli_model(
    model_id: str,
    *,
    device: str,
    allow_cpu_fallback: bool,
) -> tuple[Any, Any, int, str, str]:
    from agentic_gov.verifier.nli import _file_hash_prefix, _label_index, _local_model_path

    path = _local_model_path(model_id)
    if not path.exists():
        raise FileNotFoundError(f"Local NLI model snapshot not found at {path}")
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - server dependency.
        raise RuntimeError("transformers/torch not installed; NLI service cannot run") from exc

    requested = torch.device(device)
    if requested.type == "cuda" and not torch.cuda.is_available():
        if not allow_cpu_fallback:
            raise RuntimeError(
                "NLI service requested CUDA but no CUDA device is available; "
                "set NLI_SERVICE_ALLOW_CPU_FALLBACK=1 only for explicit local/dev fallback"
            )
        requested = torch.device("cpu")

    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(path), local_files_only=True, torch_dtype=torch.float32
    )
    model.eval()
    model.to(requested)
    entailment_idx = _label_index(model.config, "entailment")
    return (tokenizer, model, entailment_idx, _file_hash_prefix(path), str(path))


def make_handler(checker: MicroBatchingTransformersNliChecker) -> type[BaseHTTPRequestHandler]:
    class NliHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                premise = str(payload["premise"])
                hypotheses = [
                    ThresholdedHypothesis(
                        id=str(item["id"]),
                        text=str(item.get("text") or ""),
                        threshold=float(item["threshold"]),
                    )
                    for item in payload.get("hypotheses", [])
                    if isinstance(item, Mapping)
                ]
                results = checker.check(premise, hypotheses)
                self._send_json(
                    200,
                    {
                        "results": [
                            {"id": hit.id, "score": hit.score, "hit": hit.hit} for hit in results
                        ]
                    },
                )
            except Exception as exc:  # pragma: no cover - HTTP smoke covers shape only.
                self._send_json(500, {"error": type(exc).__name__, "message": str(exc)})

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                self._send_json(200, {"ok": True})
                return
            self._send_json(404, {"error": "not_found"})

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return NliHandler


def serve(
    *,
    host: str = "127.0.0.1",
    port: int = 8097,
    checker: MicroBatchingTransformersNliChecker | None = None,
) -> None:
    checker = checker or MicroBatchingTransformersNliChecker(
        model_id=os.getenv("NLI_MODEL_ID", "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"),
        device=os.getenv("NLI_DEVICE", "cuda"),
        micro_batch_window_ms=float(os.getenv("NLI_MICRO_BATCH_WINDOW_MS", "5")),
        max_batch_pairs=int(os.getenv("NLI_MAX_BATCH_PAIRS", "128")),
        allow_cpu_fallback=os.getenv("NLI_SERVICE_ALLOW_CPU_FALLBACK", "0").lower()
        in {"1", "true", "yes", "on"},
    )
    checker._load()
    server = ThreadingHTTPServer((host, port), make_handler(checker))
    server.serve_forever()


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 6 micro-batched NLI HTTP service")
    parser.add_argument("--host", default=os.getenv("NLI_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("NLI_PORT", "8097")))
    args = parser.parse_args()
    serve(host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["MicroBatchingTransformersNliChecker", "make_handler", "serve"]
