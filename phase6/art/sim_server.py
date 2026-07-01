"""Launch and manage the frozen-simulator vLLM OpenAI server subprocess.

The launcher process runs in ART's training venv (no ``vllm``).  The simulator
is served out-of-process by the isolated ``vllm_runtime/.venv`` so it can share
GPUs with the trainer/inference engines without polluting their dependencies.
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import suppress
from dataclasses import dataclass
from typing import Any


def find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


@dataclass
class SimServerHandle:
    base_url: str
    served_model_name: str
    process: subprocess.Popen[Any]
    log_path: str

    def terminate(self, timeout: float = 20.0) -> None:
        proc = self.process
        if proc.poll() is not None:
            return
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)


def start_sim_server(
    *,
    vllm_python: str,
    model: str,
    log_path: str,
    lora_path: str | None = None,
    lora_name: str = "simulator_sft",
    tokenizer: str | None = None,
    host: str = "127.0.0.1",
    port: int | None = None,
    gpu_id: str = "0",
    gpu_util: float = 0.25,
    max_model_len: int = 4096,
    max_lora_rank: int = 64,
    dtype: str = "bfloat16",
    enable_prefix_caching: bool = True,
    max_num_seqs: int = 64,
    max_num_batched_tokens: int = 32768,
    ready_timeout: float = 600.0,
) -> SimServerHandle:
    if not os.path.exists(vllm_python):
        raise FileNotFoundError(f"simulator vLLM python not found: {vllm_python}")

    port = port or find_free_port(host)
    served_model_name = lora_name if lora_path is not None else os.path.basename(model.rstrip("/"))

    cmd = [
        vllm_python,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model,
        "--host",
        host,
        "--port",
        str(port),
        "--dtype",
        dtype,
        "--gpu-memory-utilization",
        str(gpu_util),
        "--max-model-len",
        str(max_model_len),
        "--trust-remote-code",
        "--max-num-seqs",
        str(max_num_seqs),
        "--max-num-batched-tokens",
        str(max_num_batched_tokens),
    ]
    if enable_prefix_caching:
        cmd.append("--enable-prefix-caching")
    if tokenizer:
        cmd += ["--tokenizer", tokenizer]
    if lora_path is not None:
        cmd += [
            "--enable-lora",
            "--max-lora-rank",
            str(max_lora_rank),
            "--lora-modules",
            f"{lora_name}={lora_path}",
        ]

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    log_file = open(log_path, "w", buffering=1)  # noqa: SIM115 - kept open by child process
    process = subprocess.Popen(
        cmd,
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    handle = SimServerHandle(
        base_url=f"http://{host}:{port}/v1",
        served_model_name=served_model_name,
        process=process,
        log_path=log_path,
    )
    _wait_ready(host, port, process, ready_timeout, log_path)
    return handle


def _wait_ready(
    host: str,
    port: int,
    process: subprocess.Popen[Any],
    timeout: float,
    log_path: str,
) -> None:
    health_url = f"http://{host}:{port}/health"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"simulator vLLM server exited with code {process.returncode}. "
                f"Check logs at {log_path}"
            )
        try:
            with urllib.request.urlopen(health_url, timeout=5) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        time.sleep(2.0)
    raise TimeoutError(
        f"simulator vLLM server not ready within {timeout}s. Check logs at {log_path}"
    )


__all__ = ["SimServerHandle", "find_free_port", "start_sim_server"]
