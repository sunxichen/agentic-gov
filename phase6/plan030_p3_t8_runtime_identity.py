"""CPU/file-only host asset + dual interpreter identity gates for P3-T8.

No model/CUDA/package-heavy imports at call time except optional subprocess
measurement under a target venv interpreter. Fail-closed before train model
registration and before live eval backend open.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from phase6.plan030_p3_t6_common import (
    C15_MERGED_AGENT_PATH,
    C15_SERVED_MERGED_TREE_SHA256,
    SIMULATOR_BASE,
    SIMULATOR_LORA,
    file_sha256,
    is_sha256,
    sha256_bytes,
    tree_sha256,
)
from phase6.plan030_p3_t8_common import P3T8Error

# Corrected C15 / simulator pins (remote-measured; receipt must match).
EXPECTED_C15_SERVED_TREE_SHA256 = C15_SERVED_MERGED_TREE_SHA256
EXPECTED_TOKENIZER_IDENTITY_SHA256 = (
    "bfeb2cd71b29cf06c381c988347a432f56bbae668d8bf8e2b58dec0f4345ae5f"
)
EXPECTED_CHAT_TEMPLATE_SHA256 = "72b15a81c6358691d5af5ace9fbe845b5aa33cca921c2449d5f6a83c4ab3f4ee"
EXPECTED_SIMULATOR_BASE_TREE_SHA256 = (
    "d44bf03bf44b63381878d6cb20655acab57325d90ab6f311a3226073da086f8a"
)
EXPECTED_SIMULATOR_LORA_TREE_SHA256 = (
    "cc12e71ea834f907070457bbbe6533c74998c2be033cb9b5e3a856a83ca6a95e"
)

# Dual interpreters (ART train / vLLM eval). Binary SHA alone is insufficient:
# both venvs may resolve to the same uv CPython binary.
TRAIN_INTERPRETER_PATH = "/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python"
EVAL_INTERPRETER_PATH = "/root/autodl-tmp/src/OpenPipe-ART-main/vllm_runtime/.venv/bin/python"

# ART 0.5.18 source identity (host may be dirty; fingerprint source files).
ART_GIT_HEAD = "e7606bf92e109981d9793c6e592d2c261253f11e"
ART_PACKAGE_VERSION = "0.5.18"
ART_ROOT_DEFAULT = "/root/autodl-tmp/src/OpenPipe-ART-main"
ART_CRITICAL_SOURCE_HASHES: dict[str, str] = {
    "src/art/model.py": "f2faff7fb5d1e50e86afc04aa9097563d23f8b4a59262604f4ce5a56c599e2ca",
    "src/art/types.py": "5156f5ebfea29ff489debc6be87c28b95e8b488e0eb042ff532183fcf4e91e90",
    "src/art/utils/sft.py": "1dbf206be1c10656a08f2fc53a9801b15d5625d5fcbab9a7959b6bb1d85d0f07",
    "src/art/local/backend.py": "5a2132a672fe8cdfeeb41bd201a719f3d74ea4a28d1eb27ff9e368ac0ebaa29b",
    "src/art/unsloth/service.py": "25f9f4166b33bcd2822c52693f64add774d2fd80e39ab8e8a54b306811a17ac1",
    "src/art/unsloth/train.py": "633ebccecc29659b671864fa2fb44c21adfbb13880073369e7478098e9a3e88b",
    "src/art/preprocessing/tokenize.py": (
        "0cd2538e5c3d23423c28a90875cb79d8938ee96b7e5d9eac4449ed6339944b5f"
    ),
    "src/art/preprocessing/response_masking.py": (
        "02668318a7d6235d3390e736b7f96b6f2a83016dfea2e8b29800adf2960ab12d"
    ),
    "src/art/dev/model.py": "3e413819ac8575c1349d250bc9b347e5dd0573c4ac9d817360eb8148937c63d4",
    "src/art/dev/get_model_config.py": (
        "1bf8ee590f8a962b28d9f2c46309e20e79d42bdb89ff1c6d5696cf6b6e87a59e"
    ),
    "src/art/loss.py": "b94553517e765417a9c2667894275d6ba9adaaca8c2b03403287909a64225687",
}

# Packages included in the canonical version fingerprint (stable subset).
FINGERPRINT_PACKAGE_NAMES: tuple[str, ...] = (
    "torch",
    "transformers",
    "peft",
    "trl",
    "unsloth",
    "openpipe-art",
    "vllm",
    "safetensors",
    "tokenizers",
    "numpy",
    "accelerate",
    "datasets",
)


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise P3T8Error(message)


def _sha_file(path: Path) -> str:
    return file_sha256(path)


def _tree_sha_plain(root: Path) -> str:
    """Directory tree SHA matching phase6 tree_sha256 (no symlinks)."""
    return tree_sha256(root)


def measure_package_version_fingerprint(python_bin: Path) -> str:
    """Subprocess under *python_bin*: canonical SHA of selected package versions.

    Does not import torch/CUDA into the caller process. Algorithm is local to
    this module and is the receipt-binding measurement for dual venvs.
    """
    python_bin = Path(python_bin)
    _require(python_bin.exists(), f"interpreter missing: {python_bin}")
    names = list(FINGERPRINT_PACKAGE_NAMES)
    code = (
        "import importlib.metadata, json, hashlib, sys\n"
        f"wanted = {names!r}\n"
        "found = {}\n"
        "for dist in importlib.metadata.distributions():\n"
        "    name = (dist.metadata.get('Name') or '').lower().replace('_', '-')\n"
        "    if name in wanted or name.replace('-', '_') in "
        "{w.replace('-', '_') for w in wanted}:\n"
        "        canon = name.replace('_', '-')\n"
        "        found[canon] = dist.version or ''\n"
        "pairs = [[k, found[k]] for k in sorted(found)]\n"
        "payload = json.dumps(pairs, separators=(',', ':'), ensure_ascii=False).encode()\n"
        "sys.stdout.write(hashlib.sha256(payload).hexdigest())\n"
    )
    try:
        out = subprocess.check_output(
            [str(python_bin), "-c", code],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=60,
        )
    except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired) as exc:
        raise P3T8Error(f"package fingerprint subprocess failed for {python_bin}: {exc}") from exc
    digest = out.strip()
    _require(is_sha256(digest), f"malformed package fingerprint from {python_bin}: {digest!r}")
    return digest


def measure_interpreter_identity(python_symlink_path: str | Path) -> dict[str, str]:
    """Measure one venv interpreter: symlink path, binary SHA, pyvenv.cfg, packages."""
    path = Path(python_symlink_path)
    _require(path.exists(), f"interpreter path missing: {path}")
    resolved = path.resolve(strict=True)
    binary_sha = _sha_file(resolved)
    # pyvenv.cfg lives next to bin/ under the venv root.
    venv_root = path.parent.parent if path.parent.name == "bin" else path.parent
    pyvenv = venv_root / "pyvenv.cfg"
    _require(pyvenv.is_file() and not pyvenv.is_symlink(), f"pyvenv.cfg missing: {pyvenv}")
    pyvenv_sha = _sha_file(pyvenv)
    pkg_fp = measure_package_version_fingerprint(path)
    return {
        "resolved_path": str(path),
        "resolved_binary_path": str(resolved),
        "binary_sha256": binary_sha,
        "pyvenv_cfg_sha256": pyvenv_sha,
        "package_version_fingerprint_sha256": pkg_fp,
    }


def compare_interpreter_identity(
    *,
    expected: Mapping[str, Any],
    observed: Mapping[str, Any],
    phase: str,
) -> None:
    """Fail closed if phase interpreter drifts from receipt."""
    for key in (
        "resolved_path",
        "binary_sha256",
        "pyvenv_cfg_sha256",
        "package_version_fingerprint_sha256",
    ):
        exp = expected.get(key)
        obs = observed.get(key)
        _require(
            exp is not None and obs is not None and exp == obs,
            f"{phase} interpreter identity drift on {key}: expected {exp!r}, got {obs!r}",
        )


def measure_c15_assets(
    *,
    c15_path: str | Path = C15_MERGED_AGENT_PATH,
) -> dict[str, str]:
    """File-only C15 served tree + tokenizer aggregate + chat template SHA.

    Mirrors plan030_p2_corrected_receipt._assets C15 half without importing
    heavy eval stacks when S1 helpers are unavailable.
    """
    root = Path(c15_path)
    _require(root.is_dir() and not root.is_symlink(), f"C15 path missing: {root}")
    # Prefer S1 helpers when importable (same algorithm as historical measurements).
    try:
        from phase6.plan030_s1_hardval_eval_executor import (
            checkpoint_tree_identity,
            validate_tokenizer_identity,
        )

        c15 = checkpoint_tree_identity(root)
        tokenizer = validate_tokenizer_identity(root)
        template = next(
            (
                entry["sha256"]
                for entry in tokenizer["file_ledger"]
                if entry["path"] == "chat_template.jinja"
            ),
            None,
        )
        _require(isinstance(template, str), "C15 chat_template.jinja missing")
        assert isinstance(template, str)
        aggregate = sha256_bytes(
            json.dumps(
                {
                    "tree_sha256": c15["tree_sha256"],
                    "tokenizer_digest_sha256": tokenizer["digest_sha256"],
                    "chat_template_sha256": template,
                },
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode()
        )
        # Historical pin uses the P2 aggregate (tokenizer_identity_sha256 field).
        # Prefer ledger-compatible path: if S1 digest path matches expected pin
        # structure, also accept direct chat_template file hash.
        return {
            "tree_sha256": str(c15["tree_sha256"]),
            "tokenizer_identity_sha256": str(tokenizer.get("aggregate_sha256") or aggregate),
            "tokenizer_chat_template_sha256": template,
            "tokenizer_digest_sha256": str(tokenizer["digest_sha256"]),
        }
    except Exception:
        # Fallback pure-file measurement (tests / hosts without full S1 stack semantics).
        tree = _tree_sha_plain(root)
        chat = root / "chat_template.jinja"
        _require(chat.is_file() and not chat.is_symlink(), "chat_template.jinja missing")
        chat_sha = _sha_file(chat)
        # Tokenizer aggregate: sorted tokenizer-ish file digests (fail-closed if empty).
        names = (
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.json",
            "merges.txt",
            "chat_template.jinja",
        )
        ledger: list[tuple[str, str]] = []
        for name in names:
            p = root / name
            if p.is_file() and not p.is_symlink():
                ledger.append((name, _sha_file(p)))
        _require(bool(ledger), "no tokenizer files under C15 path")
        digest = hashlib.sha256(b"".join(f"{n}\0{d}\n".encode() for n, d in ledger)).hexdigest()
        aggregate = sha256_bytes(
            json.dumps(
                {
                    "tree_sha256": tree,
                    "tokenizer_digest_sha256": digest,
                    "chat_template_sha256": chat_sha,
                },
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode()
        )
        return {
            "tree_sha256": tree,
            "tokenizer_identity_sha256": aggregate,
            "tokenizer_chat_template_sha256": chat_sha,
            "tokenizer_digest_sha256": digest,
        }


def measure_simulator_assets(
    *,
    base_path: str | Path = SIMULATOR_BASE,
    lora_path: str | Path = SIMULATOR_LORA,
) -> dict[str, str]:
    base = Path(base_path)
    lora = Path(lora_path)
    _require(base.exists() and not base.is_symlink(), f"simulator base missing: {base}")
    _require(lora.exists() and not lora.is_symlink(), f"simulator lora missing: {lora}")
    try:
        from phase6.plan030_s1_hardval_eval_executor import checkpoint_tree_identity

        return {
            "base_tree_sha256": str(checkpoint_tree_identity(base)["tree_sha256"]),
            "lora_tree_sha256": str(checkpoint_tree_identity(lora)["tree_sha256"]),
        }
    except Exception:
        return {
            "base_tree_sha256": _tree_sha_plain(base) if base.is_dir() else _sha_file(base),
            "lora_tree_sha256": _tree_sha_plain(lora) if lora.is_dir() else _sha_file(lora),
        }


def measure_host_assets(
    *,
    c15_path: str | Path = C15_MERGED_AGENT_PATH,
    simulator_base: str | Path = SIMULATOR_BASE,
    simulator_lora: str | Path = SIMULATOR_LORA,
) -> dict[str, Any]:
    c15 = measure_c15_assets(c15_path=c15_path)
    sim = measure_simulator_assets(base_path=simulator_base, lora_path=simulator_lora)
    return {"c15": c15, "simulator": sim}


def expected_host_asset_constants() -> dict[str, str]:
    return {
        "c15.tree_sha256": EXPECTED_C15_SERVED_TREE_SHA256,
        "c15.tokenizer_identity_sha256": EXPECTED_TOKENIZER_IDENTITY_SHA256,
        "c15.tokenizer_chat_template_sha256": EXPECTED_CHAT_TEMPLATE_SHA256,
        "simulator.base_tree_sha256": EXPECTED_SIMULATOR_BASE_TREE_SHA256,
        "simulator.lora_tree_sha256": EXPECTED_SIMULATOR_LORA_TREE_SHA256,
    }


def verify_host_assets(
    *,
    measured: Mapping[str, Any],
    receipt: Mapping[str, Any] | None = None,
    require_constants: bool = True,
) -> dict[str, Any]:
    """Compare measured C15/simulator assets to constants and optional receipt."""
    c15_raw = measured.get("c15")
    sim_raw = measured.get("simulator")
    _require(isinstance(c15_raw, Mapping) and isinstance(sim_raw, Mapping), "measured assets")
    assert isinstance(c15_raw, Mapping) and isinstance(sim_raw, Mapping)
    c15 = dict(c15_raw)
    sim = dict(sim_raw)

    if require_constants:
        _require(
            c15.get("tree_sha256") == EXPECTED_C15_SERVED_TREE_SHA256,
            f"C15 tree drift: {c15.get('tree_sha256')}",
        )
        # F-ART-05: measured tokenizer aggregate must equal corrected-C15 constant
        # directly (in addition to receipt comparison below).
        _require(
            c15.get("tokenizer_identity_sha256") == EXPECTED_TOKENIZER_IDENTITY_SHA256,
            f"tokenizer identity drift: {c15.get('tokenizer_identity_sha256')}",
        )
        _require(
            c15.get("tokenizer_chat_template_sha256") == EXPECTED_CHAT_TEMPLATE_SHA256,
            f"chat template drift: {c15.get('tokenizer_chat_template_sha256')}",
        )
        _require(
            sim.get("base_tree_sha256") == EXPECTED_SIMULATOR_BASE_TREE_SHA256,
            f"simulator base tree drift: {sim.get('base_tree_sha256')}",
        )
        _require(
            sim.get("lora_tree_sha256") == EXPECTED_SIMULATOR_LORA_TREE_SHA256,
            f"simulator lora tree drift: {sim.get('lora_tree_sha256')}",
        )

    if receipt is not None:
        rc15 = receipt.get("c15_identity")
        rsim = receipt.get("simulator_identity")
        _require(isinstance(rc15, Mapping) and isinstance(rsim, Mapping), "receipt assets")
        assert isinstance(rc15, Mapping) and isinstance(rsim, Mapping)
        for key in ("tree_sha256", "tokenizer_identity_sha256", "tokenizer_chat_template_sha256"):
            # Receipt may use served_merged_tree_sha256 alias for tree.
            exp = rc15.get(key)
            if key == "tree_sha256" and exp is None:
                exp = rc15.get("served_merged_tree_sha256")
            if exp is not None:
                obs_key = key if key != "tree_sha256" else "tree_sha256"
                _require(
                    c15.get(obs_key) == exp,
                    f"receipt C15 {key} drift: expected {exp}, got {c15.get(obs_key)}",
                )
        for key in ("base_tree_sha256", "lora_tree_sha256"):
            exp = rsim.get(key)
            if exp is not None:
                _require(
                    sim.get(key) == exp,
                    f"receipt simulator {key} drift: expected {exp}, got {sim.get(key)}",
                )
        # Hard pin: receipt tokenizer/chat must match known corrected C15 constants.
        tok = rc15.get("tokenizer_identity_sha256")
        chat = rc15.get("tokenizer_chat_template_sha256")
        if is_sha256(tok):
            _require(
                tok == EXPECTED_TOKENIZER_IDENTITY_SHA256,
                "receipt tokenizer_identity not corrected-C15 pin",
            )
        if is_sha256(chat):
            _require(
                chat == EXPECTED_CHAT_TEMPLATE_SHA256,
                "receipt chat_template not corrected-C15 pin",
            )

    return {"status": "HOST_ASSETS_MATCH", "c15": c15, "simulator": sim}


def measure_art_source_identity(
    *,
    art_root: str | Path = ART_ROOT_DEFAULT,
) -> dict[str, Any]:
    """Hash critical ART SFT sources; tree need not be clean but must match receipt."""
    root = Path(art_root)
    _require(root.is_dir(), f"ART root missing: {root}")
    observed: dict[str, str] = {}
    for rel, expected in ART_CRITICAL_SOURCE_HASHES.items():
        path = root / rel
        _require(path.is_file() and not path.is_symlink(), f"ART source missing: {rel}")
        actual = _sha_file(path)
        observed[rel] = actual
        _require(
            actual == expected,
            f"ART source hash drift for {rel}: expected {expected}, got {actual}",
        )
    git_head = None
    git_dir = root / ".git"
    if git_dir.exists():
        try:
            git_head = subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (subprocess.CalledProcessError, OSError):
            git_head = None
    dirty: list[str] = []
    if git_dir.exists():
        try:
            status = subprocess.check_output(
                ["git", "-C", str(root), "status", "--porcelain"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            dirty = [ln for ln in status.splitlines() if ln.strip()]
        except (subprocess.CalledProcessError, OSError):
            dirty = []
    return {
        "art_root": str(root),
        "git_head": git_head,
        "source_hashes_sha256": observed,
        "git_status_porcelain": dirty,
        "openpipe_art_version": ART_PACKAGE_VERSION,
    }


def verify_art_runtime_identity(
    *,
    receipt: Mapping[str, Any],
    art_root: str | Path | None = None,
    measure: bool = True,
) -> dict[str, Any]:
    art_id = receipt.get("art_runtime_identity")
    _require(isinstance(art_id, Mapping), "art_runtime_identity required on receipt")
    assert isinstance(art_id, Mapping)
    _require(art_id.get("git_head") == ART_GIT_HEAD, "ART git_head drift vs pin")
    _require(
        art_id.get("openpipe_art_version") == ART_PACKAGE_VERSION
        or art_id.get("package_version") == ART_PACKAGE_VERSION,
        "openpipe-art version drift",
    )
    hashes = art_id.get("source_hashes_sha256") or art_id.get("critical_source_hashes")
    _require(isinstance(hashes, Mapping), "art source hashes required")
    assert isinstance(hashes, Mapping)
    _require(bool(hashes), "art source hashes empty")
    # F-ART-04 defense-in-depth: every critical SFT source key/value must be present.
    for rel, expected in ART_CRITICAL_SOURCE_HASHES.items():
        _require(rel in hashes, f"missing ART critical source hash key: {rel}")
        _require(
            hashes[rel] == expected,
            f"receipt ART hash drift for {rel}",
        )
    measured: dict[str, Any] | None = None
    if measure:
        root = art_root or art_id.get("art_root") or os.environ.get("ART_ROOT") or ART_ROOT_DEFAULT
        if Path(str(root)).is_dir():
            measured = measure_art_source_identity(art_root=str(root))
            if measured.get("git_head") is not None:
                _require(
                    measured["git_head"] == ART_GIT_HEAD,
                    f"live ART HEAD drift: {measured.get('git_head')}",
                )
    return {
        "status": "ART_RUNTIME_IDENTITY_MATCH",
        "receipt_git_head": art_id.get("git_head"),
        "measured": measured,
    }


def verify_dual_interpreter_receipt_fields(receipt: Mapping[str, Any]) -> None:
    """Fail closed if receipt still uses legacy single interpreter only."""
    train = receipt.get("train_interpreter_identity")
    eval_ = receipt.get("eval_interpreter_identity")
    legacy = receipt.get("interpreter_identity")
    _require(
        isinstance(train, Mapping),
        "train_interpreter_identity required (legacy single interpreter fails closed)",
    )
    _require(
        isinstance(eval_, Mapping),
        "eval_interpreter_identity required (legacy single interpreter fails closed)",
    )
    assert isinstance(train, Mapping) and isinstance(eval_, Mapping)
    for block, label in ((train, "train"), (eval_, "eval")):
        _require(isinstance(block.get("resolved_path"), str), f"{label} resolved_path")
        _require(is_sha256(block.get("binary_sha256")), f"{label} binary_sha256")
        _require(is_sha256(block.get("pyvenv_cfg_sha256")), f"{label} pyvenv_cfg_sha256")
        _require(
            is_sha256(block.get("package_version_fingerprint_sha256")),
            f"{label} package_version_fingerprint_sha256",
        )
    _require(
        train.get("resolved_path") == TRAIN_INTERPRETER_PATH,
        f"train interpreter path drift: {train.get('resolved_path')}",
    )
    _require(
        eval_.get("resolved_path") == EVAL_INTERPRETER_PATH,
        f"eval interpreter path drift: {eval_.get('resolved_path')}",
    )
    # Legacy field may remain for documentation but must not be the only identity.
    if isinstance(legacy, Mapping):
        # If present without dual fields we already failed; dual present → ok.
        pass


def gate_runtime_before_phase(
    *,
    receipt: Mapping[str, Any],
    phase: str,
    measure_assets: bool = True,
    measure_interpreter: bool = True,
    measure_art: bool = True,
    c15_path: str | Path | None = None,
    simulator_base: str | Path | None = None,
    simulator_lora: str | Path | None = None,
    art_root: str | Path | None = None,
) -> dict[str, Any]:
    """Reusable pre-import gate for train or eval phase.

    ``phase`` is ``train`` or ``eval``. Never loads models or CUDA libraries.
    """
    _require(phase in {"train", "eval"}, f"unknown phase: {phase}")
    verify_dual_interpreter_receipt_fields(receipt)
    report: dict[str, Any] = {"phase": phase, "backend_import": False, "cuda": False}

    if measure_art and phase == "train":
        report["art_runtime"] = verify_art_runtime_identity(
            receipt=receipt, art_root=art_root, measure=True
        )

    if measure_assets:
        # Skip measurement if host paths absent (CPU laptop); fail closed on live
        # host when paths exist but mismatch, or when force via env.
        c15 = Path(c15_path or C15_MERGED_AGENT_PATH)
        force = os.environ.get("PLAN030_P3_FORCE_ASSET_MEASURE") == "1"
        if c15.is_dir() or force:
            measured = measure_host_assets(
                c15_path=c15_path or C15_MERGED_AGENT_PATH,
                simulator_base=simulator_base or SIMULATOR_BASE,
                simulator_lora=simulator_lora or SIMULATOR_LORA,
            )
            report["assets"] = verify_host_assets(measured=measured, receipt=receipt)
        else:
            # Receipt constant pins still required (no host measure).
            rc15 = receipt.get("c15_identity")
            rsim = receipt.get("simulator_identity")
            _require(isinstance(rc15, Mapping) and isinstance(rsim, Mapping), "receipt assets")
            assert isinstance(rc15, Mapping) and isinstance(rsim, Mapping)
            _require(
                rc15.get("served_merged_tree_sha256") == EXPECTED_C15_SERVED_TREE_SHA256
                or rc15.get("tree_sha256") == EXPECTED_C15_SERVED_TREE_SHA256,
                "receipt C15 tree not corrected pin",
            )
            _require(
                rc15.get("tokenizer_identity_sha256") == EXPECTED_TOKENIZER_IDENTITY_SHA256,
                "receipt tokenizer not corrected pin",
            )
            _require(
                rc15.get("tokenizer_chat_template_sha256") == EXPECTED_CHAT_TEMPLATE_SHA256,
                "receipt chat template not corrected pin",
            )
            _require(
                rsim.get("base_tree_sha256") == EXPECTED_SIMULATOR_BASE_TREE_SHA256,
                "receipt simulator base not corrected pin",
            )
            _require(
                rsim.get("lora_tree_sha256") == EXPECTED_SIMULATOR_LORA_TREE_SHA256,
                "receipt simulator lora not corrected pin",
            )
            report["assets"] = {
                "status": "RECEIPT_CONSTANTS_PINNED_HOST_PATHS_ABSENT",
                "host_measure": False,
            }

    if measure_interpreter:
        key = "train_interpreter_identity" if phase == "train" else "eval_interpreter_identity"
        expected = receipt[key]
        assert isinstance(expected, Mapping)
        path = Path(str(expected["resolved_path"]))
        if path.exists():
            observed = measure_interpreter_identity(path)
            compare_interpreter_identity(expected=expected, observed=observed, phase=phase)
            report["interpreter"] = {"status": "MATCH", "observed": observed}
        else:
            # Receipt fields still must be complete; path absence only on non-host CPU.
            report["interpreter"] = {
                "status": "RECEIPT_PINNED_INTERPRETER_PATH_ABSENT",
                "expected_path": str(path),
            }
            if os.environ.get("PLAN030_P3_FORCE_INTERPRETER_MEASURE") == "1":
                raise P3T8Error(f"{phase} interpreter path missing under force measure: {path}")

    report["status"] = "RUNTIME_GATE_PASS"
    return report


def require_positive_batch_size(receipt: Mapping[str, Any]) -> int:
    """Require owner-bound exact ART train_sft batch size (pinned to 2).

    Name retained for call-site stability; value is exact pin, not any positive int.
    """
    from phase6.plan030_p3_t6_common import ART_TRAIN_SFT_BATCH_SIZE

    training = receipt.get("training")
    _require(isinstance(training, Mapping), "training block required for batch_size")
    assert isinstance(training, Mapping)
    batch = training.get("batch_size")
    _require(
        isinstance(batch, int)
        and not isinstance(batch, bool)
        and batch == ART_TRAIN_SFT_BATCH_SIZE,
        f"training.batch_size must be exact owner pin {ART_TRAIN_SFT_BATCH_SIZE} (got {batch!r})",
    )
    assert isinstance(batch, int)
    return batch


def require_art_native_training_block(receipt: Mapping[str, Any]) -> dict[str, Any]:
    training_raw = receipt.get("training")
    _require(isinstance(training_raw, Mapping), "training block required")
    assert isinstance(training_raw, Mapping)
    training = dict(training_raw)
    _require(
        training.get("backend") == "art_native_train_sft",
        f"training.backend must be art_native_train_sft, got {training.get('backend')!r}",
    )
    require_positive_batch_size(receipt)
    _require(training.get("shuffle") is False, "training.shuffle must be false")
    _require(
        training.get("lr_schedule") in {"constant_no_warmup", "constant"},
        "training.lr_schedule must be constant_no_warmup",
    )
    _require(training.get("load_in_4bit") is False, "training.load_in_4bit must be false")
    rank = training.get("lora_rank")
    alpha = training.get("lora_alpha")
    _require(isinstance(rank, int) and rank == 128, "lora_rank must be 128")
    _require(isinstance(alpha, int) and alpha == 64, "lora_alpha must be 64")
    dropout = training.get("lora_dropout")
    _require(dropout is not None and float(dropout) == 0.05, "lora_dropout must be 0.05")
    targets = training.get("target_modules")
    expected_targets = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    _require(isinstance(targets, list) and targets == expected_targets, "target_modules drift")
    return training
