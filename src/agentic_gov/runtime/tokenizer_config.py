"""Tokenizer metadata normalization for local Qwen checkpoints."""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True, slots=True)
class TokenizerNormalizationResult:
    path: Path
    changed: bool = False
    actions: tuple[str, ...] = field(default_factory=tuple)


def normalize_tokenizer_dir(
    path: str | Path | None,
    *,
    fixed_chat_template: str | Path | None = None,
    sync_chat_template_from_file: bool = True,
    backup: bool = False,
) -> TokenizerNormalizationResult | None:
    """Normalize local tokenizer metadata before Transformers loads it.

    Transformers 4.57 expects ``extra_special_tokens`` to be a mapping.  Some
    exported Qwen dirs carry it as a list, which crashes tokenizer construction.
    When a ``chat_template.jinja`` file exists, keep the inline
    ``tokenizer_config.json["chat_template"]`` synchronized with it so loaders
    do not prefer stale embedded templates.
    """

    if path is None:
        return None
    root = Path(path)
    if not root.exists() or not root.is_dir():
        return None

    actions: list[str] = []
    changed = False
    fixed_template_path = Path(fixed_chat_template) if fixed_chat_template is not None else None
    chat_template_path = root / "chat_template.jinja"

    if fixed_template_path is not None:
        if not fixed_template_path.exists():
            raise FileNotFoundError(f"fixed chat template not found: {fixed_template_path}")
        fixed_text = fixed_template_path.read_text(encoding="utf-8")
        existing = (
            chat_template_path.read_text(encoding="utf-8") if chat_template_path.exists() else None
        )
        if existing != fixed_text:
            _backup_file(chat_template_path, backup)
            chat_template_path.write_text(fixed_text, encoding="utf-8")
            actions.append("chat_template.jinja")
            changed = True

    cfg_path = root / "tokenizer_config.json"
    if not cfg_path.exists():
        return TokenizerNormalizationResult(root, changed, tuple(actions))

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if isinstance(cfg.get("extra_special_tokens"), list):
        cfg.pop("extra_special_tokens", None)
        actions.append("extra_special_tokens")
        changed = True

    if sync_chat_template_from_file and chat_template_path.exists():
        jinja_text = chat_template_path.read_text(encoding="utf-8")
        if cfg.get("chat_template") != jinja_text:
            cfg["chat_template"] = jinja_text
            actions.append("tokenizer_config.chat_template")
            changed = True

    if changed:
        _backup_file(cfg_path, backup)
        cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return TokenizerNormalizationResult(root, changed, tuple(actions))


def normalize_tokenizer_dirs(
    paths: list[str | Path | None],
    *,
    fixed_chat_template: str | Path | None = None,
    backup: bool = False,
) -> list[TokenizerNormalizationResult]:
    out: list[TokenizerNormalizationResult] = []
    seen: set[Path] = set()
    for raw in paths:
        if raw is None:
            continue
        path = Path(raw)
        if path in seen:
            continue
        seen.add(path)
        result = normalize_tokenizer_dir(
            path,
            fixed_chat_template=fixed_chat_template,
            backup=backup,
        )
        if result is not None:
            out.append(result)
    return out


def _backup_file(path: Path, enabled: bool) -> None:
    if not enabled or not path.exists():
        return
    backup_path = path.with_suffix(path.suffix + ".bak")
    counter = 1
    while backup_path.exists():
        backup_path = path.with_suffix(path.suffix + f".bak{counter}")
        counter += 1
    shutil.copy2(path, backup_path)


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Normalize local tokenizer_config.json metadata")
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--fixed-chat-template")
    parser.add_argument("--backup", action="store_true")
    args = parser.parse_args()
    for result in normalize_tokenizer_dirs(
        args.paths,
        fixed_chat_template=args.fixed_chat_template,
        backup=args.backup,
    ):
        actions = ",".join(result.actions) if result.actions else "none"
        print(f"{result.path}: changed={result.changed} actions={actions}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())


__all__ = [
    "TokenizerNormalizationResult",
    "normalize_tokenizer_dir",
    "normalize_tokenizer_dirs",
]
