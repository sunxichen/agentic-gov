"""ApiSpec schema (Phase 1 §5.3).

v1.5 adds declarative **subject bindings** for preconditions /
postconditions so the engine can enforce per-subject semantics (e.g.
"identity_verified on *this* id_number") without knowing anything about
the domain. See §8.1 / §9.5 of the phase-1 PRD for the rationale and the
v1.5 changelog for the review findings that motivated the addition.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ArgType = Literal["str", "int", "float", "bool"]

# Subject refs are a closed grammar of two forms:
#
#   args.<field>     -> resolves against `args` at (pre|post)condition time
#   result.<field>   -> resolves against handler's SandboxResult.data at
#                       postcondition time (never at precondition time)
#
# The grammar is intentionally minimal: no "db.*" / "call_log.*" / nested
# paths. Widening it later requires an ApiSpec schema bump.
_REF_PATTERN = re.compile(r"^(args|result)\.[A-Za-z_][A-Za-z0-9_]*$")


def _validate_refs(refs: tuple[str, ...], *, allow_result: bool) -> None:
    for ref in refs:
        if not _REF_PATTERN.match(ref):
            raise ValueError(
                f"subject ref {ref!r} must match 'args.<field>' "
                f"{'or result.<field>' if allow_result else ''}"
            )
        if not allow_result and ref.startswith("result."):
            raise ValueError(
                f"subject ref {ref!r} uses 'result.*' in a context that runs "
                "before the handler (precondition); only 'args.*' is allowed here"
            )


class ArgSpec(BaseModel):
    """Argument metadata for an API.

    `constraint` is a simple DSL understood by the engine's `_validate_arg`:
        - "> 0", ">= 0", "< 100", "<= 100", "== 0", "!= 0"  (numeric)
        - "in:rent,purchase"                                 (enum)
    Unrecognised constraints are silently ignored so that forward-compatible
    specs can carry richer metadata for prompt generation.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    type: ArgType
    constraint: str | None = None


class ApiSpec(BaseModel):
    """Static metadata for a sandbox tool.

    The engine reads this object (not the handler) to enforce generic
    preconditions, parameter completeness, and postcondition flag setting.

    Subject binding (v1.5)
    ----------------------
    `precondition_subject_refs[flag] = ("args.id_number", ...)` declares
    that the named precondition flag must have been set for that exact
    subject tuple (assembled from the current `args`) before the handler
    is allowed to run.

    `postcondition_subject_refs[flag] = ("args.id_number", ...)` (or any
    mix of `args.*` / `result.*`) declares that when the handler returns
    `status="ok"` the engine will set the flag for that subject tuple.

    Flags absent from either map are treated as **global** flags (no
    subject binding). A given flag name must be consistently scoped or
    global across all specs that reference it; the engine enforces this
    at spec-registration time.
    """

    model_config = ConfigDict(extra="forbid")

    tool_name: str
    tool_type: Literal["read", "write"]
    description: str
    required_args: list[ArgSpec] = Field(default_factory=list)
    optional_args: list[ArgSpec] = Field(default_factory=list)
    preconditions: list[str] = Field(default_factory=list)
    postconditions: list[str] = Field(default_factory=list)
    precondition_subject_refs: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    postcondition_subject_refs: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    error_codes: list[str] = Field(default_factory=list)
    recoverable_errors: list[str] = Field(default_factory=list)
    unrecoverable_errors: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _partition_must_be_consistent(self) -> ApiSpec:
        declared = set(self.error_codes)
        rec = set(self.recoverable_errors)
        unrec = set(self.unrecoverable_errors)
        unknown = (rec | unrec) - declared
        if unknown:
            raise ValueError(
                f"recoverable/unrecoverable errors not listed in error_codes: {sorted(unknown)}"
            )
        overlap = rec & unrec
        if overlap:
            raise ValueError(
                f"error codes appear in both recoverable and unrecoverable: {sorted(overlap)}"
            )
        return self

    @model_validator(mode="after")
    def _subject_refs_must_reference_declared_flags(self) -> ApiSpec:
        pre_set = set(self.preconditions)
        post_set = set(self.postconditions)
        extra_pre = set(self.precondition_subject_refs) - pre_set
        if extra_pre:
            raise ValueError(
                f"precondition_subject_refs references flags not in preconditions: "
                f"{sorted(extra_pre)}"
            )
        extra_post = set(self.postcondition_subject_refs) - post_set
        if extra_post:
            raise ValueError(
                f"postcondition_subject_refs references flags not in postconditions: "
                f"{sorted(extra_post)}"
            )
        for _flag, refs in self.precondition_subject_refs.items():
            _validate_refs(refs, allow_result=False)
        for _flag, refs in self.postcondition_subject_refs.items():
            _validate_refs(refs, allow_result=True)
        return self
