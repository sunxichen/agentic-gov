"""Sandbox engine (Phase 1 §8.2 / §8.3).

The engine is fully domain-agnostic: it only knows about ApiSpec and
Handler. Any housing-fund specific behaviour lives in the handlers.

v1.5 changes (review follow-up to Issues 1-3 / 5):

- Flag preconditions / postconditions honour subject bindings declared on
  the ApiSpec (§8.6 / §9.5 in the PRD). The engine assembles subject
  tuples from `args` for both sides, plus handler `result.data` for
  postconditions, and delegates storage to the scoped `RuntimeFlags`
  ledger.
- The `call_log` passed into handlers is deep-copied so that mutations on
  `request_args` / `result.data` never reach back into the authoritative
  history — this finally fulfils the v1.3 "read-only" contract.
- Scope consistency across all loaded specs is validated at construction
  time, so a spec that disagrees about whether `identity_verified` is
  scoped or global fails loudly the moment the sandbox is built.
"""

from __future__ import annotations

import copy
import operator
from typing import Any

from agentic_gov.sandbox.database import Database, IdGenerator
from agentic_gov.sandbox.errors import UnknownToolError, error_result
from agentic_gov.sandbox.runtime_flags import RuntimeFlags, Subject
from agentic_gov.sandbox.tool_registry import Handler
from agentic_gov.schemas.api_spec import ApiSpec, ArgSpec
from agentic_gov.schemas.policy import PolicyCard
from agentic_gov.schemas.sandbox import (
    DbSnapshot,
    SandboxError,
    SandboxResult,
    ToolCallRecord,
)

# Sentinel used when a subject ref could not be resolved (e.g. `result.foo`
# missing because the handler forgot to populate it). A ref that produces
# this sentinel causes the engine to raise a bug — it means the spec and
# handler disagree, which is not a data error.
_MISSING: Any = object()


class _ScopeMissing:
    """Module-private placeholder meaning 'this flag has never been observed'."""


_SCOPE_UNKNOWN: Any = _ScopeMissing()


class Sandbox:
    """Per-episode sandbox runtime.

    One instance per CanonicalTask; throw it away after `finalize()`.
    """

    def __init__(
        self,
        *,
        task_id: str,
        db_init_state: DbSnapshot,
        policy_card: PolicyCard,
        api_specs: dict[str, ApiSpec],
        tool_handlers: dict[str, Handler],
        policy_params: dict[str, Any] | None = None,
        sandbox_overrides: dict[str, Any] | None = None,
    ) -> None:
        missing_handlers = [name for name in api_specs if name not in tool_handlers]
        if missing_handlers:
            raise ValueError(f"API specs without handlers: {missing_handlers}")
        self.task_id = task_id
        self.policy_card = policy_card
        self.api_specs = dict(api_specs)
        self.tool_handlers = dict(tool_handlers)
        self._validate_flag_scopes()
        self._id_gen = IdGenerator(seed=task_id)
        init_state = db_init_state.model_copy(deep=True)
        init_state.tables["runtime_policy"] = [
            {"name": name, "value": value} for name, value in (policy_params or {}).items()
        ]
        self.db = Database(init_state, id_generator=self._id_gen)
        self.runtime_flags = RuntimeFlags()
        self._tool_call_log: list[ToolCallRecord] = []
        self._terminated = False
        self._call_counter: dict[str, int] = {}
        self._pending_injections: list[dict[str, Any]] = []
        if sandbox_overrides:
            for ie in sandbox_overrides.get("inject_errors", []) or []:
                self._pending_injections.append(dict(ie))

    # ---------------------------------------------------------------- public
    @property
    def tool_call_log(self) -> tuple[ToolCallRecord, ...]:
        """Immutable, defensively-copied view of the episode's tool-call history."""
        return tuple(rec.model_copy(deep=True) for rec in self._tool_call_log)

    def execute(self, tool_name: str, args: dict[str, Any]) -> SandboxResult:
        if self._terminated:
            raise RuntimeError("Sandbox already finalized; no further execute calls allowed.")

        # 1. Tool existence — unknown tools are programming bugs, not data errors.
        if tool_name not in self.api_specs:
            raise UnknownToolError(tool_name)

        # 2. Policy-level allowed_tools whitelist (cross-event guard).
        if tool_name not in self.policy_card.allowed_tools:
            result = error_result(
                SandboxError.TOOL_NOT_ALLOWED,
                tool_name=tool_name,
                allowed=list(self.policy_card.allowed_tools),
            )
            self._record(tool_name, args, result)
            return result

        spec = self.api_specs[tool_name]

        # 3. Required arg presence.
        for arg in spec.required_args:
            if arg.name not in args:
                result = error_result(SandboxError.MISSING_REQUIRED_ARG, field=arg.name)
                self._record(tool_name, args, result)
                return result

        # 4. Type and constraint validation for supplied args (required + optional).
        for arg in list(spec.required_args) + list(spec.optional_args):
            if arg.name not in args:
                continue
            ok, reason = _validate_arg(args[arg.name], arg)
            if not ok:
                result = error_result(SandboxError.INVALID_FORMAT, field=arg.name, reason=reason)
                self._record(tool_name, args, result)
                return result

        # 5. Precondition flags — subject-aware (v1.5).
        for pre in spec.preconditions:
            refs = spec.precondition_subject_refs.get(pre)
            subject: Subject | None
            if refs is None:
                subject = None
            else:
                subject = self._resolve_subject(refs, args=args, result_data=None)
                if subject is None:
                    # A required arg was missing from `args` even though the
                    # earlier check passed. This should be impossible.
                    raise RuntimeError(
                        f"internal: precondition_subject_refs[{pre!r}] could not "
                        "resolve args after required_args validation"
                    )
            if not self.runtime_flags.has(pre, subject):
                detail: dict[str, Any] = {"missing_precondition": pre}
                if subject is not None:
                    detail["required_subject"] = list(subject)
                    detail["subject_refs"] = list(refs or ())
                result = error_result(SandboxError.PRECONDITION_NOT_MET, **detail)
                self._record(tool_name, args, result)
                return result

        # 6. Error injection (§10.3). Counter advances only for calls that
        #    reach this step, so injection semantics are stable under error
        #    retries that never reach the handler.
        self._call_counter[tool_name] = self._call_counter.get(tool_name, 0) + 1
        injected = self._pop_injection(tool_name, self._call_counter[tool_name])
        if injected is not None:
            try:
                code = SandboxError(injected["error_code"])
            except ValueError as e:
                raise ValueError(
                    f"inject_errors: unknown error_code {injected['error_code']!r}"
                ) from e
            result = error_result(code, injected=True)
            self._record(tool_name, args, result)
            return result

        # 7. Dispatch to handler with a *deep-copied* view of the call log.
        #    Frozen records still expose mutable dicts for `request_args`
        #    and `result.data`; deep copying on every dispatch guarantees
        #    handlers cannot poison the authoritative log (§8.6 / Issue 3).
        handler = self.tool_handlers[tool_name]
        call_log_view: tuple[ToolCallRecord, ...] = tuple(
            rec.model_copy(deep=True) for rec in self._tool_call_log
        )
        result = handler(self.db, args, call_log_view)

        # 8. Postconditions — set all flags iff handler returned status=ok.
        #    Subject refs may touch handler-returned data, which only exists
        #    at this stage.
        if result.status == "ok":
            result_data = result.data or {}
            for flag in spec.postconditions:
                refs = spec.postcondition_subject_refs.get(flag)
                if refs is None:
                    if self.runtime_flags.set(flag):
                        result.runtime_flags_delta[flag] = True
                    continue
                subject = self._resolve_subject(refs, args=args, result_data=result_data)
                if subject is None:
                    raise RuntimeError(
                        f"postcondition subject refs {refs!r} for {flag!r} could not be "
                        f"resolved from args={args} result.data={result_data} "
                        "(handler likely forgot to populate the field)"
                    )
                if self.runtime_flags.set(flag, subject):
                    delta_key = f"{flag}:{_subject_repr(subject)}"
                    result.runtime_flags_delta[delta_key] = True

        self._record(tool_name, args, result)
        return result

    def finalize(self) -> DbSnapshot:
        """End the episode and return the final DB snapshot."""
        self._terminated = True
        return self.db.snapshot()

    def export_state(self) -> DbSnapshot:
        """Return a snapshot without terminating the episode (debug / Phase 2)."""
        return self.db.snapshot()

    # --------------------------------------------------------------- helpers
    def _record(self, tool_name: str, args: dict[str, Any], result: SandboxResult) -> None:
        record = ToolCallRecord(
            tool_name=tool_name,
            request_args=copy.deepcopy(args),
            result=result.model_copy(deep=True),
        )
        self._tool_call_log.append(record)

    def _pop_injection(self, tool_name: str, call_idx: int) -> dict[str, Any] | None:
        for i, ie in enumerate(self._pending_injections):
            if ie["tool_name"] == tool_name and ie["on_call"] == call_idx:
                return self._pending_injections.pop(i)
        return None

    def _resolve_subject(
        self,
        refs: tuple[str, ...],
        *,
        args: dict[str, Any],
        result_data: dict[str, Any] | None,
    ) -> Subject | None:
        values: list[Any] = []
        for ref in refs:
            namespace, _, field = ref.partition(".")
            source: dict[str, Any]
            if namespace == "args":
                source = args
            else:  # "result" — validated at schema load time
                if result_data is None:
                    raise RuntimeError(
                        f"subject ref {ref!r} used in precondition context; "
                        "result.* refs are only valid for postconditions"
                    )
                source = result_data
            got = source.get(field, _MISSING)
            if got is _MISSING:
                return None
            values.append(got)
        return tuple(values)

    def _validate_flag_scopes(self) -> None:
        """Fail fast if specs disagree on whether a flag is scoped or global.

        We only compare scope *shape* — (a) scoped vs global, (b) arity of
        the subject tuple. We do NOT compare the individual ref sources
        because `args.*` / `result.*` mixing is intentional: a
        postcondition routinely binds from `result.*` while downstream
        preconditions read `args.*` for the same logical value. As long as
        the arity agrees, the tuples compose correctly at runtime.
        """
        # flag_name -> (None for global, or arity for scoped)
        known_shape: dict[str, int | None] = {}

        def _touch(flag: str, refs: tuple[str, ...] | None) -> None:
            shape: int | None = None if refs is None else len(refs)
            prior = known_shape.get(flag, _SCOPE_UNKNOWN)
            if prior is _SCOPE_UNKNOWN:
                known_shape[flag] = shape
                return
            if prior != shape:
                raise ValueError(
                    f"flag {flag!r} declared with inconsistent subject scope: "
                    f"prior shape={prior!r} vs new shape={shape!r}"
                )

        for spec in self.api_specs.values():
            for pre in spec.preconditions:
                _touch(pre, spec.precondition_subject_refs.get(pre))
            for post in spec.postconditions:
                _touch(post, spec.postcondition_subject_refs.get(post))


def _subject_repr(subject: Subject) -> str:
    """Stable repr used as a key in `runtime_flags_delta` for scoped flags."""
    return "|".join(repr(s) for s in subject)


_NUMERIC_OPS: dict[str, Any] = {
    ">=": operator.ge,
    "<=": operator.le,
    "==": operator.eq,
    "!=": operator.ne,
    ">": operator.gt,
    "<": operator.lt,
}


def _validate_arg(value: Any, arg: ArgSpec) -> tuple[bool, str]:
    """Validate `value` against `arg.type` and `arg.constraint`.

    Numeric types coerce int↔float transparently (common in JSON payloads)
    but reject bool since bool is a subclass of int in Python.
    """
    expected = arg.type
    if expected == "bool" and not isinstance(value, bool):
        return False, f"expected bool, got {type(value).__name__}"
    if expected == "int" and (isinstance(value, bool) or not isinstance(value, int)):
        return False, f"expected int, got {type(value).__name__}"
    if expected == "float" and (isinstance(value, bool) or not isinstance(value, int | float)):
        return False, f"expected float, got {type(value).__name__}"
    if expected == "str" and not isinstance(value, str):
        return False, f"expected str, got {type(value).__name__}"

    c = arg.constraint
    if not c:
        return True, ""

    if c.startswith("in:"):
        allowed = [s.strip() for s in c[3:].split(",") if s.strip()]
        if str(value) not in allowed:
            return False, f"value {value!r} not in allowed set {allowed}"
        return True, ""

    for op_str in (">=", "<=", "==", "!=", ">", "<"):
        if c.startswith(op_str):
            rhs_str = c[len(op_str) :].strip()
            try:
                rhs = float(rhs_str)
            except ValueError:
                return True, ""  # unparsable; treat as documentation-only
            try:
                lhs = float(value)
            except (TypeError, ValueError):
                return False, f"non-numeric value for constraint {c!r}"
            if not _NUMERIC_OPS[op_str](lhs, rhs):
                return False, f"value {value} fails constraint {c!r}"
            return True, ""

    # Unknown constraint grammar — ignore rather than break forward compat.
    return True, ""


# Re-export for tests / external users that import `IdGenerator` via engine.
__all__ = ["IdGenerator", "Sandbox"]
