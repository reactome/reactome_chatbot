"""Make chainlit's persisted llm step settings survive json.dumps.

chainlit 2.11 copies ``invocation_params`` into ``generation.settings`` and the
SQLAlchemy data layer stores that dict with ``json.dumps``. A structured
output call binds the pydantic model class as ``response_format``; the class
stays in the request kwargs on purpose because the gpt-5.6 family refuses
function tools, so the only place to fix it is before storage. chainlit's own
``ensure_values_serializable`` already does this for run inputs; this patch
runs the same conversion over the settings dict.

The helper also returns a 2-tuple when ``invocation_params`` is missing while
``_on_run_update`` unpacks four values, so the wrapper normalises that path.
"""

from __future__ import annotations

from typing import Any

_MARK = "_reactome_llm_settings_guard"


def patch_llm_settings(helper_cls: type) -> None:
    """Patch ``GenerationHelper`` once, at app start."""
    original = helper_cls._build_llm_settings  # type: ignore[attr-defined]
    if getattr(original, _MARK, False):
        return

    def _build_llm_settings(
        self: Any,
        serialized: dict[str, Any],
        invocation_params: dict[str, Any] | None = None,
    ) -> tuple[Any, Any, Any, Any]:
        result = original(self, serialized, invocation_params)
        if not isinstance(result, tuple):
            return result  # type: ignore[no-any-return]
        if len(result) == 2:
            return None, None, None, None
        provider, model, tools, settings = result
        if settings is not None:
            settings = self.ensure_values_serializable(settings)
        return provider, model, tools, settings

    setattr(_build_llm_settings, _MARK, True)
    helper_cls._build_llm_settings = _build_llm_settings  # type: ignore[attr-defined]
