import json

from util.generation_settings import patch_llm_settings


class ModelMetaclass:
    """Stands in for the pydantic class bound as response_format."""


def _stringify(value):
    if isinstance(value, dict):
        return {key: _stringify(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_stringify(item) for item in value]
    if isinstance(value, str | int | float | bool | type(None)):
        return value
    return str(value)


class Helper:
    def ensure_values_serializable(self, data):
        return _stringify(data)

    def _build_llm_settings(self, serialized, invocation_params=None):
        if invocation_params is None:
            return None, None
        return "openai", "gpt-5.6", None, {"response_format": ModelMetaclass}


def test_settings_are_json_serializable_after_patch():
    helper = Helper()
    settings = helper._build_llm_settings({}, {"_type": "openai"})[3]
    try:
        json.dumps(settings)
    except TypeError:
        pass
    else:
        raise AssertionError("the class should not be serializable before the patch")

    patch_llm_settings(Helper)
    provider, model, tools, settings = helper._build_llm_settings(
        {}, {"_type": "openai"}
    )

    assert (provider, model, tools) == ("openai", "gpt-5.6", None)
    assert settings["response_format"] == str(ModelMetaclass)
    json.dumps(settings)


def test_missing_invocation_params_returns_four_values():
    patch_llm_settings(Helper)
    assert Helper()._build_llm_settings({}) == (None, None, None, None)


def test_patch_is_idempotent():
    patch_llm_settings(Helper)
    patch_llm_settings(Helper)
    assert Helper()._build_llm_settings({}, {"_type": "openai"})[0] == "openai"
