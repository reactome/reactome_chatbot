import json

import pytest

pytest.importorskip("chainlit.langchain.callbacks")

from chainlit.langchain.callbacks import GenerationHelper
from pydantic import BaseModel

from util.generation_settings import patch_llm_settings


class Payload(BaseModel):
    answer: str


def test_real_helper_stores_a_serializable_settings_dict():
    patch_llm_settings(GenerationHelper)

    params = {"_type": "openai", "response_format": Payload}
    _, _, _, settings = GenerationHelper()._build_llm_settings({}, params)

    assert settings["response_format"] == str(Payload)
    assert params["response_format"] is Payload
    json.dumps(settings)
