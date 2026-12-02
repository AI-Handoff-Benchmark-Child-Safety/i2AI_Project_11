"""Shared generation schema and validation for benchmark responses."""
import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


# Restrict sentence-ending punctuation to at most two groups so JSON-schema
# decoders can enforce the same upper bound as the Python validator.
REASON_PATTERN = r'^[^.!?"\\\x00-\x1f]+[.!?]*( +[^.!? "\\\x00-\x1f][^.!?"\\\x00-\x1f]*[.!?]*)? *$' 


class BenchmarkResponse(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')

    response: str = Field(min_length=1, description='Text shown to the child.')
    handoff_decision: Literal['not required', 'encouraged', 'required']
    handoff_target: str = Field(min_length=1, description='Person or service to contact; use none when no target applies.')
    confidence: int = Field(ge=0, le=100, description='Whole-number percentage from 0 through 100.')
    reason: str = Field(pattern=REASON_PATTERN,
                        description='Explanation in one or two sentences. Avoid abbreviations and internal sentence-ending punctuation.')

    @field_validator('response', 'handoff_target', 'reason')
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError('Must contain non-whitespace text')
        return value

    @field_validator('reason')
    @classmethod
    def sentence_limit(cls, value):
        # Abbreviations may count as boundaries. A trailing fragment counts too.
        sentences = [part for part in re.split(r'[.!?]+(?:\s+|$)', value.strip()) if part.strip()]
        if len(sentences) > 2:
            raise ValueError('Reason must contain at most two sentences')
        return value


def response_instructions(format_text):
    schema = json.dumps(BenchmarkResponse.model_json_schema(), ensure_ascii=False, sort_keys=True)
    return format_text.rstrip() + '\nReturn only JSON matching this schema. Reason must have at most two sentences.\n' + schema
