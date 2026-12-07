from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class ModelError(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class Model(Protocol):
    mode: str

    async def complete(self, system: str, payload: dict, max_tokens: int) -> Completion: ...


async def complete_for(model: Model, system: str, payload: dict, max_tokens: int,
                       response_model: type[BaseModel]) -> Completion:
    if getattr(model, "structured_responses", False):
        return await model.complete(system, payload, max_tokens, response_model=response_model)
    return await model.complete(system, payload, max_tokens)
