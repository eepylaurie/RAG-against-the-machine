from collections.abc import Iterable
from typing import TypeVar

_T = TypeVar("_T")

def tqdm(
    iterable: Iterable[_T],
    desc: str | None = ...,
    unit: str = ...,
) -> Iterable[_T]: ...
