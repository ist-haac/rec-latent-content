from pydantic import BaseModel
from typing import List


class Aspect(BaseModel):
    aspect: str
    definition: str
    manifestation: str

class AspectList(BaseModel):
    aspects: List[Aspect]


