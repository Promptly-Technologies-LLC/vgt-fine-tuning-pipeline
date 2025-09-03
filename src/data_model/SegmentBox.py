from ..pdf_features.PdfPage import PdfPage
from ..pdf_token_type_labels.TokenType import TokenType
from pydantic import BaseModel
from typing import Dict, Union


class SegmentBox(BaseModel):
    left: float
    top: float
    width: float
    height: float
    page_number: int
    page_width: int
    page_height: int
    text: str = ""
    type: TokenType = TokenType.TEXT

    def to_dict(self) -> Dict[str, Union[int, float, str]]:
        return {
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
            "page_number": self.page_number,
            "page_width": self.page_width,
            "page_height": self.page_height,
            "text": self.text,
            "type": self.type.value,
        }


if __name__ == "__main__":
    a = TokenType.TEXT
    print(a.value)
