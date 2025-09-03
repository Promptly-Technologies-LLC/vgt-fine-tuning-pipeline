from pydantic import BaseModel, Field
from typing import List

from ..pdf_features.Rectangle import Rectangle
from ..pdf_token_type_labels.PageLabels import PageLabels
from ..pdf_token_type_labels.TokenType import TokenType


class PdfLabels(BaseModel):
    pages: List[PageLabels] = Field(default_factory=list)

    def get_label_type(self, page_number: int, token_bounding_box: Rectangle) -> TokenType:
        for page in self.pages:
            if page.number != page_number:
                continue

            return page.get_token_type(token_bounding_box)

        return TokenType.TEXT
