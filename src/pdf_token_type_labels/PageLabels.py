from pydantic import BaseModel, Field
from typing import List

from ..pdf_features.Rectangle import Rectangle
from ..pdf_token_type_labels.Label import Label
from ..pdf_token_type_labels.TokenType import TokenType


class PageLabels(BaseModel):
    number: int
    labels: List[Label]

    def add_label(self, label: Label) -> None:
        self.labels.append(label)

    def get_token_type(self, token_bounding_box: Rectangle) -> TokenType:
        intersection_percentage: float = 0
        token_type: TokenType = TokenType.TEXT
        sorted_labels_by_area = sorted(self.labels, key=lambda x: x.area())
        for label in sorted_labels_by_area:
            if label.intersection_percentage(token_bounding_box) > intersection_percentage:
                intersection_percentage = label.intersection_percentage(token_bounding_box)
                token_type = TokenType.from_index(label.label_type)
            if intersection_percentage > 95:
                return token_type

        return token_type
