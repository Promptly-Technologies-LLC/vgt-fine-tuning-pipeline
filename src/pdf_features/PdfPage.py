from typing import Optional, Dict, List

from lxml.etree import _Element
from pydantic import BaseModel

from ..pdf_features.PdfFont import PdfFont
from ..pdf_features.PdfToken import PdfToken


class PdfPage(BaseModel):
    page_number: int
    page_width: int
    page_height: int
    tokens: list[PdfToken]
    pdf_name: Optional[str]

    @staticmethod
    def from_poppler_etree(xml_page: _Element, fonts_by_font_id: Dict[str, PdfFont], pdf_name: str) -> "PdfPage":
        number_text = xml_page.attrib.get("number", "0")
        try:
            page_number = int(number_text)
        except (ValueError, TypeError):
            page_number = 0

        # choose a default font if lookup fails
        default_font: PdfFont = next(iter(fonts_by_font_id.values()), PdfFont(font_id="unknown", font_size=0.0, bold=False, italics=False, color="#000000"))

        tokens: List[PdfToken] = []
        for xml_tag in xml_page.findall(".//text"):
            font_id = xml_tag.attrib.get("font")
            pdf_font = fonts_by_font_id.get(font_id, default_font)
            tokens.append(PdfToken.from_poppler_etree(page_number, xml_tag, pdf_font))
        tokens = [token for token in tokens if token.content.strip()]
        width_text = xml_page.attrib.get("width", "0")
        height_text = xml_page.attrib.get("height", "0")
        try:
            width = int(width_text)
        except (ValueError, TypeError):
            width = 0
        try:
            height = int(height_text)
        except (ValueError, TypeError):
            height = 0
        return PdfPage(
            page_number=page_number,
            page_width=width,
            page_height=height,
            tokens=tokens,
            pdf_name=pdf_name,
        )
