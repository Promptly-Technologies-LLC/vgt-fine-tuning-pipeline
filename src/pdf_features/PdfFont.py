from lxml.etree import _Element
from pydantic import BaseModel


class PdfFont(BaseModel):
    font_id: str
    font_size: float
    bold: bool
    italics: bool
    color: str

    @staticmethod
    def from_poppler_etree(xml_text_style_tag: _Element) -> "PdfFont":
        family_attr = xml_text_style_tag.attrib.get("family", "")
        bold: bool = "Bold" in family_attr
        italics: bool = "Italic" in family_attr

        size_text = xml_text_style_tag.attrib.get("size", "0")
        try:
            font_size: float = float(size_text)
        except (ValueError, TypeError):
            font_size = 0.0

        color_attr = xml_text_style_tag.attrib.get("color", "#000000")
        color: str = color_attr if color_attr else "#000000"

        font_id = xml_text_style_tag.attrib.get("id", "unknown")
        return PdfFont(font_id=font_id, font_size=font_size, bold=bold, italics=italics, color=color)
