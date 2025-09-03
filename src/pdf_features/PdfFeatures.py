import json
import os
import subprocess
import shutil
import tempfile
from collections import Counter
from os.path import join, exists
from pathlib import Path
from statistics import mode
from subprocess import CalledProcessError
from lxml import etree
from lxml.etree import _Element, XMLSyntaxError
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple
from pydantic import BaseModel, Field

from ..pdf_features.PdfFont import PdfFont
from ..pdf_features.PdfModes import PdfModes
from ..pdf_features.PdfPage import PdfPage
from ..pdf_features.PdfToken import PdfToken
from ..pdf_token_type_labels.PdfLabels import PdfLabels
from ..pdf_token_type_labels.TokenType import TokenType

XML_NAME = "pdf_etree.xml"
LABELS_FILE_NAME = "labels.json"
TOKEN_TYPE_RELATIVE_PATH = "labels"


class PdfFeatures(BaseModel):
    pages: List[PdfPage]
    fonts: List[PdfFont]
    file_name: str
    file_type: str
    pdf_modes: PdfModes = Field(default_factory=PdfModes)

    def model_post_init(self, ctx: Any) -> None:
        self.get_modes()
        self.get_mode_font()
        self.get_tokens_context()

    def loop_tokens(self) -> Iterator[Tuple[PdfPage, PdfToken]]:
        for page in self.pages:
            for token in page.tokens:
                yield page, token

    def set_token_types(self, labels: PdfLabels) -> None:
        if not labels.pages:
            return

        for page, token in self.loop_tokens():
            token.token_type = labels.get_label_type(token.page_number, token.bounding_box)

    @staticmethod
    def from_poppler_etree(file_path: str | Path, file_name: Optional[str] = None, dataset: Optional[str] = None) -> Optional["PdfFeatures"]:
        try:
            file_content: str = Path(file_path).read_text(encoding="utf-8", errors="ignore")
        except (OSError, UnicodeDecodeError):
            return None

        return PdfFeatures.from_poppler_etree_content(file_path, file_content, file_name, dataset)

    @staticmethod
    def from_poppler_etree_content(
        file_path: str | Path, file_content: str, file_name: Optional[str] = None, dataset: Optional[str] = None
    ) -> "PdfFeatures":
        if not file_content:
            return PdfFeatures.get_empty()

        file_bytes: bytes = file_content.encode("utf-8")

        parser = etree.XMLParser(recover=True, encoding="utf-8")
        root: _Element = etree.fromstring(file_bytes, parser=parser)

        if root is None or not len(root):
            return PdfFeatures.get_empty()

        fonts: List[PdfFont] = [PdfFont.from_poppler_etree(style_tag) for style_tag in root.findall(".//fontspec")]
        fonts_by_font_id: Dict[str, PdfFont] = {font.font_id: font for font in fonts}
        tree_pages: List[_Element] = [tree_page for tree_page in root.findall(".//page")]
        safe_file_name: str = Path(file_path).name if not file_name else file_name
        pages: List[PdfPage] = [
            PdfPage.from_poppler_etree(tree_page, fonts_by_font_id, safe_file_name) for tree_page in tree_pages
        ]

        # Cross-platform: parent directory name of the XML file path
        file_type: str = Path(file_path).parent.name if not dataset else dataset
        file_name: str = Path(file_path).name if not file_name else file_name

        return PdfFeatures(
            pages=pages,
            fonts=fonts,
            file_name=file_name,
            file_type=file_type,
        )

    @staticmethod
    def contains_text(xml_path: str) -> bool:
        try:
            file_content = Path(xml_path).read_text(encoding="utf-8", errors="ignore")
            file_bytes = file_content.encode("utf-8")
            parser = etree.XMLParser(recover=True, encoding="utf-8")
            root: _Element = etree.fromstring(file_bytes, parser=parser)
            text_elements: list[_Element] = root.findall(".//text")
        except (OSError, UnicodeDecodeError, XMLSyntaxError):
            return False
        return len(text_elements) > 0

    @staticmethod
    def is_pdf_encrypted(pdf_path: str | Path) -> bool:
        # If qpdf is not available, assume not encrypted
        if shutil.which("qpdf") is None:
            return False
        try:
            result = subprocess.run(["qpdf", "--show-encryption", str(pdf_path)], capture_output=True, text=True, check=True)
        except CalledProcessError:
            return False
        return False if "File is not encrypted" in result.stdout else True

    @staticmethod
    def from_pdf_path(pdf_path: str | Path, xml_path: str | Path | None = None) -> Optional["PdfFeatures"]:
        remove_xml = False if xml_path else True
        xml_path = str(xml_path) if xml_path else join(tempfile.gettempdir(), XML_NAME)

        if PdfFeatures.is_pdf_encrypted(pdf_path):
            # Only attempt decryption if qpdf exists
            if shutil.which("qpdf") is not None:
                try:
                    subprocess.run(["qpdf", "--decrypt", "--replace-input", str(pdf_path)], check=True)
                except CalledProcessError:
                    # If decryption fails, proceed without failing hard
                    pass

        # Ensure pdftohtml is available
        if shutil.which("pdftohtml") is None:
            return None

        try:
            subprocess.run(["pdftohtml", "-nodrm", "-i", "-xml", "-zoom", "1.0", str(pdf_path), xml_path], check=True)
        except CalledProcessError:
            return None

        if not PdfFeatures.contains_text(xml_path):
            try:
                subprocess.run(["pdftohtml", "-nodrm", "-i", "-hidden", "-xml", "-zoom", "1.0", str(pdf_path), xml_path], check=True)
            except CalledProcessError:
                # It's okay if hidden run fails; we'll try parsing whatever we have
                pass

        pdf_features = PdfFeatures.from_poppler_etree(xml_path, file_name=Path(pdf_path).name)

        if remove_xml and exists(xml_path):
            os.remove(xml_path)

        return pdf_features

    @staticmethod
    def from_labeled_data(pdf_labeled_data_root_path: str | Path, dataset: str, pdf_name: str) -> Optional["PdfFeatures"]:
        xml_path = join(pdf_labeled_data_root_path, "pdfs", pdf_name, XML_NAME)
        pdf_features = PdfFeatures.from_poppler_etree(xml_path, pdf_name, dataset)
        token_type_label_path: str = join(pdf_labeled_data_root_path, TOKEN_TYPE_RELATIVE_PATH)
        token_type_labels_path = join(token_type_label_path, dataset, pdf_name, LABELS_FILE_NAME)
        token_type_labels = PdfFeatures.load_labels(token_type_labels_path)
        if pdf_features is not None:
            pdf_features.set_token_types(token_type_labels)

        return pdf_features

    @staticmethod
    def load_labels(path: str) -> PdfLabels:
        if not exists(path):
            print(f"No labeled data for {path}")
            return PdfLabels(pages=[])

        labels_text = Path(path).read_text()
        labels_dict = json.loads(labels_text)
        return PdfLabels(**labels_dict)

    def get_modes(self) -> None:
        line_spaces, right_spaces = [0], [0]

        for page, token in self.loop_tokens():
            top, bottom = token.bounding_box.top, token.bounding_box.bottom
            left, right = token.bounding_box.left, token.bounding_box.right

            on_the_bottom = [page_token for page_token in page.tokens if bottom < page_token.bounding_box.top]

            on_the_right = [
                line_token
                for line_token in PdfToken.get_same_line_tokens(token, page.tokens)
                if right < line_token.bounding_box.left
            ]

            if len(on_the_bottom):
                line_spaces.append(min(map(lambda x: int(x.bounding_box.top - bottom), on_the_bottom)))

            if not on_the_right:
                right_spaces.append(int(right))

        self.pdf_modes.lines_space_mode = mode(line_spaces)
        self.pdf_modes.right_space_mode = int(self.pages[0].page_width - mode(right_spaces)) if self.pages else 0

    def get_mode_font(self) -> None:
        fonts_counter: Counter = Counter()
        for page, token in self.loop_tokens():
            fonts_counter.update([token.font.font_id])

        if len(fonts_counter.most_common()) == 0:
            return

        font_mode_id = fonts_counter.most_common()[0][0]
        font_mode_token = [font for font in self.fonts if font.font_id == font_mode_id]
        if font_mode_token:
            self.pdf_modes.font_size_mode = float(font_mode_token[0].font_size)

    def get_tokens_context(self) -> None:
        for page, token in self.loop_tokens():
            token.get_context(page.tokens)

    @staticmethod
    def get_empty() -> "PdfFeatures":
        return PdfFeatures(
            pages=[],
            fonts=[],
            file_name="",
            file_type="",
        )
