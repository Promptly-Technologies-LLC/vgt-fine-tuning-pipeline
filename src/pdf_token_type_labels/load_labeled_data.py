from os import listdir
from os.path import join, isdir

from typing import Generator, Iterable, List, Optional, Tuple
from ..pdf_features.PdfFeatures import PdfFeatures
from .config import TOKEN_TYPE_RELATIVE_PATH


def loop_datasets(token_type_labeled_data_path: str, filter_in: Optional[str]) -> Generator[tuple[str, str], None, None]:
    for dataset_name in listdir(token_type_labeled_data_path):
        if filter_in and filter_in not in dataset_name:
            continue

        dataset_path = join(token_type_labeled_data_path, dataset_name)

        if not isdir(dataset_path):
            continue

        yield dataset_name, dataset_path


def load_labeled_data(pdf_labeled_data_root_path: str, filter_in: Optional[str] = None) -> list[PdfFeatures]:
    if filter_in:
        print(f"Loading only datasets with the key word: {filter_in}")
        print()

    pdfs_features: list[PdfFeatures] = list()
    token_type_labeled_data_path: str = join(pdf_labeled_data_root_path, TOKEN_TYPE_RELATIVE_PATH)

    for dataset_name, dataset_path in loop_datasets(token_type_labeled_data_path, filter_in):
        print(f"loading {dataset_name} from {dataset_path}")

        dataset_pdf_name = [(dataset_name, pdf_name) for pdf_name in listdir(dataset_path)]
        for dataset, pdf_name in dataset_pdf_name:
            pdf_features_optional = PdfFeatures.from_labeled_data(pdf_labeled_data_root_path, dataset, pdf_name)
            if pdf_features_optional is not None:
                pdfs_features.append(pdf_features_optional)

    return pdfs_features
