import json
from pathlib import Path



def as_list(value):
    """Normalizza un attributo che può essere lista, stringa separata da | o scalare."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, str):
        if "|" in value:
            return [item.strip() for item in value.split("|") if item.strip()]
        value = value.strip()
        return [value] if value else []
    return [value]


def first_non_empty(*values, default=None):
    """Restituisce il primo valore non vuoto."""
    for value in values:
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        if isinstance(value, (list, tuple, dict)) and not value:
            continue
        return value
    return default


def get_document_payload(data):
    """
    Normalizza gli schemi JSON
    """
    if isinstance(data, list):
        return {}, [x for x in data if isinstance(x, dict)]

    if not isinstance(data, dict):
        return {}, []

    document_data = (
        data.get("document")
        if isinstance(data.get("document"), dict)
        else data
    )

    annotations = data.get("annotations")
    if not isinstance(annotations, list):
        annotations = []

    if not annotations and isinstance(document_data, dict):
        nested = document_data.get("annotations")
        if isinstance(nested, list):
            annotations = nested

    return document_data, [x for x in annotations if isinstance(x, dict)]


def iter_json_documents(folder_path):
    """Yield dei JSON del dataset"""
    folder = Path(folder_path).expanduser().resolve()
    if not folder.exists():
        raise FileNotFoundError(f"La cartella '{folder}' non esiste.")
    if not folder.is_dir():
        raise NotADirectoryError(f"'{folder}' non è una cartella.")

    for file_path in sorted(folder.glob("*.json")):
        with file_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        document_data, annotations = get_document_payload(data)
        yield file_path, data, document_data, annotations


def extract_plain_text(document_data):
    """Estrae il testo principale dai nomi di campo usati dal corpus."""
    if not isinstance(document_data, dict):
        return ""

    doc = (
        document_data.get("document")
        if isinstance(document_data.get("document"), dict)
        else document_data
    )

    for key in ("plainText", "text", "content"):
        value = doc.get(key)
        if isinstance(value, str):
            return value

    return ""


def extract_annotation_text(annotation, document_data):
    """Estrae il testo annotato usando start/end sul testo originale."""
    if not isinstance(annotation, dict):
        return ""

    plain_text = extract_plain_text(document_data)
    start = annotation.get("start")
    end = annotation.get("end")

    if plain_text and start is not None and end is not None:
        try:
            start_i = int(start)
            end_i = int(end)
            if 0 <= start_i <= end_i <= len(plain_text):
                return plain_text[start_i:end_i]
        except (TypeError, ValueError):
            pass

    return str(
        first_non_empty(
            annotation.get("text"),
            annotation.get("content"),
            default="",
        )
    )


def extract_document_id(document_data, fallback=""):
    return str(
        first_non_empty(
            document_data.get("_id"),
            document_data.get("id"),
            document_data.get("document_id"),
            document_data.get("name"),
            default=fallback,
        )
    )


def extract_document_name(document_data, fallback=""):
    return str(
        first_non_empty(
            document_data.get("name"),
            document_data.get("title"),
            document_data.get("document_name"),
            default=fallback,
        )
    )
