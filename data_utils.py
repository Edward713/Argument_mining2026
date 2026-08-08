import json
from pathlib import Path


def as_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        if "|" in value:
            return [item.strip() for item in value.split("|") if item.strip()]
        return [value]
    return [value]


def get_document_payload(data):
    """Normalize the dataset payload across old and new JSON schemas."""
    if isinstance(data, list):
        return {}, data

    if not isinstance(data, dict):
        return {}, []

    document_data = data.get("document") if isinstance(data.get("document"), dict) else data
    annotations = data.get("annotations", []) if isinstance(data, dict) else []
    if not annotations and isinstance(document_data, dict):
        annotations = document_data.get("annotations", [])

    return document_data, annotations


def iter_json_documents(folder_path):
    """Yield JSON files from a folder with normalized document/annotation payloads."""
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"La cartella '{folder_path}' non esiste.")

    for file_path in sorted(folder.glob("*.json")):
        with open(file_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        document_data, annotations = get_document_payload(data)
        yield file_path, data, document_data, annotations


def extract_plain_text(document_data):
    if isinstance(document_data, dict):
        if isinstance(document_data.get("document"), dict):
            doc = document_data["document"]
        else:
            doc = document_data
        for key in ("plainText", "text", "content"):
            value = doc.get(key)
            if isinstance(value, str):
                return value
    return ""


def extract_annotation_text(annotation, document_data):
    plain_text = extract_plain_text(document_data)
    start = annotation.get("start")
    end = annotation.get("end")
    if isinstance(plain_text, str) and plain_text and start is not None and end is not None:
        try:
            return plain_text[int(start):int(end)]
        except (TypeError, ValueError):
            pass
    return annotation.get("text") or annotation.get("content") or ""
