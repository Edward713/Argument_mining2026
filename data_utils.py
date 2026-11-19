# Normalizza un attributo tra lista, stringa separata da | o scalare
def as_list(value):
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


# Restituisce il primo valore non vuoto
def first_non_empty(*values, default=None):
    for value in values:
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        if isinstance(value, (list, tuple, dict)) and not value:
            continue
        return value
    return default


# Normalizza la struttura del documento e delle annotazioni JSON
def get_document_payload(data):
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


# Estrae il testo principale del documento
def extract_plain_text(document_data):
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


# Estrae lo span annotato usando gli indici start/end
def extract_annotation_text(annotation, document_data):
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
