import re

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50):
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk size or overlap")

    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(text), step):
        chunks.append(text[start:start + chunk_size])

    return chunks

def split_long_paragraph(text: str, max_size: int):
    """Split text into sentences, with a fallback for long sentences."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())

    pieces = []

    for sentence in sentences:
        if len(sentence) <= max_size:
            pieces.append(sentence)
        else:
            # Fallback for sentences larger than the limit
            for start in range(0, len(sentence), max_size):
                pieces.append(sentence[start:start + max_size])

    return pieces

def chunk_document(
    normalized_document,
    chunk_size: int = 1000,
    overlap: int = 100
):
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk size or overlap")

    chunks = []

    for section_index, section in enumerate(
        normalized_document["sections"]
    ):
        heading = section["heading"]
        heading_text = f"{heading}\n"

        available_size = chunk_size - len(heading_text)

        if available_size <= 0:
            raise ValueError("Chunk size is too small for heading")

        if overlap >= available_size:
            raise ValueError("Overlap must be smaller than available content size")

        # Convert paragraphs into sentence units.
        # Each sentence retains its original page information.
        units = []

        for item in section["content"]:
            paragraph = item["text"].strip()

            if not paragraph:
                continue

            sentences = split_long_paragraph(
                paragraph, available_size
            )

            for sentence in sentences:
                units.append({
                    "text": sentence,
                    "pages": item["page_numbers"]
                })

        start = 0
        section_chunk_index = 0

        while start < len(units):
            current = []
            current_length = 0
            end = start

            # Add sentences until the chunk is full.
            while end < len(units):
                sentence = units[end]["text"]

                extra_length = len(sentence)

                if current:
                    extra_length += 1  # Space between sentences

                if current_length + extra_length > available_size:
                    break

                current.append(units[end])
                current_length += extra_length
                end += 1

            # Safety check: always make progress.
            if end == start:
                raise ValueError(
                    "Unable to fit sentence into chunk"
                )

            chunk_content = " ".join(
                unit["text"] for unit in current
            )

            page_numbers = sorted({
                page
                for unit in current
                for page in unit["pages"]
            })

            chunks.append({
                "chunk_id": (
                    f"section_{section_index}_chunk_"
                    f"{section_chunk_index}"
                ),
                "text": heading_text + chunk_content,
                "section_heading": heading,
                "page_numbers": page_numbers
            })

            section_chunk_index += 1

            if end >= len(units):
                break

            # Move backwards to retain complete sentences
            # within the requested overlap budget.
            next_start = end
            overlap_length = 0

            while next_start > start:
                previous_sentence = units[next_start - 1]["text"]

                extra_length = len(previous_sentence)

                if overlap_length:
                    extra_length += 1

                if overlap_length + extra_length > overlap:
                    break

                overlap_length += extra_length
                next_start -= 1

            # Ensure the next iteration always advances.
            if next_start == start:
                next_start = end

            start = next_start

    return chunks

