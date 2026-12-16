from pathlib import Path

def create_normalized_document(result, file_path: str):
    elements = []
    sections = []

    current_section = None

    for index, item in enumerate(result.document.iterate_items()):
        element = item[0]

        page_numbers = [
            provenance.page_no
            for provenance in element.prov
        ]

        element_data = {
            "element_id": index,
            "text": element.text,
            "element_type": str(element.label),
            "page_numbers": page_numbers
        }

        elements.append(element_data)

        # Start a new section when a heading appears
        if str(element.label) == "section_header":
            current_section = {
                "heading": element.text,
                "page_numbers": page_numbers,
                "content": []
            }
            sections.append(current_section)

        # Attach text and list items to the current section
        elif current_section is not None:
            current_section["content"].append(element_data)

    return {
        "source_file": Path(file_path).name,
        "total_elements": len(elements),
        "total_sections": len(sections),
        "elements": elements,
        "sections": sections
    }
