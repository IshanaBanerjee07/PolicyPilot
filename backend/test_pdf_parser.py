from app.services.rag.normalized_document import create_normalized_document
from app.services.rag.pdf_parser import PDFParser
from app.services.rag.chunking import chunk_document

# Initialize the parser
parser = PDFParser()

# Replace this with the actual PDF filename in storage/documents
pdf_path = "../storage/documents/2a30c339-aa6e-4d5d-bbe7-994b3e1ad00c.pdf"

# Extract document content
text = parser.extract_text(pdf_path)

# Display extracted content
print("\n--- EXTRACTED DOCUMENT CONTENT ---\n")
print(text)

# Display total character count
print("\nTotal characters:", len(text))


# Inspect document elements and their page numbers
result = parser.converter.convert(pdf_path)

for item in result.document.iterate_items():
    element = item[0]

    page_numbers = []

    for provenance in element.prov:
        page_numbers.append(provenance.page_no)

    print(
        "TEXT:", element.text,
        "| TYPE:", element.label,
        "| PAGES:", page_numbers
    )

# Create normalized document representation
normalized_data = create_normalized_document(result, pdf_path)

print("\n--- NORMALIZED DOCUMENT ---\n")

print("Source:", normalized_data["source_file"])
print("Total elements:", normalized_data["total_elements"])

# Display the first 5 elements
for element in normalized_data["elements"][:5]:
    print(element)

print("\n--- SECTION ASSOCIATION ---\n")

for section in normalized_data["sections"]:
    print("\nHeading:", section["heading"])
    print("Pages:", section["page_numbers"])

    for content_item in section["content"]:
        print(
            "  -",
            content_item["element_type"],
            ":",
            content_item["text"][:100]
        )

# Generate structure-aware chunks
chunks = chunk_document(
    normalized_data,
    chunk_size=300,
    overlap=150
)

print("\n--- STRUCTURE-AWARE CHUNKS ---\n")
print("Total chunks:", len(chunks))

# Display the first 3 chunks
for chunk in chunks[:3]:
    print("\nChunk ID:", chunk["chunk_id"])
    print("Section:", chunk["section_heading"])
    print("Pages:", chunk["page_numbers"])
    print("Content:", chunk["text"])
    print("Chunk length:", len(chunk["text"]))

# Verify that no chunk exceeds the maximum size
for chunk in chunks:
    assert len(chunk["text"]) <= 300

print("All chunks passed the size validation!")

# Check metadata for every chunk
for chunk in chunks:
    assert chunk["chunk_id"]
    assert chunk["section_heading"]
    assert chunk["page_numbers"]

print("All chunk metadata checks passed!")