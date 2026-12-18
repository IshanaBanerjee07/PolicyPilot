class ContextBuilder:

    def build_context(self, reranked_results):

        context_parts = []
        evidence_sources = []

        for index, result in enumerate(reranked_results, start=1):

            evidence_id = f"E{index}"

            metadata = result["metadata"]

            section_heading = metadata.get(
                "section_heading",
                metadata.get("section", "Unknown Section")
            )

            document_id = metadata.get(
                "document_id", "Unknown Document"
            )

            page_numbers = metadata.get(
                "page_numbers", "Unknown"
            )

            text = result["text"]

            # Format evidence for the LLM
            evidence_text = (
                f"[{evidence_id}]\n"
                f"Section: {section_heading}\n"
                f"Content: {text}\n"
                f"Document ID: {document_id}\n"
                f"Page Numbers: {page_numbers}"
            )

            context_parts.append(evidence_text)

            # Keep source information separately
            evidence_sources.append({
                "evidence_id": evidence_id,
                "document_id": document_id,
                "section_heading": section_heading,
                "page_numbers": page_numbers,
                "text": text
            })

        final_context = "\n\n".join(context_parts)

        return {
            "context": final_context,
            "sources": evidence_sources
        }
