
import argparse
import hashlib
from pathlib import Path

import pymupdf

from app.knowledge import ensure_index, embed


def chunks(text, size=1100, overlap=180):

    text = " ".join(text.split())

    if not text:
        return []

    step = size - overlap

    return [
        text[i:i + size]
        for i in range(0, len(text), step)
        if len(text[i:i + size]) > 80
    ]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pdf",
        default="data/medical_book.pdf"
    )

    args = parser.parse_args()

    pdf = Path(args.pdf)

    if not pdf.exists():
        raise SystemExit(f"PDF file not found: {pdf}")

    # Connect to Pinecone index
    index = ensure_index()

    batch = []

    total_chunks = 0
    total_pages_with_text = 0

    # Open PDF
    with pymupdf.open(pdf) as doc:

        total_pdf_pages = len(doc)

        for page_number, page in enumerate(doc, start=1):

            page_text = page.get_text()

            page_chunks = chunks(page_text)

            if not page_chunks:
                print(f"Skipped empty page: {page_number}")
                continue

            total_pages_with_text += 1

            for part, content in enumerate(page_chunks, start=1):

                key = hashlib.sha256(
                    f"{pdf.name}:{page_number}:{part}:{content}".encode()
                ).hexdigest()

                metadata = {
                    "page": page_number,
                    "text": content,
                    "file": pdf.name,
                    "source": pdf.name
                }

                batch.append((key, content, metadata))

                # Upload every 50 chunks
                if len(batch) >= 50:

                    texts = [item[1] for item in batch]

                    vectors = embed(texts)

                    index.upsert(
                        vectors=[
                            {
                                "id": item[0],
                                "values": vector,
                                "metadata": item[2]
                            }
                            for item, vector in zip(batch, vectors)
                        ]
                    )

                    total_chunks += len(batch)

                    print(f"Uploaded {total_chunks} chunks")

                    batch = []

    # Upload remaining chunks
    if batch:

        texts = [item[1] for item in batch]

        vectors = embed(texts)

        index.upsert(
            vectors=[
                {
                    "id": item[0],
                    "values": vector,
                    "metadata": item[2]
                }
                for item, vector in zip(batch, vectors)
            ]
        )

        total_chunks += len(batch)

        print(f"Uploaded final batch. Total: {total_chunks}")

    # Stop if no text was extracted
    if total_chunks == 0:

        raise SystemExit(
            "No PDF text chunks were extracted. "
            "Check whether the PDF is scanned or empty."
        )

    # Final report
    print("\nIngestion Complete")
    print(f"Total PDF pages: {total_pdf_pages}")
    print(f"Pages containing extractable text: {total_pages_with_text}")
    print(f"Total uploaded chunks: {total_chunks}")

    # Verify Pinecone index
    print("\nChecking Pinecone index...")

    stats = index.describe_index_stats()

    print("\nPinecone Index Statistics:")
    print(stats)


if __name__ == "__main__":
    main()
