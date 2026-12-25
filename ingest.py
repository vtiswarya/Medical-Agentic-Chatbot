
import argparse
import hashlib
from pathlib import Path

import pymupdf

from app.knowledge import ensure_index, embed


def chunks(text, size=1100, overlap=180):
    text = " ".join(text.split())
    step = size - overlap

    return [
        text[i:i + size]
        for i in range(0, len(text), step)
        if len(text[i:i + size]) > 80
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", default="data/medical_book.pdf")
    args = parser.parse_args()

    pdf = Path(args.pdf)

    if not pdf.exists():
        raise SystemExit(f"PDF file not found: {pdf}")

    index = ensure_index()
    batch = []

    with pymupdf.open(pdf) as doc:
        for page_number, page in enumerate(doc, start=1):

            page_chunks = chunks(page.get_text())
           

            for part, content in enumerate(page_chunks, start=1):

                key = hashlib.sha256(
                    f"{pdf.name}:{page_number}:{part}:{content}".encode()
                ).hexdigest()

                metadata = {
                    "page": page_number,
                    "text": content,
                    "file": pdf.name
                }

                batch.append((key, content, metadata))
                print(f"Indexed page: {page_number}/{len(doc)}")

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

                    print(f"Uploaded {len(batch)} chunks")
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

        print(f"Uploaded final {len(batch)} chunks")

    print("Ingestion Complete")


if __name__ == "__main__":
    main()
