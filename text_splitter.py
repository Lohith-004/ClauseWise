
def split_text(text, chunk_size=500, chunk_overlap=100):

    if chunk_overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size")

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end]

        chunks.append(chunk)

        start += chunk_size - chunk_overlap

    return chunks


# Sample document
document = """
Employees must provide 90 days notice before resignation.

Employees must complete all assigned responsibilities
before leaving the organization.

Company assets must be returned on the final working day.

Outstanding expenses must be settled before the employee exits.
"""

chunks = split_text(document, chunk_size=100, chunk_overlap=20)

for index, chunk in enumerate(chunks):

    print(f"\nCHUNK {index + 1}")
    print(chunk)
