
from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_chunks(documents, chunk_size=700, chunk_overlap=100):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    all_chunks = []

    for document in documents:

        text = document["text"]
        page = document["page"]

        chunks = splitter.split_text(text)

        for index, chunk in enumerate(chunks):

            all_chunks.append({
                "text": chunk,
                "page": page,
                "chunk_id": len(all_chunks) + 1
            })

    return all_chunks
