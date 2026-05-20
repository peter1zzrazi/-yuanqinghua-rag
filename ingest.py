"""Load knowledge docs, chunk, embed, and store in ChromaDB."""

import os
import re
import chromadb
from chromadb.utils import embedding_functions

KNOWLEDGE_DIR = os.path.join(os.path.dirname(__file__), "knowledge")
DB_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")


def load_documents():
    docs = []
    for fname in sorted(os.listdir(KNOWLEDGE_DIR)):
        if not fname.endswith(".md"):
            continue
        path = os.path.join(KNOWLEDGE_DIR, fname)
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        docs.append({"name": fname, "content": content})
    return docs


def split_markdown(text: str, max_chars: int = 600):
    """Split markdown by ## headings, then sub-split if too long."""
    sections = re.split(r"\n(?=## )", text)
    chunks = []
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        # Extract heading as title hint
        heading_match = re.match(r"^#+ (.+)", sec)
        title = heading_match.group(1) if heading_match else ""
        if len(sec) <= max_chars:
            chunks.append({"title": title, "text": sec})
        else:
            # Sub-split by paragraphs
            paras = sec.split("\n\n")
            buf = ""
            buf_title = title
            for p in paras:
                if len(buf) + len(p) < max_chars:
                    buf += ("\n\n" + p) if buf else p
                else:
                    if buf:
                        chunks.append({"title": buf_title, "text": buf})
                    buf = p
                    buf_title = title
            if buf:
                chunks.append({"title": buf_title, "text": buf})
    return chunks


def main():
    print("Loading documents...")
    docs = load_documents()
    print(f"  Found {len(docs)} documents")

    print("Splitting into chunks...")
    all_chunks = []
    for doc in docs:
        chunks = split_markdown(doc["content"])
        for c in chunks:
            c["source"] = doc["name"]
        all_chunks.extend(chunks)
    print(f"  Created {len(all_chunks)} chunks")

    print("Initializing embedding model (this may download the model on first run)...")
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    print("Storing in ChromaDB...")
    client = chromadb.PersistentClient(path=DB_DIR)

    # Delete existing collection if any
    try:
        client.delete_collection("yuanqinghua")
    except Exception:
        pass

    collection = client.create_collection(
        name="yuanqinghua",
        embedding_function=ef,
    )

    ids = [f"chunk_{i}" for i in range(len(all_chunks))]
    documents = [c["text"] for c in all_chunks]
    metadatas = [{"title": c["title"], "source": c["source"]} for c in all_chunks]

    batch_size = 20
    for i in range(0, len(ids), batch_size):
        end = min(i + batch_size, len(ids))
        collection.add(
            ids=ids[i:end],
            documents=documents[i:end],
            metadatas=metadatas[i:end],
        )
        print(f"  Stored chunks {i}-{end - 1}")

    print(f"Done. {len(all_chunks)} chunks stored in '{DB_DIR}'.")


if __name__ == "__main__":
    main()
