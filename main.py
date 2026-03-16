import os
import pickle
from typing import List, Tuple

import faiss
import numpy as np
import requests
import streamlit as st
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

INDEX_FILE = "faiss_store_openai.pkl"
EMBED_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")


def get_openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is missing. Add it to .env or set it in the shell.")
    return OpenAI(api_key=api_key)


def fetch_url_text(url: str) -> str:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
        )
    }
    resp = requests.get(url, timeout=20, headers=headers)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "lxml")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = soup.get_text(separator=" ", strip=True)
    return " ".join(text.split())


def split_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> List[str]:
    if not text:
        return []
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


def get_embeddings(client: OpenAI, texts: List[str]) -> np.ndarray:
    vectors: List[List[float]] = []
    batch_size = 64
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(model=EMBED_MODEL, input=batch)
        vectors.extend(item.embedding for item in response.data)
    return np.array(vectors, dtype=np.float32)


def save_index(file_path: str, index: faiss.Index, chunks: List[str], sources: List[str]) -> None:
    payload = {
        "index_bytes": faiss.serialize_index(index),
        "chunks": chunks,
        "sources": sources,
    }
    with open(file_path, "wb") as f:
        pickle.dump(payload, f)


def load_index(file_path: str) -> Tuple[faiss.Index, List[str], List[str]]:
    with open(file_path, "rb") as f:
        payload = pickle.load(f)
    index = faiss.deserialize_index(payload["index_bytes"])
    chunks = payload["chunks"]
    sources = payload["sources"]
    return index, chunks, sources


def build_context(
    query: str, client: OpenAI, index: faiss.Index, chunks: List[str], sources: List[str], top_k: int = 4
) -> Tuple[str, List[str]]:
    query_vector = get_embeddings(client, [query])
    _, neighbor_ids = index.search(query_vector, top_k)
    selected_chunks: List[str] = []
    selected_sources: List[str] = []
    for idx in neighbor_ids[0]:
        if idx < 0 or idx >= len(chunks):
            continue
        selected_chunks.append(chunks[idx])
        selected_sources.append(sources[idx])
    return "\n\n".join(selected_chunks), sorted(set(selected_sources))


def answer_question(client: OpenAI, question: str, context: str) -> str:
    prompt = (
        "You are a helpful financial news assistant.\n"
        "Answer using only the provided context. "
        "If context is insufficient, say you do not have enough information.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    response = client.responses.create(model=CHAT_MODEL, input=prompt)
    return response.output_text.strip()


st.title("RockyBot: News Research Tool")
st.sidebar.title("News Article URLs")

urls = []
for i in range(3):
    url = st.sidebar.text_input(f"URL {i + 1}")
    if url:
        urls.append(url.strip())

process_url_clicked = st.sidebar.button("Process URLs")
status = st.empty()

if process_url_clicked:
    try:
        client = get_openai_client()
        all_chunks: List[str] = []
        all_sources: List[str] = []

        status.text("Loading and parsing URLs...")
        for url in urls:
            try:
                text = fetch_url_text(url)
                chunks = split_text(text)
                all_chunks.extend(chunks)
                all_sources.extend([url] * len(chunks))
            except Exception as err:
                st.warning(f"Skipped URL due to error: {url} ({err})")

        if not all_chunks:
            st.error("No content could be loaded from the given URLs.")
        else:
            status.text("Creating embeddings and FAISS index...")
            vectors = get_embeddings(client, all_chunks)
            dim = vectors.shape[1]
            index = faiss.IndexFlatL2(dim)
            index.add(vectors)
            save_index(INDEX_FILE, index, all_chunks, all_sources)
            status.success("Processing complete. You can now ask questions.")
    except Exception as err:
        st.error(f"Processing failed: {err}")

question = st.text_input("Question:")
if question:
    if not os.path.exists(INDEX_FILE):
        st.error("No FAISS index found yet. Add URLs and click Process URLs first.")
    else:
        try:
            client = get_openai_client()
            index, chunks, sources = load_index(INDEX_FILE)
            context, used_sources = build_context(question, client, index, chunks, sources)
            answer = answer_question(client, question, context)

            st.header("Answer")
            st.write(answer)

            if used_sources:
                st.subheader("Sources")
                for src in used_sources:
                    st.write(src)
        except Exception as err:
            st.error(f"Failed to answer question: {err}")
