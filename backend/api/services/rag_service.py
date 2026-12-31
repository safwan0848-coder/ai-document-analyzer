
import os
import re

from groq import Groq

from .vector_store import search_chunks
from ..models import Document


def find_relevant_documents(question: str) -> list[int]:
    """Find documents whose titles are explicitly mentioned in the question."""

    question_words = set(re.findall(r"[a-z0-9]+", question.lower()))

    ignored_words = {"resume", "cv", "pdf", "document", "file"}

    matched_ids = []

    for document in Document.objects.all():
        title_words = set(
            re.findall(r"[a-z0-9]+", document.title.lower())
        ) - ignored_words

        if title_words and title_words.issubset(question_words):
            matched_ids.append(document.id)

    return matched_ids


def answer_question(question: str) -> dict:
    """Retrieve relevant PDF chunks and generate an answer."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    document_ids = find_relevant_documents(question)

    results = search_chunks(
        question,
        top_k=5,
        document_ids=document_ids if document_ids else None,
    )

    if not results:
        return {
            "question": question,
            "answer": "I don't have enough information in the provided documents.",
            "sources": [],
        }

    context = "\n\n".join(
        f"Document: {item['metadata']['document_title']}\n"
        f"Content: {item['text']}"
        for item in results
    )

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured.")

    client = Groq(api_key=api_key)

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer using only the provided PDF context. "
                    "Use information from the relevant documents. "
                    "For comparison questions, compare only the "
                    "documents provided in the context. "
                    "Never mix up information belonging to different people. "
                    "If the answer is missing, say you don't have "
                    "enough information. Do not guess."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"PDF context:\n{context}\n\n"
                    f"Question: {question}"
                ),
            },
        ],
    )

    answer = response.choices[0].message.content

    sources = [
        {
            "document_title": item["metadata"]["document_title"],
            "chunk_index": item["metadata"]["chunk_index"],
            "distance": item["distance"],
        }
        for item in results
    ]

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
    }
