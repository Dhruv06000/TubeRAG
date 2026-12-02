"""Pre-built demo videos: config, loaders, and a one-time build step.

Build once, locally:  uv run python -m src.demos
"""
import json
import os

DEMO_DIR = "demo_data"

DEMOS = [
    {
        "id": "ZMxuMIFmDuc",
        "title": "Become a Python Core Developer in 3 Easy Steps",
        "questions": [
            "What is the typical path to becoming a Python core developer?",
            "Why does Thomas advise against relying on the 'easy' GitHub label for finding a first issue, and what resources or events does he recommend for newcomers?",
            "What does the speaker say about the Rust programming language?",
            "Summarize this talk in 5 points",
        ],
    },
    {
        "id": "MSgoeuMqUmU",
        "title": "Lecture 1: Course Overview + Introduction to the Shell",
        "questions": [
            "What is a shell and what can you do with it?",
            "Who are the instructors teaching Missing Semester IAP 2026, and what problem inspired them to create the course?",
            "What does the lecturer say about Kubernetes?",
            "Summarize this lecture in 5 points",
        ],
    },
    {
        "id": "VBrjdDifCsM",
        "title": "Kiwix: The Whole Wikipedia in Your Pocket",
        "questions": [
            "What is Kiwix and what does it let you do?",
            "Where is Kiwix deployed in places lacking reliable internet, and why does the video say half the world's population lacks it?",
            "Which programming language is Kiwix written in?",
            "Summarize this video in 3 points",
        ],
    },
    {
        "id": "gHGN6hs2gZY",
        "title": "What Is Design Thinking? An Overview",
        "questions": [
            "What is design thinking?",
            "How does Jonathan define design thinking, and how does its human-centered approach differ from traditional problem-solving processes?",
            "What does the video say about machine learning?",
            "Summarize this video in 5 points",
        ],
    },
]


def index_path(video_id: str) -> str:
    return os.path.join(DEMO_DIR, video_id, "index")


def is_demo(video_id: str) -> bool:
    return os.path.exists(os.path.join(index_path(video_id), "index.faiss"))


def load_demo_text(video_id: str) -> str:
    with open(os.path.join(DEMO_DIR, video_id, "transcript.json"), encoding="utf-8") as f:
        return json.load(f)["text"]


def build_all():
    # imported here so the app doesn't load build-only code at startup
    from dotenv import load_dotenv
    from src.chunking import chunk_transcript
    from src.embedding import get_embedding_model
    from src.faiss_index import build_vector_store, save_vector_store
    from src.ingestion import ingest_transcript_timed

    load_dotenv()
    embeddings = get_embedding_model()
    for d in DEMOS:
        vid = d["id"]
        if is_demo(vid):
            print(f"skip {vid} (already built)")
            continue
        print(f"building {vid} ...")
        text, cues = ingest_transcript_timed(vid)
        os.makedirs(os.path.join(DEMO_DIR, vid), exist_ok=True)
        with open(os.path.join(DEMO_DIR, vid, "transcript.json"), "w", encoding="utf-8") as f:
            json.dump({"text": text, "cues": cues}, f, ensure_ascii=False)
        store = build_vector_store(chunk_transcript(text, cues, vid), embeddings)
        save_vector_store(store, index_path(vid))
    print("done")


if __name__ == "__main__":
    build_all()