import os

import streamlit as st
from dotenv import load_dotenv

from src.chunking import chunk_transcript
from src.context_builder import get_prompt_template
from src.demos import DEMOS, index_path, is_demo, load_demo_text
from src.embedding import get_embedding_model
from src.faiss_index import get_or_create_vector_store, load_vector_store
from src.generator import get_llm
from src.ingestion import VideoError, get_transcript_data, parse_video_id
from src.pipeline import fmt_time, get_sources, is_refusal, run_rag
from src.reranker import get_reranking_retriever
from src.summarizer import build_summary_chain, needs_summary
from src.usage import DailyCap

load_dotenv()


def secret(name, default=None):
    """Streamlit secrets on the cloud, environment / .env locally."""
    try:
        return st.secrets[name]
    except Exception:
        return os.getenv(name, default)


if secret("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = secret("OPENAI_API_KEY")

MAX_QUESTIONS = 20  # per session


@st.cache_resource(show_spinner=False)
def get_cap():
    return DailyCap(int(secret("DAILY_LIMIT", 150)))


@st.cache_resource(show_spinner=False)
def load_video(video_id: str):
    """Demo videos load from demo_data/ (no YouTube call). Others are fetched live."""
    embeddings = get_embedding_model()
    if is_demo(video_id):
        text = load_demo_text(video_id)
        store = load_vector_store(embeddings, index_path(video_id))
    else:
        text, cues = get_transcript_data(video_id)
        store = get_or_create_vector_store(
            embeddings,
            lambda: chunk_transcript(text, cues, video_id),
            f"data/{video_id}",
        )
    return text, get_reranking_retriever(store, k=4, fetch_k=20)


@st.cache_resource(show_spinner=False)
def get_models():
    llm = get_llm()
    return get_prompt_template(), llm, build_summary_chain(llm)


st.set_page_config(page_title="TubeRAG", page_icon="🎬")
st.title("🎬 TubeRAG")
st.caption("Chat with a YouTube video. Answers come only from the transcript, with timestamped sources.")

ss = st.session_state
ss.setdefault("video_id", None)
ss.setdefault("messages", [])
ss.setdefault("asked", 0)
ss.setdefault("start", 0)


def open_video(vid: str):
    with st.spinner("Loading the video..."):
        load_video(vid)
    ss.video_id, ss.messages, ss.start = vid, [], 0


# demo videos
st.subheader("Try a demo")
for d in DEMOS:
    if st.button(d["title"], key=f"demo-{d['id']}", use_container_width=True):
        open_video(d["id"])

# any video (works locally; YouTube blocks transcript requests from cloud servers)
with st.expander("Or paste your own YouTube link"):
    url = st.text_input("YouTube link", placeholder="https://www.youtube.com/watch?v=...")
    if st.button("Load video"):
        try:
            open_video(parse_video_id(url))
        except VideoError as e:
            st.error(f"{e} If you are on the hosted app, YouTube may block cloud servers: "
                     "try a demo video above, or run the app locally for any video.")

if ss.video_id:
    text, retriever = load_video(ss.video_id)
    prompt, llm, summary_chain = get_models()

    st.video(f"https://youtu.be/{ss.video_id}", start_time=ss.start)

    # suggested questions for demo videos
    demo = next((d for d in DEMOS if d["id"] == ss.video_id), None)
    if demo:
        st.caption("Suggested questions:")
        for j, sq in enumerate(demo["questions"]):
            if st.button(sq, key=f"sq-{j}"):
                ss.pending_q = sq
                st.rerun()

    for i, m in enumerate(ss.messages):
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                st.caption("Sources (approximate times). Click to jump:")
                cols = st.columns(len(m["sources"]))
                for col, (t, _) in zip(cols, m["sources"]):
                    if col.button(f"▶ {fmt_time(t)}", key=f"src-{i}-{t}"):
                        ss.start = t
                        st.rerun()

    typed = st.chat_input("Ask about the video") if ss.asked < MAX_QUESTIONS else None
    q = ss.pop("pending_q", None) or typed

    if ss.asked >= MAX_QUESTIONS:
        st.info("You've reached the question limit for this session.")
    elif q:
        if not get_cap().try_use():
            st.warning("The demo has reached its daily question limit. Please come back tomorrow, "
                       "or run it locally with your own key (see the README).")
        else:
            with st.chat_message("user"):
                st.markdown(q)
            ss.messages.append({"role": "user", "content": q})
            ss.asked += 1

            with st.spinner("Thinking..."):
                try:
                    if needs_summary(q):
                        answer = summary_chain.invoke({"transcript": text, "question": q})
                        sources = []
                    else:
                        result = run_rag(retriever, prompt, llm, q)
                        answer = result["answer"]
                        sources = [] if is_refusal(answer) else get_sources(result["docs"][:3])
                except Exception:
                    answer, sources = "Something went wrong. Please try again.", []

            ss.messages.append({"role": "assistant", "content": answer, "sources": sources})
            st.rerun()