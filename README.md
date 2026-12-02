# TubeRAG: A Self-Evaluating YouTube Chatbot

**Live demo:** https://tuberag.streamlit.app

> The free hosting tier puts idle apps to sleep. If you see a "wake up" button, click it and wait about 30 seconds.

Chat with a YouTube video. Answers come only from the video's transcript, with timestamped links back to the moment in the video. The whole pipeline (retriever, generator, end to end) is measured with an automated evaluation suite instead of "it seems to work".

![Demo: asking about a video](docs/demo-1.png)
![Demo: summarizing a video](docs/demo-2.png)

> **Hosted app vs. local.** The hosted app comes with four pre-loaded demo videos, because YouTube blocks transcript requests from cloud server IPs. Pasting any other link works when you run the app on your own machine (see [Getting started](#getting-started)). Details are in [Limitations](#limitations).

## Why this project

Most RAG demos stop at "it answered my question". This one asks whether the answer is any good, and where it fails when it isn't. The chatbot is the product. The eval suite is what makes it trustworthy: it tests the retriever and the generator separately and then together, so a bad score points at the component that caused it. Every retrieval change in this repo was kept or rejected based on those numbers (see [Experiments](#experiments)).

## Try it

1. Open the [live demo](https://tuberag.streamlit.app).
2. Click one of the four demo videos.
3. Click a suggested question, or type your own. Each demo has two question the video can answer, one summary question, and one the video does not cover, so you can see the "I don't know based on this video." behaviour.
4. Click a source time under an answer to jump the embedded video to that moment.

To use any video you like, run the app locally.

## How it works

```mermaid
flowchart LR
    A[YouTube link] --> B[Fetch transcript]
    B --> C[Chunk<br/>1000 chars, 200 overlap]
    C --> D[Embed<br/>text-embedding-3-small]
    D --> E[(FAISS index<br/>saved to disk)]
    DV[Pre-built demo video] --> E
    Q[User question] --> R{Whole-video<br/>question?}
    R -- no --> F[Retrieve top-20]
    E --> F
    F --> G[Rerank with FlashRank<br/>keep best 4]
    G --> H[Build prompt<br/>context + question]
    H --> I[LLM answers from<br/>transcript only]
    R -- yes --> S[Full transcript<br/>+ summary prompt]
    S --> I
    I --> J[Answer + timestamped sources]
```

| Step | Module | What it does |
|---|---|---|
| 1. Ingestion | `src/ingestion.py` | Accepts a YouTube link (watch, youtu.be, Shorts) or a bare video ID, fetches the English transcript with caption timings, and caches it. Gives a clear message for missing captions, private videos, bad links, blocked requests, and transcripts over 150,000 characters. Also loads `.vtt` files for evaluation |
| 2. Chunking | `src/chunking.py` | Recursive character splitting with overlap. Each chunk records the video time where it starts, which powers the source links |
| 3. Embedding | `src/embedding.py` | OpenAI `text-embedding-3-small` for chunks and queries |
| 4. Vector store | `src/faiss_index.py` | Builds, saves and reloads a FAISS index, so each video is indexed once |
| 5. Retrieval | `src/reranker.py` | Top-20 similarity search, then a FlashRank cross-encoder keeps the best 4 |
| 6. Augmentation | `src/context_builder.py` | Joins chunks and fills the prompt template |
| 7. Generation | `src/generator.py` | Calls the LLM with the augmented prompt |
| 8. Pipeline | `src/pipeline.py` | `run_rag`: retrieve, build context, generate. Used by both the app and the end-to-end eval, so they can't drift apart. Also builds the timestamped source links |
| 9. Summaries | `src/summarizer.py` | Routes "summarize this video" questions to the full transcript, because top-k retrieval can't answer them |
| 10. Demo videos | `src/demos.py` | Config, loaders and a one-time build step for the pre-loaded demo videos. Their transcripts and FAISS indexes are saved in `demo_data/`, so the hosted app never calls YouTube for them |
| 11. Usage cap | `src/usage.py` | A shared daily question counter that protects the API budget on the hosted app |
| 12. App | `app.py` | Streamlit chat UI: pick a demo or paste a link, chat, and click a source time to jump the embedded video. Limited to 20 questions per session, plus the shared daily cap |

The prompt tells the model to use only the transcript, answer directly, clean up speech-to-text errors, say what the video does not cover, and reply "I don't know based on this video." when the answer isn't there.

**Why a summary route?** Retrieval finds the few chunks most similar to a question. "Summarize the whole video" is similar to no particular chunk, so retrieval returns arbitrary passages and the model correctly says it doesn't know. Whole-video questions skip retrieval and use the full transcript instead. This route is not RAG, and the evals below cover only the RAG path.

## Evaluation

The suite uses [DeepEval](https://github.com/confident-ai/deepeval) with `gpt-4o-mini` as the judge (threshold 0.7). Three evals, each on 15 golden questions:

| Eval | File | Metrics | Tests |
|---|---|---|---|
| Retriever | `evals/eval_retriever.py` | Contextual Recall, Contextual Precision | Does the right context come back? |
| Generator | `evals/eval_generator.py` | Faithfulness, Answer Relevancy | Given known-good context, is the answer faithful and relevant? |
| Full pipeline | `evals/eval_rag_pipeline.py` | Contextual Relevancy, Faithfulness, Answer Relevancy | The real retriever and generator together |

The generator eval feeds the generator the golden context, so a low score is the generator's fault alone. The pipeline eval uses whatever the retriever actually returns. Every run saves per-question scores, retrieved chunks and the judge's reasons to `result/`, and runs with missing scores are flagged `INCOMPLETE`.

### Generator results

Averages of 2 runs on the same golden set.

| Setup | Faithfulness | Answer Relevancy |
|---|---|---|
| `gpt-6-luna`, original prompt | 0.88 | 0.89 |
| `gpt-5.6-luna`, original prompt | 0.89 | 0.89 |
| `gpt-6-luna`, prompt v2 (current) | 0.89 | 0.88 |

The more expensive model scored the same, so the cheaper one was kept. Prompt v2 is a tie on scores and was kept because answers are about 25% shorter and refusals are consistent.

### Experiments

Each retrieval change was tested alone against a baseline, run twice, and judged on one target and two guardrails. Target: pipeline Contextual Relevancy. Guardrails: retriever recall and pipeline Faithfulness must not drop. Run-to-run noise is about 0.03 to 0.05, so smaller gaps were treated as ties.

| Setup | Retriever recall | Retriever precision | Pipeline Contextual Relevancy | Pipeline Faithfulness | Pipeline Answer Relevancy | Verdict |
|---|---|---|---|---|---|---|
| **Baseline**: chunk 1000/200, k=4, no reranker | 0.90 | 0.88 | 0.44 | 0.95 | 0.89 | reference |
| Chunk 500/100, k=4 | 0.88 | 0.75 | 0.40 | 0.92 | 0.83 | **Rejected**: worse everywhere |
| **Chunk 1000/200, top-20 + reranker, k=4** | 0.91 | 0.84 | 0.42 | 0.95 | 0.90 | **Kept**: fixes real failures |
| Chunk 1000/200, top-20 + reranker, k=3 | 0.90 | 0.85 | 0.47 (1 run) | 0.82 (1 run) | 0.86 (1 run) | **Rejected**: Faithfulness dropped 0.13 |
| Chunk 1000/200, top-20 + BGE reranker (`BAAI/bge-reranker-v2-m3`), k=4 | 0.94 | 0.89 | 0.46 | 0.94 | 0.86 | **Rejected**: better retriever, no better answers |

What each result taught:

- **Smaller chunks (500) hurt.** Contextual Relevancy didn't improve, and precision fell by 0.14. With k=4 the generator saw half as much text, and one question went from answered to "I don't know".
- **The reranker fixed specific failures without moving the average.** The "regression testing" question went from recall 0 and precision 0 to 1.0 and 1.0, because its right chunks sat at ranks 7, 15 and 26 and now reach the top 4. A step-by-step prompting question went from a flat refusal to a real answer. Contextual Relevancy stayed near 0.4, because 1000-character chunks of lecture speech contain off-topic sentences whichever chunks are picked. FlashRank was chosen over an LLM reranker because the judge is also `gpt-4o-mini`, and a reranker built on the judge would inflate the score.
- **k=3 raised the target and broke a guardrail.** Contextual Relevancy rose by 0.06, but the 4th chunk often held the answer, so Faithfulness fell by 0.13.
- **A stronger reranker improved the retriever but not the answers.** Swapping FlashRank for the multilingual BGE cross-encoder (2.2 GB, run on a GPU) raised retriever recall by 0.03 and precision by 0.05. The retrieved chunks were identical across both runs, so the retriever side is stable. But pipeline Contextual Relevancy moved only 0.04 (a tie), Faithfulness held at 0.94, and Answer Relevancy fell by 0.03 to 0.04. The step-by-step prompting question, which FlashRank answers well, stayed weak under BGE in both runs. Looking at the retriever eval alone would have suggested adopting BGE; the pipeline eval is what showed it doesn't pay for its size.

The final setup is chunk 1000/200, top-20 candidates, FlashRank reranking, k=4. The rejected runs are kept in `result/experiments/`.

### Limitations

- **Hosted app:** YouTube blocks transcript requests from cloud server IPs, so the hosted app only works with the four pre-loaded demo videos. Pasting another link there shows a message. The app runs fully on a local machine for any video with English captions.
- **Hosted app limits:** each session is limited to 20 questions, and all visitors share a daily question cap, to keep API cost bounded. The cap is a counter in memory, so it resets when the app restarts. The OpenAI account behind the demo is prepaid with auto-reload off, which is the hard limit.
- **Sleeping app:** the free hosting tier puts idle apps to sleep, so the first visit can take about 30 seconds.
- 15 golden questions per eval, so one question moves a score by about 6.7 points.
- One judge model (`gpt-4o-mini`), so judge bias is not measured. Some golden contexts mix up similar terms (MMLU vs MMLU Pro) or don't answer their question, which makes a few items unstable and caps generator Faithfulness near 0.88.
- The evals use transcripts from a course that are not included in the repo, so the retriever and pipeline results can't be reproduced without them (see Acknowledgments).
- Contextual Relevancy stays low (about 0.4), partly because of how spoken-word chunks are written, and Answer Relevancy penalizes a correct "I don't know".
- Vague questions can retrieve poorly. For example, "what are the components of FastAPI?" returns "I don't know" because the video never lists components.
- The summary route works for transcripts that fit in the model's context, and has no eval of its own. It is also the most expensive question type, because it sends the whole transcript.
- Videos whose transcript is over 150,000 characters (roughly 3 hours of speech) are refused, to keep indexing cost bounded.
- The source timestamps shown with answers are approximate (each points to the caption at or just before the start of a retrieved chunk) and have no eval of their own.
- Reranker comparisons used one candidate pool size (top-20). A wider pool was not tested.

## Getting started

**Requirements:** Python 3.12, [uv](https://docs.astral.sh/uv/), an OpenAI API key.

```bash
git clone https://github.com/Dhruv06000/TubeRAG.git
cd TubeRAG
uv sync
```

Create a `.env` file in the project root:

```
OPENAI_API_KEY=your_key_here
```

**Web app (Streamlit).**

```bash
uv run streamlit run app.py
```

Click a demo video, or open **Or paste your own YouTube link**, paste a link and click **Load video**. Ask questions, and click a source time under an answer to jump the embedded video to that moment. Each session is limited to 20 questions. To change the shared daily cap, set `DAILY_LIMIT` in `.env` (default 150).

**Terminal chat.**

```bash
uv run python main.py
```

Paste any YouTube link when asked (`youtube.com/watch?v=...`, `youtu.be/...` or a Shorts link). A bad link, a video without English captions, a private video or a very long one gives a short message and asks again. Type `exit` to quit.

The first run downloads the reranker model (about 22 MB), fetches the transcript, and builds and saves the index under `data/<VIDEO_ID>`. Asking about the same video again loads it instantly.

**Rebuild or change the demo videos.** Edit the `DEMOS` list in `src/demos.py`, then run:

```bash
uv run python -m src.demos
```

This fetches each transcript, builds its index and saves both under `demo_data/`. Videos that are already built are skipped.

**Run the evals** (they call the OpenAI API and cost money):

```bash
uv run python -m evals.eval_retriever
uv run python -m evals.eval_generator
uv run python -m evals.eval_rag_pipeline
```

The retriever and pipeline evals read `.vtt` transcript files from `knowledge_base/`, which is not included in the repo (the transcripts belong to their course). Put your own `.vtt` files there and write golden questions for them. Delete `data/knowledge_base_index` whenever you change the chunk size or embedding model.

## Deploying your own copy

The app is deployed on Streamlit Community Cloud from `app.py`, using `requirements.txt`. In the app's Secrets, set:

```
OPENAI_API_KEY = "..."
DAILY_LIMIT = 100
```

Use a separate OpenAI project and key for the deployment, and keep the account on prepaid credits with auto-reload off, so spending cannot exceed what you loaded.

## Project structure

```
.
├── app.py                  # Streamlit chat app
├── main.py                 # terminal chat loop
├── requirements.txt        # dependencies for the hosted app
├── src/                    # RAG pipeline, one module per step
│   ├── demos.py            # demo video config, loaders, build step
│   └── usage.py            # shared daily question cap
├── demo_data/              # pre-built transcripts and FAISS indexes for the demos
├── evals/                  # eval scripts and shared harness
├── goldens/                # golden question sets
├── result/                 # saved eval runs (per-question scores and reasons)
│   └── experiments/        # rejected experiments, kept for reference
├── docs/                   # screenshots
├── data/                   # saved indexes, cached transcripts (gitignored)
└── knowledge_base/         # your .vtt transcripts for evals (gitignored)
```

## Roadmap

Done: a hosted demo with pre-loaded videos, timestamped source links, and a spending cap. Planned, not built yet:

- **PDF support:** the same pipeline for text PDFs, with page-number citations and its own golden set and eval.
- **Tests and CI:** unit tests for the parsing, source and cap helpers, run on every push.
- **Chat memory** with history-aware query rewriting, so follow-up questions work.
- **Cited answers, further:** show the supporting excerpts themselves with every answer.
- **Later ideas:** a paste-transcript fallback, Hindi transcripts via translation, a Whisper fallback for videos without captions, a browser extension backed by a FastAPI service, and hybrid BM25 and MMR retrieval. The reranker already fixed the keyword-style miss that motivated BM25.

## Tech stack

Python 3.12 · LangChain · OpenAI (embeddings and chat) · FAISS · FlashRank · DeepEval · Streamlit · youtube-transcript-api · uv

## History

The first version of this project was a PDF RAG with a plain-Python eval pipeline. It is preserved at the [`pdf-rag-v1`](https://github.com/Dhruv06000/TubeRAG/tree/pdf-rag-v1) tag.

## Demo video credits

The demo videos belong to their creators. Their transcripts are included only to let visitors try the app.

- "Become a Python Core Developer in 3 Easy Steps", Tomas Roun, EuroPython Conference: https://www.youtube.com/watch?v=ZMxuMIFmDuc
- "Lecture 1: Course Overview + Introduction to the Shell", Missing Semester : https://www.youtube.com/watch?v=MSgoeuMqUmU
- "Kiwix Offline Wikipedia: The Whole Wikipedia in Your Pocket — No Internet Needed", Times of kolachi : https://www.youtube.com/watch?v=VBrjdDifCsM
- "What Is Design Thinking? An Overview", AJ&Smart and The Unscheduled CEO : https://www.youtube.com/watch?v=gHGN6hs2gZY

## Acknowledgments

The transcripts and golden questions used by the evals come from LLM's Eval by CampusX, and are used with his permission. The retriever and pipeline evals read those transcripts from `knowledge_base/`. Thanks to Nitish sir for the course that inspired this project's evaluation approach.

## License

MIT. See [LICENSE](LICENSE).

## Author

**Dhruv Kumar** · [GitHub: Dhruv06000](https://github.com/Dhruv06000)