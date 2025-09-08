import os, json, time
import streamlit as st
from dotenv import load_dotenv
from supabase import create_client, Client

# HF models
from sentence_transformers import SentenceTransformer
from transformers import pipeline

load_dotenv()

# --------- Setup ---------
@st.cache_resource
def get_clients():
    sb: Client = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_ROLE_KEY"])
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
    return sb, embedder, summarizer

sb, embedder, summarizer = get_clients()
WHITELIST = {"overview","plot","genres","genre","year","language","cast","director","rating"}

def compact(rows, limit=20):
    out = []
    for r in (rows or [])[:limit]:
        m = r.get("metadata") or {}
        m = {k:v for k,v in m.items() if k in WHITELIST}
        out.append({"id": r.get("id"), "title": r.get("title"),
                    "similarity": float(r.get("similarity", 0)), "metadata": m})
    return out

def summarize(header, items):
    lines = [header, "Top matches:"]
    for c in items[:8]:
        meta = c.get("metadata") or {}
        tag = meta.get("genre") or meta.get("genres") or ""
        yr  = meta.get("year") or ""
        lines.append(f"- {c['title']} (sim {c['similarity']:.3f}) {tag} {yr}".strip())
    prompt = "\n".join(lines) + "\nSummarize in 4–6 concise sentences; mention 2–3 standout titles."
    out = summarizer(prompt, max_length=180, min_length=60, do_sample=False)
    return out[0]["summary_text"]

def rpc_match_by_text(query: str, k: int = 20, filters: dict | None = None):
    qvec = embedder.encode([query], normalize_embeddings=True)[0].tolist()
    return sb.rpc("match_movies", {"query_embedding": qvec,
                                   "match_count": k,
                                   "metadata_filter": filters or {}}).execute().data

def rpc_similar_by_title(title: str, k: int = 20, exact: bool = False):
    return sb.rpc("similar_movies_by_title",
                  {"seed_title": title, "match_count": k, "exact": exact}).execute().data

# --------- UI ---------
st.set_page_config(page_title="Movie Recommender Demo", page_icon="🎬", layout="centered")
st.title("🎬 Movie Recommender Demo")

mode = st.radio("Choose a mode", ["More like this (by title)", "Search by description (free text)"], horizontal=True)

col1, col2 = st.columns([3,1])
with col1:
    if mode == "More like this (by title)":
        user_input = st.text_input("Movie title", placeholder="e.g., The Godfather")
        exact = st.checkbox("Exact title match", value=False, help="Case-insensitive exact; uncheck for fuzzy contains")
    else:
        user_input = st.text_input("Describe what you want", placeholder="e.g., lighthearted sci-fi with time travel")
        filters_text = st.text_input("Optional filters (JSON)", placeholder='e.g., {"genre":"Drama","language":"English"}')

with col2:
    top_k = st.number_input("Top K (fetch)", 10, 100, 20, step=5)
    top_n = st.number_input("Top N (show)", 1, 20, 8, step=1)

if st.button("Get Recommendations", type="primary") and user_input.strip():
    t0 = time.time()
    try:
        if mode == "More like this (by title)":
            raw = rpc_similar_by_title(user_input.strip(), k=int(top_k), exact=bool(exact))
            header = f"More like: {user_input.strip()}"
        else:
            filters = None
            if filters_text.strip():
                try:
                    filters = json.loads(filters_text)
                except Exception as e:
                    st.error(f"Invalid JSON in filters: {e}")
            raw = rpc_match_by_text(user_input.strip(), k=int(top_k), filters=filters)
            header = f"Query: {user_input.strip()}"

        items = compact(raw, limit=int(top_k))
        if not items:
            st.warning("No results.")
        else:
            recs = items[:int(top_n)]
            st.subheader("Top picks")
            for r in recs:
                with st.container(border=True):
                    st.markdown(f"**{r['title']}**  \nSimilarity: `{r['similarity']:.3f}`")
                    if r["metadata"]:
                        st.caption(r["metadata"])

            st.subheader("Why these?")
            st.write(summarize(header, items))
            st.caption(f"Served in {time.time() - t0:.2f}s")
    except Exception as e:
        st.error(str(e))
