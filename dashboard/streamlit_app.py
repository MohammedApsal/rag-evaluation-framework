"""Interactive retrieval evaluation on the repository's synthetic HR cases."""
import csv
from html import escape

import streamlit as st
from engine import (DOCS, HERE, MiniLM, evaluate, evaluation_cases, export, load_csv,
                    predict, rank, retrieve_policy, saved_scores)

REPO = "https://github.com/MohammedApsal/rag-evaluation-framework"
ORIGIN = "https://github.com/YaswanthGhanta/rag-evaluation-framework"
BLUE, GOLD = "#5487ee", "#e7a543"
st.set_page_config(page_title="RAG Evaluation Framework · HR policies", page_icon="🔎", layout="wide")
st.html(HERE / "style.css")


@st.cache_resource(show_spinner="Loading the MiniLM encoder…")
def encoder():
    return MiniLM()


def infer(questions):
    try:
        return encoder().scores(questions)
    except Exception:
        st.error("The MiniLM encoder could not load or run. Retry in a moment. Saved benchmark scores still work.")
        return None


def tiles(items):
    cards = "".join(f'<div class="tile"><span>{label}</span><b>{value}</b><small>{note}</small></div>'
                    for label, value, note in items)
    st.html(f'<div class="tiles">{cards}</div>')


def summary(rows):
    n = len(rows)
    a = sum(r["semantic_hit"] for r in rows)
    b = sum(r["keyword_hit"] for r in rows)
    rejected = sum(r["semantic"] == "NONE" for r in rows)
    tiles([("MiniLM accuracy", f"{a/n:.1%}", f"{a} of {n} correct"),
           ("Keyword accuracy", f"{b/n:.1%}", f"{b} of {n} correct"),
           ("Difference", f"{100*(a-b)/n:+.1f} pp", "Percentage points"),
           ("MiniLM abstentions", str(rejected), "No policy selected")])


def series(value, color, label):
    return f'<div class="track"><div style="background:{color};width:{max(0, min(100, value*100)):.3f}%"></div></div><span>{label}</span>'


def chart(data):
    text = f'<div class="labels"><span><i style="background:{BLUE}"></i>MiniLM</span><span><i style="background:{GOLD}"></i>Keyword</span></div>'
    for name, a, b in data:
        bars = series(a, BLUE, f"{a:.0%}") + series(b, GOLD, f"{b:.0%}")
        text += f'<div class="chartrow"><span>{escape(name)}</span><div class="series">{bars}</div></div>'
    st.html(text)


def policy_name(key):
    return DOCS[key]["topic"] if key in DOCS else "No policy"


def evidence(key):
    if key in DOCS:
        st.markdown(f"**{key} · {policy_name(key)}**")
        st.write(DOCS[key]["content"])
    else:
        st.info("No policy selected. Review the candidate scores or revise your question.")


def inspect(values):
    chosen, why = predict(values, threshold, gap)
    ranked = rank(values)
    st.caption(f"{why} · Top score {ranked[0][1]:.3f} · Gap {ranked[0][1]-ranked[1][1]:.3f}")
    evidence(chosen)
    with st.expander("All five similarity scores"):
        st.dataframe([{"Policy": policy_name(k), "Cosine similarity": round(s, 4)}
                      for k, s in ranked], hide_index=True, width="stretch")


def export_run(rows, key):
    st.download_button("Download results CSV", export(rows), f"{key}-results.csv", "text/csv", key=key)


dots = "".join(f'<i style="background:{["#2a416b","#4873be","#8bd9f8","#ffc770"][int(x)]}"></i>'
               for x in "000010021000120121001211211012211221121121221222121223")
st.html(f"""<div class="hero"><div><div class="kicker">HR POLICY BENCHMARK</div>
<div class="title" role="heading" aria-level="1">RAG Evaluation Framework</div>
<div class="desc">Compare two retrievers across 31 questions and 5 sample policies.</div></div>
<div class="matrix" aria-hidden="true">{dots}</div></div>""")
with st.expander("Retrieval settings  ·  Adjust MiniLM thresholds"):
    l, r = st.columns(2)
    threshold = l.slider("Minimum similarity", 0.0, 1.0, 0.30, 0.01)
    gap = r.slider("Minimum gap between top matches", 0.0, 1.0, 0.08, 0.01)
    st.caption("MiniLM abstains if either threshold is missed. Defaults are 0.30 and 0.08. Settings apply to the benchmark, search and CSV tests.")
overview, query, upload, study = st.tabs(["Benchmark", "Search", "Test a CSV", "Study results"])

with overview:
    scores = st.session_state.get("fresh", saved_scores())
    if scores is None:
        scores = infer([c["question"] for c in evaluation_cases])
    if scores is not None:
        results = evaluate(evaluation_cases, scores, threshold, gap)
        summary(results)
        st.caption("A match means selecting the expected policy or correctly returning NONE. Finding a policy does not guarantee it contains the answer.")
        left, right = st.columns([1.18, 1], gap="large")
        with left:
            st.subheader("Accuracy by question type")
            slices = []
            for cat in dict.fromkeys(c["category"] for c in results):
                group = [c for c in results if c["category"] == cat]
                n = len(group)
                slices.append((f"{cat.replace('_', ' ').capitalize()} ({n})",
                               sum(c["semantic_hit"] for c in group)/n,
                               sum(c["keyword_hit"] for c in group)/n))
            chart(slices)
        with right:
            st.subheader("Inspect a case")
            view = st.selectbox("Show cases", ["Retrievers disagree", "MiniLM errors", "Keyword errors", "All questions"])
            subset = [r for r in results if {"Retrievers disagree": r["semantic"] != r["keyword"],
                      "MiniLM errors": not r["semantic_hit"], "Keyword errors": not r["keyword_hit"],
                      "All questions": True}[view]]
            if subset:
                ids = [r["case"] for r in subset]
                number = st.selectbox("Question", ids, format_func=lambda i: f"#{i:02} · {results[i-1]['category'].replace('_',' ').capitalize()}")
                rec = results[number-1]
                st.write(rec["question"])
                st.markdown("**Expected**  ·  " + policy_name(rec["expected"]))
                for key, method in [("semantic", "MiniLM"), ("keyword", "Keyword")]:
                    mark = "Match" if rec[key + "_hit"] else "Miss"
                    st.write(f"{method}  ·  {policy_name(rec[key])}  ·  {mark}")
                st.caption("Reference evidence label  ·  " + rec["evidence_label"].capitalize())
                inspect(scores[number - 1])
            else:
                st.info("No cases meet this filter. Choose another group.")
        st.divider()
        st.subheader("All 31 decisions")
        st.caption("Scores were recomputed in this session." if "fresh" in st.session_state else
                   "Using saved MiniLM similarities for fast startup. Thresholds and keyword decisions update live. You can recompute the embeddings below.")
        with st.expander("Open detailed results"):
            st.dataframe(results, hide_index=True, width="stretch")
        a, b = st.columns(2)
        with a:
            export_run(results, "benchmark")
        with b:
            if st.button("Recompute all embeddings"):
                new = infer([c["question"] for c in evaluation_cases])
                if new is not None:
                    st.session_state.fresh = new
                    st.rerun()

with query:
    st.subheader("Find the closest policy")
    st.write("Try a question about leave, working from home or expenses. The result shows the exact policy passage for review.")
    with st.form("search"):
        q = st.text_input("Sample HR question", "Can I work from home during probation?", max_chars=400)
        run = st.form_submit_button("Search policies", type="primary")
    if run:
        st.session_state.pop("last_query", None)
        if q.strip():
            values = infer([q.strip()])
            if values is not None:
                st.session_state.last_query = (q.strip(), values[0])
        else:
            st.warning("Enter a question before searching.")
    if "last_query" in st.session_state:
        question, values = st.session_state.last_query
        st.text(question)
        x, y = st.columns(2)
        with x:
            st.subheader("MiniLM")
            inspect(values)
        with y:
            st.subheader("Keyword")
            st.caption("A unique top keyword count is required.")
            evidence((retrieve_policy(question) or {}).get("id"))
    with st.expander("Browse all sample policies"):
        for key in DOCS:
            evidence(key)
    st.caption("These policies are fictional. Search measures similarity only. Check whether the passage covers the conditions in your question.")

with upload:
    st.subheader("Evaluate your own questions")
    st.write("Use a UTF-8 CSV with question and expected_policy columns. Label each row HR001–HR005 or NONE for an out-of-scope question.")
    st.caption(" · ".join(k + " " + policy_name(k) for k in DOCS))
    example = [{"question": c["question"], "expected_policy": c["expected_policy"] or "NONE"}
               for c in evaluation_cases]
    st.download_button("Download labeled template", export(example), "questions.csv", "text/csv")
    file = st.file_uploader("Up to 50 questions · 400 characters each · 100 KB", type="csv")
    st.caption("Use synthetic examples only. The Streamlit server processes questions in memory. The app sends no questions to a model API.")
    if file is not None:
        try:
            batch = load_csv(file.getvalue())
        except (ValueError, csv.Error) as exc:
            st.error(str(exc))
        else:
            if st.button(f"Evaluate {len(batch)} questions", type="primary"):
                values = infer([row["question"] for row in batch])
                if values is not None:
                    st.session_state.batch = (batch, values)
            if st.session_state.get("batch", (None,))[0] == batch:
                output = evaluate(batch, st.session_state.batch[1], threshold, gap)
                summary(output)
                st.dataframe(output, hide_index=True, width="stretch")
                export_run(output, "custom")
    else:
        st.session_state.pop("batch", None)

with study:
    st.subheader("Original end-to-end evaluation")
    st.write("Yaswanth Ghanta’s project evaluated retrieval, reranking, evidence sufficiency and generated answers. These figures come from the repository README. The interactive benchmark above tests retrieval alone.")
    tiles([("Retrieval accuracy","74.19%","Full pipeline"), ("Sufficiency accuracy","96.77%","Evidence check"),
           ("Groundedness","93.33%","First pass"), ("Retry recovery","100%","Retried answers")])
    st.subheader("What happens after retrieval?")
    st.write("A policy can be relevant yet still leave a question unanswered. The sick leave policy lists an allowance and certificate rules. It says nothing about carrying days into next year. A reliable answer should acknowledge that gap.")
    st.table([{"Study metric": k, "Reported value": v} for k, v in [
        ("Insufficient-context precision", "93.75%"), ("Insufficient-context recall", "100%"),
        ("Retry usage", "6.67%"), ("Answer relevance", "100%"), ("Answer completeness", "100%")]])
    st.caption("The live app uses MiniLM with cosine similarity and the repository keyword baseline. It does not run the cross-encoder, Groq generation or LLM judges. Results on this small synthetic dataset do not establish production performance.")

st.divider()
st.caption(f"[Project and dataset by Yaswanth Ghanta]({ORIGIN})  ·  [GitHub repository]({REPO})  ·  [Dashboard source]({REPO}/tree/main/dashboard)")

