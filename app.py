"""Streamlit UI for the Campus Lost & Found Matcher.  Run:  streamlit run app.py"""
import tempfile
from dataclasses import asdict
from datetime import date
from pathlib import Path

import streamlit as st

import db
from src.inference import forward_chain, initialize_working_memory
from src.loader import load_rules, load_stopwords
from src.ranker import rank_candidates

DATA = Path(__file__).parent / "data"
RULES = load_rules(str(DATA / "rules.json"))
STOPWORDS = load_stopwords(str(DATA / "stopwords.txt"))

db.init_db()
st.set_page_config(page_title="Campus Lost & Found", layout="wide")
st.title("Campus Lost & Found Matcher")
tab_submit, tab_match, tab_browse = st.tabs(
    ["Submit a report", "Find matches", "Browse and import"])

# ---------------- submit ----------------
with tab_submit:
    with st.form("submit"):
        role = st.radio("I", ["lost", "found"], horizontal=True,
                        format_func=lambda r: f"{r} an item")
        text = st.text_area("Describe the item")
        c1, c2, c3 = st.columns(3)
        domain = c1.selectbox("Category", db.DOMAINS)
        when = c2.date_input("Date", value=date.today())
        zone = c3.text_input("Campus zone", placeholder="e.g. library")
        if st.form_submit_button("Submit"):
            try:
                new_id = db.add_report(role, domain, when.isoformat(), zone, text)
                st.success(f"Saved as {new_id}")
            except ValueError as err:
                st.error(str(err))

# ---------------- match ----------------
with tab_match:
    lost, found = db.load_reports()
    if not lost or not found:
        st.info("Add at least one lost and one found report first.")
    else:
        pick = st.selectbox("Choose a lost report", lost,
                            format_func=lambda r: f"{r.id}: {r.text}")
        min_score = st.slider("Hide matches scoring below", 0.0, 1.0, 0.0, 0.05)
        pool = [forward_chain(initialize_working_memory(r, STOPWORDS), RULES)
                for r in found]
        by_id = {p.report.id: p for p in pool}
        q = forward_chain(initialize_working_memory(pick, STOPWORDS), RULES)
        st.caption("Rules fired for this report: " + (", ".join(sorted(q.trace)) or "none"))

        ranking = [(fid, s) for fid, s in rank_candidates(q, pool)
                   if s > 0 and s >= min_score][:3]
        if not ranking:
            st.warning("No candidate found.")
        for fid, score in ranking:
            p = by_id[fid]
            shared = sorted(f"{a}={b}" for a, b in q.facts & p.facts if a != "token")
            with st.container(border=True):
                st.markdown(f"**{fid}**: score {score:.2f}")
                st.write(p.report.text)
                st.caption(f"{p.report.zone} | {p.report.date} | {p.report.domain}")
                st.write("Why: " + (", ".join(shared) or "only shared words"))

# ---------------- browse + import ----------------
with tab_browse:
    lost, found = db.load_reports()
    st.subheader(f"Lost reports ({len(lost)})")
    st.dataframe([asdict(r) for r in lost], use_container_width=True)
    st.subheader(f"Found reports ({len(found)})")
    st.dataframe([asdict(r) for r in found], use_container_width=True)

    st.subheader("Import from CSV")
    upload = st.file_uploader("Columns: id, domain, date, zone, text", type="csv")
    if upload and st.button("Import"):
        with tempfile.NamedTemporaryFile("wb", suffix=".csv", delete=False) as tmp:
            tmp.write(upload.getvalue())
        n, bad = db.import_csv(tmp.name)
        st.success(f"Imported {n} reports")
        for msg in bad[:10]:
            st.warning(msg)