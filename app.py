"""Web app for the review analyzer. Run locally with: streamlit run app.py"""

import io
import json
from pathlib import Path

import openai
import streamlit as st

import review_analyzer as ra

MAX_REVIEWS = 25
SAMPLE = Path(__file__).with_name("reviews.csv")
DEMO = Path(__file__).with_name("demo_results.json")

st.set_page_config(page_title="Review Analyzer", page_icon="📝")
st.title("Customer review analyzer")
st.write("Upload customer reviews to get sentiment, issues, urgent cases and draft replies.")

if st.button("See a demo (no key needed)"):
    demo = json.loads(DEMO.read_text(encoding="utf-8"))
    st.session_state["output"] = (demo["results"], demo["summary"], True)

# Visitors use their own key, so a public link can't spend the owner's money.
key = st.text_input("Your OpenAI API key", type="password",
                    help="Used for this session only. The app does not save it.")
upload = st.file_uploader('CSV with a column named "review"', type="csv")
st.caption("No file? The app uses six sample reviews. "
           "Review text is sent to OpenAI for analysis.")
votes = st.select_slider("Sentiment votes per review", options=[1, 3, 5],
                         help="More votes are steadier, but cost more API calls.")

try:
    raw = upload.getvalue() if upload else SAMPLE.read_bytes()
    reviews = ra.parse_reviews(io.StringIO(raw.decode("utf-8-sig"), newline=""))
except UnicodeDecodeError:
    st.error("Please save the file as a UTF-8 CSV and try again.")
    st.stop()
except ValueError as error:
    st.error(str(error))
    st.stop()

if len(reviews) > MAX_REVIEWS:
    st.warning(f"Only the first {MAX_REVIEWS} of {len(reviews)} reviews will be analyzed.")
    reviews = reviews[:MAX_REVIEWS]

calls = len(reviews) * (votes + 2) + 1
if st.button(f"Analyze {len(reviews)} reviews ({calls} API calls)",
             type="primary", disabled=not key):
    st.session_state.pop("output", None)
    client = openai.OpenAI(api_key=key.strip())
    bar = st.progress(0.0, "Starting...")
    try:
        results = []
        for number, review in enumerate(reviews, 1):
            bar.progress((number - 1) / len(reviews), f"Analyzing {number}/{len(reviews)}")
            results.append(ra.analyze(client, review, votes))
        summary = ra.ask(client, ra.summary_messages(results))
        st.session_state["output"] = (results, summary, False)
    except openai.AuthenticationError:
        st.error("OpenAI rejected that API key. Check it and try again.")
    except openai.RateLimitError:
        st.error("OpenAI's rate limit or your account's credit has been reached.")
    except openai.OpenAIError as error:
        st.error(f"The request to OpenAI failed ({type(error).__name__}). Please try again.")
    bar.empty()

if "output" in st.session_state:
    results, summary, is_demo = st.session_state["output"]
    if is_demo:
        st.info("Demo: saved results from a real gpt-4o-mini run on the six sample "
                "reviews (31 Dec 2026). Add a key to analyze your own.")
    st.subheader("Summary")
    st.text(summary)
    st.subheader("Reviews")
    for r in sorted(results, key=lambda r: not r["urgent"]):
        flag = "🚨 " if r["urgent"] else ""
        with st.expander(f"{flag}{r['product'] or 'Product not named'} ({r['sentiment']})"):
            st.caption("Review")
            st.text(r["review"])
            st.caption("Issues")
            st.text(", ".join(r["issues"]) or "none")
            st.caption("Draft reply")
            st.text(r["reply"])
    st.download_button("Download report", ra.build_report(results, summary), "report.md")
