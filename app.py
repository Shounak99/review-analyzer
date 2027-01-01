"""Web app for the review analyzer. Run locally with: streamlit run app.py"""

import io
import json
from pathlib import Path

import openai
import streamlit as st
from langgraph.errors import GraphRecursionError

import review_analyzer as ra
import review_chat as rc

MAX_REVIEWS = 25
SAMPLE = Path(__file__).with_name("reviews.csv")
DEMO = Path(__file__).with_name("demo_results.json")

st.set_page_config(page_title="Review Analyzer", page_icon="📝")
st.title("Customer review analyzer")


def reset_chat():
    st.session_state["chat"] = []
    st.session_state.pop("agent", None)


def openai_problem(error):
    if isinstance(error, openai.AuthenticationError):
        return "OpenAI rejected that API key. Check it and try again."
    if isinstance(error, openai.RateLimitError):
        return "OpenAI's rate limit or your account's credit has been reached."
    return f"The request to OpenAI failed ({type(error).__name__}). Please try again."


st.write("Upload customer reviews to get sentiment, issues, urgent cases and draft replies.")

if st.button("See a demo (no key needed)"):
    demo = json.loads(DEMO.read_text(encoding="utf-8"))
    st.session_state["output"] = (demo["results"], demo["summary"], True)
    reset_chat()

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
        reset_chat()
    except openai.OpenAIError as error:
        st.error(openai_problem(error))
    bar.empty()

if "output" in st.session_state:
    results, summary, is_demo = st.session_state["output"]
    if is_demo:
        st.info("Demo: saved results from a real gpt-4o-mini run on the six sample "
                "reviews (31 Dec 2026). Add a key to analyze your own.")
    st.subheader("Summary")
    st.text(summary)
    st.subheader("Reviews")
    for n, r in sorted(enumerate(results, 1), key=lambda item: not item[1]["urgent"]):
        flag = "🚨 " if r["urgent"] else ""
        with st.expander(f"{flag}#{n} {r['product'] or 'Product not named'} ({r['sentiment']})"):
            st.caption("Review")
            st.text(r["review"])
            st.caption("Issues")
            st.text(", ".join(r["issues"]) or "none")
            st.caption("Draft reply")
            st.text(r["reply"])
    st.download_button("Download report", ra.build_report(results, summary), "report.md")

    st.subheader("Ask your reviews")
    if not key:
        st.caption("Add your OpenAI API key at the top of the page to ask questions.")
    else:
        st.caption('Try: "What should we fix first?" or "How many reviews are negative?"')
    chat = st.session_state.setdefault("chat", [])
    for message in chat:
        with st.chat_message(message["role"]):
            st.text(message["text"])
            if message.get("source"):
                st.caption(message["source"])

    question = st.chat_input("Ask about these reviews", disabled=not key, max_chars=500)
    if question:
        with st.chat_message("user"):
            st.text(question)
        try:
            with st.spinner("Looking through the reviews..."):
                # Build the search index once, and again only if the key changes
                if st.session_state.get("agent", (None,))[0] != key:
                    st.session_state["agent"] = (key, rc.build_agent(results, key.strip()))
                answer, tools, numbers = rc.ask_agent(
                    st.session_state["agent"][1], question, chat)
        except openai.OpenAIError as error:
            st.error(openai_problem(error))
        except GraphRecursionError:
            st.error("That question took too many steps. Try a simpler one.")
        else:
            source = "Tools used: " + (", ".join(tools) or "none")
            if numbers:
                source += " | Reviews searched: " + ", ".join(f"#{n}" for n in numbers)
            chat += [{"role": "user", "text": question},
                     {"role": "assistant", "text": answer, "source": source}]
            st.rerun()
