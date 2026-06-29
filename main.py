import os
import streamlit as st
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader
import json

load_dotenv()
DEFAULT_API_KEY = os.getenv("GEMINI_API_KEY")


def get_client():
    """Use the user's own key if they provided one, otherwise fall back to the app's default key."""
    user_key = st.session_state.get("user_api_key", "").strip()
    active_key = user_key if user_key else DEFAULT_API_KEY
    return genai.Client(api_key=active_key)


def extract_text_from_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text


@st.cache_data(show_spinner=False)
def generate_questions(notes_text, api_key_used):
    # api_key_used is unused inside but passed so caching is correctly
    # scoped per key (same notes + different key shouldn't share a cached result)
    client = get_client()

    prompt = f"""
You are an expert teacher creating a quiz from study notes.

Read the notes below and identify the distinct topics covered.
For EACH topic, generate 3 multiple choice questions, each with 4 options (a, b, c, d) and one correct answer.

Return ONLY valid JSON, with no extra text, no markdown formatting, no ```json fences.
Do not include trailing commas anywhere.
Use exactly this structure:

{{
  "topics": [
    {{
      "topic_name": "string",
      "mcqs": [
        {{
          "question": "string",
          "options": {{"a": "string", "b": "string", "c": "string", "d": "string"}},
          "correct_answer": "a"
        }}
      ]
    }}
  ]
}}

Here are the notes:
{notes_text}
"""

    max_attempts = 3
    for attempt in range(max_attempts):
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        raw_text = response.text.strip()

        if raw_text.startswith("```"):
            raw_text = raw_text.split("```")[1]
            if raw_text.startswith("json"):
                raw_text = raw_text[4:]

        try:
            quiz_data = json.loads(raw_text)
            return quiz_data
        except json.JSONDecodeError as e:
            print(f"Attempt {attempt + 1} failed to parse JSON: {e}")
            if attempt == max_attempts - 1:
                with open("debug_failed_output.txt", "w") as f:
                    f.write(raw_text)
                raise


def flatten_quiz(quiz_data):
    flat_questions = []
    for topic in quiz_data["topics"]:
        topic_name = topic["topic_name"]
        for mcq in topic["mcqs"]:
            flat_questions.append({
                "topic": topic_name,
                "question": mcq["question"],
                "options": mcq["options"],
                "correct_answer": mcq["correct_answer"]
            })
    return flat_questions


def score_quiz(quiz, user_answers):
    results = []
    topic_stats = {}

    for i, question in enumerate(quiz):
        user_answer = user_answers[i]
        topic = question["topic"]

        if topic not in topic_stats:
            topic_stats[topic] = {"correct": 0, "total": 0}

        is_correct = (user_answer == question["correct_answer"])
        topic_stats[topic]["total"] += 1
        if is_correct:
            topic_stats[topic]["correct"] += 1

        results.append({
            "topic": topic,
            "question": question["question"],
            "options": question["options"],
            "user_answer": user_answer,
            "correct_answer": question["correct_answer"],
            "is_correct": is_correct
        })

    return results, topic_stats


# ---------- Streamlit UI ----------

st.set_page_config(page_title="StudyBuddy", page_icon="📚")
st.title("📚 StudyBuddy Quiz")

if "quiz" not in st.session_state:
    st.session_state.quiz = None
if "current_index" not in st.session_state:
    st.session_state.current_index = 0
if "user_answers" not in st.session_state:
    st.session_state.user_answers = []
if "quiz_finished" not in st.session_state:
    st.session_state.quiz_finished = False
if "user_api_key" not in st.session_state:
    st.session_state.user_api_key = ""


# ---- Stage 1: Upload + Generate ----
if st.session_state.quiz is None:
    with st.expander("⚙️ Use your own Gemini API key (optional)"):
        st.write(
            "This app runs on a shared free-tier key with limited daily requests. "
            "Paste your own free Gemini API key for unlimited personal use — "
            "get one at [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey)."
        )
        st.session_state.user_api_key = st.text_input(
            "Your Gemini API key (optional)",
            value=st.session_state.user_api_key,
            type="password"
        )

    input_method = st.radio(
        "How would you like to provide your notes?",
        options=["Upload PDF", "Paste text"],
        horizontal=True
    )

    notes_text = None

    if input_method == "Upload PDF":
        uploaded_file = st.file_uploader("Upload your notes (PDF)", type=["pdf"])
        if uploaded_file is not None:
            notes_text = extract_text_from_pdf(uploaded_file)
    else:
        pasted_text = st.text_area(
            "Paste your notes here",
            height=250,
            placeholder="Paste your study notes text here..."
        )
        if pasted_text.strip():
            notes_text = pasted_text

    if notes_text:
        if st.button("Generate Quiz"):
            with st.spinner("Generating quiz... this may take a moment"):
                key_for_cache = st.session_state.user_api_key.strip() or "default"
                try:
                    quiz_data = generate_questions(notes_text, key_for_cache)
                    st.session_state.quiz = flatten_quiz(quiz_data)
                except Exception as e:
                    if "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e):
                        st.error(
                            "The shared demo key has hit its daily limit. "
                            "Please add your own free Gemini API key above and try again."
                        )
                    elif "UNAVAILABLE" in str(e) or "503" in str(e):
                        st.error(
                            "Gemini's servers are temporarily overloaded with high demand. "
                            "Please wait a moment and click 'Generate Quiz' again."
                        )
                    else:
                        st.error(f"Something went wrong: {e}")
                    st.stop()

            st.rerun()

# ---- Stage 2: Quiz in progress ----
elif not st.session_state.quiz_finished:
    quiz = st.session_state.quiz
    index = st.session_state.current_index
    current_q = quiz[index]

    st.progress((index) / len(quiz))
    st.caption(f"Question {index + 1} of {len(quiz)} — Topic: {current_q['topic']}")
    st.subheader(current_q["question"])

    options = current_q["options"]
    choice = st.radio(
        "Choose one:",
        options=list(options.keys()),
        format_func=lambda key: f"{key}) {options[key]}",
        key=f"q_{index}"
    )

    if st.button("Next"):
        st.session_state.user_answers.append(choice)

        if index + 1 < len(quiz):
            st.session_state.current_index += 1
        else:
            st.session_state.quiz_finished = True

        st.rerun()

# ---- Stage 3: Quiz finished ----
else:
    st.success("Quiz complete! Here's how you did:")

    results, topic_stats = score_quiz(st.session_state.quiz, st.session_state.user_answers)

    total_correct = sum(stats["correct"] for stats in topic_stats.values())
    total_mcqs = sum(stats["total"] for stats in topic_stats.values())
    st.subheader(f"Score: {total_correct} / {total_mcqs} correct")

    st.write("### Topic-wise performance")
    for topic, stats in topic_stats.items():
        percent = (stats["correct"] / stats["total"] * 100) if stats["total"] > 0 else 0
        if percent < 50:
            st.write(f"🔴 **{topic}** — {stats['correct']}/{stats['total']} ({percent:.0f}%) — needs improvement")
        elif percent < 80:
            st.write(f"🟡 **{topic}** — {stats['correct']}/{stats['total']} ({percent:.0f}%) — okay, room to improve")
        else:
            st.write(f"🟢 **{topic}** — {stats['correct']}/{stats['total']} ({percent:.0f}%) — strong")

    st.write("---")
    st.write("### Detailed review")

    for r in results:
        st.write(f"**Topic: {r['topic']}**")
        st.write(f"**Q: {r['question']}**")

        for key, option_text in r["options"].items():
            if key == r["correct_answer"] and key == r["user_answer"]:
                st.write(f"✅ {key}) {option_text}  ← your answer (correct)")
            elif key == r["correct_answer"]:
                st.write(f"✅ {key}) {option_text}  ← correct answer")
            elif key == r["user_answer"]:
                st.write(f"❌ {key}) {option_text}  ← your answer")
            else:
                st.write(f"{key}) {option_text}")

        st.write("")

    if st.button("Restart Quiz"):
        st.session_state.quiz = None
        st.session_state.current_index = 0
        st.session_state.user_answers = []
        st.session_state.quiz_finished = False
        st.rerun()