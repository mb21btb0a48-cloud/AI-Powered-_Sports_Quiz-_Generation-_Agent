import streamlit as st
from datetime import datetime
from pathlib import Path

from src.database import SportsDatabase
from src.generator import generate_quiz
from src.search import get_live_news_context
from src.config import get_api_keys, get_selected_provider


st.set_page_config(
    page_title="Sports Quiz Agent",
    page_icon="🏅",
    layout="wide",
    menu_items={
        "Get Help": "https://github.com/your-repo/issues",
        "Report a bug": "https://github.com/your-repo/issues",
        "About": "Sports Quiz Agent — premium sports quiz generation.",
    },
)

SPORTS = ["Football", "Cricket", "Basketball", "Tennis", "Olympics"]
DIFFICULTIES = ["Easy", "Medium", "Hard"]
PROVIDER_LABELS = {
    "openai": "OpenAI GPT-4o-mini",
    "gemini": "Gemini 1.5 Flash",
    "offline": "Offline fallback",
}


def load_styles() -> None:
    """Load and apply the custom CSS styling for the application."""
    css_path = Path(__file__).resolve().parent / "src" / "styles.css"
    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def initialize_session_state() -> None:
    """Initialize session state for quiz UX and answer tracking."""
    defaults = {
        "quiz_payload": None,
        "selected_sport": SPORTS[0],
        "selected_difficulty": DIFFICULTIES[1],
        "generated_at": "",
        "start_time": None,
        "completed": False,
        "show_toast": False,
        "toast_message": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    for index in range(1, 6):
        if f"selected_{index}" not in st.session_state:
            st.session_state[f"selected_{index}"] = ""
        if f"submitted_{index}" not in st.session_state:
            st.session_state[f"submitted_{index}"] = False
        if f"answered_at_{index}" not in st.session_state:
            st.session_state[f"answered_at_{index}"] = ""


def render_hero(selected_sport: str, selected_difficulty: str, rag_status: str, ai_model: str) -> None:
    """Render the premium hero section."""
    st.markdown(
        f"""
        <div class="hero-card">
            <div>
                <p class="hero-eyebrow">AI-Powered Sports Quiz Studio</p>
                <h1>Build premium sports quizzes in seconds.</h1>
                <p class="hero-copy">Generate a beautiful trivia experience with live sports context, historical insights, and smart question design.</p>
                <div class="hero-pill">Sport: <strong>{selected_sport}</strong></div>
            </div>
            <div class="hero-banner">
                <div class="hero-visual">🏆</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="hero-stat-grid">
            <div class="hero-stat"><strong>Sport</strong><span>{selected_sport}</span></div>
            <div class="hero-stat"><strong>Difficulty</strong><span>{selected_difficulty}</span></div>
            <div class="hero-stat"><strong>RAG Status</strong><span>{rag_status}</span></div>
        </div>
        """.format(
            selected_sport=selected_sport,
            selected_difficulty=selected_difficulty,
            rag_status=rag_status,
        ),
        unsafe_allow_html=True,
    )


def render_toast(message: str) -> None:
    """Render a lightweight toast notification."""
    st.markdown(
        f"""
        <div class="toast-card">
            <strong>{message}</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )


def reset_quiz_state() -> None:
    """Clear quiz state and answer selections."""
    st.session_state.quiz_payload = None
    st.session_state.generated_at = ""
    st.session_state.start_time = None
    st.session_state.completed = False
    st.session_state.show_toast = False
    st.session_state.toast_message = ""
    for index in range(1, 6):
        st.session_state[f"selected_{index}"] = ""
        st.session_state[f"submitted_{index}"] = False
        st.session_state[f"answered_at_{index}"] = ""


def render_progress_panel(payload: dict[str, object] | None) -> None:
    """Render completion progress and score details."""
    if not payload:
        return

    questions = payload.get("questions", [])
    total = len(questions)
    submitted = sum(1 for idx in range(1, total + 1) if st.session_state.get(f"submitted_{idx}"))
    correct = sum(
        1
        for idx, question in enumerate(questions, start=1)
        if st.session_state.get(f"submitted_{idx}")
        and st.session_state.get(f"selected_{idx}") == question.get("correct_answer")
    )
    percent = int((submitted / total) * 100) if total else 0

    generated_time = payload.get('metadata', {}).get('generated_at', '')
    st.markdown(
        f"""
        <div class="progress-panel">
            <div style="display:flex;justify-content:space-between;gap:16px;flex-wrap:wrap;">
                <div><strong>Progress</strong><div>{submitted} / {total} answered</div></div>
                <div><strong>Score</strong><div>{correct} / {total} correct</div></div>
                <div><strong>Generated</strong><div>{generated_time}</div></div>
            </div>
            <div class="progress-bar"><div class="progress-bar-inner" style="width:{percent}%"></div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if submitted == total and total > 0 and not st.session_state.completed:
        st.session_state.completed = True
        st.session_state.toast_message = f"Quiz complete! You scored {correct}/{total}."
        st.session_state.show_toast = True
        st.balloons()


def render_quiz(payload: dict[str, object] | None) -> None:
    """Render the generated quiz cards and answer workflow."""
    if not payload:
        st.info("Use the sidebar to choose a sport and difficulty, then generate a fresh quiz.")
        return

    questions = payload.get("questions", [])
    if not isinstance(questions, list) or not questions:
        st.warning("No valid questions were generated.")
        return

    st.subheader("Generated Quiz")
    if st.session_state.show_toast and st.session_state.toast_message:
        render_toast(st.session_state.toast_message)

    sport_points = payload.get("sport_points", [])
    if isinstance(sport_points, list) and sport_points:
        st.markdown("<div class='bullet-list'>", unsafe_allow_html=True)
        for item in sport_points:
            st.markdown(f"<div class='bullet-item'>{item}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    for index, question in enumerate(questions, start=1):
        selected_key = f"selected_{index}"
        submitted_key = f"submitted_{index}"
        selected_letter = st.session_state.get(selected_key, "")
        submitted = st.session_state.get(submitted_key, False)
        options = question.get("options", {})

        st.markdown(
            f"""
            <div class='quiz-card'>
                <h4>{index}. {question.get('question', '')}</h4>
            """,
            unsafe_allow_html=True,
        )

        cols = st.columns(2)
        for option_index, letter in enumerate(["A", "B", "C", "D"]):
            option_text = options.get(letter, "")
            if not option_text:
                continue

            button_label = f"{letter}. {option_text}"
            button_key = f"q{index}_option_{letter}"
            with cols[option_index % 2]:
                if st.button(button_label, key=button_key):
                    st.session_state[selected_key] = letter
                    st.session_state[submitted_key] = True
                    st.session_state[f"answered_at_{index}"] = datetime.now().strftime("%H:%M:%S")
                    st.session_state.toast_message = f"Question {index} answered."
                    st.session_state.show_toast = True

        if submitted:
            correct_letter = question.get("correct_answer", "").strip()
            is_correct = selected_letter == correct_letter
            feedback_class = "correct" if is_correct else "incorrect"
            feedback_text = "Correct ✅" if is_correct else "Incorrect ❌"

            st.markdown(
                f"""
                <div class='feedback-pill {feedback_class}'>
                    <span>{feedback_text}</span>
                    <span>Correct answer: {correct_letter}. {options.get(correct_letter, '')}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.expander("Explanation", expanded=False):
                st.write(question.get("explanation", "No explanation available."))

        st.markdown("</div>", unsafe_allow_html=True)


def render_context_section(selected_sport: str) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Render the expandable context section."""
    database = SportsDatabase()
    database.seed_facts()
    historical_context = database.query_by_sport(selected_sport, limit=5)
    live_context = get_live_news_context(selected_sport)

    with st.expander("Retrieved Context", expanded=False):
        tabs = st.tabs(["Historical Facts", "Recent Live News"])
        with tabs[0]:
            if historical_context:
                for item in historical_context:
                    st.markdown(
                        f"<div class='context-card'>{item.get('fact', '')}</div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.info("No historical facts were retrieved.")

        with tabs[1]:
            if live_context:
                for item in live_context:
                    st.markdown(
                        f"<div class='context-card'><strong>{item.get('title', '')}</strong><br>{item.get('snippet', '')}</div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.info("No live news snippets were retrieved.")

    return historical_context, live_context


def render_footer() -> None:
    """Render the application footer."""
    st.markdown(
        """
        <div class="footer-card">
            Built for premium quiz experiences. Powered by modern sports context, smart quiz logic, and clean UI design.
        </div>
        """,
        unsafe_allow_html=True,
    )


load_styles()
initialize_session_state()

try:
    keys = get_api_keys()
    has_api_key = bool(keys.get("OPENAI_API_KEY") or keys.get("GEMINI_API_KEY"))
except Exception:
    has_api_key = False

provider = get_selected_provider()
provider_label = PROVIDER_LABELS.get(provider, provider)

render_hero(
    selected_sport=st.session_state.selected_sport,
    selected_difficulty=st.session_state.selected_difficulty,
    rag_status="Active" if st.session_state.quiz_payload else "Ready",
    ai_model=provider_label,
)

with st.sidebar:
    st.markdown('<div class="sidebar-card">', unsafe_allow_html=True)
    st.header("Quiz Settings")
    st.markdown("<p class='sidebar-label'>Craft your quiz</p>", unsafe_allow_html=True)
    sport = st.selectbox("Sport", SPORTS, index=SPORTS.index(st.session_state.selected_sport))
    difficulty = st.selectbox(
        "Difficulty",
        DIFFICULTIES,
        index=DIFFICULTIES.index(st.session_state.selected_difficulty),
    )
    st.markdown('</div>', unsafe_allow_html=True)

    if st.button("Generate Fresh Quiz", type="primary"):
        status_placeholder = st.empty()
        status_placeholder.info("Generating your premium quiz…")
        try:
            quiz_payload = generate_quiz(
                sport=sport,
                question_count=5,
                difficulty=difficulty,
            )
            st.session_state.quiz_payload = quiz_payload
            st.session_state.selected_sport = sport
            st.session_state.selected_difficulty = difficulty
            st.session_state.generated_at = quiz_payload.get("metadata", {}).get("generated_at", "")
            st.session_state.completed = False
            st.session_state.show_toast = False
            st.session_state.toast_message = ""
            for index in range(1, 6):
                st.session_state[f"selected_{index}"] = ""
                st.session_state[f"submitted_{index}"] = False
                st.session_state[f"answered_at_{index}"] = ""
            status_placeholder.success("Your quiz is ready.")
        except Exception as exc:
            st.session_state.quiz_payload = None
            status_placeholder.error(f"Unable to generate quiz: {exc}")

    if st.button("Reset Quiz"):
        reset_quiz_state()
        st.experimental_rerun()

    if not has_api_key:
        st.markdown(
            "<div class='alert-card warning'><strong>API key missing.</strong><br>Please add `OPENAI_API_KEY=sk-...` or `GEMINI_API_KEY=...` to your `.env` file and restart Streamlit. Without a valid key, the app will use offline fallback mode.</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div class='alert-card success'><strong>AI provider configured.</strong><br>Your key is loaded and the app is ready to generate full LLM-powered quizzes.</div>",
            unsafe_allow_html=True,
        )

    st.markdown('<div class="sidebar-card">', unsafe_allow_html=True)
    st.markdown("<h3>Quick Tips</h3>", unsafe_allow_html=True)
    st.markdown(
        "<ul style='padding-left:18px;margin:6px 0;color:#475569;'><li>Choose a sport and difficulty</li><li>Generate a quiz with live context</li><li>Tap option cards to answer</li><li>Review explanations on completion</li></ul>",
        unsafe_allow_html=True,
    )
    st.markdown('</div>', unsafe_allow_html=True)

render_progress_panel(st.session_state.quiz_payload)
render_quiz(st.session_state.quiz_payload)
render_context_section(st.session_state.selected_sport)
render_footer()
