"""
Client Layer — Streamlit UI
-----------------------------
Tab 1: Learning History  → shows past courses & scores
Tab 2: Learning Plan     → triggers AI agent & shows recommendations

Run with:
  streamlit run app/main.py
"""

import streamlit as st
import requests
import pandas as pd
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
API_BASE = "http://localhost:8000"
API_KEY  = "dev-secret-key-123"   # Must match API_KEY in .env
HEADERS  = {"Authorization": f"Bearer {API_KEY}"}
HISTORY_TIMEOUT_SEC = 45
PLAN_TIMEOUT_SEC = 180


@st.cache_data(show_spinner=False)
def load_employee_dataframe() -> pd.DataFrame:
    data_path = Path(__file__).resolve().parents[1] / "data" / "employees.xlsx"
    df = pd.read_excel(data_path)
    return df


@st.cache_data(show_spinner=False)
def load_employees() -> dict[str, str]:
    df = load_employee_dataframe()

    df["employee_id"] = df["Portal ID"].apply(lambda v: str(int(float(v))) if pd.notna(v) else "")
    df["name"] = (
        df["firstname"].fillna("").astype(str).str.strip()
        + " "
        + df["lastname"].fillna("").astype(str).str.strip()
    ).str.replace(r"\s+", " ", regex=True).str.strip()

    df = df[df["employee_id"] != ""]
    df = df.drop_duplicates(subset=["employee_id"]).sort_values(by=["name", "employee_id"])
    return {f"{row['employee_id']} — {row['name']}": row["employee_id"] for _, row in df.iterrows()}

@st.cache_data(show_spinner=False)
def load_employee_meta() -> dict[str, dict[str, str]]:
    df = load_employee_dataframe()
    df["employee_id"] = df["Portal ID"].apply(lambda v: str(int(float(v))) if pd.notna(v) else "")
    df["name"] = (
        df["firstname"].fillna("").astype(str).str.strip()
        + " "
        + df["lastname"].fillna("").astype(str).str.strip()
    ).str.replace(r"\s+", " ", regex=True).str.strip()

    # Try to locate a grade column (case-insensitive).
    grade_col = None
    for col in df.columns:
        if str(col).strip().lower() == "grade":
            grade_col = col
            break
    if grade_col is None:
        for col in df.columns:
            if "grade" in str(col).strip().lower():
                grade_col = col
                break

    df = df[df["employee_id"] != ""].drop_duplicates(subset=["employee_id"])
    meta: dict[str, dict[str, str]] = {}
    for _, row in df.iterrows():
        grade_val = row.get(grade_col, "") if grade_col else ""
        grade = str(grade_val).strip() if pd.notna(grade_val) else ""
        meta[str(row["employee_id"])] = {
            "name": str(row["name"]).strip(),
            "grade": grade,
        }
    return meta


EMPLOYEES = load_employees()
EMPLOYEE_META = load_employee_meta()

# ── Page setup ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Employee Upskilling Platform",
    page_icon="🎓",
    layout="wide",
)

# Auto-size employee dropdown based on available employees (cap height for long lists)
employee_count = len(EMPLOYEES)
list_rows = max(1, min(employee_count, 10))
listbox_height_px = list_rows * 30

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1a1a2e;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        padding: 1.2rem;
        border-radius: 12px;
        text-align: center;
    }
    .course-card {
        background: #f8f9ff;
        border-left: 4px solid #667eea;
        padding: 1rem;
        border-radius: 8px;
        margin-bottom: 0.8rem;
    }
    .badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .badge-beginner    { background: #d4edda; color: #155724; }
    .badge-intermediate{ background: #fff3cd; color: #856404; }
    .badge-advanced    { background: #f8d7da; color: #721c24; }
    /* Reduce metric value font sizes (Name, Role, Dept, Skill, etc.) */
    div[data-testid="stMetricValue"] {
        font-size: 1.25rem;
        line-height: 1.25;
    }
    /* Keep labels a bit smaller and consistent */
    div[data-testid="stMetricLabel"] {
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown(f"""
<style>
    div[role=\"listbox\"] {{
        max-height: {listbox_height_px}px;
        overflow-y: auto;
        scrollbar-width: auto;
    }}
    div[role=\"listbox\"]::-webkit-scrollbar {{
        width: 5px;
    }}
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">🎓 Employee Upskilling Platform</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">AI-powered personalised learning plans for your team</div>', unsafe_allow_html=True)

def safe_split(value, sep=None):
    """Safely split a string or return an empty list if value is None."""
    if isinstance(value, str):
        return value.split(sep)
    return []

def safe_str(value, default=""):
    """Return value if str, else default."""
    return value if isinstance(value, str) else default

def collapse_duplicate_grades(text: str) -> str:
    """Collapse immediate duplicate grade markers like '(Grade 13) (Grade 13)'."""
    if not isinstance(text, str):
        return text
    import re
    pattern = re.compile(r"(\(Grade\s*\d+\))\s*\1", flags=re.IGNORECASE)
    cleaned = text
    while True:
        updated = pattern.sub(r"\1", cleaned)
        if updated == cleaned:
            break
        cleaned = updated
    return cleaned

def collapse_duplicate_phrases(text: str) -> str:
    """Collapse immediate duplicate words/parenthetical phrases in summaries."""
    if not isinstance(text, str):
        return text
    import re
    cleaned = text
    # Collapse repeated parenthetical segments: "(Advanced) (Advanced)"
    paren_pattern = re.compile(r"(\([^()]+\))\s*\1", flags=re.IGNORECASE)
    # Collapse repeated single words: "the the"
    word_pattern = re.compile(r"\b(\w+)(\s+\1\b)+", flags=re.IGNORECASE)
    while True:
        updated = paren_pattern.sub(r"\1", cleaned)
        updated = word_pattern.sub(r"\1", updated)
        if updated == cleaned:
            break
        cleaned = updated
    return cleaned

# ── Sidebar — Employee Selector ───────────────────────────────────────────────
st.sidebar.title("Select Employee")
try:
    selected_label = st.sidebar.selectbox(
        "Choose an employee",
        list(EMPLOYEES.keys()),
        index=None,
        placeholder="Select an employee",
    )
except TypeError:
    employee_options = ["Select an employee..."] + list(EMPLOYEES.keys())
    selected_label = st.sidebar.selectbox("Choose an employee", employee_options, index=0)

if not selected_label or selected_label == "Select an employee...":
    employee_id = ""
else:
    employee_id = EMPLOYEES.get(safe_str(selected_label), "")

st.sidebar.markdown("---")
st.sidebar.caption(f"**Employee ID:** `{employee_id or '—'}`")
employee_name = ""
employee_grade = ""
if employee_id:
    meta = EMPLOYEE_META.get(employee_id, {})
    employee_name = meta.get("name", "")
    employee_grade = meta.get("grade", "")
if not employee_name and selected_label:
    employee_name = safe_str(safe_split(selected_label, "—")[1] if "—" in safe_str(selected_label) else "")

st.sidebar.caption(f"**Employee Name:** `{employee_name or '—'}`")
st.sidebar.caption(f"**Grade:** `{employee_grade or '—'}`")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["📚 Tab 1: Learning History", "🚀 Tab 2: AI Learning Plan"])


# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — Learning History
# ═════════════════════════════════════════════════════════════════════════════
with tab1:
    if not employee_id:
        st.info("Select an employee to view learning history.")
        st.stop()
    st.subheader(f"Learning History — {safe_str(safe_split(selected_label, '—')[0]).strip()}")

    with st.spinner("Fetching learning history..."):
        try:
            resp = requests.get(
                f"{API_BASE}/learning-history/{employee_id}",
                headers=HEADERS,
                timeout=HISTORY_TIMEOUT_SEC,
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.exceptions.ConnectionError:
            st.error("❌ Cannot connect to the API. Make sure the FastAPI server is running:\n`uvicorn api.main:app --reload`")
            st.stop()
        except Exception as e:
            st.error(f"❌ API Error: {str(e)}")
            st.stop()

    employee = data["employee"]
    courses   = data["completed_courses"]

    # ── Employee Profile Card ─────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("👤 Name",       employee["name"])
    col2.metric("💼 Role",       employee["role"])
    col3.metric("🏢 Department", employee["department"])
    col4.metric("⭐ Skill Level", employee["skill_level"])

    st.markdown("---")

    # ── Stats Row ─────────────────────────────────────────────────────────
    s1, s2, s3 = st.columns(3)
    s1.metric("📘 Courses Completed", data["total_courses"])
    s2.metric("🎯 Average Score",     f"{data['average_score']}%")
    s3.metric("📅 Experience",        f"{employee['years_experience']} years")

    st.markdown("---")

    # ── Completed Courses Table ───────────────────────────────────────────
    if courses:
        st.subheader("✅ Completed Courses")
        df = pd.DataFrame(courses)
        df = df.rename(columns={
            "course_id": "ID",
            "title": "Course Title",
            "skill_area": "Skill Area",
            "level": "Level",
            "completion_date": "Completed On",
            "score": "Score (%)",
            "status": "Status",
        })
        table_cols = ["ID", "Course Title", "Skill Area", "Level", "Completed On"]
        if "Score (%)" in df.columns:
            table_cols.append("Score (%)")
        st.dataframe(
            df[table_cols],
            use_container_width=True,
            hide_index=True,
        )

        # Score bar chart
        if "Score (%)" in df.columns:
            st.subheader("📊 Score Overview")
            chart_df = df[["Course Title", "Score (%)"]].set_index("Course Title")
            st.bar_chart(chart_df)
    else:
        st.info("No completed courses found for this employee.")


# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — AI Learning Plan
# ═════════════════════════════════════════════════════════════════════════════
with tab2:
    if not employee_id:
        st.info("Select an employee to generate a learning plan.")
        st.stop()
    st.subheader(f"🤖 AI-Generated Learning Plan — {safe_str(safe_split(selected_label, '—')[0]).strip()}")
    st.caption("Powered by CrewAI (Planner + Recommender agents) using your employee data.")

    plan_cache = st.session_state.setdefault("plan_cache", {})
    last_employee = st.session_state.get("last_employee_selection")
    if last_employee != employee_id:
        st.session_state["last_employee_selection"] = employee_id
        plan_cache.pop(employee_id, None)
        needs_generation = True
    else:
        needs_generation = False

    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        generate = st.button("✨ Generate Learning Plan", type="primary", use_container_width=True)
    with col_info:
        pass

    plan = None
    result = None
    if generate:
        with st.spinner("🧠 AI agents are working... Planner is analysing, Recommender is selecting courses..."):
            try:
                resp = requests.post(
                    f"{API_BASE}/learning-plan",
                    json={"employee_id": employee_id},
                    headers=HEADERS,
                    timeout=PLAN_TIMEOUT_SEC,
                )
                resp.raise_for_status()
                result = resp.json()
            except requests.exceptions.ConnectionError:
                st.error("❌ Cannot connect to the API. Make sure FastAPI is running.")
                st.stop()
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                st.stop()

        plan = result.get("plan", {})
        plan_cache[employee_id] = {"plan": plan, "result": result}
        needs_generation = False
    else:
        cached = plan_cache.get(employee_id)
        if cached:
            plan = cached["plan"]
            result = cached["result"]

    if not plan:
        st.info("Select Generate Learning Plan to create a unique suggestion for this employee.")
        st.stop()
    course_catalog = {c["course_id"]: c.get("title", "") for c in plan.get("all_courses", []) if isinstance(c, dict)}
    if not course_catalog:
        try:
            courses_path = Path(__file__).resolve().parents[1] / "data" / "courses.xlsx"
            courses_df = pd.read_excel(courses_path)
            course_catalog = {
                str(int(float(row["Course ID"]))): str(row["Course Full Name"]).strip()
                for _, row in courses_df.iterrows()
                if pd.notna(row.get("Course ID"))
            }
        except Exception:
            course_catalog = {}

    if "error" in plan:
        st.warning("⚠️ Agent returned raw output (JSON parse issue):")
        st.text(plan.get("raw_output", "No output"))
        st.stop()

    st.success("✅ Learning plan generated successfully!")

    # ── Summary Banner ────────────────────────────────────────────
    st.markdown("---")
    st.subheader("📋 Plan Summary")
    summary_text = plan.get("learning_summary", "No summary provided.")
    st.markdown(summary_text)
    highlights = plan.get("plan_highlights", [])
    if highlights:
        st.markdown("**Plan Highlights**")
        for highlight in highlights:
            st.markdown(f"- {highlight}")

    # Skill Gaps
    gaps = plan.get("skill_gaps", [])
    if gaps:
        st.subheader("🧩 Identified Skill Gaps")
        summary_parts = []
        for gap in gaps:
            if isinstance(gap, dict):
                label = gap.get("gap") or gap.get("area") or gap.get("label") or "Skill gap"
                description = gap.get("description") or gap.get("details") or ""
            else:
                label = str(gap).strip()
                description = ""

            label = collapse_duplicate_phrases(collapse_duplicate_grades(label)).strip()
            description = collapse_duplicate_phrases(collapse_duplicate_grades(description)).strip()

            if description:
                part = f"{label}: {description}"
            else:
                part = label

            if part and part[-1] not in ".!?:":
                part += "."
            if part:
                summary_parts.append(part)

        summary_text = " ".join(summary_parts) if summary_parts else "No skill gaps provided."
        st.markdown(summary_text)
    # ── Recommended Courses ─────────────────────────────────────────────────────────────────────────
    courses_rec = plan.get("recommended_courses", [])
    if courses_rec:
        st.markdown("---")
        st.subheader("🎯 Recommended Courses")
        for course in courses_rec:
            priority = course.get("priority", "—")
            course_id = str(course.get("course_id", "")).strip()
            resolved_title = course.get("title") or course_catalog.get(course_id) or "N/A"
            reason_text = course.get("reason", "Reason will be shared by the agent.")
            outcome_text = (
                course.get("outcome")
                or course.get("summary")
                or "Expected learning outcomes will be clarified during onboarding."
            )
            level = course.get("level", "Any")

            heading = f"#{priority} • {resolved_title}"
            with st.container():
                st.markdown(f"""
                <div class="course-card">
                    <div style="font-size:1rem;font-weight:600;margin-bottom:0.3rem;">{heading}</div>
                    <div style="color:#555; font-size:0.85rem; margin-bottom:0.5rem;">
                        <strong>Course ID:</strong> {course_id or "TBD"} &nbsp; | &nbsp;
                        <strong>Course Name:</strong> {resolved_title} &nbsp; | &nbsp;
                        <strong>Level:</strong> {level}
                    </div>
                    <div style="color:#333; font-size:0.9rem; margin-bottom:0.25rem;">
                        <strong>Why it matters:</strong> {reason_text}
                    </div>
                    <div style="color:#333; font-size:0.9rem;">
                        <strong>What you achieve:</strong> {outcome_text}
                    </div>
                </div>
                """, unsafe_allow_html=True)
    with st.expander("🔍 View Raw JSON Response"):
        st.json(plan)
