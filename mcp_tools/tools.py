"""
MCP Tools Layer
---------------
These are the 3 tools the AI Agent calls to fetch data.
Think of them as the agent's "hands" — it uses them to read data.
"""

import pandas as pd
import os
from datetime import datetime
from functools import lru_cache
from typing import Optional

# ── Path helpers ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")


@lru_cache(maxsize=8)
def _load_cached(filename: str) -> pd.DataFrame:
    path = os.path.join(DATA_DIR, filename)
    if filename.lower().endswith(".xlsx"):
        return pd.read_excel(path)
    return pd.read_csv(path)


def _load(filename: str) -> pd.DataFrame:
    # Return a copy so callers can safely mutate without affecting cache.
    return _load_cached(filename).copy()


def _normalize_employee_id(value) -> str:
    if pd.isna(value):
        return ""
    try:
        return str(int(float(value)))
    except Exception:
        return str(value).strip()


def _safe_text(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def _safe_int(value, default: int = 0) -> int:
    if pd.isna(value):
        return default
    try:
        return int(float(value))
    except Exception:
        return default


def _to_iso_datetime(value):
    if pd.isna(value):
        return None
    dt = pd.to_datetime(value, errors="coerce")
    if pd.isna(dt):
        return None
    return dt.to_pydatetime().isoformat()


def _skill_level_from_grade(grade) -> str:
    if pd.isna(grade):
        return "Unknown"
    try:
        g = int(float(grade))
    except Exception:
        return "Unknown"
    if g <= 10:
        return "Beginner"
    if g <= 13:
        return "Intermediate"
    return "Advanced"


def _years_experience_from_hire_date(hire_date) -> int:
    if pd.isna(hire_date):
        return 0
    if not isinstance(hire_date, datetime):
        hire_date = pd.to_datetime(hire_date, errors="coerce")
    if pd.isna(hire_date):
        return 0
    today = datetime.now()
    years = today.year - hire_date.year - ((today.month, today.day) < (hire_date.month, hire_date.day))
    return max(years, 0)


def _normalize_employees(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["employee_id"] = result["Portal ID"].apply(_normalize_employee_id)
    result["name"] = (result["firstname"].fillna("").astype(str).str.strip() + " " + result["lastname"].fillna("").astype(str).str.strip()).str.replace(r"\s+", " ", regex=True).str.strip()
    result["department"] = result["emp_practise"].apply(_safe_text)
    result["role"] = result.apply(
        lambda r: f"{_safe_text(r.get('employee_type'))} (Grade {_safe_int(r.get('grade'))})"
        if not pd.isna(r.get("grade"))
        else _safe_text(r.get("employee_type")),
        axis=1,
    )
    result["skill_level"] = result["grade"].apply(_skill_level_from_grade)
    result["years_experience"] = result["hireddate"].apply(_years_experience_from_hire_date)
    return result


def _infer_course_skill_area(title: Optional[str], summary: Optional[str]) -> str:
    t = title if isinstance(title, str) else ""
    s = summary if isinstance(summary, str) else ""
    text = f"{t} {s}".lower()
    if any(k in text for k in ["java", "jaxp", "hibernate", "spring"]):
        return "Backend"
    if any(k in text for k in ["python", "data", "ml", "analytics"]):
        return "Data"
    if any(k in text for k in ["cloud", "aws", "azure", "gcp", "devops", "docker", "kubernetes"]):
        return "Cloud"
    if any(k in text for k in ["project", "management", "communication", "leadership"]):
        return "Soft Skills"
    return "General"


def _infer_course_level(summary: Optional[str]) -> str:
    text = summary.lower() if isinstance(summary, str) else ""
    if any(k in text for k in ["advanced", "expert"]):
        return "Advanced"
    if any(k in text for k in ["intermediate"]):
        return "Intermediate"
    return "Beginner"


def _normalize_courses(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["course_id"] = result["Course ID"].apply(_normalize_employee_id)
    result["title"] = result["Course Full Name"].apply(_safe_text)
    result["summary"] = result["summary"].apply(_safe_text)
    result["skill_area"] = result.apply(
        lambda r: _infer_course_skill_area(str(r.get("title") or ""), str(r.get("summary") or "")),
        axis=1,
    )
    result["level"] = result["summary"].apply(lambda s: _infer_course_level(str(s or "")))
    return result


def _normalize_completions(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["employee_id"] = result["Portal ID"].apply(_normalize_employee_id)
    result["course_id"] = result["Course ID"].apply(_normalize_employee_id)
    result["status"] = result["Completion Status"].fillna("not_completed").astype(str).str.strip().str.lower()
    result["completion_date"] = result["Completed Date"]
    result["enrolment_date"] = result["Enrolment Date"]
    return result


# ── Tool 1: employees.get / search ────────────────────────────────────────────
def get_employee(employee_id: str) -> dict:
    """
    MCP Tool: employees.get
    Returns profile data for a single employee.
    """
    df = _normalize_employees(_load("employees.xlsx"))
    row = df[df["employee_id"] == _normalize_employee_id(employee_id)]
    if row.empty:
        return {"error": f"Employee {employee_id} not found"}
    employee = row.iloc[0]
    return {
        "employee_id": employee["employee_id"],
        "name": employee["name"],
        "email": _safe_text(employee.get("email")),
        "country": _safe_text(employee.get("emp_country_name")),
        "department": employee["department"],
        "role": employee["role"],
        "skill_level": employee["skill_level"],
        "years_experience": int(employee["years_experience"]),
        "manager_employee_id": _normalize_employee_id(employee.get("manager_portalid")),
        "grade": _safe_int(employee["grade"], default=0) if not pd.isna(employee["grade"]) else None,
        "training_goal": _safe_int(employee.get("Training Goal"), default=0)
        if not pd.isna(employee.get("Training Goal"))
        else None,
    }


def search_employees(department: Optional[str] = None, skill_level: Optional[str] = None) -> list[dict]:
    """
    MCP Tool: employees.search
    Returns a filtered list of employees.
    """
    df = _normalize_employees(_load("employees.xlsx"))
    if department is not None:
        dept = str(department) if department is not None else ""
        df = df[df["department"].fillna("").astype(str).str.lower() == dept.lower()]
    if skill_level is not None:
        skill = str(skill_level) if skill_level is not None else ""
        df = df[df["skill_level"].fillna("").astype(str).str.lower() == skill.lower()]
    return [
        {
            "employee_id": row["employee_id"],
            "name": row["name"],
            "department": row["department"],
            "role": row["role"],
            "skill_level": row["skill_level"],
            "years_experience": int(row["years_experience"]),
        }
        for _, row in df.iterrows()
    ]


# ── Tool 2: courses.list / get ────────────────────────────────────────────────
def list_courses(skill_area: Optional[str] = None, level: Optional[str] = None) -> list[dict]:
    """
    MCP Tool: courses.list
    Returns all available courses, with optional filters.
    """
    df = _normalize_courses(_load("courses.xlsx"))
    if skill_area is not None:
        sa = str(skill_area) if skill_area is not None else ""
        df = df[df["skill_area"].fillna("").astype(str).str.lower() == sa.lower()]
    if level is not None:
        lvl = str(level) if level is not None else ""
        df = df[df["level"].fillna("").astype(str).str.lower() == lvl.lower()]
    return df[["course_id", "title", "skill_area", "level", "summary"]].to_dict(orient="records")


def get_course(course_id: str) -> dict:
    """
    MCP Tool: courses.get
    Returns details of a single course.
    """
    df = _normalize_courses(_load("courses.xlsx"))
    row = df[df["course_id"] == _normalize_employee_id(course_id)]
    if row.empty:
        return {"error": f"Course {course_id} not found"}
    course = row.iloc[0]
    return {
        "course_id": course["course_id"],
        "title": course["title"],
        "summary": course["summary"],
        "skill_area": course["skill_area"],
        "level": course["level"],
    }


# ── Tool 3: completions.get_by_employee ──────────────────────────────────────
def get_completions_by_employee(employee_id: str) -> list[dict]:
    """
    MCP Tool: completions.get_by_employee
    Returns all completed courses for a given employee,
    enriched with course titles.
    """
    completions_df = _normalize_completions(_load("completions.xlsx"))
    courses_df = _normalize_courses(_load("courses.xlsx"))

    emp_completions = completions_df[completions_df["employee_id"] == _normalize_employee_id(employee_id)]
    emp_completions = emp_completions[emp_completions["status"] == "completed"]
    if emp_completions.empty:
        return []

    # Join with course details to get titles
    merged = emp_completions.merge(courses_df, on="course_id", how="left")
    return [
        {
            "course_id": row["course_id"],
            "title": _safe_text(row.get("title")),
            "skill_area": _safe_text(row.get("skill_area")),
            "level": _safe_text(row.get("level")),
            "enrolment_date": _to_iso_datetime(row.get("enrolment_date")),
            "completion_date": _to_iso_datetime(row.get("completion_date")),
            "status": _safe_text(row.get("status")),
        }
        for _, row in merged.iterrows()
    ]
