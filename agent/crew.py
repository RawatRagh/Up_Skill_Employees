"""
Agent Layer — CrewAI Planner + Recommender
------------------------------------------
Two agents collaborate:
  1. PlannerAgent  → Analyses the employee's profile & history
  2. RecommenderAgent → Picks the best courses from the catalog

The agents use the 3 MCP tools (as Python functions) to fetch data.
Output is structured JSON — a personalised learning plan.
"""

import os
import json
import sys
from typing import ForwardRef, Callable, Any, cast
from functools import lru_cache
from math import log, sqrt
import pandas as pd
from dotenv import load_dotenv
import truststore
import certifi
truststore.inject_into_ssl()
os.environ['SSL_CERT_FILE'] = certifi.where()
os.environ['REQUESTS_CA_BUNDLE'] = certifi.where()
load_dotenv(override=True)  

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("EMBEDCHAIN_CONFIG_DIR", PROJECT_ROOT)
# Force CrewAI storage into the project to avoid AppData permission issues in sandbox.
os.environ["LOCALAPPDATA"] = PROJECT_ROOT
os.environ.setdefault("CREWAI_STORAGE_DIR", PROJECT_ROOT)

# Python 3.12 changed ForwardRef._evaluate signature (recursive_guard kw-only),
# while older pydantic v1 callers still pass 3 args positionally.
# CrewAI's dependency tree may import that path via langsmith.
if sys.version_info >= (3, 12):
    _orig_forward_ref_eval: Callable[..., Any] | None = getattr(ForwardRef, "_evaluate", None)
    if _orig_forward_ref_eval is not None and callable(_orig_forward_ref_eval):
        def _patched_forward_ref_evaluate(self, globalns, localns, *args, **kwargs):
            orig = cast(Callable[..., Any], _orig_forward_ref_eval)
            type_params = args[0] if len(args) >= 1 else None
            recursive_guard = kwargs.pop("recursive_guard", None)
            if recursive_guard is None and len(args) >= 2:
                recursive_guard = args[1]
            if recursive_guard is None:
                recursive_guard = set()
            try:
                if type_params is None:
                    return orig(self, globalns, localns, recursive_guard=recursive_guard, **kwargs)
                return orig(
                    self,
                    globalns,
                    localns,
                    type_params,
                    recursive_guard=recursive_guard,
                    **kwargs,
                )
            except TypeError:
                if type_params is None:
                    return orig(self, globalns, localns, recursive_guard)
                return orig(self, globalns, localns, type_params, recursive_guard)
        ForwardRef._evaluate = _patched_forward_ref_evaluate

from crewai import Agent, Task, Crew, Process
from langchain_openai import ChatOpenAI
from pydantic.v1 import SecretStr

# --- OpenAI LLM Configuration ---
# CrewAI can accept a model name directly. It reads OPENAI_API_KEY from the environment.
openai_model = os.getenv("OPENAI_MODEL_NAME", "gpt-4o-mini")


def _validate_openai_llm_config() -> None:
    model_name = (openai_model or "").strip()
    model_lower = model_name.lower()
    if "claude" in model_lower or "anthropic" in model_lower:
        raise ValueError(
            "OPENAI_MODEL_NAME is set to an OpenAI model. "
            "This file is configured for OpenAI. "
            "Set OPENAI_MODEL_NAME to an OpenAI model (e.g., gpt-4o-mini) "
            "and provide a real OPENAI_API_KEY, or switch this file to use "
            "CrewAI's LLM class with OPENAI_API_KEY."
        )

    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    placeholder_keys = {"not-needed", "your-key", "changeme", "placeholder"}
    if not api_key or api_key.lower() in placeholder_keys:
        raise ValueError(
            "OPENAI_API_KEY is missing or a placeholder. "
            "Set OPENAI_API_KEY to a valid OpenAI key to call the OpenAI LLM."
        )


_validate_openai_llm_config()

# Construct the LangChain OpenAI chat model used by CrewAI.
_openai_api_key = os.getenv("OPENAI_API_KEY")
openai_llm = ChatOpenAI(
    model=openai_model,
    api_key=SecretStr(_openai_api_key) if _openai_api_key else None,
)

from langchain.tools import tool as crewai_tool

load_dotenv()

from mcp_tools import (
    get_employee,
    list_courses,
    get_completions_by_employee,
)


def _keyword_tokens(text: str) -> set[str]:
    tokens = []
    for raw in (text or "").lower().replace("/", " ").replace("-", " ").split():
        t = "".join(ch for ch in raw if ch.isalnum())
        if len(t) >= 4:
            tokens.append(t)
    return set(tokens)


def _tokenize(text: str) -> list[str]:
    out: list[str] = []
    for raw in (text or "").lower().replace("/", " ").replace("-", " ").split():
        t = "".join(ch for ch in raw if ch.isalnum())
        if len(t) >= 3:
            out.append(t)
    return out


def _normalize_id(value) -> str:
    try:
        return str(int(float(value)))
    except Exception:
        return str(value).strip()


def _topic_key(title: str, summary: str, skill_area: str) -> str:
    stop = {
        "course","courses","certification","training","program","module","overview","summary",
        "basic","advanced","intermediate","introduction","intro","fundamentals","foundation",
        "level","grade","development","management","applications","application","services",
        "learning","project","performance","tools","system","systems","implementation",
    }
    tokens = _tokenize(f"{title} {summary}")
    for t in tokens:
        if t in stop:
            continue
        return f"{skill_area}:{t}"
    return skill_area or "General"


def _level_to_rank(level: str) -> int:
    l = (level or "").lower()
    if l == "beginner":
        return 0
    if l == "intermediate":
        return 1
    if l == "advanced":
        return 2
    return 1


def _rank_to_level(rank: int) -> str:
    if rank <= 0:
        return "Beginner"
    if rank == 1:
        return "Intermediate"
    return "Advanced"


def _derive_employee_level_rank(employee: dict) -> int:
    base = _level_to_rank(employee.get("skill_level", ""))
    grade = employee.get("grade")
    if isinstance(grade, (int, float)):
        if grade <= 10:
            base = max(base, 0)
        elif grade <= 13:
            base = max(base, 1)
        else:
            base = max(base, 2)
    years = employee.get("years_experience")
    if isinstance(years, (int, float)):
        if years >= 7:
            base = max(base, 2)
        elif years >= 3:
            base = max(base, 1)
    return base


@lru_cache(maxsize=1)
def _course_index():
    courses = list_courses()
    doc_freq: dict[str, int] = {}
    tokenized: list[list[str]] = []
    for c in courses:
        text = f"{c.get('title','')} {c.get('summary','')}"
        tokens = _tokenize(text)
        tokenized.append(tokens)
        for t in set(tokens):
            doc_freq[t] = doc_freq.get(t, 0) + 1

    n_docs = max(len(courses), 1)
    idf: dict[str, float] = {}
    for t, df in doc_freq.items():
        idf[t] = log((n_docs + 1) / (df + 1)) + 1.0

    indexed: list[dict] = []
    for c, tokens in zip(courses, tokenized):
        tf: dict[str, int] = {}
        for t in tokens:
            tf[t] = tf.get(t, 0) + 1
        vec: dict[str, float] = {}
        norm_sq = 0.0
        for t, f in tf.items():
            w = f * idf.get(t, 0.0)
            vec[t] = w
            norm_sq += w * w
        indexed.append(
            {
                "course_id": c.get("course_id"),
                "title": c.get("title") or "",
                "summary": c.get("summary") or "",
                "skill_area": c.get("skill_area") or "",
                "level": c.get("level") or "",
                "_vec": vec,
                "_norm": sqrt(norm_sq),
            }
        )
    return indexed, idf


@lru_cache(maxsize=1)
def _course_popularity_index():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    emp_df = pd.read_excel(os.path.join(data_dir, "employees.xlsx"))
    comp_df = pd.read_excel(os.path.join(data_dir, "completions.xlsx"))

    emp_df["employee_id"] = emp_df["Portal ID"].apply(_normalize_id)
    emp_df["department"] = emp_df["emp_practise"].fillna("").astype(str).str.lower()
    emp_dept = dict(zip(emp_df["employee_id"], emp_df["department"]))

    comp_df["employee_id"] = comp_df["Portal ID"].apply(_normalize_id)
    comp_df["course_id"] = comp_df["Course ID"].apply(_normalize_id)
    comp_df["status"] = comp_df["Completion Status"].fillna("").astype(str).str.lower().str.strip()
    comp_df = comp_df[comp_df["status"] == "completed"]
    if comp_df.empty:
        return {}, {}

    comp_df["department"] = comp_df["employee_id"].map(emp_dept).fillna("")

    total_completed_employees = comp_df["employee_id"].nunique()
    pop_ratio: dict[str, float] = {}
    course_emp_counts = comp_df.groupby("course_id")["employee_id"].nunique()
    for course_id, count in course_emp_counts.items():
        pop_ratio[str(course_id)] = float(count) / float(total_completed_employees)

    dept_ratio: dict[str, dict[str, float]] = {}
    dept_totals = comp_df.groupby("department")["employee_id"].nunique().to_dict()
    course_dept_counts = comp_df.groupby(["course_id", "department"])["employee_id"].nunique()
    for (course_id, dept), count in course_dept_counts.items():
        total_in_dept = float(dept_totals.get(dept, 0) or 0.0)
        if total_in_dept <= 0:
            continue
        dept_ratio.setdefault(str(course_id), {})[dept] = float(count) / total_in_dept

    return pop_ratio, dept_ratio


def _build_candidate_courses(employee_id: str, max_candidates: int = 40) -> list[dict]:
    employee = get_employee(employee_id)
    if employee.get("error"):
        return []

    completions = get_completions_by_employee(employee_id)
    completed_ids = {c.get("course_id") for c in completions if c.get("course_id")}

    keywords = _keyword_tokens(employee.get("department", "")) | _keyword_tokens(employee.get("role", ""))

    level_rank = _derive_employee_level_rank(employee)
    allowed_levels = {_rank_to_level(level_rank), _rank_to_level(level_rank - 1), _rank_to_level(level_rank + 1)}

    courses, idf = _course_index()
    pop_ratio, dept_ratio = _course_popularity_index()
    emp_dept = (employee.get("department") or "").lower()
    profile_text = f"{employee.get('role','')} {employee.get('department','')}"
    completed_titles = " ".join([c.get("title", "") for c in completions if c.get("title")])
    # Weight completed courses higher to personalize within same department/role
    profile_text = f"{profile_text} {completed_titles} {completed_titles} {completed_titles} {completed_titles}"
    profile_tokens = _tokenize(profile_text)
    profile_tf: dict[str, int] = {}
    for t in profile_tokens:
        profile_tf[t] = profile_tf.get(t, 0) + 1
    profile_vec: dict[str, float] = {}
    profile_norm_sq = 0.0
    for t, f in profile_tf.items():
        w = f * idf.get(t, 0.0)
        profile_vec[t] = w
        profile_norm_sq += w * w
    profile_norm = sqrt(profile_norm_sq)

    def cosine(vec_a: dict[str, float], norm_a: float, vec_b: dict[str, float], norm_b: float) -> float:
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        dot = 0.0
        if len(vec_a) <= len(vec_b):
            for t, w in vec_a.items():
                dot += w * vec_b.get(t, 0.0)
        else:
            for t, w in vec_b.items():
                dot += w * vec_a.get(t, 0.0)
        return dot / (norm_a * norm_b)

    # Build average vector of completed courses for negative filtering
    completed_vec: dict[str, float] = {}
    completed_norm = 0.0
    completed_count = 0
    completed_set = {c.get("course_id") for c in completions if c.get("course_id")}
    for c in courses:
        if c.get("course_id") in completed_set:
            vec = c.get("_vec", {})
            for t, w in vec.items():
                completed_vec[t] = completed_vec.get(t, 0.0) + w
            completed_count += 1
    if completed_count > 0:
        for t in list(completed_vec.keys()):
            completed_vec[t] /= float(completed_count)
        completed_norm_sq = 0.0
        for w in completed_vec.values():
            completed_norm_sq += w * w
        completed_norm = sqrt(completed_norm_sq)

    candidates: list[dict] = []
    redundant_threshold = 0.25
    min_completed_similarity = 0.10
    global_popularity_cutoff = 0.10
    dept_popularity_cutoff = 0.10
    for c in courses:
        if c.get("course_id") in completed_ids:
            continue
        level = (c.get("level") or "")
        if level not in allowed_levels:
            continue
        title = (c.get("title") or "")
        summary = (c.get("summary") or "")
        if len(summary) > 240:
            summary = summary[:240].rstrip() + "..."
        text = f"{title} {summary}".lower()
        kw_hits = sum(1 for k in keywords if k in text)
        semantic = cosine(profile_vec, profile_norm, c.get("_vec", {}), float(c.get("_norm", 0.0)))
        redundant = cosine(completed_vec, completed_norm, c.get("_vec", {}), float(c.get("_norm", 0.0)))
        if completed_count > 0 and redundant >= redundant_threshold:
            continue
        if completed_count > 0 and redundant < min_completed_similarity:
            continue
        level_score = 0.3 if level == _rank_to_level(level_rank) else 0.1
        popularity = pop_ratio.get(c.get("course_id"), 0.0)
        dept_pop = dept_ratio.get(c.get("course_id"), {}).get(emp_dept, 0.0)
        if popularity >= global_popularity_cutoff or dept_pop >= dept_popularity_cutoff:
            continue
        score = (
            semantic
            + level_score
            + (min(kw_hits, 5) * 0.05)
            - (redundant * 0.35)
            - (popularity * 0.25)
            - (dept_pop * 0.35)
        )
        candidates.append(
            {
                "course_id": c.get("course_id"),
                "title": title,
                "skill_area": c.get("skill_area") or "",
                "level": level,
                "summary": summary,
                "_score": score,
            }
        )

    if len(candidates) < 10:
        candidates = []
        for c in courses:
            if c.get("course_id") in completed_ids:
                continue
            level = (c.get("level") or "")
            title = (c.get("title") or "")
            summary = (c.get("summary") or "")
            if len(summary) > 240:
                summary = summary[:240].rstrip() + "..."
            text = f"{title} {summary}".lower()
            kw_hits = sum(1 for k in keywords if k in text)
            semantic = cosine(profile_vec, profile_norm, c.get("_vec", {}), float(c.get("_norm", 0.0)))
            redundant = cosine(completed_vec, completed_norm, c.get("_vec", {}), float(c.get("_norm", 0.0)))
            if completed_count > 0 and redundant >= redundant_threshold:
                continue
            if completed_count > 0 and redundant < min_completed_similarity:
                continue
            level_diff = abs(_level_to_rank(level) - level_rank)
            level_score = max(0.0, 0.3 - (0.15 * level_diff))
            popularity = pop_ratio.get(c.get("course_id"), 0.0)
            dept_pop = dept_ratio.get(c.get("course_id"), {}).get(emp_dept, 0.0)
            if popularity >= global_popularity_cutoff or dept_pop >= dept_popularity_cutoff:
                continue
            score = (
                semantic
                + level_score
                + (min(kw_hits, 5) * 0.05)
                - (redundant * 0.35)
                - (popularity * 0.25)
                - (dept_pop * 0.35)
            )
            candidates.append(
                {
                    "course_id": c.get("course_id"),
                    "title": title,
                    "skill_area": c.get("skill_area") or "",
                    "level": level,
                    "summary": summary,
                    "_score": score,
                }
            )

    candidates.sort(key=lambda x: (x.get("_score", 0), x.get("title", "")), reverse=True)

    # Diversity pass: ensure different topics (skill area + keyword) appear when possible
    picked: list[dict] = []
    seen_ids: set[str] = set()
    seen_topics: set[str] = set()
    area_counts: dict[str, int] = {}
    for c in candidates:
        area = (c.get("skill_area") or "General")
        topic = _topic_key(c.get("title") or "", c.get("summary") or "", area)
        cid = c.get("course_id")
        if cid in seen_ids:
            continue
        if area_counts.get(area, 0) >= 2:
            continue
        if topic not in seen_topics:
            picked.append(c)
            seen_ids.add(cid)
            seen_topics.add(topic)
            area_counts[area] = area_counts.get(area, 0) + 1
        if len(picked) >= max_candidates:
            break

    if len(picked) < max_candidates:
        for c in candidates:
            cid = c.get("course_id")
            if cid in seen_ids:
                continue
            picked.append(c)
            seen_ids.add(cid)
            if len(picked) >= max_candidates:
                break

    trimmed = picked[:max_candidates]
    for c in trimmed:
        c.pop("_score", None)
    return trimmed

# ── Wrap MCP functions as CrewAI tools ────────────────────────────────────────

@crewai_tool("Get Employee Profile")
def tool_get_employee(employee_id: str) -> str:
    """Fetch the profile of an employee by their ID."""
    result = get_employee(employee_id)
    return json.dumps(result)


@crewai_tool("Get Employee Completions")
def tool_get_completions(employee_id: str) -> str:
    """Fetch all completed courses for an employee."""
    result = get_completions_by_employee(employee_id)
    return json.dumps(result)


@crewai_tool("List Available Courses")
def tool_list_courses(filters: Any = "{}") -> str:
    """
    List all available courses.
    Optionally pass filters as JSON string or dict:
    {"skill_area": "ML", "level": "Beginner"}
    """
    if isinstance(filters, dict):
        f = filters
    elif isinstance(filters, str):
        try:
            f = json.loads(filters)
        except Exception:
            f = {}
    else:
        f = {}
    result = list_courses(**f)
    return json.dumps(result)


# ── Define Agents ─────────────────────────────────────────────────────────────

planner_agent = Agent(
    role="Employee Learning Planner",
    goal=(
        "Analyse the employee's profile, skill level, years of experience, "
        "and completed courses to identify skill gaps and learning priorities."
    ),
    backstory=(
        "You are a senior L&D (Learning & Development) specialist with 15 years "
        "of experience building personalised upskilling paths for tech employees. "
        "You understand career progressions, skill maps, and what it takes to "
        "move from one level to the next."
    ),
    tools=[tool_get_employee, tool_get_completions],
    llm=openai_llm,
    verbose=True,
    allow_delegation=False,
)

recommender_agent = Agent(
    role="Course Recommender",
    goal=(
        "Based on the skill gap analysis, recommend the top 3-5 courses from "
        "the catalog that will best help the employee grow. Avoid courses "
        "already completed. Prioritise logical learning progression."
    ),
    backstory=(
        "You are an intelligent course recommendation engine trained on thousands "
        "of employee learning journeys. You know which courses lead to promotions, "
        "which unlock advanced topics, and how to sequence learning for maximum impact."
    ),
    tools=[tool_list_courses],
    llm=openai_llm,
    verbose=True,
    allow_delegation=False,
)


# ── Define Tasks ──────────────────────────────────────────────────────────────

def build_tasks(employee_id: str):
    employee_profile = get_employee(employee_id)
    completed = get_completions_by_employee(employee_id)
    candidate_courses = _build_candidate_courses(employee_id)

    plan_task = Task(
        description=(
            f"Fetch the profile and completed courses for employee ID: {employee_id}. "
            "Identify: (1) their current role & level, (2) what they have already learned, "
            "(3) what skill gaps exist based on their role, department, training_goal, grade, and experience. "
            "Summarise your findings clearly.\n\n"
            "Return a JSON object with keys:\n"
            "employee_id, employee_name, role, department, skill_level, years_experience,\n"
            "completed_courses (list of titles), skill_gaps (list), focus_areas (list).\n"
            "Use the employee's actual profile and completions; avoid generic gaps."
        ),
        expected_output=(
            "A valid JSON object with the requested keys and employee-specific gaps."
        ),
        agent=planner_agent,
    )

    recommend_task = Task(
        description=(
            "Using the skill gap analysis from the Planner, consider the full course catalog "
            "and recommend the top 3 to 5 courses for this employee. "
            "For each course, explain WHY it was chosen for this specific employee. "
            "Only recommend courses that address the employee's skill gaps and fit their role, grade, and experience level.\n\n"
            "Employee profile (for grounding):\n"
            f"{json.dumps(employee_profile)}\n\n"
            "Completed courses:\n"
            f"{json.dumps(completed)}\n\n"
            "Top-ranked candidate courses (from full catalog, filtered by completion history):\n"
            f"{json.dumps(candidate_courses)}\n\n"
            "You MUST choose only from the candidate list above. Do NOT invent course IDs or titles. "
            "Return your answer as a JSON object with this exact structure:\n"
            "{\n"
            '  "employee_id": "<id>",\n'
            '  "employee_name": "<name>",\n'
            '  "role": "<role>",\n'
            '  "skill_gaps": ["gap1", "gap2"],\n'
            '  "recommended_courses": [\n'
            '    {\n'
            '      "course_id": "C00X",\n'
            '      "title": "Course Title",\n'
            '      "reason": "Why this course suits this employee",\n'
            '      "priority": 1\n'
            '    }\n'
            '  ],\n'
            '  "learning_summary": "One paragraph summary of the overall plan"\n'
            "}"
        ),
        expected_output=(
            "A valid JSON object containing recommended courses with reasons and priorities."
        ),
        agent=recommender_agent,
        context=[plan_task],
    )

    return [plan_task, recommend_task]


# ── Main function called by the API ──────────────────────────────────────────

def generate_learning_plan(employee_id: str) -> dict:
    """
    Entry point: runs the CrewAI crew and returns a structured learning plan.
    """
    tasks = build_tasks(employee_id)

    crew = Crew(
        agents=[planner_agent, recommender_agent],
        tasks=tasks,
        process=Process.sequential,   # Planner runs first, then Recommender
        verbose=True,
    )

    result = crew.kickoff()

    # The last task output is the JSON plan
    raw_output = str(result)

    # Try to extract clean JSON from the output
    try:
        start = raw_output.find("{")
        end = raw_output.rfind("}") + 1
        if start == -1 or end == 0 or start >= end:
            raise ValueError("Could not find JSON object boundaries in output")
        json_str = raw_output[start:end]
        plan = json.loads(json_str)
    except Exception:
        # If parsing fails, return raw with a wrapper
        plan = {
            "employee_id": employee_id,
            "raw_output": raw_output,
            "error": "Could not parse structured JSON — see raw_output"
        }

    # Enforce candidate-only recommendations
    try:
        candidates = _build_candidate_courses(employee_id, max_candidates=10)
        candidate_ids = {c.get("course_id") for c in candidates if c.get("course_id")}
        completed_ids = {c.get("course_id") for c in get_completions_by_employee(employee_id) if c.get("course_id")}
        recs = plan.get("recommended_courses", [])
        if isinstance(recs, list):
            filtered = []
            for r in recs:
                cid = r.get("course_id") if isinstance(r, dict) else None
                if cid in candidate_ids and cid not in completed_ids:
                    filtered.append(r)
            if len(filtered) < 3:
                used = {r.get("course_id") for r in filtered if isinstance(r, dict)}
                for c in candidates:
                    cid = c.get("course_id")
                    if cid in used or cid in completed_ids:
                        continue
                    filtered.append(
                        {
                            "course_id": cid,
                            "title": c.get("title"),
                            "reason": "Selected from top-ranked candidate list based on role, level, and completion history.",
                            "priority": len(filtered) + 1,
                        }
                    )
                    if len(filtered) >= 5:
                        break
            plan["recommended_courses"] = filtered[:5]
    except Exception:
        pass

    return plan
