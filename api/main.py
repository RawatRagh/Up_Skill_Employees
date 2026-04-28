"""
Service Layer — FastAPI Backend
--------------------------------
Exposes two endpoints:
  GET  /learning-history/{employee_id}  → returns past completions + profile
  POST /learning-plan                   → triggers CrewAI agent, returns plan

Run with:
  uvicorn api.main:app --reload --port 8000
"""

from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
import logging
import time
import os
from dotenv import load_dotenv
from typing import Any

from mcp_tools import get_employee, get_completions_by_employee, list_courses

load_dotenv()

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Employee Upskilling API",
    description="AI-powered learning plan generator for employees",
    version="1.0.0",
)

# CORS — allows the Streamlit UI to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # In production: restrict to your Streamlit domain
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Logging / Observability ───────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    duration = round((time.time() - start) * 1000, 2)
    logger.info(f"{request.method} {request.url.path} → {response.status_code} [{duration}ms]")
    return response


# ── Simple API Key Auth (AuthN/AuthZ) ────────────────────────────────────────
API_KEY = os.getenv("API_KEY", "dev-secret-key-123")   # Set in .env for production
security = HTTPBearer(auto_error=False)


def verify_api_key(credentials: HTTPAuthorizationCredentials = Depends(security)):
    if credentials is None or credentials.credentials != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    return credentials.credentials


# ── Request/Response Models ───────────────────────────────────────────────────
class LearningPlanRequest(BaseModel):
    employee_id: str


class LearningHistoryResponse(BaseModel):
    employee: dict
    completed_courses: list
    total_courses: int
    average_score: float


def _build_fallback_learning_plan(employee_id: str) -> dict:
    employee = get_employee(employee_id)
    completions = get_completions_by_employee(employee_id)
    completed_course_ids = {c["course_id"] for c in completions}
    available_courses = [c for c in list_courses() if c["course_id"] not in completed_course_ids]

    role = str(employee.get("role", "")).lower()
    employee_role_label = employee.get("role", "their role")
    experience_years = max(int(employee.get("years_experience", 0)), 0)
    experience_boost = 1 if experience_years >= 5 else 0
    level_order = {"Beginner": 0, "Intermediate": 1, "Advanced": 2}
    employee_skill_level_label = employee.get("skill_level", "Beginner")
    skill_level_target = level_order.get(employee_skill_level_label, 0)
    preferred_skill_areas = []
    if "engineer" in role:
        preferred_skill_areas = ["Backend", "DevOps", "Cloud", "Python", "ML", "Data"]
    elif "data" in role:
        preferred_skill_areas = ["Data", "ML", "Analytics", "Python"]
    elif "product" in role:
        preferred_skill_areas = ["Product Management", "Project Management", "Soft Skills"]

    completed_area_stats: dict[str, dict[str, Any]] = {}
    recent_completions = []
    for completion in completions:
        area = completion.get("skill_area") or "General"
        lvl = completion.get("level") or "Beginner"
        if area not in completed_area_stats:
            completed_area_stats[area] = {
                "count": 0,
                "max_level": -1,
                "last_completion": None,
                "total_score": 0.0,
                "score_count": 0,
                "recent_titles": [],
            }
        stats = completed_area_stats[area]
        stats["count"] += 1
        stats["max_level"] = max(stats["max_level"], level_order.get(lvl, 0))
        completion_date = completion.get("completion_date")
        if completion_date:
            stored = stats.get("last_completion")
            if stored is None or completion_date > stored:
                stats["last_completion"] = completion_date
        score = completion.get("score")
        if isinstance(score, (int, float)):
            stats["total_score"] += float(score)
            stats["score_count"] += 1
        title = completion.get("title")
        if isinstance(title, str) and title.strip():
            stats["recent_titles"].append(title.strip())
        if completion_date:
            recent_completions.append((completion_date, area, completion.get("title", "")))

    # Compute recent areas based on completion dates (most recent first).
    recent_completions.sort(key=lambda item: item[0], reverse=True)
    recent_areas = []
    for _, area, _ in recent_completions[:5]:
        if area not in recent_areas:
            recent_areas.append(area)

    # Prioritize areas where the employee has started but not yet reached advanced.
    gap_sorted = sorted(
        completed_area_stats.items(),
        key=lambda item: (
            -(max(level_order.values()) - item[1]["max_level"]),
            -item[1]["count"],
        ),
    )
    target_areas = [area for area, _ in gap_sorted]
    for area in preferred_skill_areas:
        if len(target_areas) >= 3:
            break
        if area not in target_areas:
            target_areas.append(area)

    if not target_areas:
        target_areas = preferred_skill_areas[:3] or ["General"]

    desired_levels = {}
    for area in target_areas:
        stats = completed_area_stats.get(area)
        if stats:
            desired_levels[area] = min(
                stats["max_level"] + 1 + experience_boost,
                max(level_order.values()),
            )
        else:
            desired_levels[area] = min(skill_level_target + experience_boost, max(level_order.values()))

    def course_score(course: dict) -> float:
        area = course.get("skill_area") or "General"
        level_name = course.get("level") or "Beginner"
        level_ord = level_order.get(level_name, 0)
        area_rank = target_areas.index(area) if area in target_areas else len(target_areas) + 2
        desired_level = desired_levels.get(area, skill_level_target)
        stats = completed_area_stats.get(area)

        # Base score: prefer target areas and nearby levels.
        score = 0.0
        score += max(0, 3 - area_rank)  # top target areas get higher weight
        score += max(0, 2 - abs(level_ord - desired_level))

        # Prefer next-step progression within areas already started.
        if stats:
            if level_ord == stats["max_level"] + 1:
                score += 2.0
            elif level_ord <= stats["max_level"]:
                score -= 1.0

            avg_score = (
                stats["total_score"] / stats["score_count"]
                if stats["score_count"] > 0
                else None
            )
            if avg_score is not None and avg_score < 75 and level_ord <= stats["max_level"]:
                score += 0.5  # reinforce weaker areas

        # Light boost for recent focus areas.
        if area in recent_areas:
            score += 0.5

        # Role alignment boost.
        if area in preferred_skill_areas:
            score += 0.5

        return score

    ranked = sorted(
        available_courses,
        key=lambda course: (-course_score(course), course.get("title", "")),
    )

    recommendations = []
    selected_area_counts: dict[str, int] = {}
    for course in ranked:
        if len(recommendations) >= 5:
            break
        area = course.get("skill_area") or "General"
        # Encourage area diversity in the final list.
        if selected_area_counts.get(area, 0) >= 2 and len(selected_area_counts) < 3:
            continue
        selected_area_counts[area] = selected_area_counts.get(area, 0) + 1

        outcome_text = course.get("summary") or (
            f"Completing this course deepens {course.get('skill_area', 'General')} fundamentals at the "
            f"{course.get('level', 'Beginner')} level."
        )
        level_name = course.get("level") or "Beginner"
        if area in completed_area_stats:
            prev_level = min(completed_area_stats[area]["max_level"], max(level_order.values()))
            prev_level_label = ["Beginner", "Intermediate", "Advanced"][prev_level]
            reason = (
                f"Builds on your {employee_skill_level_label}-level {area} journey (up to {prev_level_label}) and "
                f"advances toward {level_name}-level depth for {experience_years} years of experience."
            )
        else:
            reason = (
                f"Introduces {area} work that complements your {employee_skill_level_label}-level background "
                f"and aligns with {employee_role_label}'s projects."
            )
        recommendations.append(
            {
                "course_id": course["course_id"],
                "title": course["title"],
                "skill_area": area,
                "level": level_name,
                "reason": reason,
                "outcome": outcome_text,
                "priority": len(recommendations) + 1,
            }
        )

    focus_areas = target_areas[:3] if target_areas else ["Role-aligned fundamentals"]
    focus_text = ", ".join(focus_areas)

    grade = employee.get("grade")
    skill_gap_entries = []
    for area in focus_areas:
        stats = completed_area_stats.get(area)
        if stats:
            prev_level = min(stats["max_level"], max(level_order.values()))
            prev_label = ["Beginner", "Intermediate", "Advanced"][prev_level]
            last_note = f" (latest: {stats['last_completion'].split('T')[0]})" if stats.get("last_completion") else ""
            description = (
                f"Need greater depth in {area} to support {employee_role_label} (Grade {grade}) and "
                f"complement the {stats['count']} completed {area} course{'s' if stats['count'] != 1 else ''} "
                f"at the {prev_label} level{last_note}."
            )
        else:
            description = (
                f"Need greater depth in {area} to support {employee_role_label} (Grade {grade}) and align new learning "
                f"with upcoming workstreams in {area}."
            )
        skill_gap_entries.append({"gap": area, "description": description})

    top_completed = [
        area for area, stats in sorted(completed_area_stats.items(), key=lambda item: -item[1]["count"])
    ][:2]
    completed_note = ""
    if top_completed:
        completed_note = f" Recent strengths include {', '.join(top_completed)}."
    summary_lines = [
        f"{employee.get('name', 'The employee')} brings {employee.get('years_experience', 0)} years of experience "
        f"as a {employee.get('role', 'core contributor')}. The plan prioritises {focus_text}.{completed_note}",
    ]
    if recommendations:
        top_course = recommendations[0]["title"]
        summary_lines.append(
            f"Starting with {top_course}, the recommended path steadily builds depth in {focus_areas[0]}."
        )
    learning_summary = " ".join(summary_lines)

    highlights = [f"Target skill areas: {focus_text}."]
    if recommendations:
        highlights.append(
            f"Complete {len(recommendations)} courses that unlock structured progress from {recommendations[0]['level']} "
            f"to {recommendations[-1]['level']} readiness in {focus_areas[0]}."
        )

    return {
        "employee_id": employee_id,
        "employee_name": employee.get("name", ""),
        "role": employee.get("role", ""),
        "skill_gaps": skill_gap_entries,
        "recommended_courses": recommendations,
        "learning_summary": learning_summary,
        "plan_highlights": highlights,
    }


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"message": "Employee Upskilling API is running ✅", "version": "1.0.0"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get(
    "/learning-history/{employee_id}",
    response_model=LearningHistoryResponse,
    summary="Get an employee's learning history",
)
def get_learning_history(
    employee_id: str,
    _: str = Depends(verify_api_key),
):
    """
    Returns the employee profile + all completed courses.
    This powers Tab 1 in the Streamlit UI.
    """
    # Validate employee exists
    employee = get_employee(employee_id)
    if "error" in employee:
        raise HTTPException(status_code=404, detail=employee["error"])

    # Get completions
    completions = get_completions_by_employee(employee_id)

    # Calculate average score
    scores = [c["score"] for c in completions if c.get("score")]
    avg_score = round(sum(scores) / len(scores), 1) if scores else 0.0

    logger.info(f"Learning history fetched for employee {employee_id}")

    return {
        "employee": employee,
        "completed_courses": completions,
        "total_courses": len(completions),
        "average_score": avg_score,
    }


@app.post(
    "/learning-plan",
    summary="Generate an AI learning plan for an employee",
)
def get_learning_plan(
    body: LearningPlanRequest,
    _: str = Depends(verify_api_key),
):
    """
    Triggers the CrewAI agent to generate a personalised learning plan.
    This powers Tab 2 in the Streamlit UI.
    """
    # Validate employee
    employee = get_employee(body.employee_id)
    if "error" in employee:
        raise HTTPException(status_code=404, detail=employee["error"])

    logger.info(f"Generating learning plan for employee {body.employee_id}...")

    use_crewai = os.getenv("USE_CREWAI", "false").lower() == "true"
    if not use_crewai:
        fallback_plan = _build_fallback_learning_plan(body.employee_id)
        return {
            "status": "success",
            "plan": fallback_plan,
            "note": "CrewAI disabled (set USE_CREWAI=true to enable AI agent).",
        }

    try:
        # Lazy import to keep API bootable even if CrewAI stack has dependency issues.
        from agent import generate_learning_plan
        plan = generate_learning_plan(body.employee_id)
        logger.info(f"Plan generated successfully for {body.employee_id}")
        return {"status": "success", "plan": plan}
    except Exception as e:
        logger.error(f"Agent unavailable for {body.employee_id}, using fallback plan. Error: {str(e)}")
        fallback_plan = _build_fallback_learning_plan(body.employee_id)
        return {
            "status": "success",
            "plan": fallback_plan,
            "note": "AI agent unavailable, returned fallback plan.",
        }
