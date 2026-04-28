"""
Quick tests for MCP Tools — run without API key needed.

Run with:  pytest tests/test_tools.py -v
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from mcp_tools import (
    get_employee,
    search_employees,
    list_courses,
    get_course,
    get_completions_by_employee,
)


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")


def test_get_employee_found():
    employees = pd.read_excel(os.path.join(DATA_DIR, "employees.xlsx"))
    first = employees.iloc[0]
    employee_id = str(int(first["Portal ID"]))
    result = get_employee(employee_id)
    assert result["employee_id"] == employee_id
    assert result["name"].startswith(str(first["firstname"]))
    assert "department" in result
    assert "skill_level" in result


def test_get_employee_not_found():
    result = get_employee("99999999")
    assert "error" in result


def test_search_employees_by_department():
    employees = pd.read_excel(os.path.join(DATA_DIR, "employees.xlsx"))
    dept = str(employees.iloc[0]["emp_practise"])
    results = search_employees(department=dept)
    assert len(results) >= 1
    assert all(r["department"] == dept for r in results)


def test_list_all_courses():
    courses = list_courses()
    assert len(courses) >= 5


def test_list_courses_filtered():
    courses = list_courses(level="Beginner")
    assert all(c["level"] == "Beginner" for c in courses)


def test_get_course_found():
    courses = pd.read_excel(os.path.join(DATA_DIR, "courses.xlsx"))
    first = courses.iloc[0]
    course_id = str(int(first["Course ID"]))
    course = get_course(course_id)
    assert course["course_id"] == course_id
    assert course["title"] == str(first["Course Full Name"]).strip()


def test_get_completions():
    completions_df = pd.read_excel(os.path.join(DATA_DIR, "completions.xlsx"))
    employee_id = str(int(completions_df[completions_df["Completion Status"] == "completed"].iloc[0]["Portal ID"]))
    completions = get_completions_by_employee(employee_id)
    assert len(completions) >= 1
    assert "employee_id" not in completions[0]  # merged output intentionally excludes employee_id
    assert "title" in completions[0]
    assert completions[0]["status"] == "completed"


def test_get_completions_empty():
    completions = get_completions_by_employee("99999999")
    assert completions == []
