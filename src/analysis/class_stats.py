"""Class-level statistics for a list of 0 to 20 grades.

These are display helpers for the dashboard: where one student sits in the
class, and what the class looks like as a whole. Nothing here trains or
predicts; the model files stay untouched.
"""

MIN_GRADE = 0.0
MAX_GRADE = 20.0
PASS_GRADE = 10.0
GOOD_GRADE = 14.0
EXCELLENT_GRADE = 17.0


def _as_grade(value):
    """Return the grade as a float, or raise ValueError with a clear reason."""
    try:
        grade = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Grade must be a number, got {value!r}.") from None
    if grade != grade or grade in (float("inf"), float("-inf")):
        raise ValueError(f"Grade must be a finite number, got {value!r}.")
    if not MIN_GRADE <= grade <= MAX_GRADE:
        raise ValueError("Grade must be between 0 and 20.")
    return grade


def _as_grades(grades):
    """Return a non-empty list of checked grades."""
    values = [_as_grade(grade) for grade in grades]
    if not values:
        raise ValueError("Give at least one grade.")
    return values


def percentile_rank(grades, grade):
    """Share of the class at or below this grade, as a percentage 0 to 100.

    Ties count as at or below, so a grade everyone shares sits at 100. The
    result is rounded to one decimal place.
    """
    values = _as_grades(grades)
    target = _as_grade(grade)
    at_or_below = sum(1 for value in values if value <= target)
    return round(100.0 * at_or_below / len(values), 1)


def class_summary(grades):
    """Count, mean, median, highest, lowest and pass rate for the class."""
    values = sorted(_as_grades(grades))
    count = len(values)
    middle = count // 2
    if count % 2:
        median = values[middle]
    else:
        median = (values[middle - 1] + values[middle]) / 2
    passed = sum(1 for value in values if value >= PASS_GRADE)
    return {
        "count": count,
        "mean": round(sum(values) / count, 2),
        "median": round(median, 2),
        "highest": max(values),
        "lowest": min(values),
        "pass_rate": round(100.0 * passed / count, 1),
    }
