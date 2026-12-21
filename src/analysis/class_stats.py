"""Class-level statistics for a list of 0 to 20 grades.

These are display helpers for the dashboard: where one student sits in the
class, and what the class looks like as a whole. Nothing here trains or
predicts; the model files stay untouched.
"""

import math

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


GRADE_BANDS = ("Fail", "Pass", "Good", "Excellent")


def band_for_grade(grade):
    """Return the band name for one checked grade.

    The lines are the same ones `grade_band` in src/models/prediction.py
    describes: below 10 is Fail, 10 to under 14 is Pass, 14 to under 17 is
    Good, and 17 or more is Excellent.
    """
    value = _as_grade(grade)
    if value < PASS_GRADE:
        return "Fail"
    if value < GOOD_GRADE:
        return "Pass"
    if value < EXCELLENT_GRADE:
        return "Good"
    return "Excellent"


NEXT_BAND = {"Fail": "Pass", "Pass": "Good", "Good": "Excellent"}


def points_to_next_band(grade):
    """How far one grade is from the next band up.

    The dashboard can tell a student "2.0 more points for Good" instead of only
    naming the band they are in. Returns the band, the band above it and the
    points needed, rounded to one decimal place. Excellent is the top band, so
    it has no next band and needs nothing: `next_band` is None and
    `points_needed` is 0.0.
    """
    value = _as_grade(grade)
    band = band_for_grade(value)
    next_band = NEXT_BAND.get(band)
    if next_band is None:
        return {"band": band, "next_band": None, "points_needed": 0.0}
    lines = {"Pass": PASS_GRADE, "Good": GOOD_GRADE, "Excellent": EXCELLENT_GRADE}
    needed = max(0.0, lines[next_band] - value)
    return {
        "band": band,
        "next_band": next_band,
        "points_needed": round(needed, 1),
    }


def grade_distribution(grades):
    """Count and share of each grade band across the class.

    Returns {"counts": {...}, "shares": {...}} keyed by GRADE_BANDS. A band
    nobody is in still appears, with 0 and 0.0, so a table built from this
    keeps the same four rows for every class. Shares are percentages rounded
    to one decimal place.
    """
    values = _as_grades(grades)
    counts = {band: 0 for band in GRADE_BANDS}
    for value in values:
        counts[band_for_grade(value)] += 1
    total = len(values)
    shares = {band: round(100.0 * counts[band] / total, 1) for band in GRADE_BANDS}
    return {"counts": counts, "shares": shares}


def at_risk_grades(grades, pass_mark=PASS_GRADE):
    """Return the grades below the pass mark, lowest first.

    This is the "who needs help" list for the dashboard: the same pass line
    `class_summary` and `band_for_grade` use, unless a different mark is
    passed in. A class where nobody is below the line gives an empty list.
    """
    values = _as_grades(grades)
    mark = _as_grade(pass_mark)
    return sorted(value for value in values if value < mark)


def grade_spread(grades):
    """How wide the class is: the range and the sample standard deviation.

    The range is the highest grade minus the lowest. The standard deviation
    uses n-1 in the divisor, so it says how far a typical student sits from
    the class mean; one grade on its own has a spread of 0.0 rather than an
    error, because there is nothing to compare it with. Both numbers are
    rounded to two decimal places.
    """
    values = _as_grades(grades)
    count = len(values)
    mean = sum(values) / count
    if count == 1:
        deviation = 0.0
    else:
        variance = sum((value - mean) ** 2 for value in values) / (count - 1)
        deviation = variance ** 0.5
    return {
        "range": round(max(values) - min(values), 2),
        "stdev": round(deviation, 2),
    }


def pass_rate(grades, pass_mark=PASS_GRADE):
    """Share of the class at or above the pass mark, as a percentage.

    The headline number for a class: 30 of 40 students at 10 or more is 75.0.
    The pass line is the same one `class_summary` and `at_risk_grades` use,
    unless a different mark is passed in. The result is rounded to one decimal
    place, so two runs on the same class always print the same number.
    """
    values = _as_grades(grades)
    mark = _as_grade(pass_mark)
    passed = sum(1 for value in values if value >= mark)
    return round(passed * 100.0 / len(values), 1)


def students_needed_for_target(grades, target_percent):
    """How many more students must pass to reach a target pass rate.

    A teacher asking "what does 80% take?" gets a countable answer instead of
    a guess. The current pass rate and the target are both percentages rounded
    to one decimal place. `passes_needed` is how many students in total must be
    at or above the pass mark for that target, and `students_needed` is how
    many more than now, which is zero once the target is met.
    """
    values = _as_grades(grades)
    try:
        target = float(target_percent)
    except (TypeError, ValueError):
        raise ValueError(
            f"Target must be a number, got {target_percent!r}.") from None
    if not 0.0 <= target <= 100.0:
        raise ValueError("Target must be between 0 and 100 percent.")

    count = len(values)
    mark = PASS_GRADE
    passed = sum(1 for value in values if value >= mark)
    current = round(passed * 100.0 / count, 1)

    needed_passes = min(count, math.ceil(target * count / 100.0 - 1e-9))
    return {
        "pass_rate": current,
        "target": round(target, 1),
        "passes_needed": needed_passes,
        "students_needed": max(0, needed_passes - passed),
    }
