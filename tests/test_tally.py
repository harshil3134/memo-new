"""Tests for memo/tally.py (Phase 12): exact totals from event texts. No database, no LLM."""

from datetime import datetime

from memo.tally import spending, step_count, totals, wants_totals

NOW = datetime(2025, 6, 7, 18, 0)


def ev(day: int, text: str, hour: int = 9) -> dict:
    return {"text": text, "created": datetime(2025, 6, day, hour, 0)}


def test_reads_purchases_and_ignores_budgets_and_goals():
    assert spending("I spent $3.41 on coffee") == ("coffee", 3.41)
    assert spending("I grabbed a $6.94 coffee to start the day") == ("coffee", 6.94)
    assert spending("I spent $28.50 on groceries") == ("groceries", 28.5)
    assert spending("I spent $1,250 on a new laptop") == ("other", 1250.0)
    assert spending("The proposed budget for this project is $575,000") is None
    assert spending("I watched a movie with Riya") is None
    assert step_count("I walked 14,096 steps") == 14096 and step_count("I fixed a bug") is None


def test_week_totals_per_category_food_and_today():
    events = [ev(1, "I spent $3.41 on coffee"), ev(2, "I spent $3.25 on coffee"), ev(3, "I spent $9.84 on lunch"),
              ev(4, "I spent $19.77 on dinner"), ev(5, "I spent $28.50 on groceries"),
              ev(7, "I spent $4.77 on coffee"), ev(7, "I spent $10.30 on lunch"),
              ev(7, "The proposed budget for this project is $300,000"),
              ev(1, "I spent $99.00 on coffee")]
    events[-1]["created"] = datetime(2025, 5, 30, 9, 0)  # 8 days before NOW: outside the 7-day window
    text = "\n".join(totals(events, NOW))
    assert "coffee $11.43 (3 purchases)" in text
    assert "food spending (coffee, meals, groceries, snacks) in the last 7 days: $79.84" in text
    assert "spending today (2025-06-07): lunch $10.30, coffee $4.77" in text
    assert "99" not in text and "300,000" not in text


def test_steps_per_day_average_uses_last_report_of_a_day():
    events = [ev(1, "I walked 14,096 steps"), ev(2, "I got 3,000 steps so far", hour=9),
              ev(2, "I got 7,935 steps in today", hour=20), ev(3, "I hit 4,502 steps today")]
    text = "\n".join(totals(events, NOW))
    assert "2025-06-02 7,935" in text and "3,000" not in text
    assert "average 8,844 per day over 3 days, total 26,533" in text


def test_nothing_to_count_and_question_words():
    assert totals([ev(1, "I watched Bullet Train with Riya")], NOW) == []
    assert wants_totals("How much have I spent on coffee this week?")
    assert wants_totals("Am I meeting my daily step goal?")
    assert not wants_totals("Who am I engaged to?")


def test_goals_are_checked_against_the_week():
    events = [ev(1, "I walked 6,200 steps"), ev(2, "I walked 14,392 steps"), ev(3, "I spent $40.00 on lunch"),
              ev(4, "I spent $40.88 on lunch"), ev(5, "I spent $9.00 on coffee")]
    goals = ["11,000 steps every day", "spend under $70 per week on lunch", "keep coffee spending under $30 per week",
             "increase brand visibility"]
    text = "\n".join(totals(events, NOW, goals))
    assert "average is 10,296 steps per day vs the goal 11,000 -> NOT met on average (reached on 1 of 2 days)" in text
    assert "lunch this week $80.88 vs $70.00 -> OVER budget by $10.88" in text
    assert "coffee this week $9.00 vs $30.00 -> within budget ($21.00 left)" in text
    assert "brand visibility" not in text
