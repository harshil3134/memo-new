"""Exact totals from remembered events (Phase 12), so the answering LLM never adds up numbers in its head.

Extraction stores every purchase and count as its own event in a fixed form ("I spent $3.41 on coffee",
"I walked 14,096 steps"). Here plain code reads the amounts back and recall() adds a "Totals" block:

    lines = totals(events, now)       # [] when no event has an amount or a step count
    - spending in the last 7 days (2025-06-01 to 2025-06-07): coffee $79.49 (13 purchases), lunch $68.79 (5), ...
    - steps per day: 2025-06-01 14,096; ...; average 7,324 per day over 7 days

goal_checks compares each goal with this week's numbers ("NOT met on average", "OVER budget by $10.88").
wants_totals(question) says whether a question is about money, counts or goals (only then is the block added).
"""

import re
from collections import defaultdict
from datetime import datetime, timedelta

MONEY = re.compile(r"\$\s?(\d[\d,]*(?:\.\d{1,2})?)")
STEPS = re.compile(r"(\d[\d,]*)\s+steps\b", re.IGNORECASE)
# Only real spending: "The proposed budget is $575,000" is not a purchase.
SPEND_WORDS = re.compile(r"\b(spent|spend|paid|pay|bought|buy|grabbed|got|ordered|cost|purchased)\b", re.IGNORECASE)
CATEGORIES = {  # word in the event -> category (first match wins, in this order)
    "coffee": "coffee", "latte": "coffee", "espresso": "coffee", "cappuccino": "coffee",
    "breakfast": "breakfast", "brunch": "breakfast", "lunch": "lunch", "dinner": "dinner",
    "groceries": "groceries", "grocery": "groceries", "supermarket": "groceries", "snack": "snacks",
}
FOOD = {"coffee", "breakfast", "lunch", "dinner", "groceries", "snacks"}
QUESTION_WORDS = re.compile(r"\b(spen[dt]|spending|cost|costs|budget|money|expenses?|paid|pay|price|total|"
                            r"how much|how many|steps?|walk(ed|ing)?|goal|average|\$)", re.IGNORECASE)
WINDOW_DAYS = 7


def wants_totals(question: str) -> bool:
    return bool(QUESTION_WORDS.search(question))


def _number(text: str) -> float:
    return float(text.replace(",", ""))


def spending(text: str) -> tuple[str, float] | None:
    """('coffee', 3.41) for "I spent $3.41 on coffee"; None if the event is not a purchase."""
    money = MONEY.search(text)
    if not money or not SPEND_WORDS.search(text):
        return None
    lowered = text.lower()
    category = next((c for word, c in CATEGORIES.items() if re.search(rf"\b{word}\b", lowered)), "other")
    return category, _number(money.group(1))


def step_count(text: str) -> int | None:
    m = STEPS.search(text)
    return int(_number(m.group(1))) if m else None


def _money(x: float) -> str:
    return f"${x:,.2f}"


def goal_checks(goals: list[str], by_cat: dict, per_day: dict) -> list[str]:
    """Each goal compared, in code, with this week's numbers: a step goal with the daily average, a spending goal
    with that category's total ("spend under $70 per week on lunch" vs lunch this week)."""
    lines = []
    for goal in goals:
        lowered = goal.lower()
        if "step" in lowered and per_day and (m := re.search(r"(\d[\d,]*)", goal)):
            target, avg = int(_number(m.group(1))), sum(per_day.values()) / len(per_day)
            reached = sum(1 for n in per_day.values() if n >= target)
            lines.append(f"goal \"{goal}\": this week's average is {avg:,.0f} steps per day vs the goal {target:,} "
                         f"-> {'MET' if avg >= target else 'NOT met'} on average (reached on {reached} of "
                         f"{len(per_day)} days)")
        elif (m := MONEY.search(goal)) and (cat := next((c for word, c in CATEGORIES.items()
                                                        if re.search(rf"\b{word}\b", lowered)), None)):
            limit, spent = _number(m.group(1)), by_cat.get(cat, 0.0)
            verdict = (f"OVER budget by {_money(spent - limit)}" if spent > limit
                       else f"within budget ({_money(limit - spent)} left)")
            lines.append(f"goal \"{goal}\": {cat} this week {_money(spent)} vs {_money(limit)} -> {verdict}")
    return lines


def totals(events: list[dict], now: datetime, goals: list[str] = ()) -> list[str]:
    """Lines for recall's Totals block, from events with 'text' and 'created'. [] when there is nothing to count.
    goals: the user's goal attributes ("walk 8,000 steps per day"), each checked against the numbers."""
    # Whole calendar days: the 7 days ending with today, all of today included (a question asked in the morning
    # still counts what happened later that day in a replay; in live chat nothing is later than now anyway).
    end = datetime.combine(now.date() + timedelta(days=1), datetime.min.time())
    start = end - timedelta(days=WINDOW_DAYS)
    window = [ev for ev in events if start <= ev["created"] < end]
    lines = []

    by_cat, count = defaultdict(float), defaultdict(int)
    today = defaultdict(float)
    for ev in window:
        if (s := spending(ev["text"])) is None:
            continue
        cat, amount = s
        by_cat[cat] += amount
        count[cat] += 1
        if ev["created"].date() == now.date():
            today[cat] += amount
    if by_cat:
        days = f"{start:%Y-%m-%d} to {now:%Y-%m-%d}"
        parts = [f"{cat} {_money(v)} ({count[cat]} purchase{'s' if count[cat] > 1 else ''})"
                 for cat, v in sorted(by_cat.items(), key=lambda kv: -kv[1])]
        food = sum(v for cat, v in by_cat.items() if cat in FOOD)
        lines.append(f"spending in the last {WINDOW_DAYS} days ({days}): " + ", ".join(parts))
        lines.append(f"food spending (coffee, meals, groceries, snacks) in the last {WINDOW_DAYS} days: {_money(food)}; "
                     f"all spending: {_money(sum(by_cat.values()))}")
        if today:
            lines.append(f"spending today ({now:%Y-%m-%d}): "
                         + ", ".join(f"{cat} {_money(v)}" for cat, v in sorted(today.items(), key=lambda kv: -kv[1])))

    per_day = {}
    for ev in sorted(window, key=lambda ev: ev["created"]):
        if (n := step_count(ev["text"])) is not None:
            per_day[ev["created"].date()] = n  # the last report of a day is the day's count
    if per_day:
        avg = sum(per_day.values()) / len(per_day)
        lines.append("steps per day: " + "; ".join(f"{d:%Y-%m-%d} {n:,}" for d, n in sorted(per_day.items())))
        lines.append(f"steps: average {avg:,.0f} per day over {len(per_day)} day{'s' if len(per_day) > 1 else ''}, "
                     f"total {sum(per_day.values()):,}")
    if by_cat or per_day:
        lines += goal_checks(list(goals), by_cat, per_day)
    return lines
