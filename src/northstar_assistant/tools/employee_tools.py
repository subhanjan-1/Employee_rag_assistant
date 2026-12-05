from datetime import date, datetime
from decimal import Decimal

from langchain_core.tools import tool


@tool
def get_current_date() -> str:
    """Get today's date.

    Use this tool when the user's question requires knowing
    the current date.
    """
    return date.today().isoformat()


@tool
def calculate_days(start_date: str, end_date: str) -> int:
    """Calculate the number of days between two dates.

    Dates must be provided in YYYY-MM-DD format.
    """
    start = datetime.strptime(start_date, "%Y-%m-%d").date()
    end = datetime.strptime(end_date, "%Y-%m-%d").date()

    return (end - start).days


@tool
def calculate_expense_total(amounts: list[float]) -> str:
    """Calculate the total of multiple expense amounts.

    Use this for deterministic expense calculations.
    """

    total = sum(Decimal(str(amount)) for amount in amounts)

    return str(total)


TOOLS = [
    get_current_date,
    calculate_days,
    calculate_expense_total,
]