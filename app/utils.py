import pandas as pd


def build_application_from_dict(d, expected_cols):
    df = pd.DataFrame([d])

    for c in df.select_dtypes(include=["object", "string"]).columns:
        df[c] = df[c].str.strip()

    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing Input Columns: {missing}")

    return df[expected_cols]


def format_inr(amount: float) -> str:
    """Format a number into the Indian numbering system (e.g., ₹14,08,228.23)."""
    is_negative = amount < 0
    amount = abs(amount)
    int_part, dec_part = f"{amount:.2f}".split(".")

    if len(int_part) > 3:
        last_three = int_part[-3:]
        remaining = int_part[:-3]
        groups = []
        while len(remaining) > 2:
            groups.append(remaining[-2:])
            remaining = remaining[:-2]
        if remaining:
            groups.append(remaining)
        formatted_int = ",".join(reversed(groups)) + "," + last_three
    else:
        formatted_int = int_part

    sign = "-" if is_negative else ""
    return f"{sign}₹{formatted_int}.{dec_part}"
