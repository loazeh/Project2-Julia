"""The agent's tool: predict_price_tier, which calls the Part 1 model service over HTTP.

The model needs 20 specs, but nobody types 20 specs into a chat. The LLM may pass the seven that people know; the
rest are filled with the training medians and reported back as assumptions.
"""

import re

import httpx

from . import settings
from .guardrails import normalise

# Medians of data/train.csv (tests/agent/test_tool.py checks them against the file).
MEDIANS = {
    "battery_power": 1226, "blue": 0, "clock_speed": 1.5, "dual_sim": 1, "fc": 3, "four_g": 1, "int_memory": 32,
    "m_dep": 0.5, "mobile_wt": 141, "n_cores": 4, "pc": 10, "px_height": 564, "px_width": 1247, "ram": 2146,
    "sc_h": 12, "sc_w": 5, "talk_time": 11, "three_g": 1, "touch_screen": 1, "wifi": 1,
}
# Tool argument -> (model feature, largest value in the training data, description for the LLM)
ARGUMENTS = {
    "ram_mb": ("ram", 3998, "RAM in MB (1 GB = 1024 MB)"),
    "battery_mah": ("battery_power", 1998, "battery capacity in mAh"),
    "px_height": ("px_height", 1960, "screen resolution height in pixels"),
    "px_width": ("px_width", 1998, "screen resolution width in pixels"),
    "storage_gb": ("int_memory", 64, "internal storage in GB"),
    "cores": ("n_cores", 8, "number of processor cores"),
    "camera_mp": ("pc", 20, "main camera megapixels"),
}
LABELS_AR = {
    "low cost": "منخفضة التكلفة", "medium cost": "متوسطة التكلفة",
    "high cost": "مرتفعة التكلفة", "very high cost": "مرتفعة التكلفة جداً",
}
http = httpx.Client(timeout=10)  # shared, because creating a client takes longer than a prediction
REVIEW_BELOW = 0.60  # knowledge/05_review_policy.md

SCHEMA = {
    "type": "function",
    "function": {
        "name": "predict_price_tier",
        "description": "Predict the price tier of one phone from its hardware specs, with our own ML model. "
                       "Pass every spec that the user wrote. Only RAM is required, so never ask for the others.",
        "parameters": {
            "type": "object",
            "properties": {name: {"type": "number", "description": d} for name, (_, _, d) in ARGUMENTS.items()},
            "required": ["ram_mb"],
        },
    },
}


MENTIONS_RAM = re.compile(r"\bram\b|\d\s*(gb|mb|gigabytes?|megabytes?)\b|رام|ذاكر|جيجا|غيغا|ميجا|ميغا", re.IGNORECASE)


def can_answer(question: str) -> bool:
    """RAM is required, so a question without a number or without a word for memory can only end in a rejection."""
    text = normalise(question)
    return any(c.isdigit() for c in text) and MENTIONS_RAM.search(text) is not None


class ToolInputError(ValueError):
    """The arguments cannot be used. The message is written for the LLM, which passes it on to the user."""


def ground_arguments(arguments: dict, question: str) -> dict:
    """Keep only the values that the user really wrote: small LLMs like to invent the missing specs.

    RAM written in GB is converted with 1 GB = 1024 MB, whether the LLM passed 3, 3000 or 3072 for "3 GB".
    """
    written = {float(n) for n in re.findall(r"\d+(?:\.\d+)?", normalise(question).replace(",", ""))}
    kept = {}
    for name, value in arguments.items():
        if name not in ARGUMENTS or isinstance(value, bool) or not isinstance(value, (int, float, str)):
            continue
        try:
            value = float(value)
        except ValueError:
            continue
        if name == "ram_mb" and (value <= 64 or value not in written):
            in_gb = next((gb for gb in (value, value / 1024, value / 1000) if 0 < gb <= 64 and gb in written), None)
            if in_gb:
                kept[name] = in_gb * 1024
        elif value in written:
            kept[name] = value
    return kept


def predict_price_tier(arguments: dict, question: str) -> dict:
    """Validate the arguments, call POST /predict, and return a small result that the LLM can explain."""
    known = ground_arguments(arguments, question)
    if "ram_mb" not in known:
        raise ToolInputError("The user did not give the RAM size. Ask for it; do not guess a price tier.")
    features = {**MEDIANS, **{ARGUMENTS[name][0]: int(value) for name, value in known.items()}}
    imputed = sorted(set(MEDIANS) - {ARGUMENTS[name][0] for name in known})
    response = http.post(settings.price_api_url() + "/predict", json=features,
                         headers={"X-Imputed-Features": ",".join(imputed)})
    response.raise_for_status()
    prediction = response.json()
    confidence = max(prediction["probabilities"].values())
    return {
        "price_tier": prediction["label"],
        "price_tier_ar": LABELS_AR[prediction["label"]],
        "confidence": round(confidence, 2),
        "needs_analyst_review": confidence < REVIEW_BELOW,
        "specs_used": known,
        "specs_assumed_average": len(imputed),
        "outside_training_range": [name for name, value in known.items() if value > ARGUMENTS[name][1]],
    }
