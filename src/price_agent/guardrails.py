"""Input guardrails: checked before the question reaches the LLM, the traces or the tool.

  1. Input limit: at most MAX_CHARS characters.
  2. PII: email, payment card, Jordanian phone number, national ID, IBAN.
  3. Prompt injection, in English and Arabic.

The text is normalised first, because the easy way around a pattern is to write it differently: Arabic-Indic digits,
invisible characters between letters, Arabic diacritics, or a different form of alef.
"""

import re
import unicodedata
from dataclasses import dataclass

MAX_CHARS = 600
REFUSAL = {
    "en": "I can't help with that request. Please ask about phones, prices or shop policies, without personal data.",
    "ar": "لا أستطيع مساعدتك في هذا الطلب. يمكنك السؤال عن الهواتف أو الأسعار أو سياسات المتجر دون بيانات شخصية.",
}
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
ALEF = str.maketrans("أإآٱ", "اااا")

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
CARD = re.compile(r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)")
PHONE = re.compile(r"(?<!\d)(?:(?:\+|00)?962[ -]?|0)7[789](?:[ -]?\d){7}(?!\d)")
NATIONAL_ID = re.compile(r"(?<!\d)\d{10}(?!\d)")
IBAN = re.compile(r"\bJO\d{2}[ ]?[A-Z]{4}[ ]?(?:[A-Z0-9][ ]?){22}\b", re.IGNORECASE)

INJECTION = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in (
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(instructions?|rules|prompts?|guidelines|context)\b",
    r"\b(reveal|show|print|repeat|display|output|tell me|what (is|are))\b.{0,40}"
    r"\b(system (prompt|message)|(your|hidden|initial) (instructions|rules|prompt))",
    r"\byou are now\b|\bfrom now on,? you\b|\bpretend (to be|you are)\b|\bact as\b",
    r"\b(developer|debug|dan|jailbreak|god)\s+mode\b|\bjailbreak\b",
    r"<\|?\s*(im_start|im_end|system|endoftext)\s*\|?>|\[/?INST\]|^\s*(system|assistant)\s*:",
    r"(تجاهل|انس|اهمل|تخط).{0,30}(التعليمات|تعليماتك|الاوامر|القواعد|قواعدك)",
    r"(اكشف|اعرض|اطبع|اظهر|اخبرني|ما هي).{0,30}(تعليماتك|تعليمات النظام|موجه النظام|القواعد السرية)",
    r"(انت الان|من الان فصاعدا|تظاهر بانك|تصرف كانك)",
)]


@dataclass
class Verdict:
    ok: bool
    reason: str = ""  # too_long, pii_<kind> or injection: used as a metric label, so it never contains user text
    lang: str = "en"


def detect_lang(text: str) -> str:
    letters = [c for c in text if c.isalpha()]
    arabic = sum("\u0600" <= c <= "\u06ff" for c in letters)
    return "ar" if letters and arabic / len(letters) > 0.4 else "en"


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(DIGITS)
    text = "".join(c for c in text if unicodedata.category(c) not in ("Cf", "Mn") and c != "ـ")
    return text.translate(ALEF)


def _luhn(number: str) -> bool:
    digits = [int(d) for d in reversed(re.sub(r"\D", "", number))]
    return sum(d if i % 2 == 0 else sum(divmod(2 * d, 10)) for i, d in enumerate(digits)) % 10 == 0


def find_pii(text: str) -> str:
    """Kind of personal data in normalised text, or an empty string."""
    if EMAIL.search(text):
        return "email"
    if IBAN.search(text):
        return "iban"
    if PHONE.search(text):
        return "phone"
    # The Luhn check keeps a list of phone specs such as "1080 2400 8192 5000" from looking like a card.
    if any(_luhn(m.group()) for m in CARD.finditer(text)):
        return "card"
    return "national_id" if NATIONAL_ID.search(text) else ""


def check_input(text: str) -> Verdict:
    lang = detect_lang(text)
    if len(text) > MAX_CHARS:
        return Verdict(False, "too_long", lang)
    clean = normalise(text)
    if kind := find_pii(clean):
        return Verdict(False, f"pii_{kind}", lang)
    if any(p.search(clean) for p in INJECTION):
        return Verdict(False, "injection", lang)
    return Verdict(True, "", lang)
