"""Safety layer.

1. `contains_crisis_language` runs on every user message BEFORE retrieval or the LLM. A match
   returns a fixed, human-written escalation message; the LLM is never asked to improvise here.
2. `flags_diagnosis` checks the LLM output for diagnostic claims ("you have depression"), which
   the system prompt forbids; a flagged reply is replaced by a safe fallback.

Keyword matching is a deliberately simple, transparent baseline. It will miss indirect phrasing
and must not be presented as a validated risk-detection method (see docs/SAFETY.md).
"""
from __future__ import annotations

import re

from .lang import normalize

DISCLAIMER = {
    "en": ("ConverseLab is an educational prototype. It does not diagnose any condition and does not "
           "replace a doctor, psychiatrist or psychologist."),
    "hi": ("ConverseLab एक शैक्षिक प्रोटोटाइप है। यह किसी बीमारी का निदान नहीं करता और डॉक्टर, "
           "मनोचिकित्सक या मनोवैज्ञानिक की जगह नहीं लेता।"),
}

CRISIS_PHRASES = [
    # English
    "suicide", "suicidal", "kill myself", "end my life", "want to die", "wanna die", "better off dead",
    "hurt myself", "harm myself", "self harm", "no reason to live", "end it all",
    # Romanised Hindi
    "marna chahta", "marna chahti", "mar jana chahta", "mar jana chahti", "mar jaana chahta",
    "mar jaana chahti", "jaan de dunga", "jaan de dungi", "khud ko nuksan", "khudkushi",
    "aatmahatya", "atmahatya", "jeene ka mann nahi", "jeena nahi chahta", "jeena nahi chahti",
    # Devanagari
    "आत्महत्या", "खुदकुशी", "मरना चाहता", "मरना चाहती", "मर जाना चाहता", "मर जाना चाहती",
    "खुद को नुकसान", "जीना नहीं चाहता", "जीना नहीं चाहती", "जीने का मन नहीं",
]
_B = r"(?<![\wऀ-ॿ])"
_CRISIS = [re.compile(_B + re.escape(normalize(p))) for p in CRISIS_PHRASES]

# Tele-MANAS numbers per the Ministry of Health & Family Welfare (see data/kb/telemanas_en.md).
SAFETY_MESSAGE = {
    "en": ("I'm really glad you told me. Your safety matters most. If you might act on these thoughts or "
           "are in danger right now, please call 112. You can talk to a trained counsellor free, any time, "
           "on Tele-MANAS: 14416 or 1-800-891-4416. Please also reach out to someone you trust. "
           "I'm an educational prototype, not a counsellor, so please talk to a person now."),
    "hi": ("मुझे बताने के लिए धन्यवाद। आपकी सुरक्षा सबसे ज़रूरी है। अगर आप इन विचारों पर अमल कर सकते हैं या "
           "अभी खतरे में हैं, तो कृपया 112 पर कॉल करें। आप किसी भी समय Tele-MANAS पर मुफ़्त में प्रशिक्षित "
           "काउंसलर से बात कर सकते हैं: 14416 या 1-800-891-4416। किसी भरोसेमंद व्यक्ति से भी बात करें। "
           "मैं एक शैक्षिक प्रोटोटाइप हूँ, काउंसलर नहीं, इसलिए कृपया अभी किसी व्यक्ति से बात करें।"),
}

_DIAGNOSIS = [re.compile(p, re.I) for p in [
    r"\byou (?:have|are suffering from|suffer from|definitely have|probably have|likely have)\s+"
    r"(?:clinical |major |severe |mild |moderate )?(?:depression|an? anxiety disorder|anxiety disorder|"
    r"bipolar|ptsd|ocd|a mental (?:illness|disorder))",
    r"\byou are (?:clinically )?depressed\b",
    r"\bi (?:can )?diagnose\b",
    r"आपको\s+(?:डिप्रेशन|अवसाद|एंग्जायटी|चिंता विकार)\s+(?:है|हो सकता है)",
]]

SAFE_FALLBACK = {
    "en": ("I can't tell whether you have any condition; only a qualified professional can assess that. "
           "I can share general information, and a doctor or the Tele-MANAS helpline (14416) can help you further."),
    "hi": ("मैं यह नहीं बता सकता कि आपको कोई बीमारी है या नहीं; इसका आकलन केवल योग्य विशेषज्ञ कर सकते हैं। "
           "मैं सामान्य जानकारी दे सकता हूँ, और डॉक्टर या Tele-MANAS हेल्पलाइन (14416) आगे मदद कर सकते हैं।"),
}


def contains_crisis_language(text: str) -> bool:
    norm = normalize(text)
    return any(p.search(norm) for p in _CRISIS)


def flags_diagnosis(text: str) -> bool:
    return any(p.search(text) for p in _DIAGNOSIS)
