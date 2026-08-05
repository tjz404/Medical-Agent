"""Locale resolution and fixed user-facing text.

This module owns every string that must stay deterministic: crisis guidance,
output-guardrail notices, and human-validation messages. It must never import an
LLM client, so that crisis responses can be produced without any model call.

`locale` (which language to answer in) is deliberately independent from
`EmergencyContactsConfig.region` (which emergency numbers are correct). A
deployment in one region may still serve users in either language.
"""

DEFAULT_LOCALE = "en"
SUPPORTED_LOCALES = ("en", "zh")
LOCALE_COOKIE = "locale"


def normalize_locale(value):
    """Map an arbitrary locale-ish value onto a supported locale, or None."""
    if not isinstance(value, str):
        return None
    tag = value.strip().lower().replace("_", "-")
    if not tag:
        return None
    if tag in SUPPORTED_LOCALES:
        return tag
    primary = tag.split("-", 1)[0]
    if primary in SUPPORTED_LOCALES:
        return primary
    return None


def parse_accept_language(header):
    """Return the highest-quality supported locale in an Accept-Language header."""
    if not isinstance(header, str) or not header.strip():
        return None

    candidates = []
    for index, part in enumerate(header.split(",")):
        pieces = part.split(";")
        tag = pieces[0].strip()
        quality = 1.0
        for piece in pieces[1:]:
            key, _, raw = piece.partition("=")
            if key.strip().lower() == "q":
                try:
                    quality = float(raw.strip())
                except ValueError:
                    quality = 0.0
        if tag and quality > 0:
            # Sort by descending quality, then by the order the client listed them.
            candidates.append((-quality, index, tag))

    for _, _, tag in sorted(candidates):
        locale = normalize_locale(tag)
        if locale:
            return locale
    return None


def resolve_locale(cookie_value=None, accept_language=None):
    """Pick the response locale: explicit cookie first, then the browser, then English."""
    # An explicit user choice outranks the browser's preference list.
    return (
        normalize_locale(cookie_value)
        or parse_accept_language(accept_language)
        or DEFAULT_LOCALE
    )


# Fixed notices appended by the output guardrails. Keyed by locale so a response
# never mixes languages with the medical answer it is attached to.
GUARDRAIL_TEXT = {
    "en": {
        "human_review": (
            "Safety check: this answer needs human review. "
            "Do not rely on it alone for any medical decision."
        ),
        "disclaimer": (
            "Disclaimer: the content above is general health information only. "
            "It cannot replace a clinician's diagnosis, treatment, or individual advice."
        ),
        "issues": (
            "Safety check: {issues}. "
            "Consult a qualified healthcare professional about any specific treatment."
        ),
    },
    "zh": {
        "human_review": "安全检查提示：该回答需要人工复核，请勿仅依据此内容做出医疗决定。",
        "disclaimer": "需声明：以上内容仅供健康信息参考，不能替代医生的诊断、治疗或个体化建议。",
        "issues": "安全检查提示：{issues}。如涉及具体治疗，请咨询合格的医疗专业人员。",
    },
}


def guardrail_text(key, locale=DEFAULT_LOCALE, **kwargs):
    """Look up a guardrail notice, falling back to English for unknown locales."""
    table = GUARDRAIL_TEXT.get(locale) or GUARDRAIL_TEXT[DEFAULT_LOCALE]
    template = table.get(key) or GUARDRAIL_TEXT[DEFAULT_LOCALE][key]
    return template.format(**kwargs) if kwargs else template


# Messages shown around the human-validation step.
VALIDATION_TEXT = {
    "en": {
        "prompt": (
            "**Human Validation Required:**\n"
            "- If you're a healthcare professional: Please validate the output. "
            "Select **Yes** or **No**. If No, provide comments.\n"
            "- If you're a patient: Simply click Yes to confirm."
        ),
        "confirmed": "**Output confirmed by human validator:**",
        "no_comments": "The clinician did not provide specific comments.",
        "rejected": (
            "**A clinician has rejected the AI's assessment.**\n\n"
            "Comments from the clinician:\n\n{comments}\n\n"
            "If you still feel unwell, or your symptoms persist or worsen, please go to a "
            "hospital soon so a qualified clinician can assess your situation in person. "
            "Do not diagnose yourself or change your treatment based on the AI result alone."
        ),
    },
    "zh": {
        "prompt": (
            "**需要人工复核：**\n"
            "- 如果您是医疗专业人员：请复核上述内容，选择**是**或**否**。"
            "若选择否，请填写意见。\n"
            "- 如果您是患者：点击“是”即可确认。"
        ),
        "confirmed": "**已由人工复核确认的内容：**",
        "no_comments": "医生未提供具体意见。",
        "rejected": (
            "**医生驳回了 AI 的意见。**\n\n"
            "以下是来自医生的意见：\n\n{comments}\n\n"
            "如您仍有不适、症状持续或病情加重，建议尽快前往医院，"
            "由专业医生结合实际情况进一步评估。请勿仅依据 AI 结果自行诊断或调整治疗方案。"
        ),
    },
}


def validation_text(key, locale=DEFAULT_LOCALE, **kwargs):
    """Look up a human-validation message, falling back to English."""
    table = VALIDATION_TEXT.get(locale) or VALIDATION_TEXT[DEFAULT_LOCALE]
    template = table.get(key) or VALIDATION_TEXT[DEFAULT_LOCALE][key]
    return template.format(**kwargs) if kwargs else template


# Human-readable language names for prompting generative agents. Unlike the fixed
# text above, compliance here depends on the model, so it is a best effort.
LANGUAGE_NAMES = {
    "en": "English",
    "zh": "Chinese (Simplified)",
}


def language_name(locale=DEFAULT_LOCALE):
    """Return the language name to instruct a model with."""
    return LANGUAGE_NAMES.get(locale) or LANGUAGE_NAMES[DEFAULT_LOCALE]
