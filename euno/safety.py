CRISIS_WORDS = [
    "kill myself", "end my life", "suicide", "suicidal", "want to die",
    "wanna die", "self harm", "self-harm", "hurt myself", "cut myself",
    "don't want to live", "dont want to live", "better off dead",
]

CRISIS_MESSAGE = (
    "It sounds like you might be going through something really heavy, and I'm glad you "
    "said it out loud. I'm an AI and I can't be the support you deserve right now. "
    "If you're in immediate danger, please call your local emergency number. You can also "
    "find a crisis line for your country at findahelpline.com, or reach out to someone "
    "you trust right now."
)


def check_crisis(text):
    lowered = text.lower()
    for word in CRISIS_WORDS:
        if word in lowered:
            return True
    return False