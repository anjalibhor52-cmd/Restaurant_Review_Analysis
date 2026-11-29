"""
Complaint themes: which part of the restaurant experience a review talks about.

Each theme has a list of keyword patterns. A review "mentions" a theme if any
pattern matches. This is simple, fast and easy to explain in a viva.
Edit the lists below to improve accuracy for your own data.

Patterns are regular expressions matched against lowercase text.
'deliver\\w*' matches deliver, delivered, delivery, ...
"""

import re

THEMES = {
    "Delivery": [
        r"deliver\w*", r"late", r"delay\w*", r"rider\w*", r"delivery boy",
        r"packag\w*", r"packed", r"spill\w*", r"leak\w*", r"arriv\w*",
        r"swiggy", r"zomato", r"missing", r"wrong order", r"never came",
        r"took \w+ (hour|hours|minutes|mins)",
    ],
    "Service": [
        r"servic\w*", r"staff", r"waiter\w*", r"waitress\w*", r"rude\w*",
        r"slow", r"wait\w*", r"attitude", r"manager", r"behavio\w*",
        r"ignor\w*", r"unprofessional", r"reservation\w*", r"server\w*",
        r"impolite", r"courteous", r"hospitality", r"friendly",
    ],
    "Food quality": [
        r"tast\w*", r"bland", r"stale", r"cold", r"oily", r"salty",
        r"spicy", r"undercook\w*", r"overcook\w*", r"raw", r"burnt",
        r"quality", r"fresh\w*", r"flavou?r\w*", r"portion\w*",
        r"quantity", r"hair", r"soggy", r"delicious", r"yummy", r"tasty",
    ],
    "Price": [
        r"pric\w*", r"expensive", r"overpriced", r"cost\w*", r"pricey",
        r"value for money", r"money", r"bill\w*", r"charg\w*", r"worth",
        r"cheap\w*", r"affordable",
    ],
    "Cleanliness": [
        r"dirty", r"clean\w*", r"hygien\w*", r"unhygienic", r"cockroach\w*",
        r"insect\w*", r"flies", r"washroom\w*", r"toilet\w*", r"filthy",
        r"dust\w*", r"smell\w*", r"stink\w*",
    ],
    "Ambience": [
        r"ambien\w*", r"noisy", r"noise", r"music", r"crowd\w*",
        r"seating", r"decor\w*", r"atmosphere", r"parking", r"interior\w*",
        r"lighting", r"vibe\w*", r"cramped",
    ],
}

_COMPILED = {
    name: re.compile(r"\b(?:" + "|".join(patterns) + r")\b", re.IGNORECASE)
    for name, patterns in THEMES.items()
}

THEME_NAMES = list(THEMES.keys())


def find_themes(text):
    """Return the list of theme names a review mentions."""
    if not text:
        return []
    text = str(text)
    return [name for name, regex in _COMPILED.items() if regex.search(text)]


# Advice shown in the report's "What to fix first" section.
RECOMMENDATIONS = {
    "Delivery": (
        "Speed up delivery",
        "{pct}% of negative reviews mention delivery: late orders, missing items or poor packaging. "
        "Review delivery partner timing at peak hours and use sealed, insulated packaging.",
    ),
    "Service": (
        "Improve front-of-house service",
        "{pct}% of negative reviews mention staff or waiting. "
        "Consider staff training, more staff at busy times and a clear table wait-time system.",
    ),
    "Food quality": (
        "Check consistency of key dishes",
        "{pct}% of negative reviews mention taste, temperature or portions. "
        "Review recipes, cooking times and portion checks for your most-ordered items.",
    ),
    "Price": (
        "Review pricing and value",
        "{pct}% of negative reviews mention price or value. "
        "Compare prices with nearby competitors and consider combo meals or portion changes.",
    ),
    "Cleanliness": (
        "Raise hygiene standards",
        "{pct}% of negative reviews mention cleanliness. "
        "Set a visible cleaning schedule for tables, washrooms and the kitchen.",
    ),
    "Ambience": (
        "Improve the dining space",
        "{pct}% of negative reviews mention the atmosphere. "
        "Look at noise, seating comfort, lighting and crowding at peak hours.",
    ),
}
