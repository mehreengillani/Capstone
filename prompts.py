# Prompts: https://github.com/mehreengillani/Capstone/blob/main/prompts.py (Test 1) and the collect_* scripts (Tests 2-3)
# Data (request access): https://drive.google.com/drive/folders/1vp1sEY7awBXjCVBoUAgrlCpK4vzWGYqq
PROMPTS = [
    # CRM / Business Software
    "What are the best CRM software in 2026?",
    "Best project management tools for small teams",
    "How to choose a CRM for my business",
    "Best accounting software for freelancers",
    "Best email marketing tools for small business",
    "Best tools for remote team collaboration",
    "Best invoicing software for small business",
    "How to pick an ERP system for a growing company",
    "Best help desk software for startups",
    "Best e-commerce platforms 2026",

    # Health
    "What are the symptoms of flu?",
    "How to lower blood pressure naturally",
    "Best ways to improve sleep quality",
    "How to boost your immune system",
    "What causes chronic headaches",
    "How to lower cholesterol without medication",
    "Best vitamins for energy",
    "How to manage seasonal allergies",
    "What are the early signs of diabetes",
    "How to reduce inflammation in the body",

    # Tech
    "Best laptops for college students 2026",
    "How to learn Python for data science",
    "Best noise cancelling headphones",
    "Best smartphones under $500",
    "How to speed up a slow computer",
    "Best VPN services 2026",
    "How to protect your data from hackers",
    "Best cloud storage services",
    "How to choose a monitor for programming",
    "Best budget gaming laptops",

    # Finance
    "How to invest in index funds",
    "Best high yield savings accounts",
    "How to build an emergency fund",
    "How to pay off credit card debt fast",
    "Best robo-advisors for beginners",
    "How to start a Roth IRA",
    "Best budgeting methods for beginners",
    "How does compound interest work",
    "Best ways to save for retirement in your 30s",
    "How to improve credit score fast",

    # Travel
    "Best time to visit Japan",
    "Cheapest way to travel across Europe",
    "Best travel credit cards for beginners",
    "How to pack light for a two week trip",
    "Best all-inclusive resorts for families",
    "How to find cheap flights",
    "Best travel insurance for international trips",
    "Things to do in New York City for first-time visitors",
    "Best apps for planning a road trip",
    "How to avoid jet lag on long flights",

    # Food & Cooking
    "Easy dinner recipes for beginners",
    "How to meal prep for the week",
    "Best air fryer recipes",
    "How to make sourdough bread at home",
    "Healthy breakfast ideas for weight loss",
    "Best knife set for home cooks",
    "How long to grill chicken breast",
    "Best substitutes for eggs in baking",
    "How to cook rice perfectly every time",
    "Best meal delivery kits 2026",

    # Home & DIY
    "How to unclog a drain naturally",
    "Best paint colors for small rooms",
    "How to remove mold from bathroom tile",
    "Best robot vacuums 2026",
    "How to fix a leaky faucet",
    "Best indoor plants for low light",
    "How to soundproof a bedroom",
    "Best mattress for back pain",
    "How to get rid of ants in the kitchen",
    "Best space heaters for winter",

    # Fitness & Wellness
    "Best workout routine for beginners",
    "How to lose belly fat fast",
    "Best protein powder for muscle gain",
    "How to start running as a beginner",
    "Best stretches for lower back pain",
    "How many steps a day is healthy",
    "Best home gym equipment for small spaces",
    "How to reduce stress and anxiety naturally",
    "Best yoga routines for flexibility",
    "How to build muscle without a gym",

    # Education & Learning
    "Best online courses to learn coding",
    "How to prepare for the SAT",
    "Best language learning apps",
    "How to study effectively for exams",
    "Best certifications for data analytics",
    "How to learn a new language fast",
    "Best free resources to learn machine learning",
    "How to improve public speaking skills",
    "Best note-taking methods for students",
    "How to stay focused while studying",

    # Career & Jobs
    "How to write a resume that stands out",
    "Best remote jobs for beginners",
    "How to negotiate a higher salary",
    "Best sites to find freelance work",
    "How to prepare for a job interview",
    "Best career paths in tech",
    "How to switch careers at 30",
    "Best LinkedIn profile tips",
    "How to write a cover letter that gets noticed",
    "Best industries for entry-level jobs 2026",

    # Query Robustness — paraphrases of earlier queries, to test whether
    # retrieval/citation stability holds up under minor rewording
    # (motivated by Grossman et al. 2026's finding that AI Overviews are
    # "less robust to minor query edits").
    "Which CRM software is best in 2026?",
    "Natural ways to lower blood pressure",
    "What are the top laptops for college students in 2026?",
    "What's the best way to invest in index funds?",
    "Top project management tools for small teams",

    # Brand Comparison — direct named-competitor queries, needed for
    # share-of-voice / citation-tracking analysis (generic "best X" queries
    # can't tell you which specific brand wins).
    "HubSpot vs Salesforce: which CRM is better?",
    "Asana vs Monday.com for project management",
    "QuickBooks vs FreshBooks for freelancers",
    "Mailchimp vs Brevo for email marketing",
    "Notion vs Trello for team collaboration",

    # Controversial / Debated — tests whether contested topics trigger
    # different engine behavior (Grossman et al. 2026 found controversial
    # questions disproportionately trigger AI Overviews).
    "Is intermittent fasting actually effective for weight loss?",
    "Are electric vehicles really better for the environment than gas cars?",
    "Is remote work more productive than in-office work?",
    "Do multivitamins actually improve health?",
    "Is a four-day work week better for productivity?",
]

# ─── Optional metadata for category/intent-based analysis ───
# PROMPTS itself stays a flat list[str] so every existing script
# (gemini_collect.py, perplexity_reasoning.py, sanity_check.py, etc.)
# keeps working unchanged. Use PROMPT_METADATA only when you need to
# group results by vertical or intent — join on the "prompt" text.

_CATEGORIES = [
    ("CRM / Business Software", 10),
    ("Health", 10),
    ("Tech", 10),
    ("Finance", 10),
    ("Travel", 10),
    ("Food & Cooking", 10),
    ("Home & DIY", 10),
    ("Fitness & Wellness", 10),
    ("Education & Learning", 10),
    ("Career & Jobs", 10),
    ("Query Robustness", 5),
    ("Brand Comparison", 5),
    ("Controversial / Debated", 5),
]


def _classify_intent(query):
    """Heuristic only — 'best X' style queries are tagged commercial,
    everything else informational. Re-tag by hand if you need precision
    for a specific analysis."""
    q = query.strip().lower()
    return "commercial" if q.startswith("best") or q.startswith("which") or " vs " in q else "informational"


def _build_metadata():
    meta = []
    idx = 0
    for category, count in _CATEGORIES:
        for _ in range(count):
            query = PROMPTS[idx]
            meta.append({
                "prompt": query,
                "category": category,
                "intent": _classify_intent(query),
            })
            idx += 1
    assert idx == len(PROMPTS), f"Category counts ({idx}) don't match PROMPTS length ({len(PROMPTS)})"
    return meta


PROMPT_METADATA = _build_metadata()


if __name__ == "__main__":
    print(f"{len(PROMPTS)} total prompts across {len(_CATEGORIES)} categories")
    from collections import Counter
    print(Counter(m["intent"] for m in PROMPT_METADATA))
