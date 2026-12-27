"""Patient-reported symptom catalogue and conservative triage metadata.

The catalogue is intentionally written in patient language.  It is a
prototype decision-support input, not a diagnosis list or a clinically
validated triage guideline.  Only the small legacy set marked as urgent or
moderate changes the existing rule-based acuity calculation; new catalogue
items default to a low-risk weight until explicitly reviewed.
"""

from dataclasses import dataclass
import re


CATEGORY_SYMPTOMS = {
    "Heart & Circulation": [
        "chest pain", "palpitations", "racing heartbeat", "irregular heartbeat",
        "slow heartbeat", "fainting", "ankle swelling", "leg swelling",
        "cold hands or feet", "dizziness on standing", "chest pressure",
        "cold sweats", "clammy skin", "exercise intolerance", "leg cramps",
        "swollen feet",
    ],
    "Breathing & Lungs": [
        "shortness of breath", "moderate breathing difficulty", "cough", "wheezing",
        "chest tightness", "rapid breathing", "noisy breathing", "breathing pauses",
        "coughing blood", "blue lips", "breathless on exertion", "cough with phlegm",
        "dry cough", "cough at night", "whistling breath", "night breathing trouble",
    ],
    "Brain & Nerves": [
        "headache", "mild headache", "severe headache", "migraine", "dizziness", "seizures",
        "stroke symptoms", "unconscious", "numbness", "weakness", "confusion",
        "tingling", "pins and needles", "balance problems", "memory problems",
        "speech difficulty", "tremor", "loss of coordination", "spinning sensation",
    ],
    "Eyes & Vision": [
        "blurred vision", "double vision", "eye pain", "red eye", "itchy eyes",
        "watery eyes", "light sensitivity", "vision loss", "floaters", "eye discharge",
        "loss of peripheral vision", "eye swelling", "eyelid twitching", "dry eyes",
        "crusty eyelids", "trouble focusing", "seeing halos", "flashing lights",
    ],
    "Ear, Nose & Throat": [
        "sore throat", "ear pain", "ringing in ears", "hearing loss", "blocked nose",
        "runny nose", "sinus pressure", "sneezing", "hoarse voice", "painful swallowing",
        "facial pain", "nosebleed", "loss of smell", "loss of taste", "postnasal drip",
        "swollen tonsils", "mouth sores", "tooth pain", "snoring",
    ],
    "Stomach & Digestion": [
        "abdominal pain", "vomiting", "nausea", "diarrhea", "constipation", "heartburn",
        "bloating", "excessive gas", "loss of appetite", "black or bloody stool",
        "indigestion", "stomach cramps", "vomiting blood", "rectal bleeding",
        "mucus in stool", "urgent bowel movements", "painful bowel movements",
        "food intolerance symptoms",
    ],
    "Bones, Joints & Muscles": [
        "body pain", "back pain", "neck pain", "joint pain", "muscle ache", "limb pain",
        "shoulder pain", "knee pain", "hip pain", "muscle stiffness",
        "wrist pain", "ankle pain", "foot pain", "hand pain",
        "elbow pain", "muscle cramps", "joint stiffness", "difficulty walking",
    ],
    "Skin & Hair": [
        "rash", "itching skin", "hives", "dry skin", "skin redness", "skin swelling",
        "skin blister", "hair loss", "nail changes", "skin wound",
        "acne", "skin peeling", "skin warmth", "skin discoloration", "mole change",
        "scaly skin", "skin ulcer", "sunburn",
    ],
    "Urinary & Kidney": [
        "painful urination", "frequent urination", "blood in urine", "urine leakage",
        "difficulty urinating", "reduced urine", "flank pain", "pelvic pain",
        "nighttime urination", "cloudy urine",
        "urinary urgency", "bad smelling urine", "foamy urine", "bedwetting",
        "urinary retention", "weak urine stream", "kidney area pain", "genital swelling",
    ],
    "Blood & General": [
        "high fever", "mild fever", "fever", "cold", "fatigue", "chills", "night sweats",
        "severe bleeding", "easy bruising", "pale skin", "swollen glands",
        "unplanned weight loss", "unplanned weight gain", "poor wound healing",
        "generalized itching", "feeling faint", "hot flashes", "general weakness",
    ],
    "Hormonal & Metabolic": [
        "increased thirst", "increased hunger", "heat intolerance", "cold intolerance",
        "excessive sweating", "hand tremor", "unplanned weight change", "low energy",
        "increased urination", "hair thinning",
        "neck swelling", "low blood sugar feelings", "high blood sugar feelings",
        "skin darkening", "growth changes", "breast enlargement",
        "irregular body temperature", "slow growth",
    ],
    "Mental Health": [
        "anxiety", "panic feelings", "low mood", "sadness", "irritability", "high stress",
        "sleep problems", "nightmares", "poor concentration", "feeling unsafe",
        "hopelessness", "mood swings", "racing thoughts", "intrusive thoughts",
        "social withdrawal", "loss of interest", "restlessness",
        "self harm thoughts",
    ],
    "Injuries & Trauma": [
        "fall", "cut or scrape", "burn", "sprain", "possible fracture", "head injury",
        "neck injury", "back injury", "road accident injury", "animal bite",
        "bruising after injury", "swelling after injury", "bleeding wound",
        "concussion symptoms", "burn blister", "dislocated joint",
        "crush injury", "puncture wound",
    ],
    "Women's Health": [
        "menstrual cramps", "heavy menstrual bleeding", "missed period", "unexpected vaginal bleeding",
        "vaginal discharge", "breast lump", "breast pain", "pregnancy nausea",
        "pregnancy bleeding", "postpartum pain",
        "pelvic pressure", "breast discharge", "nipple changes", "vaginal itching",
        "painful intercourse", "labor contractions", "reduced fetal movement",
        "pregnancy urinary symptoms",
    ],
    "Children's Health": [
        "poor feeding", "child fever", "child cough", "child vomiting", "child diarrhea",
        "child rash", "child breathing difficulty", "child sleepiness", "unusual crying",
        "developmental concern",
        "child sore throat", "child ear pain", "child runny nose",
        "child wheezing", "child abdominal pain", "child headache", "child seizure like activity",
        "child dehydration",
    ],
    "Other": [
        "general discomfort", "feeling unwell", "dehydration signs", "unexplained pain",
        "unusual swelling", "unusual discharge", "appetite change", "sleepiness",
        "symptom not listed", "other concern",
        "bad breath", "change in voice", "face swelling", "unexplained bruising",
        "reduced activity", "new lump", "symptom worsening", "taste change",
    ],
}


ALIASES = {
    "stomach ache": "abdominal pain",
    "belly pain": "abdominal pain",
    "tummy pain": "abdominal pain",
    "throwing up": "vomiting",
    "being sick": "vomiting",
    "breathlessness": "shortness of breath",
    "breathless": "shortness of breath",
    "trouble breathing": "shortness of breath",
    "cannot breathe": "shortness of breath",
    "gas": "excessive gas",
    "flatulence": "excessive gas",
    "body ache": "body pain",
    "body aches": "body pain",
    "generalized body pain": "body pain",
    "generalized body pain": "body pain",
    "dizzy": "dizziness",
    "faint": "fainting",
    "head pain": "headache",
    "blurry vision": "blurred vision",
    "blurred eyesight": "blurred vision",
    "high temperature": "high fever",
    "heart racing": "racing heartbeat",
    "passed out": "fainting",
    "fits": "seizures",
    "pins and needles": "pins and needles",
    "ringing in ear": "ringing in ears",
    "ringing in the ear": "ringing in ears",
    "tinnitus": "ringing in ears",
    "itchy skin": "itching skin",
    "pee pain": "painful urination",
    "worry": "anxiety",
}


LEGACY_CRITICAL = {
    "chest pain", "shortness of breath", "unconscious",
    "severe bleeding", "seizures", "stroke symptoms",
}
LEGACY_MODERATE = {
    "high fever", "vomiting", "severe headache", "abdominal pain",
    "dizziness", "palpitations", "moderate breathing difficulty",
}

_CATEGORY_DEPARTMENT = {
    "Heart & Circulation": "Cardiology",
    "Breathing & Lungs": "Pulmonology",
    "Brain & Nerves": "Neurology",
    "Eyes & Vision": "Ophthalmology",
    "Ear, Nose & Throat": "ENT",
    "Stomach & Digestion": "Gastroenterology",
    "Bones, Joints & Muscles": "Orthopedics",
    "Skin & Hair": "Dermatology",
    "Urinary & Kidney": "Urology",
    "Blood & General": "General Medicine",
    "Hormonal & Metabolic": "Endocrinology",
    "Mental Health": "Mental Health",
    "Injuries & Trauma": "Emergency Medicine",
    "Women's Health": "Gynecology",
    "Children's Health": "Pediatrics",
    "Other": "General Medicine",
}


@dataclass(frozen=True)
class SymptomDefinition:
    symptom_id: str
    name: str
    category: str
    aliases: tuple[str, ...]
    triage_weight: int
    risk_flags: tuple[str, ...]
    department_relevance: str
    may_trigger_follow_up: bool

    def as_dict(self):
        return {
            "id": self.symptom_id,
            "name": self.name,
            "category": self.category,
            "aliases": list(self.aliases),
            "triage_weight": self.triage_weight,
            "risk_flags": list(self.risk_flags),
            "department_relevance": self.department_relevance,
            "may_trigger_follow_up": self.may_trigger_follow_up,
        }


def _slug(value):
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


_aliases_by_canonical = {}
for alias, canonical in ALIASES.items():
    _aliases_by_canonical.setdefault(canonical, []).append(alias)

CATALOGUE = []
for category, names in CATEGORY_SYMPTOMS.items():
    for name in names:
        weight = 5 if name in LEGACY_CRITICAL else 3 if name in LEGACY_MODERATE else 1
        flags = ("legacy-urgent",) if name in LEGACY_CRITICAL else ()
        CATALOGUE.append(SymptomDefinition(
            symptom_id=_slug(name),
            name=name,
            category=category,
            aliases=tuple(_aliases_by_canonical.get(name, ())),
            triage_weight=weight,
            risk_flags=flags,
            department_relevance=_CATEGORY_DEPARTMENT[category],
            may_trigger_follow_up=("pain" in name or name in {
                "vomiting", "diarrhea", "fever", "high fever", "mild fever",
                "shortness of breath", "rash", "bleeding",
            }),
        ))

BY_NAME = {item.name: item for item in CATALOGUE}
BY_ID = {item.symptom_id: item for item in CATALOGUE}
ALIAS_TO_CANONICAL = {alias: canonical for alias, canonical in ALIASES.items()}
CANONICAL_SYMPTOM_COUNT = len(CATALOGUE)


def canonicalize_symptoms(values):
    """Normalize submitted canonical names/aliases and remove duplicates."""
    result = []
    seen = set()
    for value in values or ():
        normalized = " ".join(str(value).strip().lower().split())
        canonical = ALIAS_TO_CANONICAL.get(normalized, normalized)
        if canonical in BY_NAME and canonical not in seen:
            result.append(canonical)
            seen.add(canonical)
    return result


def search_symptoms(query, limit=None):
    """Return catalogue matches in patient-friendly relevance order.

    Search is intentionally conservative: canonical names and explicitly
    reviewed aliases are matched by exact, prefix, then substring order.  The
    catalogue order remains the stable tie-breaker within each match class.
    """
    normalized_query = " ".join(str(query or "").strip().lower().split())
    if not normalized_query:
        return []

    ranked = []
    for index, item in enumerate(CATALOGUE):
        name = item.name.lower()
        aliases = [alias.lower() for alias in item.aliases]
        if name == normalized_query:
            rank = 0
        elif name.startswith(normalized_query):
            rank = 1
        elif normalized_query in name:
            rank = 2
        elif any(alias.startswith(normalized_query) for alias in aliases):
            rank = 3
        elif any(normalized_query in alias for alias in aliases):
            rank = 4
        else:
            continue
        ranked.append((rank, index, item))

    ranked.sort(key=lambda match: (match[0], match[1]))
    matches = [item.as_dict() for _, _, item in ranked]
    return matches[:limit] if limit else matches


def symptom_groups_for_ui():
    return [
        (category, [item.as_dict() for item in CATALOGUE if item.category == category])
        for category in CATEGORY_SYMPTOMS
    ]


def common_symptoms_for_ui():
    common = [
        "fever", "cough", "headache", "chest pain", "shortness of breath",
        "abdominal pain", "vomiting", "fatigue", "back pain", "sore throat",
    ]
    return [BY_NAME[name].as_dict() for name in common]


def get_symptom_definition(name):
    normalized = " ".join(str(name or "").strip().lower().split())
    return BY_NAME.get(ALIAS_TO_CANONICAL.get(normalized, normalized))


def get_weight(name):
    definition = get_symptom_definition(name)
    return definition.triage_weight if definition else 1


def is_urgent(name):
    definition = get_symptom_definition(name)
    return bool(definition and "legacy-urgent" in definition.risk_flags)


def department_for_symptom(name):
    definition = get_symptom_definition(name)
    return definition.department_relevance if definition else "General Medicine"
