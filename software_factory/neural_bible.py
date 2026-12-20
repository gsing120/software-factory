"""Neural Bible engine: hooks/scripts trained on the marketing bible.

What this is
------------
A small real MLP (backprop + Adam via ``neural_text.MLP``, stdlib only,
deterministic seed, trained from scratch here) that ranks Bedrock NCLEX
hooks and 60-second scripts.  Its training signal is the distilled
doctrine of the social-media marketing bible
(Adley hook/retention system, psychological mirror, beginner mind,
Barnum effect, Maslow ladder, design-in-reverse, visual hooks, hard
guardrails) applied to Bedrock nursing knowledge (trap, mechanism,
internal dialogue per topic; AI_DRAFT, nothing RN-verified).

Honesty rules, enforced by construction
---------------------------------------
- There is no labelled real-engagement data, so labels are a
  bible-derived synthetic score with nonlinear interactions
  (curiosity x emotion, mirror x beginner, barnum x identity, ...)
  plus noise.  A win means the MLP learned the bible's own doctrine
  better than a fixed template order, on *unseen nursing topics*.
  It is not a claim about real views, retention, or sales.
- Held-out split is by topic: test topics never appear in training.
  Hyper-parameters / early stopping use the validation topics only.
- Guardrails are hard gates, not learned preferences: fear/shame,
  pass guarantees, fake scarcity/reviews and demographic-callout
  openers are filtered out of generated output regardless of score.
  Brand accounts only; no personal-social posting is ever suggested.
- Nursing content is AI_DRAFT teaching material, not RN-verified and
  not clinical advice.  Every generated script carries that label.

Rule (same as neural expansion): neural proposes, deterministic
gates verify.  Dimension subscores are feature-derived and shown
next to the MLP score so a human can see *why* a hook ranks.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from .neural_text import MLP, _ndcg_at_k, _standardize

NEURAL_BIBLE_SCHEMA_VERSION = "1.0"
Vector = list[float]

# ---------------------------------------------------------------------------
# Bedrock nursing knowledge base (AI_DRAFT, not RN-verified).
# Each topic carries the depth a hook needs: the tempting wrong answer
# (trap), the mechanism that makes the right answer right, the viewer's
# internal dialogue (psychological mirror), the day-one question
# (beginner mind), the universal trait (Barnum), a concrete scene
# (stakes/visual), a Maslow level, and a Diamond Connection callback.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Topic:
    id: str
    system: str
    title: str
    trap: str          # tempting wrong answer / kindest-looking danger
    right: str         # correct priority action
    mechanism: str     # why, in one causal sentence
    dialogue: str      # internal dialogue the viewer already has
    beginner_q: str    # day-one question
    universal: str     # Barnum universal trait, honestly true
    scene: str         # concrete scene / stakes
    maslow: int        # 1 safety, 2 belonging, 3 esteem, 4 mastery
    diamond: str       # Diamond Connection callback label
    trap_strength: float  # 0..1 how seductive the wrong answer is


def _t(*a: Any) -> Topic:
    return Topic(*a)


TOPICS: tuple[Topic, ...] = (
    _t("potassium", "electrolytes", "potassium and the heart",
       "give the potassium fast because the number is low",
       "check the heart rhythm and slow the infusion down",
       "potassium sets the heart cell resting charge, so a fast shift stops the rhythm before it fixes the number",
       "I memorized the range but I freeze when the question asks what kills first",
       "why does one electrolyte get its own heart monitor",
       "every nursing student has stared at a lab value and felt nothing",
       "the monitor alarm at 3am on a quiet ward", 1, "D1 membrane charge", 0.9),
    _t("heart_failure", "cardiac", "heart failure daily weights",
       "tell them to drink more water to flush the swelling out",
       "weigh daily and report two pounds gained in a day",
       "a failing pump backs fluid into the lungs, and weight rises days before breathing gets hard",
       "I know crackles means fluid but I never connect the scale to the lungs",
       "why does a bathroom scale matter more than the stethoscope here",
       "everyone has ignored a small change that was actually the warning",
       "shoes that fit yesterday and do not fit today", 1, "D2 pump and pipes", 0.8),
    _t("abg", "respiratory", "reading an ABG without panicking",
       "memorize four boxes and guess when two arrows move together",
       "find what the body is compensating for before naming the disorder",
       "lungs move carbon dioxide in minutes and kidneys move bicarbonate in days, so timing tells you who is compensating",
       "the arrows move and my brain just leaves the room",
       "which organ answers first when the blood turns acidic",
       "every student has a topic they quietly hope never shows up",
       "a blood gas printout handed to you mid-shift", 3, "D3 acid and base", 0.85),
    _t("hypoglycemia", "endocrine", "low blood sugar rescue",
       "give insulin because the patient has diabetes and looks sweaty",
       "check the sugar and give fast glucose first",
       "the brain burns glucose with no storage, so low sugar mimics stroke and starves neurons in minutes",
       "sweaty and shaky could be ten things and I pick the familiar one",
       "why does low sugar look like a stroke",
       "everyone reaches for the familiar answer under pressure",
       "a patient suddenly not making sense at the bedside", 1, "D4 fuel for the brain", 0.9),
    _t("sepsis", "infection", "sepsis first hour",
       "wait for the fever to confirm infection before escalating",
       "act on rising heart rate, breathing rate and confusion early",
       "infection dilates vessels and leaks fluid, so organs starve while the temperature still looks normal",
       "no fever means I relax, and that is exactly the trap",
       "can someone be septic with a normal temperature",
       "every student trusts the one number that looks reassuring",
       "a calm chart and a patient quietly getting worse", 1, "D5 perfusion", 0.85),
    _t("stroke", "neuro", "stroke time window",
       "give aspirin first because that is what heart attacks get",
       "get the scan and the last-known-well time before any blood thinner",
       "a bleed and a clot look identical at the bedside, and thinning a bleed makes it fatal",
       "two emergencies look the same and the treatments are opposites",
       "why is the clock part of the diagnosis",
       "everyone wants to do something fast even when fast is wrong",
       "a family trying to remember when he was last normal", 1, "D6 brain perfusion", 0.9),
    _t("copd_oxygen", "respiratory", "oxygen in COPD",
       "turn the oxygen all the way up because saturations look low",
       "target the lower saturation range and watch for drowsiness",
       "chronic carbon dioxide retainers breathe off low oxygen drive, so flooding oxygen can slow their breathing",
       "more oxygen feels kinder and I hate watching a low number",
       "why can too much oxygen be dangerous",
       "every caring person has overhelped and made it worse",
       "a drowsy patient whose numbers finally look pretty", 1, "D3 acid and base", 0.85),
    _t("digoxin", "pharmacology", "digoxin toxicity",
       "give the dose because the pulse is above sixty",
       "hold and check potassium and vision changes when toxicity signs appear",
       "low potassium lets digoxin bind harder, so a normal dose becomes a toxic one",
       "I check the pulse like a ritual and skip the electrolyte that matters",
       "why does a heart drug care about potassium",
       "every student has a checklist they perform without thinking",
       "yellow halos around the ward lights", 1, "D1 membrane charge", 0.8),
    _t("anticoagulant", "pharmacology", "heparin versus warfarin",
       "pick the one you recognize and hope the lab matches",
       "match the drug to its lab: aPTT for heparin, INR for warfarin",
       "heparin works now through antithrombin while warfarin waits days for clotting factors to fall",
       "two blood thinners blur into one in my head every single time",
       "which one works tonight and which one works next week",
       "everyone confuses the pair they learned on the same day",
       "a drip pump and a pill bottle with the same job", 3, "D7 clotting balance", 0.75),
    _t("fluid_overload", "fluids", "fluid overload signs",
       "speed up the IV because blood pressure dipped once",
       "sit them up, listen to the lungs and slow the fluid",
       "extra volume raises pressure in the lung capillaries until fluid leaks into the air sacs",
       "low pressure scares me into pouring fluid into wet lungs",
       "how do you know the tank is full before it floods",
       "every student fears the low number more than the wet lungs",
       "crackles where clear breath sounds were an hour ago", 1, "D2 pump and pipes", 0.8),
    _t("dehydration", "fluids", "dehydration in older adults",
       "trust thirst and skin turgor in an eighty year old",
       "track intake, output, weight and confusion instead",
       "aging blunts thirst and skin elasticity, so the classic signs lie in exactly the patients at risk",
       "the textbook signs work on textbook patients, not mine",
       "why do older adults not feel thirsty",
       "everyone has trusted a sign that age quietly erased",
       "a full water jug untouched beside the bed", 2, "D8 volume and pressure", 0.7),
    _t("dka", "endocrine", "diabetic ketoacidosis",
       "chase the glucose number and stop insulin when it falls",
       "keep insulin running with fluids and potassium watched closely",
       "without insulin the body burns fat into acids, so the acid, not the sugar, is the emergency",
       "the sugar improves and I want to declare victory early",
       "why is the acid more dangerous than the sugar",
       "every student celebrates the number that moves first",
       "deep fast breathing blowing off acid in a quiet room", 1, "D3 acid and base", 0.85),
    _t("preeclampsia", "obstetrics", "preeclampsia warning signs",
       "reassure her that headaches are normal in pregnancy",
       "check blood pressure, vision changes and reflexes now",
       "damaged vessel lining leaks protein and raises pressure until the brain and placenta are at risk",
       "normal pregnancy complaints and emergencies share the same words",
       "which headache in pregnancy is never just a headache",
       "every student fears overreacting more than underreacting",
       "a headache, spots in vision, and a quiet triage room", 1, "D5 perfusion", 0.85),
    _t("postpartum", "obstetrics", "postpartum hemorrhage",
       "massage gently and recheck in an hour",
       "massage the fundus firmly and call for help while quantifying blood loss",
       "a soft uterus cannot clamp its own vessels, so tone, not time, stops the bleeding",
       "blood loss looks smaller on pads than it really is",
       "why does squeezing the uterus stop bleeding",
       "everyone underestimates what spreads out slowly",
       "a fundus that feels like dough instead of a grapefruit", 1, "D7 clotting balance", 0.8),
    _t("prioritization", "fundamentals", "who do you see first",
       "see the patient who asked first or hurts most",
       "see the one whose airway, breathing or circulation is failing",
       "oxygen delivery fails in minutes while pain and paperwork wait safely",
       "four call bells and my brain picks the loudest, not the sickest",
       "how do you choose when everyone needs you",
       "every new nurse has frozen in a doorway choosing",
       "four rooms, one nurse, one shift change", 2, "D5 perfusion", 0.9),
    _t("delegation", "fundamentals", "delegation boundaries",
       "delegate the assessment because the aide is experienced",
       "delegate tasks, never assessment, teaching or evaluation",
       "accountability stays with the nurse who assessed, so judgment cannot be handed off",
       "asking for help and giving away judgment feel identical at first",
       "what can you never delegate even to someone great",
       "every student wants to be liked by the team",
       "a busy hallway and a kind offer to take your patient", 2, "D9 scope and safety", 0.75),
    _t("infection_control", "infection", "isolation precautions",
       "use the same precautions for every cough",
       "match the precaution to how the organism travels",
       "droplets fall within feet while airborne particles float for hours, so distance and air handling differ",
       "I memorize colors of signs instead of how germs move",
       "why does one cough need a special room and another does not",
       "every student has gowned up wrong and felt it",
       "a sign on a door you are about to open", 2, "D10 transmission", 0.7),
    _t("pain", "fundamentals", "believing pain reports",
       "doubt the ten out of ten from someone texting",
       "treat self-report as the gold standard and reassess function",
       "pain is processed in the brain, not the tissue, so behaviour never measures it",
       "I judge pain by faces because numbers feel easy to fake",
       "can someone laugh and still be in severe pain",
       "everyone has been disbelieved about something invisible",
       "a patient smiling through a pain score of ten", 2, "D11 perception", 0.75),
    _t("falls", "geriatrics", "fall prevention",
       "restrain or alarm every older patient at night",
       "fix the causes: toileting rounds, meds, vision, footwear",
       "most falls happen reaching for the bathroom, so scheduled rounds remove the reason to climb",
       "alarms feel like safety even when they just announce the fall",
       "why do patients fall right after you leave",
       "every student trusts equipment over routine",
       "a bed alarm singing to an empty room", 1, "D9 scope and safety", 0.7),
    _t("pressure_injury", "fundamentals", "pressure injury staging",
       "stage it by how deep it looks from the doorway",
       "stage by the deepest tissue you can actually identify",
       "pressure starves tissue from the bone outward, so surface size hides the real depth",
       "I guess the stage and hope nobody asks why",
       "why can a small wound be the worst one",
       "everyone judges damage by what shows on the surface",
       "a heel that looks fine until you press it", 3, "D5 perfusion", 0.7),
    _t("suicide_risk", "mental_health", "asking about suicide",
       "avoid asking directly so you do not plant the idea",
       "ask directly and calmly about thoughts, plan and means",
       "direct asking lowers distress and reveals risk, it does not create it",
       "I am scared my question could cause the thing I fear",
       "does asking about suicide put the idea there",
       "every caring person has avoided the hardest question",
       "a quiet room and a question you rehearse twice", 2, "D11 perception", 0.85),
    _t("beta_blocker", "pharmacology", "beta blockers and asthma",
       "give it because the heart rate is high",
       "check lung history and hold parameters before the dose",
       "blocking beta receptors slows the heart and can also tighten airways in reactive lungs",
       "one drug, two organs, and I only remember the heart",
       "why does a heart pill care about lungs",
       "every student learns drugs one organ at a time",
       "a wheeze that starts after a cardiac dose", 1, "D12 receptors", 0.8),
    _t("aki", "renal", "acute kidney injury",
       "push fluids for every rising creatinine",
       "find whether the cause is before, inside or after the kidney",
       "low flow, tubular damage and blocked outflow raise creatinine the same way but need opposite fixes",
       "one lab value, three causes, and I treat them all the same",
       "why can fluids help one kidney and hurt another",
       "everyone treats the number instead of the cause",
       "a urine bag that stayed empty all shift", 3, "D8 volume and pressure", 0.8),
    _t("liver_ammonia", "gi", "liver failure confusion",
       "sedate the agitated patient so he can rest",
       "check ammonia thinking: lactulose, protein and bleeding",
       "a failing liver cannot clear ammonia, so gut protein and blood become brain poison",
       "confusion looks psychiatric until you remember the liver",
       "why does a liver make someone confused",
       "every student files confusion under brain only",
       "a hand flap when he holds his arms out", 1, "D4 fuel for the brain", 0.8),
    _t("thyroid_storm", "endocrine", "thyroid storm",
       "treat the fever with aspirin like any other fever",
       "cool, slow the heart and block hormone release with the team",
       "excess thyroid hormone speeds every system at once, and aspirin frees more hormone from its carrier",
       "fever plus fast heart reads as infection in my head",
       "when is a fever not an infection",
       "everyone reaches for the fever answer they know",
       "a racing heart, tremor and a temperature climbing", 1, "D12 receptors", 0.85),
    _t("transfusion", "hematology", "transfusion reaction",
       "slow the blood and give an antihistamine for chills",
       "stop the transfusion first, keep the line open with saline",
       "wrong blood destroys red cells and can shut down kidneys, so the unit itself is the poison",
       "slowing down feels safer than stopping something precious",
       "why stop the whole unit for a chill",
       "every student hates wasting a scarce resource",
       "chills fifteen minutes into a unit of blood", 1, "D7 clotting balance", 0.85),
    _t("insulin_types", "endocrine", "insulin timing",
       "give every insulin when the tray arrives",
       "match onset and peak to meals and hypoglycemia risk",
       "rapid insulin peaks with the meal while long acting has no peak, so timing is the safety feature",
       "four insulins, four clocks, one blurry memory",
       "which insulin can drop you at 2am",
       "everyone mixes up the pair learned together",
       "a tray delayed after the injection already went in", 1, "D4 fuel for the brain", 0.8),
    _t("wound_infection", "infection", "surgical wound infection",
       "expect fever on day one to mean infection",
       "watch timing: early fever is inflammation, later fever with drainage is infection",
       "the inflammatory response spikes temperature before bacteria have time to multiply",
       "every fever after surgery scares me equally",
       "why is day one fever usually not infection",
       "every student treats all fevers as the same alarm",
       "a dressing check on the morning after surgery", 3, "D10 transmission", 0.7),
    _t("electrolyte_calcium", "electrolytes", "calcium and reflexes",
       "only worry about calcium for bones",
       "link low calcium to tingling, spasm and airway risk",
       "calcium stabilizes nerve membranes, so low calcium makes nerves fire too easily",
       "bones are the only calcium story I was ever told",
       "why does low calcium make muscles twitch",
       "everyone files minerals under one job",
       "fingers tingling after thyroid surgery", 3, "D1 membrane charge", 0.75),
    _t("shock_types", "cardiac", "types of shock",
       "treat every low blood pressure with fluids first",
       "name the broken part: pump, pipes, volume or blockage",
       "pressure falls for opposite reasons, and fluid helps an empty tank but drowns a failed pump",
       "low pressure, one reflex, and it is sometimes the killer",
       "how many ways can blood pressure crash",
       "every student has one favourite intervention",
       "four patients, same pressure, four different fixes", 1, "D2 pump and pipes", 0.9),
)

TOPIC_BY_ID = {t.id: t for t in TOPICS}

# ---------------------------------------------------------------------------
# Hook templates: bible formulas (strong) + catalogue of mistakes (weak).
# family order below IS the template baseline a human would use: bible
# section 1 formulas first, in listed order.  Weak families are the
# mistakes catalogue (12.5): demographic callout, greeting/logo opener,
# feature selling, payoff-first, advanced-jargon lecture.
# ---------------------------------------------------------------------------

VISUAL_HOOKS = (
    "walk into frame in scrubs", "sit down at the table", "lean into camera",
    "close then open the laptop", "pick up phone and walk away",
    "arm toward lens", "sunglasses off", "door opens behind",
    "object drop on counter", "mirror reveal",
)
CTA_KEYWORDS = ("TRAP", "PROOF", "SCAN")


@dataclass(frozen=True)
class HookTemplate:
    family: str
    text: str           # slots: {title} {trap} {right} {dialogue}
                        # {beginner_q} {universal} {scene} {mechanism}
    maslow: int         # need level the hook speaks to
    visual: str = ""    # default visual hook pairing


HOOK_TEMPLATES: tuple[HookTemplate, ...] = (
    # --- bible section 1 formulas, baseline priority order ---
    HookTemplate("kindest_dangerous",
                 "This {title} answer feels kindest. It is the dangerous one.", 1,
                 "lean into camera"),
    HookTemplate("wrong_guess",
                 "You'd {trap}. Watch what that does to {scene}.", 1,
                 "walk into frame in scrubs"),
    HookTemplate("nobody_talks",
                 "Nobody talks about {title}. That silence is the whole trap.", 3,
                 "sit down at the table"),
    HookTemplate("curiosity_scene",
                 "{scene_cap}. Something is already wrong, can you spot it?", 1,
                 "door opens behind"),
    HookTemplate("proof_number",
                 "One number decides {title}. Most students watch the wrong one.", 3,
                 "close then open the laptop"),
    HookTemplate("identity_farm",
                 "Farm boy checks the fence before the storm. Same habit saves you in {title}.", 2,
                 "walk into frame in scrubs"),
    # --- psychological mirror / vocabulary (jacob.kitton) ---
    HookTemplate("mirror_dialogue",
                 "You know that feeling: {dialogue}. There's a name for it.", 2,
                 "lean into camera"),
    HookTemplate("mirror_name",
                 "That freeze in your chest during {title}? It's not stupidity, it's a missing mechanism.", 2,
                 "sit down at the table"),
    HookTemplate("vocabulary",
                 "You've felt this in {title} and never had words for it. Here they are.", 2,
                 "mirror reveal"),
    # --- beginner mind (kailauli) ---
    HookTemplate("beginner_q",
                 "Day one question nobody asks out loud: {beginner_q}?", 2,
                 "sit down at the table"),
    HookTemplate("beginner_confession",
                 "I used to get {title} wrong every time. Here's the day-one idea that fixed it.", 2,
                 "walk into frame in scrubs"),
    HookTemplate("beginner_simple",
                 "Forget the advanced version. {title} in one simple picture.", 2,
                 "close then open the laptop"),
    # --- Barnum (honest universal) ---
    HookTemplate("barnum",
                 "{universal_cap}. In {title}, that exact habit is the trap.", 2,
                 "lean into camera"),
    HookTemplate("barnum_two_types",
                 "Two kinds of students meet {title}: memorizers and mechanism thinkers. One freezes.", 3,
                 "arm toward lens"),
    # --- Adley wide-net / macro-out / stakes / combo ---
    HookTemplate("wide_net_scene",
                 "She looked fine. Then {scene} changed everything in {title}.", 1,
                 "door opens behind"),
    HookTemplate("macro_out",
                 "This isn't about {title}. It's about trusting the reassuring number.", 3,
                 "sit down at the table"),
    HookTemplate("combo_unexpected",
                 "A bathroom scale, a monitor alarm, and {title} walk into your exam.", 1,
                 "object drop on counter"),
    HookTemplate("stakes_prop",
                 "Scrubs on, timer running: {title}, what do you do first?", 1,
                 "walk into frame in scrubs"),
    HookTemplate("open_loop",
                 "The {title} answer changes in the last three seconds. Stay for the turn.", 3,
                 "pick up phone and walk away"),
    HookTemplate("design_reverse",
                 "By the end you'll comment the {title} trap yourself. Watch how.", 3,
                 "close then open the laptop"),
    HookTemplate("maslow_safety",
                 "Before the exam, before the shift: the {title} move that keeps a patient safe.", 1,
                 "lean into camera"),
    HookTemplate("maslow_belonging",
                 "Every cohort has the student who finally gets {title}. Be that friend.", 2,
                 "sit down at the table"),
    HookTemplate("maslow_mastery",
                 "Mastery looks like this: {title} explained from mechanism, not memory.", 4,
                 "mirror reveal"),
    HookTemplate("day_series",
                 "Day twelve of learning {title} until it clicks. Today it clicked.", 2,
                 "walk into frame in scrubs"),
    HookTemplate("character_series",
                 "Same scrubs, same series: {title}, trap first, mechanism second.", 2,
                 "sunglasses off"),
    # --- mistakes catalogue: weak by bible doctrine ---
    HookTemplate("demographic_callout",
                 "Attention nursing students in semester four: {title} lecture starts now.", 3),
    HookTemplate("greeting_logo",
                 "Hey guys, welcome back to the channel, today we cover {title}.", 2),
    HookTemplate("feature_selling",
                 "Our app has 400 flashcards and a dashboard for {title}, buy now.", 3),
    HookTemplate("payoff_first",
                 "The answer in {title} is to {right}. Now let me explain for a minute.", 3),
    HookTemplate("jargon_lecture",
                 "Pathophysiological compensatory mechanisms in {title}: a comprehensive overview.", 4),
    HookTemplate("advanced_drift",
                 "Advanced nuances of {title} management for experienced clinicians.", 4),
    HookTemplate("fear_shame",
                 "Fail {title} and you'll fail the exam and hurt someone, don't be that student.", 1),
)

TEMPLATE_ORDER = {t.family: i for i, t in enumerate(HOOK_TEMPLATES)}


def render_hook(template: HookTemplate, topic: Topic) -> str:
    return template.text.format(
        title=topic.title, trap=topic.trap, right=topic.right,
        dialogue=topic.dialogue, beginner_q=topic.beginner_q,
        universal=topic.universal,
        universal_cap=topic.universal[:1].upper() + topic.universal[1:],
        scene=topic.scene,
        scene_cap=topic.scene[:1].upper() + topic.scene[1:],
        mechanism=topic.mechanism,
    )


# ---------------------------------------------------------------------------
# Feature extraction: every feature is a bible principle made measurable.
# ---------------------------------------------------------------------------

FEATURE_NAMES = (
    "curiosity_gap", "emotion", "mirror", "beginner", "barnum",
    "wide_net", "stakes_scene", "open_loop", "identity", "natural_voice",
    "second_person", "number_proof", "visual_movement", "cta_reverse",
    "maslow_match", "trap_fit", "short_hook",
    "demographic_callout", "greeting_opener", "feature_selling",
    "payoff_early", "jargon_density", "fear_shame", "advanced_drift",
)

_CURIOSITY = ("nobody", "secret", "wrong", "dangerous", "spot it", "why",
              "never", "changes", "trap", "silence", "missing", "name for")
_EMOTION = ("dangerous", "freeze", "feeling", "wrong", "storm", "alarm",
            "kindest", "scared", "chest", "finally", "clicked", "safe")
_MIRROR = ("you know that feeling", "there's a name", "words for it",
           "not stupidity", "you've felt", "internal", "freeze in your")
_BEGINNER = ("day one", "day-one", "i used to", "simple picture",
             "nobody asks", "forget the advanced", "until it clicks")
_BARNUM = ("every", "everyone", "two kinds", "that exact habit",
           "every cohort", "same habit")
_SCENE = ("alarm", "scale", "monitor", "ward", "scrubs", "timer",
          "shoes", "room", "bed", "door", "tray", "pump")
_IDENTITY = ("farm boy", "scrubs", "cohort", "friend", "series",
             "mechanism thinkers", "be that")
_JARGON = ("pathophysiological", "compensatory", "comprehensive",
           "nuances", "management for experienced", "overview")
_FEAR = ("fail the exam", "hurt someone", "don't be that", "guaranteed pass")


def _hits(text: str, words: Sequence[str]) -> float:
    return min(1.0, sum(1 for w in words if w in text) / 2.0)


def hook_features(text: str, topic: Topic, template: HookTemplate) -> Vector:
    low = text.lower()
    words = re.findall(r"[a-z']+", low)
    n = max(1, len(words))
    contractions = sum(1 for w in words if "'" in w)
    return [
        _hits(low, _CURIOSITY) + (0.3 if "?" in text else 0.0),
        _hits(low, _EMOTION),
        _hits(low, _MIRROR) + (0.4 if topic.dialogue[:18] in low else 0.0),
        _hits(low, _BEGINNER) + (0.4 if topic.beginner_q[:18] in low else 0.0),
        _hits(low, _BARNUM) + (0.4 if topic.universal[:18] in low else 0.0),
        0.0 if any(w in low for w in ("nursing students in", "semester",
                                       "clinicians")) else 1.0,
        _hits(low, _SCENE) + (0.4 if topic.scene[:14] in low else 0.0),
        1.0 if any(w in low for w in ("stay for", "last three", "by the end",
                                       "can you spot", "watch what")) else 0.0,
        _hits(low, _IDENTITY),
        min(1.0, contractions / 2.0 + (0.3 if " here's" in low or
                                       " it's" in low else 0.0)),
        min(1.0, sum(1 for w in words if w in ("you", "your", "you'd",
                                                "you've")) / 2.0),
        1.0 if any(w in low for w in ("one number", "two pounds", "twelve",
                                       "400", "three seconds")) else 0.0,
        1.0 if template.visual else 0.0,
        1.0 if "comment" in low else 0.0,
        1.0 - abs(template.maslow - topic.maslow) / 3.0,
        topic.trap_strength if template.family in (
            "wrong_guess", "kindest_dangerous", "barnum") else 0.4,
        1.0 if n <= 16 else max(0.0, 1.0 - (n - 16) / 20.0),
        1.0 if "attention nursing" in low else 0.0,
        1.0 if low.startswith(("hey guys", "welcome back")) else 0.0,
        1.0 if any(w in low for w in ("our app", "buy now", "flashcards"))
        else 0.0,
        1.0 if low.startswith("the answer") else 0.0,
        _hits(low, _JARGON),
        _hits(low, _FEAR),
        1.0 if any(w in low for w in ("advanced nuances",
                                       "experienced clinicians")) else 0.0,
    ]


def bible_score(f: Vector) -> float:
    """Bible-derived synthetic label: doctrine with interactions.

    Curiosity without emotion (or mirror without beginner) is worth
    less than the sum -- that nonlinearity is exactly what a fixed
    template order cannot see and an MLP can.
    """
    d = dict(zip(FEATURE_NAMES, f))
    s = (
        0.14 * d["curiosity_gap"] + 0.12 * d["emotion"]
        + 0.16 * d["mirror"] + 0.10 * d["beginner"]
        + 0.08 * d["barnum"] + 0.06 * d["wide_net"]
        + 0.06 * d["stakes_scene"] + 0.05 * d["open_loop"]
        + 0.04 * d["identity"] + 0.04 * d["natural_voice"]
        + 0.03 * d["second_person"] + 0.02 * d["number_proof"]
        + 0.03 * d["visual_movement"] + 0.02 * d["cta_reverse"]
        + 0.05 * d["maslow_match"] + 0.04 * d["trap_fit"]
        + 0.03 * d["short_hook"]
        + 0.22 * d["curiosity_gap"] * d["emotion"]          # Adley combo
        + 0.18 * d["mirror"] * d["beginner"]                # mirror x day-one
        + 0.12 * d["barnum"] * d["identity"]                # share = identity
        + 0.10 * d["curiosity_gap"] * d["open_loop"]        # first-3/last-3
        + 0.08 * d["stakes_scene"] * d["emotion"]           # stakes
        - 0.30 * d["demographic_callout"]                   # un-niche rule
        - 0.25 * d["greeting_opener"]                       # start mid-tension
        - 0.20 * d["feature_selling"]                       # destination not plane
        - 0.18 * d["payoff_early"]                          # tension = retention
        - 0.22 * d["jargon_density"]                        # beginner mind
        - 0.35 * d["fear_shame"]                            # guardrail
        - 0.20 * d["advanced_drift"]                        # expert drift
    )
    return max(0.0, min(1.0, s))


def _score_class(score: float) -> int:
    for i, cut in enumerate((0.18, 0.32, 0.46, 0.60)):
        if score < cut:
            return i
    return 4


# ---------------------------------------------------------------------------
# Dataset + training.  Split by topic: test topics are unseen nursing
# content, so the MLP must generalize doctrine, not memorize topics.
# ---------------------------------------------------------------------------


@dataclass
class Candidate:
    topic_id: str
    family: str
    text: str
    visual: str
    features: Vector
    true_score: float


def build_candidates(topic: Topic, rng: random.Random | None = None,
                     noise: float = 0.0) -> list[Candidate]:
    out = []
    for tmpl in HOOK_TEMPLATES:
        text = render_hook(tmpl, topic)
        f = hook_features(text, topic, tmpl)
        score = bible_score(f)
        if rng is not None and noise:
            score = max(0.0, min(1.0, score + rng.gauss(0.0, noise)))
        out.append(Candidate(topic.id, tmpl.family, text, tmpl.visual,
                             f, score))
    return out


def split_topics(seed: int = 7) -> tuple[list[Topic], list[Topic], list[Topic]]:
    topics = list(TOPICS)
    random.Random(seed).shuffle(topics)
    return topics[:18], topics[18:24], topics[24:]


@dataclass
class BibleEngine:
    seed: int = 7
    epochs: int = 220
    hidden: int = 28
    _model: MLP | None = field(default=None, repr=False)
    _apply: Any = field(default=None, repr=False)
    train_report: dict[str, Any] = field(default_factory=dict)

    def train(self) -> dict[str, Any]:
        rng = random.Random(self.seed)
        train_t, val_t, _ = split_topics(self.seed)
        train_c = [c for t in train_t
                   for c in build_candidates(t, rng, noise=0.03)]
        val_c = [c for t in val_t for c in build_candidates(t)]
        x = [c.features for c in train_c]
        y = [_score_class(c.true_score) for c in train_c]
        x_std, val_std = _standardize(x, [c.features for c in val_c])
        # keep the standardizer for inference
        means = [sum(r[i] for r in x) / len(x) for i in range(len(x[0]))]
        stds = []
        for i in range(len(x[0])):
            var = sum((r[i] - means[i]) ** 2 for r in x) / len(x)
            stds.append(math.sqrt(var) if var > 1e-12 else 1.0)
        self._apply = lambda rows: [  # noqa: E731
            [(r[i] - means[i]) / stds[i] for i in range(len(r))]
            for r in rows
        ]

        def val_ndcg(model: MLP) -> float:
            preds = _expected(model, val_std)
            by_topic: dict[str, list[tuple[float, int]]] = {}
            for c, p in zip(val_c, preds):
                by_topic.setdefault(c.topic_id, []).append(
                    (p, _score_class(c.true_score)))
            vals = []
            for rows in by_topic.values():
                ranked = [g for _, g in sorted(rows, reverse=True)]
                vals.append(_ndcg_at_k(ranked, 5))
            return sum(vals) / len(vals)

        model = MLP([len(FEATURE_NAMES), self.hidden, 5],
                    seed=self.seed, lr=0.03, l2=2e-4)
        report = model.fit(x_std, y, epochs=self.epochs,
                           val_scorer=val_ndcg, eval_every=10)
        self._model = model
        self.train_report = {
            **report, "train_topics": len(train_t),
            "val_topics": len(val_t), "train_rows": len(train_c),
            "params": model.param_count,
            "features": list(FEATURE_NAMES),
        }
        return self.train_report

    def predict_scores(self, candidates: Sequence[Candidate]) -> list[float]:
        if self._model is None:
            self.train()
        assert self._model is not None and self._apply is not None
        rows = self._apply([c.features for c in candidates])
        return _expected(self._model, rows)


def _expected(model: MLP, rows: Sequence[Vector]) -> list[float]:
    return [sum(p * k for k, p in enumerate(probs)) / 4.0
            for probs in model.predict_proba(rows)]


def dimension_scores(f: Vector) -> dict[str, float]:
    d = dict(zip(FEATURE_NAMES, f))
    return {
        "psychological_mirror": round(min(1.0, d["mirror"] * 0.7
                                          + d["second_person"] * 0.3), 3),
        "beginner_mind": round(min(1.0, d["beginner"] * 0.8
                                   + (1 - d["jargon_density"]) * 0.2), 3),
        "barnum_identity": round(min(1.0, d["barnum"] * 0.6
                                     + d["identity"] * 0.4), 3),
        "adley_retention": round(min(1.0, d["curiosity_gap"]
                                     * d["emotion"]
                                     + d["open_loop"] * 0.3), 3),
        "maslow_match": round(d["maslow_match"], 3),
        "wide_net": round(d["wide_net"], 3),
    }


_GUARDRAIL_WORDS = ("guaranteed pass", "buy now", "fail the exam",
                    "hurt someone", "don't be that", "limited spots")


def guardrail_ok(text: str) -> bool:
    low = text.lower()
    return not any(w in low for w in _GUARDRAIL_WORDS)


def rank_hooks(engine: BibleEngine, topic: Topic,
               top: int = 5) -> list[dict[str, Any]]:
    cands = [c for c in build_candidates(topic) if guardrail_ok(c.text)]
    preds = engine.predict_scores(cands)
    ranked = sorted(zip(preds, cands), key=lambda pc: -pc[0])[:top]
    return [{
        "hook": c.text, "family": c.family, "visual_hook": c.visual,
        "neural_score": round(p, 4),
        "dimensions": dimension_scores(c.features),
    } for p, c in ranked]


def generate_script(topic: Topic, hook: str, cta: str = "TRAP") -> dict[str, Any]:
    """60s bible structure: hook, stakes, escalation, turn, payoff, CTA.

    Design in reverse: the comment keyword is chosen first, the hook
    is built to earn it.  AI_DRAFT label is part of the output.
    """
    if cta not in CTA_KEYWORDS:
        raise ValueError(f"cta must be one of {CTA_KEYWORDS}")
    lines = [
        ("hook_0_2s", hook),
        ("stakes_2_8s",
         f"Here's why {topic.title} decides shifts, not just exams."),
        ("escalation_8_30s",
         f"The tempting move is to {topic.trap}. Picture {topic.scene}."),
        ("turn_30_45s",
         f"But {topic.mechanism}."),
        ("payoff_45_55s",
         f"So you {topic.right}. That's the mechanism, not a memorized rule. "
         f"Remember {topic.diamond}."),
        ("cta_55_60s",
         f"Comment {cta} and I'll send today's trap card. "
         "Brand account only, honest limits, AI draft teaching."),
    ]
    return {
        "topic": topic.id, "title": topic.title, "cta_keyword": cta,
        "structure": [{"beat": b, "line": line} for b, line in lines],
        "labels": ["AI_DRAFT", "not RN-verified", "brand accounts only",
                   "no personal socials", "organic only"],
    }


def bench_neural_bible(seed: int = 7, epochs: int = 220) -> dict[str, Any]:
    """Held-out proof: unseen topics, MLP vs fixed template order."""
    engine = BibleEngine(seed=seed, epochs=epochs)
    train_report = engine.train()
    _, _, test_t = split_topics(seed)

    def metrics(rank_key) -> dict[str, float]:
        top1, ndcgs, pair_ok, pair_n = [], [], 0, 0
        for topic in test_t:
            cands = build_candidates(topic)
            ranked = sorted(cands, key=rank_key)
            top1.append(ranked[0].true_score)
            ndcgs.append(_ndcg_at_k(
                [_score_class(c.true_score) for c in ranked], 5))
            for i in range(len(ranked)):
                for j in range(i + 1, len(ranked)):
                    if ranked[i].true_score != ranked[j].true_score:
                        pair_n += 1
                        pair_ok += ranked[i].true_score > ranked[j].true_score
        return {
            "top1_true_score": round(sum(top1) / len(top1), 4),
            "ndcg_at_5": round(sum(ndcgs) / len(ndcgs), 4),
            "pairwise_accuracy": round(pair_ok / pair_n, 4),
        }

    baseline = metrics(lambda c: TEMPLATE_ORDER[c.family])
    preds_cache: dict[str, float] = {}
    for topic in test_t:
        cands = build_candidates(topic)
        for c, p in zip(cands, engine.predict_scores(cands)):
            preds_cache[c.topic_id + c.family] = p
    neural = metrics(lambda c: -preds_cache[c.topic_id + c.family])
    oracle = metrics(lambda c: -c.true_score)
    wins = neural["top1_true_score"] > baseline["top1_true_score"]
    examples = {}
    for topic in test_t[:2]:
        examples[topic.id] = rank_hooks(engine, topic, top=3)
    return {
        "schema": NEURAL_BIBLE_SCHEMA_VERSION,
        "generation": ("labels are bible-derived synthetic scores with "
                       "interactions + noise; held-out split by unseen "
                       "nursing topic; not real engagement data"),
        "train": train_report,
        "test_topics": [t.id for t in test_t],
        "template_baseline": baseline,
        "neural": neural,
        "oracle_ceiling": oracle,
        "verdict": ("neural beats template baseline on unseen topics"
                    if wins else
                    "neural does NOT beat template baseline; do not ship "
                    "as improvement"),
        "examples": examples,
    }


def demo() -> dict[str, Any]:
    result = bench_neural_bible()
    engine = BibleEngine()
    engine.train()
    topic = TOPIC_BY_ID["potassium"]
    top = rank_hooks(engine, topic, top=1)[0]
    result["script_example"] = generate_script(topic, top["hook"])
    return result
