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
from .tone_rhythm import (delivery_direction, score_script,
                          sentence_rhythm)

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
    HookTemplate("identity_proof",
                 "Final-year scrubs, builder brain. Same trap, same proof in {title}.", 2,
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
    # Adley eight (paraphrased): smart viewer, POV, specified persona,
    # service media, substance, 100-people, guarded edge, follow promise.
    "viewer_smart", "strong_pov", "persona_specific", "service_media",
    "business_substance", "hundred_people", "guarded_edge",
    "follow_promise",
    # You-are-the-niche (Mind Grains, paraphrased): people follow how
    # you see, not a topic box. POV lens across pillars, coherence.
    "pov_lens", "pillar_coherence", "lens_transfer", "follow_lens",
    # Comment design in reverse (Adley, paraphrased): desired comment
    # first, benign noticeable detail/question/trap, warm keyword.
    "desired_comment", "benign_detail", "comment_question",
    "warm_keyword",
    # Marketing books (ideas paraphrased, no book text): positioning
    # category, contagious sharing, predictable pipeline, offer value.
    "competitive_alternative", "unique_attribute", "value_theme",
    "best_fit_customer", "market_category",
    "social_currency", "trigger_cue", "public_visibility",
    "practical_value", "story_carrier",
    "pipeline_icp", "pipeline_source", "pipeline_qualification",
    "pipeline_math", "pipeline_cadence",
    "dream_outcome", "likelihood_proof", "fast_first_win",
    "low_effort",
    "demographic_callout", "greeting_opener", "feature_selling",
    "payoff_early", "jargon_density", "fear_shame", "advanced_drift",
    "polite_hedging", "vague_self", "boring_business",
    "random_topics", "niche_box", "personal_posting",
    "deceptive_bait", "fake_mistake", "clinical_trust_risk",
    "fake_guarantee", "fake_scarcity", "hype_claim",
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
_IDENTITY = ("final-year", "scrubs", "cohort", "friend", "series",
             "mechanism thinkers", "be that")
_JARGON = ("pathophysiological", "compensatory", "comprehensive",
           "nuances", "management for experienced", "overview")
_FEAR = ("fail the exam", "hurt someone", "don't be that", "guaranteed pass")
_SMART = ("mechanism", "name for", "distinction", "words for it",
          "explain", "spot it", "that's why", "rule is")
_POV = ("wrong", "never", "stop", "nobody", "trap", "myth",
        "here's why", "decides", "not a memorized")
_PERSONA = ("builder", "scrubs", "final-year", "proof-carrying",
            "series", "day one", "cohort")
_SERVICE = ("checklist", "card", "send", "save this", "step",
            "trap card", "how to", "remember")
_SUBSTANCE = ("mechanism", "decides shifts", "right", "evidence",
              "proof", "result", "first win")
_HUNDRED = ("every cohort", "everyone", "you know that feeling",
            "same habit", "two kinds", "day-one")
_EDGE = ("dangerous", "kindest", "wrong", "trap", "silence",
         "nobody asks", "uncomfortable")
_FOLLOW = ("easier", "clearer", "richer", "less lonely", "send today's",
           "series", "every day", "follow")
_HEDGE = ("maybe", "just my opinion", "everyone is right",
          "sorry but", "i guess", "kind of")
_VAGUE_SELF = ("be yourself", "authentic self", "just be real",
               "vibes")
_BORING_BIZ = ("our app", "buy now", "flashcards", "features include",
               "sign up today")
# POV lens: the recurring way of seeing that travels across pillars.
_LENS = ("mechanism", "trap", "proof", "day one", "day-one",
         "how i see", "the way i see", "lens", "first principles",
         "checklist", "receipts", "not a memorized", "decides")
# Three pillars. Domains are surfaces; the lens is the niche.
# Bedrock nursing only for now (Dec 21, 2026): advanced VFX/3D
# teaching. No FARMLIFE/farm, Rattle, Folio or Gainly content funnel
# until Gurvir reopens them.
_PILLARS = {
    "bedrock": ("nursing", "nurse", "bedrock", "nclex", "ward", "scrubs",
                "patient", "clinical", "exam", "mechanism", "trap"),
    "vfx3d": ("3d", "vfx", "organ", "diagram", "animation", "render",
              "camera", "overlay", "blender", "motion"),
}
_REMOVED_BRAND = ("farmlife", "farm boy", "farm photo", "on the farm",
                  "rattle", "folio", "gainly")
_RANDOM = ("random", "whatever", "anything goes", "topic of the day",
           "unrelated", "just posting")
_NICHE_BOX = ("only nursing", "only ai", "stay in my niche",
              "my niche is", "pick one topic", "one topic only")
_PERSONAL_POST = ("personal account", "personal social", "my personal page",
                  "post on my personal")
# Comment design in reverse. The benign detail is a harmless,
# noticeable prop/question/trap viewers can safely correct or answer;
# it is never a planted clinical error or deceptive bait.
_DESIRED_COMMENT = ("comment", "tell me", "which one", "spot it",
                    "did you catch", "answer below", "your turn")
_BENIGN_DETAIL = ("background", "on the desk", "sticky note", "whiteboard",
                  "prop", "timer", "clock", "card on", "notice the",
                  "in the corner", "trap card", "coffee mug")
_COMMENT_QUESTION = ("which", "spot", "catch", "notice", "guess",
                     "what would you", "trap or", "safe or")
_WARM_KEYWORD = ("comment trap", "comment proof", "comment scan",
                 "keyword", "send today's", "trap card", "checklist")
_DECEPTIVE_BAIT = ("wardrobe malfunction", "see through", "sexy nurse",
                   "hot nurse", "cleavage", "thirst trap", "body check",
                   "fake spill", "pretend to drop", "staged accident")
_FAKE_MISTAKE = ("fake mistake", "planted error", "wrong dose on purpose",
                 "misspell the drug", "wrong lab value", "fake typo",
                 "intentionally wrong answer", "pretend i don't know")
_CLINICAL_TRUST_RISK = ("wrong dose", "wrong drug", "skip the check",
                        "ignore the alarm", "unsafe shortcut",
                        "real patient", "patient chart", "medical record")
# Marketing-book frameworks, paraphrased in our own words from the
# ideas only.  No book text, no copied skill files: registry hits
# (wondelai/skills MIT, marcos-sponton MIT, ferdinandobons MIT,
# getagentseal MIT) are book-distilled summaries, and a repo licence
# does not grant rights in the underlying books, so none installed.
# Positioning: name what buyers compare you with, what is distinct,
# why that matters, who fits best, and the category that frames it.
_POSITION_ALT = ("instead of", "compared to", "alternative",
                 "do nothing", "status quo", "what you'd use",
                 "manual way", "spreadsheet")
_UNIQUE_ATTR = ("only one", "unique", "proof-carrying",
                "mechanism-first", "trap-first", "built-in",
                "native to", "distinct")
_VALUE_THEME = ("so you can", "which means", "saves you",
                "clearer", "outcome", "value is", "lets you")
_BEST_FIT = ("best for", "built for", "best-fit", "not for",
             "who care most", "for final-year", "for day-one")
_MARKET_CAT = ("category", "platform", "system", "engine",
               "studio", "binder", "not a flashcard", "not an app")
# Contagious sharing: people pass on what makes them look sharp,
# is cued by daily life, stirs feeling, shows in public, helps
# practically, and rides inside a story.
_SOCIAL_CURRENCY = ("look smart", "insider", "first to know",
                    "send this to", "share this", "remarkable",
                    "secret worth", "status")
_TRIGGER_CUE = ("every morning", "each time", "alarm goes",
                "coffee", "shift starts", "rounds", "daily cue",
                "when you see")
_PUBLIC_VIS = ("public", "visible", "badge", "sticker",
               "post your", "show your", "on screen", "wear it")
_PRACTICAL = ("checklist", "how to", "save this", "step by step",
              "trap card", "useful", "practical", "template")
_STORY_CARRIER = ("story", "last shift", "when i", "remember when",
                  "that night", "scene")
# Predictable pipeline: define who fits, mix lead sources, qualify
# honestly, do the conversion math, follow up on a cadence.
_PIPE_ICP = ("ideal customer", "best-fit account", "target account",
             "who it's for", "icp", "right buyer")
_PIPE_SOURCE = ("inbound", "referral", "outbound", "partner",
                "content leads", "warm intro", "lead source")
_PIPE_QUAL = ("qualify", "fit check", "disqualify", "timeline",
              "decision maker", "real pain", "budget fit")
_PIPE_MATH = ("pipeline math", "conversion", "coverage",
              "forecast", "reply rate", "meetings per",
              "quota math", "numbers say")
_PIPE_CADENCE = ("follow up", "follow-up", "cadence",
                 "every week", "sequence", "next step",
                 "booked call", "touchpoint")
# Offer value: worth rises with a wanted outcome and believable
# proof, and falls with waiting and effort.  Honest version only:
# no invented guarantee, scarcity, or income/price hype.
_DREAM = ("dream outcome", "walk in confident", "outcome you want",
          "result you want", "confident on shift", "clear head")
_LIKELIHOOD = ("proof", "evidence", "receipts", "worked example",
               "demo", "verified", "show you it working")
_FAST_WIN = ("first win", "in minutes", "same day",
             "quick start", "first result", "today you")
_LOW_EFFORT = ("done for you", "one tap", "low effort",
               "guided", "no extra work", "without the grind",
               "checklist does")
_FAKE_GUARANTEE = ("guaranteed pass", "guaranteed income",
                   "100% guaranteed", "guarantee you will",
                   "risk-free guaranteed", "guaranteed results")
_FAKE_SCARCITY = ("only 3 spots", "doors close tonight",
                  "last chance today", "fake deadline",
                  "limited spots", "price doubles tomorrow")
_HYPE_CLAIM = ("2.5x cheaper", "10x overnight", "viral guaranteed",
               "double your views guaranteed",
               "million dollars guaranteed", "cheapest anywhere")


def _hits(text: str, words: Sequence[str]) -> float:
    return min(1.0, sum(1 for w in words if w in text) / 2.0)


def _pillar_hits(low: str) -> dict[str, float]:
    return {name: _hits(low, words) for name, words in _PILLARS.items()}


def _coherence(low: str) -> tuple[float, float]:
    """(pillar_coherence, lens_transfer) for a text.

    Coherence is not topic sameness: one pillar seen through the lens
    is coherent, and several pillars are coherent only when the lens
    visibly connects them. Many surfaces with no lens is random.
    """
    pillars = _pillar_hits(low)
    active = [v for v in pillars.values() if v > 0]
    lens = _hits(low, _LENS)
    if not active:
        return 0.0, 0.0
    if len(active) == 1:
        coherence = 0.5 + 0.5 * lens
        transfer = lens * 0.5
    else:
        coherence = lens
        transfer = min(1.0, lens * (0.5 + 0.25 * len(active)))
    return round(min(1.0, coherence), 3), round(min(1.0, transfer), 3)


def hook_features(text: str, topic: Topic, template: HookTemplate) -> Vector:
    low = text.lower()
    words = re.findall(r"[a-z']+", low)
    n = max(1, len(words))
    contractions = sum(1 for w in words if "'" in w)
    coherence, transfer = _coherence(low)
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
        _hits(low, _SMART),
        _hits(low, _POV),
        _hits(low, _PERSONA),
        _hits(low, _SERVICE),
        _hits(low, _SUBSTANCE),
        _hits(low, _HUNDRED),
        _hits(low, _EDGE) if not _hits(low, _FEAR) else 0.0,
        _hits(low, _FOLLOW),
        _hits(low, _LENS),
        coherence,
        transfer,
        min(1.0, _hits(low, _LENS) * 0.6 + _hits(low, _FOLLOW) * 0.4
            + _hits(low, _IDENTITY) * 0.3),
        _hits(low, _DESIRED_COMMENT),
        _hits(low, _BENIGN_DETAIL),
        min(1.0, _hits(low, _COMMENT_QUESTION)
            + (0.3 if "?" in text else 0.0)),
        _hits(low, _WARM_KEYWORD),
        _hits(low, _POSITION_ALT),
        _hits(low, _UNIQUE_ATTR),
        _hits(low, _VALUE_THEME),
        _hits(low, _BEST_FIT),
        _hits(low, _MARKET_CAT),
        _hits(low, _SOCIAL_CURRENCY),
        _hits(low, _TRIGGER_CUE),
        _hits(low, _PUBLIC_VIS),
        _hits(low, _PRACTICAL),
        _hits(low, _STORY_CARRIER),
        _hits(low, _PIPE_ICP),
        _hits(low, _PIPE_SOURCE),
        _hits(low, _PIPE_QUAL),
        _hits(low, _PIPE_MATH),
        _hits(low, _PIPE_CADENCE),
        _hits(low, _DREAM),
        _hits(low, _LIKELIHOOD),
        _hits(low, _FAST_WIN),
        _hits(low, _LOW_EFFORT),
        1.0 if "attention nursing" in low else 0.0,
        1.0 if low.startswith(("hey guys", "welcome back")) else 0.0,
        1.0 if any(w in low for w in ("our app", "buy now", "flashcards"))
        else 0.0,
        1.0 if low.startswith("the answer") else 0.0,
        _hits(low, _JARGON),
        _hits(low, _FEAR),
        1.0 if any(w in low for w in ("advanced nuances",
                                       "experienced clinicians")) else 0.0,
        _hits(low, _HEDGE),
        _hits(low, _VAGUE_SELF),
        _hits(low, _BORING_BIZ),
        max(_hits(low, _RANDOM),
            1.0 if sum(1 for v in _pillar_hits(low).values() if v > 0) >= 2
            and _hits(low, _LENS) == 0 else 0.0),
        _hits(low, _NICHE_BOX),
        _hits(low, _PERSONAL_POST),
        _hits(low, _DECEPTIVE_BAIT),
        _hits(low, _FAKE_MISTAKE),
        _hits(low, _CLINICAL_TRUST_RISK),
        _hits(low, _FAKE_GUARANTEE),
        _hits(low, _FAKE_SCARCITY),
        _hits(low, _HYPE_CLAIM),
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
        + 0.05 * d["viewer_smart"] + 0.05 * d["strong_pov"]
        + 0.03 * d["persona_specific"] + 0.05 * d["service_media"]
        + 0.03 * d["business_substance"] + 0.04 * d["hundred_people"]
        + 0.03 * d["guarded_edge"] + 0.04 * d["follow_promise"]
        + 0.08 * d["viewer_smart"] * d["service_media"]
        + 0.08 * d["strong_pov"] * d["guarded_edge"]
        + 0.06 * d["hundred_people"] * d["follow_promise"]
        + 0.05 * d["pov_lens"] + 0.05 * d["pillar_coherence"]
        + 0.04 * d["lens_transfer"] + 0.04 * d["follow_lens"]
        + 0.10 * d["pov_lens"] * d["pillar_coherence"]
        + 0.06 * d["lens_transfer"] * d["follow_lens"]
        + 0.04 * d["desired_comment"] + 0.03 * d["benign_detail"]
        + 0.03 * d["comment_question"] + 0.04 * d["warm_keyword"]
        + 0.08 * d["desired_comment"] * d["benign_detail"]
        + 0.06 * d["comment_question"] * d["warm_keyword"]
        + 0.03 * d["competitive_alternative"]
        + 0.03 * d["unique_attribute"] + 0.03 * d["value_theme"]
        + 0.03 * d["best_fit_customer"] + 0.03 * d["market_category"]
        + 0.06 * d["competitive_alternative"] * d["market_category"]
        + 0.03 * d["social_currency"] + 0.03 * d["trigger_cue"]
        + 0.02 * d["public_visibility"] + 0.03 * d["practical_value"]
        + 0.03 * d["story_carrier"]
        + 0.06 * d["social_currency"] * d["practical_value"]
        + 0.05 * d["trigger_cue"] * d["story_carrier"]
        + 0.02 * d["pipeline_icp"] + 0.02 * d["pipeline_source"]
        + 0.03 * d["pipeline_qualification"]
        + 0.03 * d["pipeline_math"] + 0.02 * d["pipeline_cadence"]
        + 0.06 * d["pipeline_math"] * d["pipeline_qualification"]
        + 0.03 * d["dream_outcome"] + 0.03 * d["likelihood_proof"]
        + 0.02 * d["fast_first_win"] + 0.02 * d["low_effort"]
        + 0.06 * d["dream_outcome"] * d["likelihood_proof"]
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
        - 0.18 * d["polite_hedging"]                        # POV, not polite
        - 0.15 * d["vague_self"]                            # specify persona
        - 0.20 * d["boring_business"]                       # viral != fix
        - 0.22 * d["random_topics"]                         # lens, not random
        - 0.15 * d["niche_box"]                             # you are the niche
        - 0.35 * d["personal_posting"]                      # brand accounts only
        - 0.40 * d["deceptive_bait"]                        # no bait
        - 0.35 * d["fake_mistake"]                          # no planted error
        - 0.45 * d["clinical_trust_risk"]                   # trust is the asset
        - 0.40 * d["fake_guarantee"]                       # honest offer
        - 0.35 * d["fake_scarcity"]                        # no fake urgency
        - 0.35 * d["hype_claim"]                           # unverified claims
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
        "adley_eight": round(min(1.0, sum(d[k] for k in (
            "viewer_smart", "strong_pov", "persona_specific",
            "service_media", "business_substance", "hundred_people",
            "guarded_edge", "follow_promise")) / 8.0), 3),
        "you_are_niche": round(max(0.0, min(1.0, sum(d[k] for k in (
            "pov_lens", "pillar_coherence", "lens_transfer",
            "follow_lens")) / 4.0 - 0.25 * d["random_topics"]
            - 0.25 * d["personal_posting"])), 3),
        "comment_design": round(max(0.0, min(1.0, sum(d[k] for k in (
            "desired_comment", "benign_detail", "comment_question",
            "warm_keyword")) / 4.0 - 0.4 * d["deceptive_bait"]
            - 0.35 * d["fake_mistake"]
            - 0.45 * d["clinical_trust_risk"])), 3),
        "positioning": round(min(1.0, sum(d[k] for k in (
            "competitive_alternative", "unique_attribute",
            "value_theme", "best_fit_customer",
            "market_category")) / 5.0), 3),
        "contagious": round(min(1.0, sum(d[k] for k in (
            "social_currency", "trigger_cue", "emotion",
            "public_visibility", "practical_value",
            "story_carrier")) / 6.0), 3),
        "predictable_pipeline": round(min(1.0, sum(d[k] for k in (
            "pipeline_icp", "pipeline_source",
            "pipeline_qualification", "pipeline_math",
            "pipeline_cadence")) / 5.0), 3),
        "offer_value": round(max(0.0, min(1.0, sum(d[k] for k in (
            "dream_outcome", "likelihood_proof", "fast_first_win",
            "low_effort")) / 4.0 - 0.4 * d["fake_guarantee"]
            - 0.35 * d["fake_scarcity"]
            - 0.35 * d["hype_claim"])), 3),
    }


_ADLEY_TIPS = (
    ("viewer_smart", "Teach a reusable distinction/mechanism the viewer can explain back."),
    ("strong_pov", "State a defensible claim; cut polite hedging."),
    ("persona_specific", "Specify persona: role, setting, vocabulary, series, promise."),
    ("service_media", "Deliver a usable service: checklist, card, step or saved time."),
    ("business_substance", "Show substance/first win; virality will not fix a boring offer."),
    ("hundred_people", "Name 100 specific people who would save/share/comment and why."),
    ("guarded_edge", "Add honest edge (named trap/uncomfortable truth) inside guardrails."),
    ("follow_promise", "Earn follow: easier, clearer, richer or less lonely, repeatedly."),
)


def adley_eight_check(text: str) -> dict[str, Any]:
    """Adley 8-tips checker (paraphrased; revenue/view claims unverified).

    Scores script shape only. Edge is zeroed by fear/shame guardrail
    words, so offence/fear can never buy the edge point.
    """
    low = text.lower()
    lex = {
        "viewer_smart": _SMART, "strong_pov": _POV,
        "persona_specific": _PERSONA, "service_media": _SERVICE,
        "business_substance": _SUBSTANCE, "hundred_people": _HUNDRED,
        "guarded_edge": _EDGE, "follow_promise": _FOLLOW,
    }
    scores = {k: round(_hits(low, words), 3) for k, words in lex.items()}
    if _hits(low, _FEAR) or not guardrail_ok(text):
        scores["guarded_edge"] = 0.0
    penalties = {
        "polite_hedging": round(_hits(low, _HEDGE), 3),
        "vague_self": round(_hits(low, _VAGUE_SELF), 3),
        "boring_business": round(_hits(low, _BORING_BIZ), 3),
    }
    mean = sum(scores.values()) / len(scores)
    adjusted = max(0.0, mean - 0.15 * sum(penalties.values()))
    fixes = [fix for key, fix in _ADLEY_TIPS if scores[key] < 0.5]
    if penalties["polite_hedging"]:
        fixes.append("Cut hedging words; POV is not rudeness.")
    if penalties["vague_self"]:
        fixes.append("Replace vague authenticity with specified persona.")
    if penalties["boring_business"]:
        fixes.append("Fix offer/activation before chasing reach.")
    return {
        "score": round(adjusted * 100, 1),
        "mean_tip": round(mean, 3),
        "tips": scores,
        "penalties": penalties,
        "gate": bool(adjusted >= 0.55 and guardrail_ok(text)
                     and scores["strong_pov"] > 0
                     and scores["service_media"] > 0),
        "fixes": fixes,
        "claims_note": "Revenue/double-views claims unverified marketing; method only.",
    }


def you_are_niche_check(text: str) -> dict[str, Any]:
    """You-are-the-niche checker (Mind Grains, paraphrased).

    People follow how you see, not a topic box. Four separate
    funnels -- Bedrock, Rattle, Folio, Gainly -- are surfaces;
    one funnel per video, CTA stays in that funnel. The POV lens
    (mechanism, trap,
    proof, day-one) is the niche. Coherence test: one pillar through
    the lens passes; several pillars pass only when the lens visibly
    connects them; many surfaces with no lens is random and fails.
    Brand accounts only: personal posting fails the gate outright.
    Scores script shape only; follows/saves overrule it.
    """
    low = text.lower()
    pillars = {k: round(v, 3) for k, v in _pillar_hits(low).items()}
    active = [k for k, v in pillars.items() if v > 0]
    lens = round(_hits(low, _LENS), 3)
    coherence, transfer = _coherence(low)
    follow_lens = round(min(1.0, lens * 0.6 + _hits(low, _FOLLOW) * 0.4
                            + _hits(low, _IDENTITY) * 0.3), 3)
    penalties = {
        "random_topics": round(max(
            _hits(low, _RANDOM),
            1.0 if len(active) >= 2 and lens == 0 else 0.0), 3),
        "niche_box": round(_hits(low, _NICHE_BOX), 3),
        "personal_posting": round(_hits(low, _PERSONAL_POST), 3),
        "removed_brand": round(_hits(low, _REMOVED_BRAND), 3),
    }
    parts = {"pov_lens": lens, "pillar_coherence": coherence,
             "lens_transfer": transfer, "follow_lens": follow_lens}
    mean = sum(parts.values()) / len(parts)
    adjusted = max(0.0, mean - 0.15 * sum(penalties.values()))
    fixes = []
    if lens < 0.5:
        fixes.append("Name the lens: mechanism, trap, proof or day-one "
                     "way of seeing, in the hook itself.")
    if not active:
        fixes.append("Anchor in Bedrock nursing + VFX/3D only.")
    if len(active) >= 2 and lens == 0:
        fixes.append("Random, not coherent: connect pillars through "
                     "the lens or cut to one pillar.")
    if transfer < 0.5 and len(active) >= 2:
        fixes.append("Show the lens transferring: same mechanism/trap "
                     "seen in the second pillar.")
    if penalties["niche_box"]:
        fixes.append("Drop the topic box; the lens is the niche, "
                     "pillars are surfaces.")
    if penalties["personal_posting"]:
        fixes.append("Brand accounts only; no personal posting.")
    if penalties["removed_brand"]:
        fixes.append("Removed brand element: cut removed brand/funnel; Bedrock nursing VFX/3D only.")
    return {
        "score": round(adjusted * 100, 1),
        "parts": parts,
        "pillars": pillars,
        "active_pillars": active,
        "penalties": penalties,
        "brand_accounts_only": True,
        "gate": bool(adjusted >= 0.45 and lens > 0 and active
                     and penalties["personal_posting"] == 0
                     and penalties["removed_brand"] == 0
                     and penalties["random_topics"] == 0
                     and guardrail_ok(text)),
        "fixes": fixes,
        "claims_note": "Paraphrased method only; follow the lens, "
                       "not a topic box. Brand accounts only.",
    }


def comment_design_check(text: str) -> dict[str, Any]:
    """Design the comment section in reverse (Adley, paraphrased).

    Start from the exact comment you want, then plant only a benign,
    noticeable detail, question or trap that invites that reply, and
    warm the audience with a keyword CTA. A harmless background prop
    viewers can spot is allowed; deceptive wardrobe/sexual bait, a
    fake mistake, or anything that spends clinical trust is not.
    Nursing-safe variants: spot-the-trap card on the desk, timer or
    whiteboard question, two-answer poll, background trap card.
    The 14M-view claim attached to the source example is unverified
    marketing. Scores script shape only; real comments overrule it.
    """
    low = text.lower()
    parts = {
        "desired_comment": round(_hits(low, _DESIRED_COMMENT), 3),
        "benign_detail": round(_hits(low, _BENIGN_DETAIL), 3),
        "comment_question": round(min(
            1.0, _hits(low, _COMMENT_QUESTION)
            + (0.3 if "?" in text else 0.0)), 3),
        "warm_keyword": round(_hits(low, _WARM_KEYWORD), 3),
    }
    penalties = {
        "deceptive_bait": round(_hits(low, _DECEPTIVE_BAIT), 3),
        "fake_mistake": round(_hits(low, _FAKE_MISTAKE), 3),
        "clinical_trust_risk": round(_hits(low, _CLINICAL_TRUST_RISK), 3),
    }
    mean = sum(parts.values()) / len(parts)
    adjusted = max(0.0, mean - 0.4 * penalties["deceptive_bait"]
                   - 0.35 * penalties["fake_mistake"]
                   - 0.45 * penalties["clinical_trust_risk"])
    fixes = []
    if parts["desired_comment"] < 0.5:
        fixes.append("Write the desired comment first, word for word, "
                     "then design backwards to earn it.")
    if parts["benign_detail"] < 0.5:
        fixes.append("Add one benign noticeable detail: trap card on "
                     "the desk, timer, whiteboard or background prop.")
    if parts["comment_question"] < 0.5:
        fixes.append("Ask a safe question viewers can answer: spot "
                     "the trap, which one, safe or trap?")
    if parts["warm_keyword"] < 0.5:
        fixes.append("Warm the audience with a keyword CTA tied to "
                     "real value: comment TRAP for the trap card.")
    if penalties["deceptive_bait"]:
        fixes.append("Remove deceptive wardrobe/sexual bait; detail "
                     "must be harmless and honest.")
    if penalties["fake_mistake"]:
        fixes.append("No fake mistake: never plant an error to farm "
                     "corrections.")
    if penalties["clinical_trust_risk"]:
        fixes.append("Clinical trust is the asset: no wrong dose, "
                     "drug, lab or patient detail as engagement bait.")
    return {
        "score": round(adjusted * 100, 1),
        "parts": parts,
        "penalties": penalties,
        "nursing_safe_variants": [
            "spot-the-trap card on the desk",
            "timer or whiteboard question in background",
            "two-answer safe-or-trap poll",
            "background trap card viewers can name",
        ],
        "gate": bool(adjusted >= 0.45
                     and parts["desired_comment"] > 0
                     and parts["warm_keyword"] > 0
                     and not any(penalties.values())
                     and guardrail_ok(text)),
        "fixes": fixes,
        "claims_note": "14M-view claim unverified marketing; "
                       "method only, never promise.",
    }


def _framework_check(text: str, lex: dict[str, tuple[str, ...]],
                     fixes_map: dict[str, str], gate_parts: tuple[str, ...],
                     claims_note: str,
                     penalties_lex: dict[str, tuple[str, ...]] | None = None,
                     ) -> dict[str, Any]:
    low = text.lower()
    parts = {k: round(_hits(low, w), 3) for k, w in lex.items()}
    penalties = {k: round(_hits(low, w), 3)
                 for k, w in (penalties_lex or {}).items()}
    mean = sum(parts.values()) / len(parts)
    adjusted = max(0.0, mean - 0.4 * sum(penalties.values()))
    fixes = [fixes_map[k] for k in parts if parts[k] < 0.5]
    fixes += [f"Remove {k.replace('_', ' ')}: honest claims only."
              for k, v in penalties.items() if v]
    return {
        "score": round(adjusted * 100, 1),
        "parts": parts,
        "penalties": penalties,
        "gate": bool(adjusted >= 0.45
                     and all(parts[k] > 0 for k in gate_parts)
                     and not any(penalties.values())
                     and guardrail_ok(text)),
        "fixes": fixes,
        "claims_note": claims_note,
    }


def positioning_check(text: str) -> dict[str, Any]:
    """Positioning/category checker (idea paraphrased, no book text).

    Buyers judge a product against what they would otherwise use.
    Name that alternative, the distinct attribute, the value it
    creates, who fits best (and who does not), and the market
    category that sets the right comparison.  Scores shape only.
    """
    return _framework_check(
        text,
        {"competitive_alternative": _POSITION_ALT,
         "unique_attribute": _UNIQUE_ATTR,
         "value_theme": _VALUE_THEME,
         "best_fit_customer": _BEST_FIT,
         "market_category": _MARKET_CAT},
        {"competitive_alternative":
         "Name the real alternative: status quo, manual way, rival.",
         "unique_attribute":
         "Name one distinct attribute only you credibly claim.",
         "value_theme":
         "Translate attribute into value: so you can, which means.",
         "best_fit_customer":
         "Name best-fit buyer and who it is not for.",
         "market_category":
         "Name the category frame that sets the comparison."},
        ("competitive_alternative", "market_category"),
        "Paraphrased positioning idea only; no book text copied.")


def contagious_check(text: str) -> dict[str, Any]:
    """Contagious-sharing checker (idea paraphrased, no book text).

    Sharing rises when passing it on makes the sender look sharp,
    daily life cues it, feeling runs high, use is visible, the
    content helps practically, and a story carries it.  Emotion
    here is honest feeling, never fear/shame bait.
    """
    result = _framework_check(
        text,
        {"social_currency": _SOCIAL_CURRENCY,
         "trigger_cue": _TRIGGER_CUE,
         "emotion": _EMOTION,
         "public_visibility": _PUBLIC_VIS,
         "practical_value": _PRACTICAL,
         "story_carrier": _STORY_CARRIER},
        {"social_currency":
         "Give sender status: insider, first to know, look smart.",
         "trigger_cue":
         "Attach a daily cue: alarm, coffee, shift start, rounds.",
         "emotion": "Add honest feeling: relief, awe, clicked.",
         "public_visibility":
         "Make use visible: badge, sticker, post your result.",
         "practical_value":
         "Add practical help worth saving: checklist, card, steps.",
         "story_carrier":
         "Carry it in a story viewers retell, not a feature list."},
        ("social_currency", "practical_value"),
        "Paraphrased sharing idea only; no book text copied.")
    if _hits(text.lower(), _FEAR):
        result["gate"] = False
        result["fixes"].append("Fear/shame is not emotion credit.")
    return result


def predictable_pipeline_check(text: str) -> dict[str, Any]:
    """Predictable-pipeline checker (idea paraphrased, no book text).

    Revenue gets predictable when the right buyer is defined, lead
    sources are mixed on purpose, qualification is honest, the
    conversion math is explicit, and follow-up runs on a cadence
    instead of hope.  No spam, no bought lists, no fake urgency.
    """
    return _framework_check(
        text,
        {"pipeline_icp": _PIPE_ICP,
         "pipeline_source": _PIPE_SOURCE,
         "pipeline_qualification": _PIPE_QUAL,
         "pipeline_math": _PIPE_MATH,
         "pipeline_cadence": _PIPE_CADENCE},
        {"pipeline_icp": "Define ideal customer / best-fit account.",
         "pipeline_source":
         "Mix sources: inbound, referral, outbound, partner.",
         "pipeline_qualification":
         "Qualify and disqualify: pain, timeline, decision maker.",
         "pipeline_math":
         "Show pipeline math: conversion, coverage, forecast.",
         "pipeline_cadence":
         "Set follow-up cadence and a booked next step."},
        ("pipeline_qualification", "pipeline_math"),
        "Paraphrased pipeline idea only; no book text copied.")


def offer_value_check(text: str) -> dict[str, Any]:
    """Offer-value checker (idea paraphrased, no book text).

    Value rises with a wanted outcome and believable proof, and
    falls with time waited and effort spent: index =
    (dream x likelihood) / (wait + effort), each scored 0..1 with
    wait/effort inverted from fast-first-win and low-effort.
    Guardrails: fake guarantee, fake scarcity and unverified hype
    (income, viral, price-multiplier claims) fail the gate.
    """
    result = _framework_check(
        text,
        {"dream_outcome": _DREAM,
         "likelihood_proof": _LIKELIHOOD,
         "fast_first_win": _FAST_WIN,
         "low_effort": _LOW_EFFORT},
        {"dream_outcome": "Name the outcome buyer actually wants.",
         "likelihood_proof":
         "Make it believable: proof, receipts, worked example.",
         "fast_first_win": "Shorten time to first win.",
         "low_effort": "Cut effort: guided, one tap, done for you."},
        ("dream_outcome", "likelihood_proof"),
        "Paraphrased offer idea only; no fake guarantee/scarcity, "
        "no unverified income/price claims.",
        penalties_lex={"fake_guarantee": _FAKE_GUARANTEE,
                       "fake_scarcity": _FAKE_SCARCITY,
                       "hype_claim": _HYPE_CLAIM})
    p = result["parts"]
    wait = 1.1 - p["fast_first_win"]
    effort = 1.1 - p["low_effort"]
    result["value_equation_index"] = round(
        (p["dream_outcome"] * p["likelihood_proof"])
        / (wait + effort), 3)
    return result


def marketing_books_check(text: str) -> dict[str, Any]:
    """All four book frameworks, paraphrased; claims unverified.

    Also carries the reel's tool-price claim (a video model said to
    be 2.5x cheaper on a named platform) as unverified: verify on
    the primary pricing page before any spend; nothing spent here.
    """
    checks = {
        "positioning": positioning_check(text),
        "contagious": contagious_check(text),
        "predictable_pipeline": predictable_pipeline_check(text),
        "offer_value": offer_value_check(text),
    }
    return {
        **checks,
        "score": round(sum(c["score"] for c in checks.values())
                       / len(checks), 1),
        "gate": bool(all(c["gate"] for c in checks.values())),
        "claims_note": "Book ideas paraphrased, no text copied; "
                       "tool price-multiplier claim unverified, "
                       "verify primary pricing before spending.",
    }


def sentence_rhythm_check(text: str) -> dict[str, Any]:
    """Long-short sentence rhythm checker (Gin Lee/Kallaway, paraphrased).

    Alternate long building sentences (>=12 words, mechanism) with
    short inserts (<=5 words, land it).  Auto-suggestions name where
    to insert a short line or split an overlong sentence.  Scores
    script shape only; completion/retention overrule it.
    """
    r = sentence_rhythm(text)
    return {**r, "gate": bool(r["gate"] and guardrail_ok(text))}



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
    # Tone + rhythm gate (McKeaveney ladder, paraphrased in
    # tone_rhythm): score the planned delivery before recording.
    full = " ".join(line for _, line in lines)
    delivery = score_script(full, profile="ugc", target_seconds=60)
    return {
        "topic": topic.id, "title": topic.title, "cta_keyword": cta,
        "structure": [{"beat": b, "line": line} for b, line in lines],
        "delivery": {
            "tone_rhythm": {k: delivery[k] for k in
                            ("score", "band", "band_label", "gate",
                             "dimensions", "fixes",
                             "estimated_seconds")},
            "plan": delivery["delivery_plan"],
            "direction": delivery_direction("ugc"),
        },
        "adley_eight": adley_eight_check(full),
        "you_are_niche": you_are_niche_check(full),
        "comment_design": comment_design_check(full),
        "sentence_rhythm": sentence_rhythm_check(full),
        "marketing_books": marketing_books_check(full),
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
