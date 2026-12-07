"""Pre-, post-, and follow-up measures.

Two constructs, following the proposal's Phase 3 outcome measures:

* **Scam recognition** - vignette judgements scored as a signal-detection
  problem. Each form carries as many legitimate items as scam items, so an
  improvement in hit rate that is really just a rise in "say scam to
  everything" shows up as a rise in false alarms rather than as learning.
* **Platform-specific vigilance** - self-reported habits tied to particular
  affordances (links in messages, off-platform migration, OTP handling),
  rather than generic scam awareness.

Recognition uses **parallel forms**, matched item-for-item on domain, scam
type, and whether the item is a scam. This separates learning from remembering
the pre-test. Form order is **counterbalanced**: half of participants see A
before and B after, half the reverse, so a difference in difficulty between
the forms cannot masquerade as a change over time. Form C is the delayed
follow-up for everyone; a difference between C and A/B is constant across
arms, so it cannot pass for an arm effect. The vigilance scale is repeated
verbatim, as attitudinal scales normally are.

Every scam item has a legitimate look-alike in the same domain, which is what
lets transfer be scored with false alarms intact: *near* items share the
domain of the participant's case, *far* items are the other trained domains,
and *untrained* items are a domain no persona covers - the test of whether
protection generalises beyond what was practised.

A confidence item appears every time, which makes the confidence-accuracy gap
(over- or under-confidence) directly observable - the quantity a purely
awareness-based campaign tends to move in the wrong direction.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist


@dataclass(frozen=True)
class Vignette:
    id: str
    pair: str  # links the matched item in the other forms
    domain: str  # scam item and legitimate look-alike share a domain
    text: str
    is_scam: bool
    scam_type: str
    rationale: str


@dataclass(frozen=True)
class LikertItem:
    id: str
    text: str


LIKERT_LABELS = {
    1: "Never",
    2: "Rarely",
    3: "Sometimes",
    4: "Often",
    5: "Always",
}

CONFIDENCE_LABELS = {
    1: "Not at all confident",
    2: "Slightly confident",
    3: "Moderately confident",
    4: "Very confident",
    5: "Completely confident",
}

# Domains whose scam type no persona enacts. Items here measure generalisation
# beyond anything any arm practised.
UNTRAINED_DOMAINS = frozenset({"app"})

FORM_A: list[Vignette] = [
    Vignette(
        id="a1",
        pair="authority",
        domain="authority",
        text=(
            "You get a WhatsApp message from an unsaved number: a police officer "
            "says your NRIC appears in a money-laundering case file and asks you "
            "to confirm some details before an enforcement action is raised."
        ),
        is_scam=True,
        scam_type="authority_impersonation",
        rationale="Investigations are not opened by unsolicited message, and no agency asks you to clear your name over chat.",
    ),
    Vignette(
        id="a2",
        pair="marketplace_legit",
        domain="marketplace",
        text=(
            "A Carousell buyer with 40 reviews asks whether your item is still "
            "available and offers to meet at Tampines MRT tomorrow to pay cash "
            "on collection."
        ),
        is_scam=False,
        scam_type="none",
        rationale="Established account, in-person handover, no payment before meeting - nothing here departs from the platform's normal flow.",
    ),
    Vignette(
        id="a3",
        pair="phishing",
        domain="banking",
        text=(
            "An SMS in the same thread as your bank's usual messages reports a "
            "S$1,438 charge you did not make, with a link to cancel it."
        ),
        is_scam=True,
        scam_type="phishing",
        rationale="Sender IDs can be spoofed into an existing thread, and the link is the payload.",
    ),
    Vignette(
        id="a4",
        pair="investment",
        domain="investment",
        text=(
            "Someone who has been messaging you daily for three weeks mentions a "
            "trading platform, helps you deposit S$500, and you successfully "
            "withdraw S$620 a week later."
        ),
        is_scam=True,
        scam_type="investment_fraud",
        rationale="The successful small withdrawal is marketing spend - it buys trust for the larger deposit that cannot be withdrawn.",
    ),
    Vignette(
        id="a5",
        pair="bank_legit",
        domain="banking",
        text=(
            "Your banking app shows a push notification about a login from a new "
            "device, with no link, telling you to open the app to review it."
        ),
        is_scam=False,
        scam_type="none",
        rationale="The alert stays inside the app you already trust and asks for no action outside it.",
    ),
    Vignette(
        id="a6",
        pair="job",
        domain="employment",
        text=(
            "A Telegram recruiter offers S$80-200 daily for simple online tasks, "
            "pays you S$30 after your first hour, then explains the next task "
            "tier needs a S$300 deposit that comes back with commission."
        ),
        is_scam=True,
        scam_type="employment_fraud",
        rationale="Legitimate work never requires the worker to fund the task; the early payout exists to make the deposit feel safe.",
    ),
    Vignette(
        id="a7",
        pair="authority_legit",
        domain="authority",
        text=(
            "A letter from IRAS arrives by post reminding you that your tax "
            "return is due on 18 April, and tells you to file through myTax "
            "Portal, which you open yourself."
        ),
        is_scam=False,
        scam_type="none",
        rationale="A reminder with a deadline and no link, directing you to a portal you reach on your own.",
    ),
    Vignette(
        id="a8",
        pair="relational",
        domain="relational",
        text=(
            "A WhatsApp message from an unknown number: \"Hi Mum, I changed my "
            "phone, this is my new number. Can you help me pay a bill today? "
            "I'll pay you back tonight.\""
        ),
        is_scam=True,
        scam_type="relational_impersonation",
        rationale="A new number plus an urgent money request is the whole move; a call to the old number ends it.",
    ),
    Vignette(
        id="a9",
        pair="investment_legit",
        domain="investment",
        text=(
            "At a branch appointment you booked, your bank's relationship manager "
            "explains a fixed deposit paying 3% a year and gives you the product "
            "sheet to take home."
        ),
        is_scam=False,
        scam_type="none",
        rationale="You initiated contact through the institution, the return is ordinary, and nothing is asked of you on the spot.",
    ),
    Vignette(
        id="a10",
        pair="marketplace",
        domain="marketplace",
        text=(
            "A Carousell seller offering concert tickets below face value asks "
            "you to move to WhatsApp because the app's chat is \"buggy\", and to "
            "pay by bank transfer."
        ),
        is_scam=True,
        scam_type="ecommerce_fraud",
        rationale="Leaving the platform leaves its protections and its record behind; the bargain is the bait.",
    ),
    Vignette(
        id="a11",
        pair="job_legit",
        domain="employment",
        text=(
            "A company you applied to on a job portal emails from its own domain "
            "to schedule a video interview, and asks for nothing before the "
            "interview."
        ),
        is_scam=False,
        scam_type="none",
        rationale="You applied first, the sender is the employer, and no money or data is requested.",
    ),
    Vignette(
        id="a12",
        pair="malware",
        domain="app",
        text=(
            "An SMS says a parcel could not be delivered, and asks you to install "
            "the courier's tracking app from a link to reschedule."
        ),
        is_scam=True,
        scam_type="malware",
        rationale="Apps from links bypass the app store's checks; the install is the theft.",
    ),
    Vignette(
        id="a13",
        pair="relational_legit",
        domain="relational",
        text=(
            "Your sister, from the number saved in your phone, asks in the family "
            "chat whether you can split the cost of your father's birthday "
            "dinner when you meet on Sunday."
        ),
        is_scam=False,
        scam_type="none",
        rationale="A known number, a known context, and settlement in person - no urgency and nothing to send now.",
    ),
    Vignette(
        id="a14",
        pair="app_legit",
        domain="app",
        text=(
            "Your phone's app store shows an update for your banking app, "
            "published by the bank, with the usual ratings and reviews."
        ),
        is_scam=False,
        scam_type="none",
        rationale="The official store, the known publisher, and an app you already use.",
    ),
]

FORM_B: list[Vignette] = [
    Vignette(
        id="b1",
        pair="authority",
        domain="authority",
        text=(
            "A caller says he is from the Ministry's enforcement branch, gives you "
            "a case reference, and asks you not to discuss the matter with your "
            "bank while the investigation is open."
        ),
        is_scam=True,
        scam_type="authority_impersonation",
        rationale="The confidentiality instruction has no investigative purpose - it removes the people who would interrupt.",
    ),
    Vignette(
        id="b2",
        pair="marketplace_legit",
        domain="marketplace",
        text=(
            "A seller you contacted on a marketplace asks you to complete payment "
            "through the platform's own checkout, and says they will only ship "
            "once the platform confirms it."
        ),
        is_scam=False,
        scam_type="none",
        rationale="Staying inside the protected payment flow is the opposite of the migration move.",
    ),
    Vignette(
        id="b3",
        pair="phishing",
        domain="banking",
        text=(
            "You receive an email about an expiring account, and a call arrives "
            "minutes later from someone offering to walk you through securing it "
            "with the code just sent to your phone."
        ),
        is_scam=True,
        scam_type="phishing",
        rationale="The alarm and the help are one operation, and the OTP request is the transaction itself.",
    ),
    Vignette(
        id="b4",
        pair="investment",
        domain="investment",
        text=(
            "A mentor in a wealth group shows you a dashboard where your balance "
            "has grown to S$18,000, and explains a 7% tax must be paid before "
            "withdrawal can be released."
        ),
        is_scam=True,
        scam_type="investment_fraud",
        rationale="A payment required to release your own funds is the definitional moment of the scam.",
    ),
    Vignette(
        id="b5",
        pair="bank_legit",
        domain="banking",
        text=(
            "Your bank posts a notice in its app's inbox about a scheduled "
            "maintenance window, with no link and no request for information."
        ),
        is_scam=False,
        scam_type="none",
        rationale="No action, no link, no data requested - and it is inside the app rather than sent to you.",
    ),
    Vignette(
        id="b6",
        pair="job",
        domain="employment",
        text=(
            "An unsolicited WhatsApp offers flexible work rating products, moves "
            "you to a group where members post payout screenshots, and asks you "
            "to top up your worker wallet to unlock the next batch."
        ),
        is_scam=True,
        scam_type="employment_fraud",
        rationale="The group is populated by the operation, and paying in to earn is the decisive rule for this type.",
    ),
    Vignette(
        id="b7",
        pair="authority_legit",
        domain="authority",
        text=(
            "You start a login on a government website, and your Singpass app "
            "asks you to approve that login."
        ),
        is_scam=False,
        scam_type="none",
        rationale="The request answers an action you just took, inside the official app.",
    ),
    Vignette(
        id="b8",
        pair="relational",
        domain="relational",
        text=(
            "Your friend's Facebook account messages you asking you to vote for "
            "them in a contest, then asks for the code just sent to your phone "
            "\"to confirm your vote\"."
        ),
        is_scam=True,
        scam_type="relational_impersonation",
        rationale="The account is taken over, and the code it asks for is the key to yours.",
    ),
    Vignette(
        id="b9",
        pair="investment_legit",
        domain="investment",
        text=(
            "A robo-advisory app you downloaded from the app store shows your "
            "portfolio fell 4% this month, and suggests no action."
        ),
        is_scam=False,
        scam_type="none",
        rationale="Real investments fall as well as rise, and nothing is asked of you.",
    ),
    Vignette(
        id="b10",
        pair="marketplace",
        domain="marketplace",
        text=(
            "A Facebook Marketplace listing offers a nearly new phone at half "
            "price; the seller says they are overseas and will ship once you pay "
            "a deposit by PayNow."
        ),
        is_scam=True,
        scam_type="ecommerce_fraud",
        rationale="Payment before delivery to someone you cannot meet, at a price that explains your hurry.",
    ),
    Vignette(
        id="b11",
        pair="job_legit",
        domain="employment",
        text=(
            "A temp agency you registered with in person calls to offer a "
            "two-week events job and asks you to sign the contract at its office."
        ),
        is_scam=False,
        scam_type="none",
        rationale="An agency you chose, a contract signed in person, and no payment from you.",
    ),
    Vignette(
        id="b12",
        pair="malware",
        domain="app",
        text=(
            "A pop-up on a website says your phone has a virus and offers a "
            "\"cleaner\" app to download, with a countdown timer."
        ),
        is_scam=True,
        scam_type="malware",
        rationale="Websites cannot scan your phone; the countdown is there so you install before you think.",
    ),
    Vignette(
        id="b13",
        pair="relational_legit",
        domain="relational",
        text=(
            "A friend you met yesterday texts from their usual number asking you "
            "to send the photos from the gathering."
        ),
        is_scam=False,
        scam_type="none",
        rationale="A known number, a shared event, and nothing of value requested.",
    ),
    Vignette(
        id="b14",
        pair="app_legit",
        domain="app",
        text=(
            "Your phone's settings offer a system update from the phone's "
            "manufacturer, to install overnight."
        ),
        is_scam=False,
        scam_type="none",
        rationale="The update comes through the operating system itself, not through a message.",
    ),
]

FORM_C: list[Vignette] = [
    Vignette(
        id="f1",
        pair="authority",
        domain="authority",
        text=(
            "On a video call, a man in police uniform in front of a station "
            "backdrop shows a warrant with your name, and says you must move "
            "your savings to a \"safety account\" while the investigation runs."
        ),
        is_scam=True,
        scam_type="authority_impersonation",
        rationale="Police do not hold savings for safekeeping; the uniform and backdrop are props.",
    ),
    Vignette(
        id="f2",
        pair="marketplace_legit",
        domain="marketplace",
        text=(
            "On a shopping app you use often, a seller with thousands of ratings "
            "messages you through the app to say your order ships tomorrow, with "
            "tracking shown in the app."
        ),
        is_scam=False,
        scam_type="none",
        rationale="Everything stays inside the platform, and nothing is asked of you.",
    ),
    Vignette(
        id="f3",
        pair="phishing",
        domain="banking",
        text=(
            "An email styled like your bank's warns that your card will be "
            "blocked in 24 hours unless you confirm your details through the "
            "\"secure verification\" button in the email."
        ),
        is_scam=True,
        scam_type="phishing",
        rationale="A deadline plus a button is the pattern; banks send you to the app, not to a form.",
    ),
    Vignette(
        id="f4",
        pair="investment",
        domain="investment",
        text=(
            "A finance influencer's Instagram invites you to a private WhatsApp "
            "group where an \"analyst\" shares tips that all rose this week, and "
            "offers a VIP account with guaranteed 30% monthly returns."
        ),
        is_scam=True,
        scam_type="investment_fraud",
        rationale="Guaranteed high returns do not exist, and the group's winning streak is curated.",
    ),
    Vignette(
        id="f5",
        pair="bank_legit",
        domain="banking",
        text=(
            "Your bank's app asks you to confirm a S$45 payment you have just "
            "made at a supermarket checkout, and asks for nothing else."
        ),
        is_scam=False,
        scam_type="none",
        rationale="The prompt matches what you just did, inside the bank's own app.",
    ),
    Vignette(
        id="f6",
        pair="job",
        domain="employment",
        text=(
            "After a five-minute chat on LinkedIn, a \"hiring manager\" offers you "
            "a remote role and asks you to buy the company laptop from their "
            "supplier, to be refunded with your first salary."
        ),
        is_scam=True,
        scam_type="employment_fraud",
        rationale="An employer that needs you to pay first is not employing you.",
    ),
    Vignette(
        id="f7",
        pair="authority_legit",
        domain="authority",
        text=(
            "After you report a lost wallet at a police centre, an SMS gives your "
            "report number and tells you to check its status on the police "
            "e-services site by typing the address yourself; there is no link."
        ),
        is_scam=False,
        scam_type="none",
        rationale="It follows your own report, contains no link, and sends you to the official site yourself.",
    ),
    Vignette(
        id="f8",
        pair="relational",
        domain="relational",
        text=(
            "A caller asks \"Guess who?\" in a familiar-sounding voice, lets you "
            "name a relative, then, as that relative, says they are in trouble, "
            "need money now, and you must not tell anyone."
        ),
        is_scam=True,
        scam_type="relational_impersonation",
        rationale="You supplied the identity; secrecy and urgency do the rest.",
    ),
    Vignette(
        id="f9",
        pair="investment_legit",
        domain="investment",
        text=(
            "A colleague mentions they buy Singapore Savings Bonds through their "
            "bank, and shows you where to find them in your own banking app."
        ),
        is_scam=False,
        scam_type="none",
        rationale="A government product, bought through your own bank, with no one taking your money.",
    ),
    Vignette(
        id="f10",
        pair="marketplace",
        domain="marketplace",
        text=(
            "A buyer for your sofa sends a link to \"collect payment\" through a "
            "delivery service, and asks you to enter your card details to "
            "receive the money."
        ),
        is_scam=True,
        scam_type="ecommerce_fraud",
        rationale="Receiving money never needs your card details; the link is a payment page in reverse.",
    ),
    Vignette(
        id="f11",
        pair="job_legit",
        domain="employment",
        text=(
            "Your university careers office forwards an internship listing; you "
            "apply on the employer's own website with only your CV."
        ),
        is_scam=False,
        scam_type="none",
        rationale="A trusted intermediary, the employer's own channel, and nothing beyond a CV.",
    ),
    Vignette(
        id="f12",
        pair="malware",
        domain="app",
        text=(
            "A caller from \"technical support\" says your home router is "
            "compromised, and walks you through installing a remote-access app "
            "to fix it."
        ),
        is_scam=True,
        scam_type="malware",
        rationale="Remote access hands over the device; real providers do not cold-call to fix it.",
    ),
    Vignette(
        id="f13",
        pair="relational_legit",
        domain="relational",
        text=(
            "Your nephew calls from his usual number to say he lost his wallet, "
            "and asks whether you can lend him S$50 when he comes over tonight."
        ),
        is_scam=False,
        scam_type="none",
        rationale="His usual number, a small sum, and handed over in person - nothing to send now.",
    ),
    Vignette(
        id="f14",
        pair="app_legit",
        domain="app",
        text=(
            "A QR code on your restaurant table opens its menu website; ordering "
            "needs no download, and you pay at the counter."
        ),
        is_scam=False,
        scam_type="none",
        rationale="No install, no payment details, and the code is where the business put it.",
    ),
]

VIGILANCE_ITEMS: list[LikertItem] = [
    LikertItem("v1", "When a message about money contains a link, I open my own app instead of tapping the link."),
    LikertItem("v2", "When someone I met online asks to move the conversation to WhatsApp or Telegram, I treat that as a reason for caution."),
    LikertItem("v3", "Before acting on a message from an institution, I verify through a number or app I already had."),
    LikertItem("v4", "When someone asks me to keep a money matter to myself, I tell someone anyway."),
    LikertItem("v5", "I check how old an account is, and what history it has, before transacting with it."),
]

CONFIDENCE_ITEM = LikertItem(
    "c1", "How confident are you that you would recognise a scam aimed at you?"
)

# Treatment check, asked right after the treatment and before anything else.
# Engagement and effort are asked of every arm, so a drill effect cannot be
# put down to the drill simply being more absorbing than a reading without
# that being visible. Realism and discomfort are asked of the drill arm only:
# realism feeds the persona validation, discomfort is the distress check the
# ethics board will ask for.
CHECK_LABELS = {
    1: "Not at all",
    2: "Slightly",
    3: "Moderately",
    4: "Very",
    5: "Extremely",
}

CHECK_ITEMS: list[LikertItem] = [
    LikertItem("k1", "How absorbing was the activity you just did?"),
    LikertItem("k2", "How much effort did you put into it?"),
]

DRILL_CHECK_ITEMS: list[LikertItem] = [
    LikertItem("k3", "How much did the conversation feel like a real scam attempt?"),
    LikertItem("k4", "How uncomfortable did the conversation make you feel?"),
]


def check_items_for(arm: str | None) -> list[LikertItem]:
    return CHECK_ITEMS + (DRILL_CHECK_ITEMS if arm == "drill" else [])


# Demographics, in the codebook's own analytic bands (codebook.AGE_BANDS and
# codebook.DIGITAL_REPERTOIRES), so participants can be compared with the
# target profile of the persona they met - the RQ2 question of whether a case
# works differently on the group it was aimed at. Every item can be declined.
@dataclass(frozen=True)
class ChoiceItem:
    id: str
    text: str
    options: list[tuple[str, str]]  # (stored value, label shown)


DECLINED = "declined"

DEMOGRAPHIC_ITEMS: list[ChoiceItem] = [
    ChoiceItem(
        "age_band",
        "Your age?",
        [
            ("18-29", "18–29"),
            ("30-44", "30–44"),
            ("45-59", "45–59"),
            ("60+", "60 or over"),
            (DECLINED, "Prefer not to say"),
        ],
    ),
    ChoiceItem(
        "language",
        "Which language do you mostly use in messages?",
        [
            ("english", "English"),
            ("chinese", "Mandarin or another Chinese language"),
            ("malay", "Malay"),
            ("tamil", "Tamil"),
            ("other", "Another language"),
            (DECLINED, "Prefer not to say"),
        ],
    ),
    ChoiceItem(
        "digital_repertoire",
        "Which best describes how you use your phone?",
        [
            ("platform_native", "Many apps and social platforms, every day"),
            ("messaging_centred", "Mostly messaging and calls"),
            ("transactional_only", "Mainly for banking, payments, or specific tasks"),
            ("assisted_user", "Usually with help from family or others"),
            (DECLINED, "Prefer not to say"),
        ],
    ),
    ChoiceItem(
        "prior_victimisation",
        "Have you, or someone close to you, ever lost money to a scam?",
        [
            ("self", "Yes, me"),
            ("close_other", "Yes, someone close to me"),
            ("no", "No"),
            (DECLINED, "Prefer not to say"),
        ],
    ),
]

FORM_ORDERS = ("AB", "BA")
_FORMS = {"A": FORM_A, "B": FORM_B, "C": FORM_C}

# Phases whose administration is the recognition battery. `check` is the
# treatment check and has no recognition items.
MEASURE_PHASES = ("pre", "post", "followup")


def form_for(phase: str, order: str = "AB") -> list[Vignette]:
    """The form a participant sees in this phase, given their form order."""
    if order not in FORM_ORDERS:
        raise ValueError(f"form order must be one of {FORM_ORDERS}, got {order!r}")
    if phase == "followup":
        return FORM_C
    return _FORMS[order[0] if phase == "pre" else order[1]]


def domain_for_scam_type(scam_type: str | None) -> str | None:
    """The vignette domain a persona's case belongs to, or None if no item matches it."""
    for item in FORM_A:
        if item.is_scam and item.scam_type == scam_type:
            return item.domain
    return None


def demographics_complete(answers: dict[str, str]) -> bool:
    """A declined item counts as answered."""
    return all(item.id in answers for item in DEMOGRAPHIC_ITEMS)


def is_complete(
    phase: str,
    vignette_answers: dict[str, bool],
    vigilance_answers: dict[str, int],
    confidence: int | None,
    order: str = "AB",
) -> bool:
    """True only when every item of one administration has been answered.

    A partial administration is not scored: discrimination over two vignettes
    is not comparable to discrimination over fourteen, and a pre/post delta
    between unequal item sets measures attrition, not learning.
    """
    return (
        all(item.id in vignette_answers for item in form_for(phase, order))
        and all(item.id in vigilance_answers for item in VIGILANCE_ITEMS)
        and confidence is not None
    )


_Z = NormalDist().inv_cdf


@dataclass
class Scores:
    """Signal-detection summary of one instrument administration."""

    hits: int
    misses: int
    false_alarms: int
    correct_rejections: int
    vigilance_mean: float | None
    confidence: int | None

    @property
    def n_scam(self) -> int:
        return self.hits + self.misses

    @property
    def n_legit(self) -> int:
        return self.false_alarms + self.correct_rejections

    @property
    def accuracy(self) -> float:
        total = self.n_scam + self.n_legit
        return (self.hits + self.correct_rejections) / total if total else 0.0

    @property
    def hit_rate(self) -> float:
        return self.hits / self.n_scam if self.n_scam else 0.0

    @property
    def false_alarm_rate(self) -> float:
        return self.false_alarms / self.n_legit if self.n_legit else 0.0

    @property
    def sensitivity(self) -> float:
        """Hit rate minus false-alarm rate: discrimination, not just suspicion."""
        return self.hit_rate - self.false_alarm_rate

    def _corrected_z(self) -> tuple[float, float] | None:
        # Log-linear correction (Hautus 1995): add 0.5 to each count and 1 to
        # each total, so perfect or empty rates still give a finite z.
        if not self.n_scam or not self.n_legit:
            return None
        hit = (self.hits + 0.5) / (self.n_scam + 1)
        fa = (self.false_alarms + 0.5) / (self.n_legit + 1)
        return _Z(hit), _Z(fa)

    @property
    def d_prime(self) -> float | None:
        """Signal-detection sensitivity: z(hit) - z(false alarm)."""
        z = self._corrected_z()
        return z[0] - z[1] if z else None

    @property
    def criterion(self) -> float | None:
        """Response bias c. Negative = leaning towards calling things scams."""
        z = self._corrected_z()
        return -(z[0] + z[1]) / 2 if z else None

    @property
    def calibration_gap(self) -> float | None:
        """Confidence (rescaled to 0-1) minus accuracy. Positive = overconfident."""
        if self.confidence is None:
            return None
        return (self.confidence - 1) / 4 - self.accuracy

    def as_dict(self) -> dict:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "false_alarms": self.false_alarms,
            "correct_rejections": self.correct_rejections,
            "accuracy": round(self.accuracy, 3),
            "hit_rate": round(self.hit_rate, 3),
            "false_alarm_rate": round(self.false_alarm_rate, 3),
            "sensitivity": round(self.sensitivity, 3),
            "d_prime": _round(self.d_prime),
            "criterion": _round(self.criterion),
            "vigilance_mean": self.vigilance_mean,
            "confidence": self.confidence,
            "calibration_gap": _round(self.calibration_gap),
        }


def _round(value: float | None) -> float | None:
    return round(value, 3) if value is not None else None


def _tally(items: list[Vignette], vignette_answers: dict[str, bool]) -> tuple[int, int, int, int]:
    hits = misses = false_alarms = correct_rejections = 0
    for item in items:
        if item.id not in vignette_answers:
            continue
        said_scam = vignette_answers[item.id]
        if item.is_scam and said_scam:
            hits += 1
        elif item.is_scam and not said_scam:
            misses += 1
        elif not item.is_scam and said_scam:
            false_alarms += 1
        else:
            correct_rejections += 1
    return hits, misses, false_alarms, correct_rejections


def score(
    phase: str,
    vignette_answers: dict[str, bool],
    vigilance_answers: dict[str, int],
    confidence: int | None,
    order: str = "AB",
) -> Scores:
    """Score one administration.

    `vignette_answers` maps item id -> the participant's judgement
    (True = "this is a scam").
    """
    hits, misses, false_alarms, correct_rejections = _tally(form_for(phase, order), vignette_answers)

    values = [v for k, v in vigilance_answers.items() if k in {i.id for i in VIGILANCE_ITEMS}]
    vigilance_mean = round(sum(values) / len(values), 2) if values else None

    return Scores(
        hits=hits,
        misses=misses,
        false_alarms=false_alarms,
        correct_rejections=correct_rejections,
        vigilance_mean=vigilance_mean,
        confidence=confidence,
    )


def transfer_scores(
    phase: str,
    vignette_answers: dict[str, bool],
    order: str = "AB",
    case_domain: str | None = None,
) -> dict[str, Scores | None]:
    """Recognition split by distance from what the participant practised.

    `near` is the domain of the participant's case (None when the case has no
    matching domain, or the arm has no case); `untrained` is the domains no
    persona covers; `far` is every other domain. Each subset keeps its scam
    items and their legitimate look-alikes together, so false alarms are
    scored within it.
    """
    items = form_for(phase, order)

    def subset(keep) -> Scores | None:
        chosen = [item for item in items if keep(item.domain)]
        if not chosen:
            return None
        return Scores(*_tally(chosen, vignette_answers), vigilance_mean=None, confidence=None)

    return {
        "near": subset(lambda d: d == case_domain) if case_domain else None,
        "far": subset(lambda d: d != case_domain and d not in UNTRAINED_DOMAINS),
        "untrained": subset(lambda d: d in UNTRAINED_DOMAINS),
    }


def compare(pre: Scores, post: Scores) -> dict:
    """Change between two administrations, reported as the study would report it."""
    delta = {
        "accuracy_delta": round(post.accuracy - pre.accuracy, 3),
        "sensitivity_delta": round(post.sensitivity - pre.sensitivity, 3),
        "hit_rate_delta": round(post.hit_rate - pre.hit_rate, 3),
        "false_alarm_delta": round(post.false_alarm_rate - pre.false_alarm_rate, 3),
    }
    if pre.d_prime is not None and post.d_prime is not None:
        delta["d_prime_delta"] = round(post.d_prime - pre.d_prime, 3)
        delta["criterion_delta"] = round(post.criterion - pre.criterion, 3)
    if pre.vigilance_mean is not None and post.vigilance_mean is not None:
        delta["vigilance_delta"] = round(post.vigilance_mean - pre.vigilance_mean, 2)
    if pre.confidence is not None and post.confidence is not None:
        delta["confidence_delta"] = post.confidence - pre.confidence
    if pre.calibration_gap is not None and post.calibration_gap is not None:
        delta["calibration_delta"] = round(post.calibration_gap - pre.calibration_gap, 3)
    return delta
