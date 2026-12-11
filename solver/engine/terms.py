"""Brief terms embedded as defaults (the Platform dataset only references a terms file).

Annual earthquake payout exceedance probabilities per tier (>=25%, >=50%, >=75%, 100%) and
the conditional trigger probabilities between the two countries.
"""

DEFAULT_TIERS = {
    "KGZ": (0.03883, 0.02331, 0.01790, 0.01184),
    "TJK": (0.03925, 0.01743, 0.01332, 0.01043),
}
# Pr(TJK triggers | KGZ triggers), Pr(KGZ triggers | TJK triggers)
DEFAULT_COND = {("KGZ", "TJK"): 0.075, ("TJK", "KGZ"): 0.074}

ALIASES = {"KG": "KGZ", "TJ": "TJK", "KYRGYZ REPUBLIC": "KGZ", "TAJIKISTAN": "TJK"}


def canon(code):
    c = str(code).strip().upper()
    return ALIASES.get(c, c)
