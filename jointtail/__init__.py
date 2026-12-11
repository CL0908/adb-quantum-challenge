"""jointtail: joint-tail risk of multi-country, multi-peril parametric covers (Phase 2 public layer).

    from jointtail import PoolSpec, Question, solve
    spec = PoolSpec.from_preset("adb-base")
    solve(spec, Question.exceedance(80e6))            # -> Answer (exact when the router can)
"""
__version__ = "0.1.0"

from .answer import Answer
from .questions import Question
from .spec import PoolSpec, load_spec, presets
from .router import solve, solve_request

__all__ = ["PoolSpec", "Question", "Answer", "solve", "solve_request", "load_spec", "presets", "__version__"]
