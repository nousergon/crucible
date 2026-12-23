"""Facts this package shares with the rest of crucible.

The zip cannot carry their owners, so they are repeated here once, and
`tests/test_dispatcher_contract.py` fails when a copy differs from its owner.
"""

#: `crucible.config.DEFAULT_STACK_NAME`: the `system` tag, and the start of every name and page.
SYSTEM = "crucible-v2"

#: The crucible store's folder in its bucket.
STORE_ROOT = "crucible/"
#: `crucible.keys.DISPATCH_ROOT` and the names under it. The only folder this function writes.
DISPATCH_ROOT = STORE_ROOT + "runs/_dispatch/"
EXIT_RECORD_SUFFIX = ".exit.json"
BACKSTOP_ROOT = DISPATCH_ROOT + "weekly-backstop/"
BACKSTOP_EXHAUSTED_NAME = "exhausted.json"
TRADING_WAKE_ROOT = DISPATCH_ROOT + "trading-wake/"

#: `crucible.runner.MAX_ATTEMPTS`: a first run and one relaunch, never a loop.
MAX_ATTEMPTS = 2
#: `crucible.runner.SPOT_INTERRUPTION_REASON`: the only reason that adds an attempt.
SPOT_INTERRUPTION = "spot_interruption"

#: `crucible.weekly.ARC_JOB`, and the words its failure reason puts before the stage.
WEEKLY_JOB = "weekly"
FAILED_STAGE_WORDS = "weekly arc stage "
#: `crucible.replay.REPLAY_JOB`: reads its own universe and writes its own store.
REPLAY_JOB = "replay.full_universe"
#: Jobs the trader's own wheel runs, under the trader's own role.
TRADER_JOB_PREFIX = "trader."
#: The jobs whose failure page stops or endangers the day's trading.
TRADING_JOBS = ("trader.session", "trader.reconcile", "serve.daily", "data.daily")
