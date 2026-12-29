"""How good is the order in which the program lists the papers nobody has judged yet?
See README.md. Nothing here is part of the plugin."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The program is no installed package, so `evals.program` finds it by this.
sys.path.insert(0, str(ROOT / "skills" / "paper-survey" / "scripts"))
