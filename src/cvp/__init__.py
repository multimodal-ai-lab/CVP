"""CVP — calibrated variance propagation.

Importing the package quiets HuggingFace's model-loading chatter. Every CVP model
adds a `*_var` beside each parameter, so `from_pretrained` always reports hundreds of
"newly initialized" layer names — once per seed, per method, per job — for something that
is correct by construction and drowns the output that matters. Set CVP_HF_VERBOSE=1 to
get them back.

Two mechanisms, because either import order is possible: the env var is what
transformers reads when it is imported later, and the direct call covers the case
where it was already imported before this package.
"""

import os
import sys

if os.environ.get("CVP_HF_VERBOSE") != "1":
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    if "transformers" in sys.modules:
        sys.modules["transformers"].logging.set_verbosity_error()
