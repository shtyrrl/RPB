#!/usr/bin/env python3
"""Compatibility wrapper for evaluating checkpoints written by the V4 entry.

The training entry historically stored ``V4ConfigParser`` while it was loaded
as ``__main__``.  Registering that class on the evaluation process' main module
allows torch to deserialize those checkpoints without changing the original
evaluation code or rewriting model files.
"""

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FRAMEWORK_ROOT = ROOT / "darl_framework"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(FRAMEWORK_ROOT) not in sys.path:
    sys.path.insert(0, str(FRAMEWORK_ROOT))

from parse_config import ConfigParser  # noqa: E402


def main():
    current_main = sys.modules["__main__"]
    # Pickle only needs a compatible class at ``__main__.V4ConfigParser``.
    # The saved subclass adds output-path construction but no extra instance
    # representation, so the repository ConfigParser is the safe loader.
    setattr(current_main, "V4ConfigParser", ConfigParser)
    target = FRAMEWORK_ROOT / "test_ood_energy.py"
    sys.argv = [str(target), *sys.argv[1:]]
    # Execute in this module's globals so torch's ``__main__`` lookup keeps
    # seeing the compatibility alias above.  ``runpy(..., run_name='__main__')``
    # installs a temporary main namespace and loses that alias.
    namespace = globals()
    namespace["__file__"] = str(target)
    code = compile(target.read_bytes(), str(target), "exec")
    exec(code, namespace, namespace)


if __name__ == "__main__":
    main()
