import os
import sys

# On Windows with Python 3.15, transformers crashed the process while loading CLIP in worker
# threads. Every model is loaded from this package, so this runs first; your own value wins.
if sys.platform == "win32":
    os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
