"""work_v1_long uses the work_v1 client unchanged: this file loads it (and its judges) from the sibling work_v1."""
import importlib.util
import pathlib
import sys

_WORK = pathlib.Path(__file__).resolve().parent.parent / "work_v1"
if str(_WORK) not in sys.path:
    sys.path.append(str(_WORK))
_spec = importlib.util.spec_from_file_location("work_v1_client", _WORK / "work_client.py")
_mod = importlib.util.module_from_spec(_spec)
sys.modules["work_v1_client"] = _mod  # dataclasses look their module up here
_spec.loader.exec_module(_mod)
globals().update({k: v for k, v in vars(_mod).items() if not k.startswith("__")})
HERE = pathlib.Path(__file__).resolve().parent
