"""The original source of this module is gone. Run the saved 3.12 bytecode."""
import marshal
from pathlib import Path

_blob = Path(__file__).resolve().parent / "_compiled.pyc"
exec(marshal.loads(_blob.read_bytes()[16:]), globals())
