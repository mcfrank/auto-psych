"""Write a variant theory file from a base file by exact text replacements (each must match once).

    python scripts/rsa/challenge/mk.py <base.py> <new name> "<docstring>" <old1> <new1> [<old2> <new2> ...]
"""
import re
import sys
from pathlib import Path

base, name, doc, *pairs = sys.argv[1:]
text = Path(base).read_text()
text = re.sub(r'^""".*?"""', lambda m: '"""' + doc + '"""', text, count=1, flags=re.S)
for old, new in zip(pairs[::2], pairs[1::2]):
    old, new = old.replace("\\n", "\n"), new.replace("\\n", "\n")
    if text.count(old) != 1:
        raise SystemExit(f"{name}: {old!r} occurs {text.count(old)} times in {base}")
    text = text.replace(old, new)
out = Path(base).with_name(name + ".py")
out.write_text(text)
print(out)
