"""Convert notebook/pawpledge.py (percent format) to notebook/pawpledge.ipynb."""
import json, re, pathlib
root = pathlib.Path(__file__).resolve().parent.parent
src = (root / "notebook" / "pawpledge.py").read_text()
cells, cur, kind = [], [], None
def flush():
    global cur, kind
    if kind is None: return
    body = "\n".join(cur).strip("\n")
    if kind == "markdown":
        body = "\n".join(re.sub(r"^# ?", "", l) for l in body.split("\n"))
        cells.append({"cell_type": "markdown", "metadata": {}, "source": body.splitlines(True)})
    elif body:
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": body.splitlines(True)})
    cur = []
for line in src.split("\n"):
    if line.startswith("# %%"):
        flush(); kind = "markdown" if "[markdown]" in line else "code"
    else:
        cur.append(line)
flush()
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(root / "notebook" / "pawpledge.ipynb").write_text(json.dumps(nb, indent=1))
print("cells:", len(cells))
