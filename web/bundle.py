"""Embed the worker with its module and licence notices in a classic script."""
import json
from pathlib import Path
import sys

solver, client, *notices = map(Path, sys.argv[1:])
worker = solver.read_text() + "\n" + Path("engine.js").read_text()
source = json.dumps(worker).replace("<", r"\u003c")
script = Path("client.js").read_text().replace("'/* worker */'", source)
header = ["Vertex", "PCG C++ headers, copyright 2014 Melissa O'Neill, Apache 2.0"]
header.extend(path.read_text() for path in notices)
client.write_text("/*!\n" + "\n".join(header) + "\n*/\n" + script)
