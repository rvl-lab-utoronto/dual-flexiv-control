"""Extract full Doxygen entries from the same Git objects used by the native build.

Run with the project Python after building the native controller. The output is
checked in so agents, wheels and worker builds need neither the SDK nor a network.
"""

import argparse
import json
from pathlib import Path
import re
import subprocess
import tomllib

from dual_flexiv_control.policy.rdk_docs import CATALOG, LICENSE, symbols


ROOT = Path(__file__).resolve().parents[1]
HEADERS = ROOT / "build/native-flexiv-rt/_deps/flexiv_rdk_headers-src"
COPYRIGHT = "Copyright (C) 2016-2025 Flexiv Ltd. All Rights Reserved."


def pins():
    cmake = (ROOT / "native/flexiv_rt_controller/CMakeLists.txt").read_text()
    revision = re.search(r"GIT_TAG\s+([0-9a-f]{40})\b", cmake)[1]
    version = re.search(r"flexivrdk\.__version__ == '([\d.]+)'", cmake)[1]
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    if f"flexivrdk=={version}" not in project["dependencies"]:
        raise ValueError("Native and Python RDK version pins differ")
    return version, revision


def _comment(raw):
    """Remove comment markers and soft line wrapping, retaining every Doxygen section."""
    lines = [re.sub(r"^\s*\* ?", "", line).strip() for line in raw.splitlines()]
    return re.sub(r"(?<=\S)\n(?!@|\n)", " ", "\n".join(lines).strip())


def _extract(header, url, wanted, entries):
    if COPYRIGHT not in header:
        raise ValueError(f"Review changed attribution for {url}")

    def add(name, start, end, doc, declaration):
        if name not in wanted:
            return
        if name in entries or not doc:
            raise ValueError(f"Missing or ambiguous RDK documentation for {name}")
        first = header.count("\n", 0, start) + 1
        last = header.count("\n", 0, end) + 1
        entries[name] = dict(signature=declaration, doc=doc, url=f"{url}#L{first}-L{last}")

    # Only accept a documented declaration directly inside the selected type.
    # An unrecognized header layout fails generation at the coverage check.
    types = r"^(class|struct|enum class) (\w+)\s*\{\n(.*?)^\};"
    for block in re.finditer(types, header, re.M | re.S):
        kind, owner, body = block.groups()
        if kind == "enum class":
            start = header.rindex("/**", 0, block.start())
            doc = _comment(header[start + 3:block.start()].strip().removesuffix("*/"))
            add(owner, start, block.end(), doc, block[0])
            continue
        for item in re.finditer(r"/\*\*(.*?)\*/\s*([^;]+;)", body, re.S):
            signature = " ".join(item[2].split())
            name = re.search(r"(\w+)\s*(?:\(|=)", signature)
            if name:
                add(f"{owner}.{name[1]}", block.start(3) + item.start(),
                    block.start(3) + item.end(), _comment(item[1]), signature)


def generate(checkout):
    version, revision = pins()

    def read(path):
        return subprocess.check_output(
            ["git", "-C", str(checkout), "show", f"{revision}:{path}"], encoding="utf-8")

    wanted, entries = symbols(), {}
    for stem in ("robot", "model", "gripper", "data", "mode"):
        path = f"include/flexiv/rdk/{stem}.hpp"
        url = f"https://github.com/flexivrobotics/flexiv_rdk/blob/{revision}/{path}"
        _extract(read(path), url, wanted, entries)
    if missing := wanted - entries.keys():
        raise ValueError(f"Missing pinned RDK declarations: {sorted(missing)}")
    notice = (f"{COPYRIGHT} Apache-2.0. Extracted and reformatted from the Flexiv RDK headers "
              "by scripts/build_rdk_docs.py. See LICENSE.flexiv-rdk.")
    catalog = dict(version=version, revision=revision, notice=notice, entries=entries)
    return {CATALOG: json.dumps(catalog, indent=2, sort_keys=True) + "\n", LICENSE: read("LICENSE")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=HEADERS)
    parser.add_argument("--check", action="store_true", help="Fail on drift without writing files")
    args = parser.parse_args()
    for path, content in generate(args.checkout).items():
        if args.check:
            if path.read_text(encoding="utf-8") != content:
                raise SystemExit(f"Stale {path}. Run scripts/build_rdk_docs.py")
        else:
            path.write_text(content, encoding="utf-8")
