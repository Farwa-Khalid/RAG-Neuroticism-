"""
Update behavioral_evidence_schema.md and .json in place.

Run from the project root:

    python update_schemas.py            preview only, changes nothing
    python update_schemas.py --apply    writes, after saving .bak copies

In both files it (1) adds "frequency" to the worry and rumination schemas, (2) uses the
IPIP facet names Anger and Immoderation, and in the .md file only (3) marks example
values that the example sentence does not support as unknown.

The changes in (3) are research judgements. Read the preview and ask your
supervisor if you disagree with any of them.
"""

import json
import re
import shutil
import sys
from pathlib import Path

# (words in the example sentence, attributes it does not support)
UNSUPPORTED = [
    ("get my mind off it", ["negative_content"]),
    ("get upset immediately", ["intensity", "recovery"]),
    ("will notice my mistakes", ["perceived_judgment"]),
    ("handle anything", ["perceived_stress"]),
    ("make a small mistake",
     ["self_doubt", "self_criticism", "perceived_failure"]),
]


def add_frequency(text, construct, changes):
    block = re.search(
        rf"(?m)^[ \t]*{construct}:[ \t]*\n(?:(?:[ \t]*\w+)?[ \t]*\n)+",
        text,
    )

    if not block or "persistence" not in block.group(0):
        changes.append(f"NOT FOUND  {construct} schema list (edit by hand)")
        return text

    if re.search(r"(?m)^[ \t]*frequency[ \t]*$", block.group(0)):
        changes.append(f"ALREADY    {construct}: frequency")
        return text

    updated = re.sub(
        r"(?m)^([ \t]*)persistence",
        r"\1frequency\n\1persistence",
        block.group(0),
        count=1,
    )
    changes.append(f"CHANGE     {construct}: add frequency")

    return text[:block.start()] + updated + text[block.end():]


def mark_unknown(text, anchor, attribute, changes):
    start = text.find(anchor)

    if start == -1:
        changes.append(f"NOT FOUND  example '{anchor}'")
        return text

    match = re.compile(
        rf"(?m)^([ \t]*{attribute}[ \t]*=[ \t]*)(.+?)[ \t]*$"
    ).search(text, start)

    # Stay inside this example.
    if not match or match.start() - start > 1500:
        changes.append(f"NOT FOUND  {attribute} after '{anchor}'")
        return text

    if match.group(2) == "unknown":
        changes.append(f"ALREADY    {attribute} after '{anchor}'")
        return text

    changes.append(
        f"CHANGE     {attribute}: {match.group(2)} -> unknown "
        f"(example '{anchor}')"
    )

    return text[:match.start(2)] + "unknown" + text[match.end(2):]


def update(text):
    changes = []

    for construct in ("worry", "rumination"):
        text = add_frequency(text, construct, changes)

    for old, new in (("Angry Hostility", "Anger"),
                     ("Impulsiveness", "Immoderation")):
        count = text.count(old)
        changes.append(
            f"CHANGE     {old} -> {new} ({count} places)" if count
            else f"ALREADY    {old} not present"
        )
        text = text.replace(old, new)

    for anchor, attributes in UNSUPPORTED:
        for attribute in attributes:
            text = mark_unknown(text, anchor, attribute, changes)

    return text, changes


def update_json(text):
    changes = []

    for construct in ("worry", "rumination"):
        block = re.search(
            rf'"{construct}"\s*:\s*\{{[^{{}}]*?"attributes"\s*:\s*\[[^\]]*\]',
            text,
        )

        if not block or '"persistence"' not in block.group(0):
            changes.append(f"NOT FOUND  {construct} attributes (edit by hand)")
        elif '"frequency"' in block.group(0):
            changes.append(f"ALREADY    {construct}: frequency")
        else:
            updated = re.sub(
                r'(?m)^([ \t]*)"persistence"',
                r'\1"frequency",\n\1"persistence"',
                block.group(0),
                count=1,
            )

            if updated == block.group(0):
                updated = updated.replace(
                    '"persistence"', '"frequency", "persistence"', 1
                )

            text = text[:block.start()] + updated + text[block.end():]
            changes.append(f"CHANGE     {construct}: add frequency")

    for old, new in (('"angry_hostility"', '"anger"'),
                     ('"impulsiveness"', '"immoderation"')):
        changes.append(
            f"CHANGE     {old} -> {new}" if old in text
            else f"ALREADY    {old} not present"
        )
        text = text.replace(old, new)

    json.loads(text)  # Stop here rather than save a broken file.

    return text, changes


def process(path, updater, apply):
    raw = path.read_bytes().decode("utf-8")
    newline = "\r\n" if "\r\n" in raw else "\n"
    original = raw.replace("\r\n", "\n")
    text, changes = updater(original)

    print(f"\n{path}")
    print("\n".join(changes))

    if not apply or text == original:
        return

    backup = path.with_name(path.name + ".bak")

    if not backup.exists():
        shutil.copy2(path, backup)

    path.write_bytes(text.replace("\n", newline).encode("utf-8"))
    print(f"Saved. Original kept at {backup}")


def main():
    apply = "--apply" in sys.argv

    for name, updater in (
        ("behavioral_evidence_schema.md", update),
        ("behavioral_evidence_schema.json", update_json),
    ):
        paths = [
            p for p in Path.cwd().rglob(name) if ".venv" not in p.parts
        ]

        if len(paths) != 1:
            print(f"\nSKIPPED: expected one {name}, found: {paths}")
            continue

        process(paths[0], updater, apply)

    if not apply:
        print("\nPreview only. Add --apply to write these changes.")


if __name__ == "__main__":
    main()
