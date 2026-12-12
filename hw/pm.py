#!/usr/bin/env python3
"""Work tracker for the chip. State lives in blocks.toml beside this file.

A track is a path of steps: research, then the decision, then the hardware.
The research log is the [[log]] entries at the end of the same file.
Who owns each step is in owners.toml, one line per step.

  ./pm.py                      every track
  ./pm.py next [--owner X]     steps in progress or ready to start
  ./pm.py set ID FIELD VALUE   ID is track.step; FIELD is status, owner or note
  ./pm.py owners               rebuild owners.toml after steps change; names are kept
  ./pm.py check                bad references, cycles, log entries, disagreement with stub.args
  ./pm.py md                   markdown table
  ./pm.py json                 data for the project page
  ./pm.py pull SRC             fold status edits made on the page into blocks.toml
"""
import argparse, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(HERE, "blocks.toml")
OWNERS = os.path.join(os.path.dirname(HERE), "owners.toml")  # repo root; hw/owners.toml links to it
STUBS = os.path.join(HERE, "rtl", "stub.args")
STATUSES = ("todo", "doing", "review", "done")
TYPES = ("research", "decision", "design", "rtl", "hardware", "verify", "test")
KINDS = ("result", "question", "decision", "reference")
MARK = {"done": "x", "doing": ">", "review": "?", "next": "*", "waiting": "-", "later": " "}
STEP_KEYS = ("id", "title", "type", "status", "owner", "note", "needs", "files")
OWNERS_HEAD = """\
# Who is working on what. The project page shows these names.
# To take a step, put your name between its quotes and commit to main.
# Several people: "aditi, ananya". Status and notes are in blocks.toml.
# ./pm.py owners rebuilds this list after steps change; names are kept.
"""


def link(s):
    # "label https://url": the URL is the last word
    m = re.match(r"(?:(.*\S)\s+)?(https?://\S+)$", s.strip())
    return {"label": m.group(1) or m.group(2), "url": m.group(2)} if m else {"label": s, "url": ""}


def fold(text):
    # lines join into one block. A new block starts at a blank line, at a line starting
    # with "- " (a bullet), and at an unindented line after a bullet (the next topic).
    blocks, fresh, bullet = [], True, False
    for raw in text.split("\n"):
        line = " ".join(raw.split())
        if not line:
            fresh = True
        elif line.startswith("- ") or fresh or (bullet and not raw[:1].isspace()):
            blocks.append(line)
            fresh, bullet = False, line.startswith("- ")
        else:
            blocks[-1] += " " + line
    return "\n".join(blocks)


def read_owners():
    # owners.toml: one `track.step = "name"` per line
    out = {}
    if not os.path.exists(OWNERS):
        return out
    for n, line in enumerate(open(OWNERS), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r'([\w-]+\.[\w-]+)\s*=\s*"([^"]*)"', line)
        if not m:
            sys.exit(f"owners.toml:{n}: cannot parse: {line}")
        out[m.group(1)] = m.group(2).strip()
    return out


def write_owners(tracks, owners):
    width = max(len(s["id"]) for t in tracks for s in t["steps"])
    out = [OWNERS_HEAD]
    for t in tracks:
        out.append(f"\n# {t['title']}\n")
        for s in t["steps"]:
            name = owners.get(s["id"], "").replace('"', "'")
            out.append(f'{s["id"]:<{width}} = "{name}"'.ljust(width + 14) + f"  # {s['title']}\n")
    open(OWNERS, "w").write("".join(out))


def owns(s, who):
    return who in [n.strip().lower() for n in s["owner"].split(",")]


def load():
    # the subset blocks.toml uses: [track], [track.step] and [[log]] tables; strings,
    # """ text (paragraphs and "- " bullets, see fold) and lists of strings
    tracks, log, cur = [], [], None
    lines = open(DB).read().split("\n")
    n = 0
    while n < len(lines):
        line = lines[n].strip()
        n += 1
        if not line or line.startswith("#"):
            continue
        if line == "[[log]]":
            cur = {"date": "", "kind": "", "step": "", "title": "", "body": "", "links": []}
            log.append(cur)
            continue
        m = re.match(r"\[([\w-]+)(?:\.([\w-]+))?\]$", line)
        if m:
            tid, sid = m.groups()
            track = next((t for t in tracks if t["id"] == tid), None)
            if sid is None:
                if track:
                    sys.exit(f"blocks.toml:{n}: duplicate track '{tid}'")
                cur = {"id": tid, "title": tid, "goal": "", "steps": []}
                tracks.append(cur)
            else:
                if track is None:
                    sys.exit(f"blocks.toml:{n}: step '{tid}.{sid}' comes before its track")
                full = tid + "." + sid
                if any(s["id"] == full for s in track["steps"]):
                    sys.exit(f"blocks.toml:{n}: duplicate step '{full}'")
                cur = {"id": full, "title": sid, "type": "", "status": "todo", "owner": "",
                       "note": "", "needs": [], "files": []}
                track["steps"].append(cur)
            continue
        m = re.match(r"(\w+)\s*=\s*(.+)$", line)
        if not m or cur is None:
            sys.exit(f"blocks.toml:{n}: cannot parse: {line}")
        k, v = m.groups()
        if k == "owner":
            sys.exit(f"blocks.toml:{n}: owners go in owners.toml")
        if v.startswith('"""'):
            v = v[3:]
            while '"""' not in v:
                if n >= len(lines):
                    sys.exit(f'blocks.toml:{n}: unclosed """')
                v += "\n" + lines[n]
                n += 1
            cur[k] = fold(v.split('"""')[0])
            continue
        while v.startswith("[") and not v.rstrip().endswith("]"):
            if n >= len(lines):
                sys.exit(f"blocks.toml:{n}: unclosed list")
            v += "\n" + lines[n]
            n += 1
        vals = re.findall(r'"((?:[^"\\]|\\.)*)"', v)
        cur[k] = vals if v.startswith("[") else (vals[0] if vals else "")
    for e in log:
        e["links"] = [link(s) for s in e["links"]]
    owners = read_owners()
    for t in tracks:
        for s in t["steps"]:
            s["owner"] = owners.get(s["id"], "")
    return tracks, log


def index(tracks):
    steps, prev = {}, {}
    for t in tracks:
        last = None
        for s in t["steps"]:
            steps[s["id"]] = s
            prev[s["id"]] = last
            last = s["id"]
    return steps, prev


def state(steps, prev, s):
    if s["status"] != "todo":
        return s["status"]
    p = prev[s["id"]]
    if p and steps[p]["status"] != "done":
        return "later"
    if any(steps[n]["status"] != "done" for n in s["needs"] if n in steps):
        return "waiting"
    return "next"


def show(tracks, steps, prev, keep):
    for t in tracks:
        rows = [s for s in t["steps"] if keep(s)]
        if not rows:
            continue
        done = sum(s["status"] == "done" for s in t["steps"])
        print(f"\n{t['title']}  {done}/{len(t['steps'])}")
        for s in rows:
            wait = [n for n in s["needs"] if n in steps and steps[n]["status"] != "done"]
            tail = f"  <- {', '.join(wait)}" if wait and s["status"] != "done" else ""
            print(f"  [{MARK[state(steps, prev, s)]}] {s['id']:<20}{s['type']:<10}"
                  f"{s['owner'] or '-':<9}{s['title']}{tail}")
    print("\n  [x] done  [>] doing  [?] review  [*] up next  [-] waiting on another track  [ ] later")


def check(tracks, steps, prev, log):
    errs = []
    for e in log:
        at = f"log {e['date']} '{e['title']}'"
        if not re.match(r"\d{4}-\d\d-\d\d$", e["date"]):
            errs.append(f"{at}: date must be YYYY-MM-DD")
        if e["kind"] not in KINDS:
            errs.append(f"{at}: kind '{e['kind']}'")
        if not e["title"]:
            errs.append(f"{at}: needs a title")
        if e["step"] and e["step"] not in steps:
            errs.append(f"{at}: unknown step '{e['step']}'")
        for l in e["links"]:
            if not l["url"]:
                errs.append(f"{at}: link has no URL: {l['label']}")
    stale = sorted(set(read_owners()) ^ set(steps))
    if stale:
        errs.append(f"owners.toml does not match the steps ({', '.join(stale)}); run ./pm.py owners")
    for i, s in steps.items():
        if s["status"] not in STATUSES:
            errs.append(f"{i}: status '{s['status']}'")
        if s["type"] not in TYPES:
            errs.append(f"{i}: type '{s['type']}'")
        for n in s["needs"]:
            if n not in steps:
                errs.append(f"{i}: needs unknown '{n}'")
        for f in s["files"]:
            if not os.path.exists(os.path.join(HERE, f)):
                errs.append(f"{i}: missing file {f}")

    seen, stack = set(), []

    def walk(i):
        if i in stack:
            errs.append("cycle: " + " -> ".join(stack[stack.index(i):] + [i]))
            return
        if i in seen or i not in steps:
            return
        seen.add(i)
        stack.append(i)
        for n in ([prev[i]] if prev[i] else []) + steps[i]["needs"]:
            walk(n)
        stack.pop()

    for i in steps:
        walk(i)

    if os.path.exists(STUBS):
        stubs = {l.strip() for l in open(STUBS) if l.strip() and not l.startswith("#")}
        for i, s in steps.items():
            for f in s["files"]:
                if f in stubs and s["status"] in ("review", "done"):
                    errs.append(f"{i}: {s['status']} but {f} is still in stub.args")
        tracked = {f for s in steps.values() for f in s["files"]}
        for f in sorted(stubs - tracked):
            errs.append(f"stub.args lists {f}, which no step tracks")
    return errs


def set_field(i, field, value):
    if field not in ("status", "owner", "note"):
        sys.exit("field must be status, owner or note")
    if field == "status" and value not in STATUSES:
        sys.exit(f"status must be one of {', '.join(STATUSES)}")
    if "." not in i:
        sys.exit("ID must be track.step")
    if field == "owner":
        tracks = load()[0]
        steps = index(tracks)[0]
        if i not in steps:
            sys.exit(f"no step '{i}'")
        steps[i]["owner"] = value
        write_owners(tracks, {k: s["owner"] for k, s in steps.items()})
        print(f"{i}: owner = {value}")
        return
    text = open(DB).read()
    m = re.search(rf"^\[{re.escape(i)}\]\n(.*?)(?=^\[|\Z)", text, re.S | re.M)
    if not m:
        sys.exit(f"no step '{i}'")
    body = m.group(1)
    # the file format has no escapes, so keep quotes and backslashes out of values
    line = field + ' = "' + value.replace('"', "'").replace("\\", "/") + '"\n'
    # the old value may be a triple-quoted block
    old = (re.search(rf'^{field} = """.*?"""\n', body, re.S | re.M)
           or re.search(rf"^{field} = .*\n", body, re.M))
    if old:
        body2 = body[:old.start()] + line + body[old.end():]
    else:
        body2 = body.rstrip("\n") + "\n" + line + "\n"
    open(DB, "w").write(text[:m.start(1)] + body2 + text[m.end(1):])
    print(f"{i}: {field} = {value}")


def pull(src):
    if re.match(r"https?://", src):
        import urllib.request
        raw = urllib.request.urlopen(src, timeout=20).read().decode()
    else:
        raw = open(src).read()
    steps, _ = index(load()[0])
    n = 0
    for i, e in sorted(json.loads(raw).get("items", {}).items()):
        if i not in steps:
            print(f"skip unknown step '{i}'")
            continue
        if e.get("status") in STATUSES and e["status"] != steps[i]["status"]:
            set_field(i, "status", e["status"])
            n += 1
    print(f"{n} change(s) applied")


def md(tracks, steps, prev):
    print("| track | step | type | state | owner |")
    print("|---|---|---|---|---|")
    for t in tracks:
        for s in t["steps"]:
            print(f"| {t['title']} | {s['title']} | {s['type']} | {state(steps, prev, s)} | {s['owner']} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="status",
                    choices=["status", "next", "set", "owners", "check", "md", "json", "pull"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--owner")
    a = ap.parse_args()

    if a.cmd == "set":
        if len(a.args) < 3:
            sys.exit("usage: pm.py set ID FIELD VALUE")
        set_field(a.args[0], a.args[1], " ".join(a.args[2:]))
        return
    if a.cmd == "pull":
        if not a.args:
            sys.exit("usage: pm.py pull FILE_OR_URL")
        pull(a.args[0])
        return

    tracks, log = load()
    steps, prev = index(tracks)
    who = (a.owner or "").lower()
    if a.cmd == "status":
        show(tracks, steps, prev, lambda s: not who or owns(s, who))
    elif a.cmd == "next":
        # unowned steps are listed too, so they can be picked up
        show(tracks, steps, prev, lambda s: state(steps, prev, s) in ("next", "doing", "review")
             and (not who or not s["owner"] or owns(s, who)))
    elif a.cmd == "md":
        md(tracks, steps, prev)
    elif a.cmd == "owners":
        for i, name in sorted(read_owners().items()):
            if i not in steps and name:
                print(f"dropped {i} (was {name})")
        write_owners(tracks, {i: s["owner"] for i, s in steps.items()})
        print(f"wrote owners.toml  ({len(steps)} steps)")
    elif a.cmd == "json":
        out = [{"id": t["id"], "title": t["title"], "goal": t["goal"],
                "steps": [{k: s[k] for k in STEP_KEYS} for s in t["steps"]]} for t in tracks]
        print(json.dumps({"tracks": out, "log": log}, indent=1))
    elif a.cmd == "check":
        errs = check(tracks, steps, prev, log)
        print("\n".join(errs) if errs else f"ok  ({len(steps)} steps in {len(tracks)} tracks, {len(log)} log entries)")
        sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
