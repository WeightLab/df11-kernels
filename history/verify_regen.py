"""Check a filter-repo rewrite commit by commit: every old commit maps to a new one (or was dropped as empty), with the
same author, committer, dates and parents (mapped), the same message once the removed lines are taken out and quoted
hashes mapped, and the same
files with the same bytes, except the removed paths and blobs whose only difference is the listed text replacements.
Prints counts only (no file contents).

    python verify_regen.py OLD_REPO NEW_REPO COMMIT_MAP REPLACEMENTS

REPLACEMENTS is the file given to git filter-repo --replace-text (`old==>new` per line), kept out of the repository
because its left side is what was removed.
"""
import re
import subprocess
import sys

OLD, NEW, CMAP, REPL = sys.argv[1:5]
REMOVED_PATHS = {"cuda/pr43/CLAIMS.md", "pr43/CLAIMS.md"}
REPLACE = [tuple(x.encode() for x in line.rstrip("\n").split("==>")) for line in open(REPL) if "==>" in line]
ZERO = "0" * 40


def git(repo, *a, raw=False):
    out = subprocess.run(["git", "-C", repo, *a], capture_output=True, check=True).stdout
    return out if raw else out.decode()


def meta(repo, h):
    f = git(repo, "show", "-s", "--format=%an%x00%ae%x00%aI%x00%cn%x00%ce%x00%cI%x00%P", h).rstrip("\n").split("\0")
    return f[:6], f[6].split()


def files(repo, h):
    out = {}
    for line in git(repo, "ls-tree", "-r", "-z", h).split("\0"):
        if line:
            info, path = line.split("\t", 1)
            out[path] = info.split()[2]
    return out


cmap = {}
for line in open(CMAP):
    a, b = line.split()
    if a != "old":
        cmap[a] = b
old_commits = git(OLD, "rev-list", "--all").split()
counts = {"old commits": len(old_commits), "dropped (empty)": 0, "checked": 0, "files compared": 0,
          "blobs identical": 0, "blobs differing only by the replacements": 0, "paths removed": 0}
errors = []
for oh in old_commits:
    nh = cmap.get(oh)
    if nh is None:
        errors.append(f"{oh[:7]}: not in the commit map")
        continue
    if nh == ZERO:
        counts["dropped (empty)"] += 1
        continue
    (om, op), (nm, np_) = meta(OLD, oh), meta(NEW, nh)
    if om != nm:
        errors.append(f"{oh[:7]}: author/committer/dates differ")
    mapped = [cmap[p] for p in op if cmap.get(p) != ZERO]
    if mapped != np_:
        # a dropped parent is replaced by its own (mapped) parent: accept when every new parent is a mapped ancestor
        if not all(p in cmap.values() for p in np_):
            errors.append(f"{oh[:7]}: parents differ")
    omsg = git(OLD, "show", "-s", "--format=%B", oh)
    nmsg = git(NEW, "show", "-s", "--format=%B", nh)
    def remap(m):  # filter-repo rewrites quoted commit hashes to the new ones
        t = m.group(0)
        full = [o for o in cmap if o.startswith(t)]
        return cmap[full[0]][:len(t)] if len(full) == 1 and cmap[full[0]] != ZERO else t
    omsg = re.sub(r"\b[0-9a-f]{7,40}\b", remap, omsg)
    if re.sub(r"\n?Claude-Session: [^\n]*", "", omsg) != nmsg:
        errors.append(f"{oh[:7]}: message differs beyond the Claude-Session line")
    of, nf = files(OLD, oh), files(NEW, nh)
    if set(of) - REMOVED_PATHS != set(nf):
        errors.append(f"{oh[:7]}: file list differs")
    counts["paths removed"] += len(set(of) & REMOVED_PATHS)
    for path, nb in nf.items():
        counts["files compared"] += 1
        ob = of.get(path)
        if ob == nb:
            counts["blobs identical"] += 1
            continue
        a = git(OLD, "cat-file", "blob", ob, raw=True)
        for x, y in REPLACE:
            a = a.replace(x, y)
        if a == git(NEW, "cat-file", "blob", nb, raw=True):
            counts["blobs differing only by the replacements"] += 1
        else:
            errors.append(f"{oh[:7]} {path}: content differs beyond the replacements")
    counts["checked"] += 1
for k, v in counts.items():
    print(f"{k}: {v}")
print(f"errors: {len(errors)}")
for e in errors[:30]:
    print("  " + e)
sys.exit(1 if errors else 0)
