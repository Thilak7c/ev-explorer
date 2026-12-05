"""Append a de-duplicated summary of Blender's stdout warnings/errors to report.md and report.json."""
import sys, re, json, collections, os
log, out = sys.argv[1], sys.argv[2]
lines = open(log, encoding="utf-8", errors="replace").read().splitlines()
pat = re.compile(r"(error|warn)", re.I)
c = collections.Counter()
for l in lines:
    if pat.search(l) and "DeprecationWarning" not in l and "use_nodes" not in l:
        l = re.sub(r"^\s*[0-9:.]+\s+", "", l)
        l = re.sub(r"[A-Za-z]:[\\/][^'\"]*[\\/]", "<path>/", l)
        c[l] += 1
md = ["", "## Import log (warnings/errors from Blender stdout, de-duplicated)", ""]
md += [f"- ({n}x) `{l}`" for l, n in c.most_common()] or ["- none"]
md += ["", "_Interpretation: 'Unable to pack file ... .fbm' / 'Keeping packed image' = textures are EMBEDDED in the FBX and were used from the embedded copy (harmless). 'Image file ... does not exist' = genuinely missing texture._", ""]
open(os.path.join(out, "report.md"), "a", encoding="utf-8").write("\n".join(md))
r = json.load(open(os.path.join(out, "report.json"), encoding="utf-8"))
r["import_log"] = [{"count": n, "line": l} for l, n in c.most_common()]
json.dump(r, open(os.path.join(out, "report.json"), "w", encoding="utf-8"), indent=2)
print("appended", len(c), "unique lines")
