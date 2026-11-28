"""Offline tests of download_checkpoint.py with a fake downloader (stdlib only, no network, no torch).
   python tests/test_download_checkpoint.py [--out docs/download_results.json]"""
import argparse, hashlib, io, json, sys, tempfile
from contextlib import redirect_stderr
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="download_results.json"); a = ap.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import download_checkpoint as dc

res = {}
def check(name, ok, detail=""):
    res[name] = dict(ok=bool(ok), detail=str(detail)); print(("PASS " if ok else "FAIL ") + name, detail)

GOOD = b"G" * (dc.MIN_BYTES + 1000)                      # stands in for the real file; any content above the size floor
GOOD_SHA = hashlib.sha256(GOOD).hexdigest()
OTHER = b"O" * (dc.MIN_BYTES + 10)
calls = []
def fetch_ok(content):
    def f(file_id, dest):
        calls.append(file_id); Path(dest).write_bytes(content)
    return f
def fetch_fail(file_id, dest):
    calls.append(file_id); Path(dest).write_bytes(b"partial")                         # leaves a partial file behind, then fails
    raise RuntimeError("Too many users have viewed or downloaded this file recently")
def fetch_none(file_id, dest):
    calls.append(file_id)
def quiet(): return lambda s: None
def refused(**kw):
    try:
        dc.ensure(log=quiet(), check=None, **kw); return None
    except dc.DownloadError as e:
        return str(e)

tmp = Path(tempfile.mkdtemp())

# 1. fresh download into a directory that does not exist yet
out = tmp / "new" / "dir" / "SNAP_Aerial.pth"; calls.clear()
p = dc.ensure(out, sha256=GOOD_SHA, fetch=fetch_ok(GOOD), check=None, log=quiet())
check("fresh download creates the folder, installs the file, leaves no .part", p == out and out.read_bytes() == GOOD and not out.with_name(out.name + ".part").exists() and calls == [dc.DRIVE_ID], f"{out.stat().st_size:,} bytes")

# 2. already there and verified: no download
calls.clear(); dc.ensure(out, sha256=GOOD_SHA, fetch=fetch_ok(GOOD), check=None, log=quiet())
check("a verified file already at --out is not downloaded again", calls == [])

# 3. a different file there, no --force: refused, untouched, nothing fetched
(tmp / "other.pth").write_bytes(OTHER); calls.clear(); before = (tmp / "other.pth").read_bytes()
msg = refused(out=tmp / "other.pth", sha256=GOOD_SHA, fetch=fetch_ok(GOOD))
check("a file with another hash is refused without --force, left untouched, nothing fetched", msg and "--force" in msg and (tmp / "other.pth").read_bytes() == before and calls == [], (msg or "")[:90])

# 4. --force replaces it, but only after the verified download
dc.ensure(tmp / "other.pth", sha256=GOOD_SHA, force=True, fetch=fetch_ok(GOOD), check=None, log=quiet())
check("--force replaces the other file with the verified download", (tmp / "other.pth").read_bytes() == GOOD)

# 5. --force with a download that has the wrong hash: the old file stays
(tmp / "keep.pth").write_bytes(OTHER)
msg = refused(out=tmp / "keep.pth", sha256=GOOD_SHA, force=True, fetch=fetch_ok(OTHER + b"x"))
check("--force with a wrong-hash download keeps the old file and removes the .part", msg and "mismatch" in msg and (tmp / "keep.pth").read_bytes() == OTHER and not (tmp / "keep.pth.part").exists(), (msg or "")[:90])

# 6. wrong hash on a fresh download: nothing installed
msg = refused(out=tmp / "w" / "x.pth", sha256=GOOD_SHA, fetch=fetch_ok(OTHER))
check("wrong hash: error names --accept-any-hash, nothing installed, no .part", msg and "--accept-any-hash" in msg and not (tmp / "w" / "x.pth").exists() and not (tmp / "w" / "x.pth.part").exists(), (msg or "")[:90])

# 7. --accept-any-hash installs it
dc.ensure(tmp / "w" / "x.pth", sha256=GOOD_SHA, accept_any_hash=True, fetch=fetch_ok(OTHER), check=None, log=quiet())
check("--accept-any-hash installs a download with a different hash", (tmp / "w" / "x.pth").read_bytes() == OTHER)

# 8. tiny file (Drive's HTML error page)
msg = refused(out=tmp / "t" / "y.pth", sha256=GOOD_SHA, fetch=fetch_ok(b"<html>Quota exceeded</html>"))
check("a tiny download (an HTML error page) is rejected and removed", msg and "only" in msg and not (tmp / "t" / "y.pth").exists() and not (tmp / "t" / "y.pth.part").exists(), (msg or "")[:90])

# 9. downloader raises after writing a partial file; downloader returns without writing
msg = refused(out=tmp / "f" / "z.pth", sha256=GOOD_SHA, fetch=fetch_fail)
check("a failed download removes the partial file and tells you to download by hand", msg and "download it by hand" in msg and dc.DRIVE_ID in msg and not (tmp / "f" / "z.pth.part").exists() and not (tmp / "f" / "z.pth").exists(), (msg or "")[:90].replace("\n", " "))
msg = refused(out=tmp / "g" / "n.pth", sha256=GOOD_SHA, fetch=fetch_none)
check("a downloader that writes nothing is reported, not installed", msg is not None and not (tmp / "g" / "n.pth").exists())

# 10. the loadability check can veto a download with the right hash, and an existing file
def bad_check(path): raise ValueError("pickle references os.system")
msg = refused_ = None
try:
    dc.ensure(tmp / "c" / "v.pth", sha256=GOOD_SHA, fetch=fetch_ok(GOOD), check=bad_check, log=quiet())
except dc.DownloadError as e:
    msg = str(e)
check("a download that fails the weights_only check is not installed", msg and "plain weights" in msg and not (tmp / "c" / "v.pth").exists() and not (tmp / "c" / "v.pth.part").exists(), (msg or "")[:90])
try:
    dc.ensure(out, sha256=GOOD_SHA, fetch=fetch_ok(GOOD), check=bad_check, log=quiet()); msg = None
except dc.DownloadError as e:
    msg = str(e)
check("an existing file with the right hash that fails the check is reported", msg and "plain weights" in msg)

# 11. a stale .part from an earlier interrupted run is replaced
(tmp / "s").mkdir(); (tmp / "s" / "q.pth.part").write_bytes(b"stale")
dc.ensure(tmp / "s" / "q.pth", sha256=GOOD_SHA, fetch=fetch_ok(GOOD), check=None, log=quiet())
check("a stale .part file from an interrupted run does not matter", (tmp / "s" / "q.pth").read_bytes() == GOOD and not (tmp / "s" / "q.pth.part").exists())

# 12. command line: exit status 2 and the message on stderr, nothing on stdout paths
buf = io.StringIO()
with redirect_stderr(buf):
    code = dc.main(["--out", str(tmp / "other.pth"), "--sha256", "0" * 64])
check("command line: refusal exits with status 2 and prints ERROR on stderr", code == 2 and buf.getvalue().startswith("ERROR:"), buf.getvalue()[:70])
check("pinned constants look right (Drive id of the SNAP README, 64-hex SHA-256)", dc.DRIVE_ID == "1VnRuXuLfxs-CTG5_bAbJ5MO7Kd-MSCAK" and len(dc.SHA256) == 64 and all(c in "0123456789abcdef" for c in dc.SHA256))

json.dump(res, open(a.out, "w"), indent=1)
print(f"\n{sum(v['ok'] for v in res.values())}/{len(res)} checks passed"); sys.exit(0 if all(v["ok"] for v in res.values()) else 1)
