"""Command line: the whole pipeline through `python -m laz_loader`, in a subprocess, exactly as a user runs it."""
from __future__ import annotations

import json
import subprocess
import sys
import time

import laspy
import numpy as np
import pytest

from conftest import ROOT


def dl(*args, check=False):
    p = subprocess.run([sys.executable, "-m", "laz_loader", *map(str, args)], cwd=ROOT, capture_output=True, text=True, timeout=120)
    if check:
        assert p.returncode == 0, p.stdout + p.stderr
    return p


def test_plan_crop_list_verify(tmp_path, source):
    out = tmp_path / "run"
    p = dl("plan", source, "--out", out, "--max-points", 15000, check=True)
    assert "p01" in p.stdout and (out / "plan.json").is_file() and not (out / "pieces").exists()
    again = dl("crop", source, "--out", out, "--pieces", "1", check=True)
    assert (out / "pieces" / "p01.laz").is_file() and not (out / "pieces" / "p02.laz").exists()
    listing = dl("list", "--out", out, check=True).stdout
    assert "p01" in listing and "p02" in listing
    v = dl("verify", "--out", out)
    assert v.returncode == 0 and "PASS" in v.stdout
    dl("crop", source, "--out", out, check=True)
    v = dl("verify", "--out", out)
    assert v.returncode == 0 and "every source point is in exactly one piece" in v.stdout
    assert json.loads((out / "verify.json").read_text())["complete_partition"] is True


def test_run_does_everything(tmp_path, source):
    out = tmp_path / "run"
    p = dl("run", source, "--out", out, "--bands", 3, "--pieces", "all")
    assert p.returncode == 0, p.stdout + p.stderr
    assert len(list((out / "pieces").glob("*.laz"))) == 3 and json.loads((out / "verify.json").read_text())["status"] == "pass"


def test_bad_input_gives_a_message_and_a_nonzero_exit(tmp_path, source):
    out = tmp_path / "run"
    dl("plan", source, "--out", out, "--max-points", 15000, check=True)
    for args in (("crop", source, "--out", out, "--pieces", "99"), ("crop", tmp_path / "nope.laz", "--out", out),
                 ("plan", tmp_path / "nope.laz", "--out", tmp_path / "x"), ("verify", "--out", tmp_path / "empty")):
        p = dl(*args)
        assert p.returncode != 0 and "Traceback" not in p.stderr, (args, p.stderr[-300:])
        assert p.stderr.strip() or p.stdout.strip()


def test_a_second_plan_does_not_orphan_existing_pieces(tmp_path, source):
    out = tmp_path / "run"
    dl("run", source, "--out", out, "--max-points", 15000, "--pieces", "1", check=True)
    p = dl("plan", source, "--out", out, "--max-points", 30000)
    assert p.returncode != 0 and "already has pieces" in p.stderr
    assert dl("plan", source, "--out", out, "--max-points", 30000, "--force").returncode == 0


def test_verify_exit_code_is_nonzero_for_fail(tmp_path, source):
    out = tmp_path / "run"
    dl("run", source, "--out", out, "--max-points", 15000, "--pieces", "all", check=True)
    (out / "pieces" / "p02.laz").unlink()
    p = dl("verify", "--out", out)
    assert p.returncode == 1 and "FAIL" in p.stdout


def test_verify_exit_code_is_nonzero_for_unverified(tmp_path, source):
    out = tmp_path / "run"
    dl("run", source, "--out", out, "--max-points", 15000, "--pieces", "all", check=True)
    plan = json.loads((out / "plan.json").read_text())
    plan["source"]["path"] = str(tmp_path / "gone.laz")                                  # source not comparable: not a pass
    (out / "plan.json").write_text(json.dumps(plan))
    p = dl("verify", "--out", out)
    assert p.returncode == 1 and "UNVERIFIED" in p.stdout and "not compared" in p.stdout


def test_serve_refuses_to_bind_to_a_public_address(tmp_path, source):
    out = tmp_path / "run"
    dl("run", source, "--out", out, "--max-points", 15000, "--pieces", "1", check=True)
    p = dl("serve", "--out", out, "--bind", "0.0.0.0", "--port", 0)
    assert p.returncode != 0 and "refusing" in (p.stderr + p.stdout)


def test_serve_with_no_pieces_says_so(tmp_path, source):
    out = tmp_path / "run"
    dl("plan", source, "--out", out, "--max-points", 15000, check=True)
    p = dl("serve", "--out", out)
    assert p.returncode != 0 and "no pieces" in p.stderr


def test_detached_crop_runs_in_the_background_and_reports_done(tmp_path, source):
    out = tmp_path / "run"
    dl("plan", source, "--out", out, "--max-points", 15000, check=True)
    p = dl("crop", source, "--out", out, "--detach", check=True)
    deadline = time.time() + 60
    text = ""
    while time.time() < deadline:
        text = dl("status", "--out", out).stdout
        if "done" in text.lower() and "running" not in text.lower():
            break
        time.sleep(0.5)
    assert "done" in text.lower(), text
    assert len(list((out / "pieces").glob("*.laz"))) == len(json.loads((out / "plan.json").read_text())["pieces"])


def wait_for_job(out, want, timeout=90):
    deadline = time.time() + timeout
    text = ""
    while time.time() < deadline:
        text = dl("status", "--out", out).stdout.lower()
        if want in text and "running" not in text:
            return text
        time.sleep(0.5)
    return text


def test_detached_run_is_one_background_job_for_the_whole_pipeline(tmp_path, source):
    out = tmp_path / "run"
    t0 = time.time()
    p = dl("run", source, "--out", out, "--max-points", 15000, "--pieces", "all", "--detach", check=True)
    assert "started job run-" in p.stdout and time.time() - t0 < 30
    text = wait_for_job(out, "done")
    assert "done" in text, text
    res = json.loads((out / "verify.json").read_text())
    assert res["status"] == "pass" and res["complete_partition"] is True
    log = next((out / "logs").glob("run-*.log")).read_text()
    assert "plan written" in log and "every source point is in exactly one piece" in log and log.rstrip().endswith("DONE")


def test_detached_run_that_fails_ends_with_failed_not_a_hang(tmp_path):
    out = tmp_path / "run"
    dl("run", tmp_path / "nope.laz", "--out", out, "--detach", check=True)
    text = wait_for_job(out, "failed")
    assert "failed" in text and "no such file" in text, text
    assert next((out / "logs").glob("run-*.log")).read_text().rstrip().splitlines()[-1].startswith("[") is True
