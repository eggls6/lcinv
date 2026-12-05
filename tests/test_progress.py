"""Progress markers, dynesty status parsing and the batch status line."""
import io
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lcinv import progress  # noqa: E402


def test_emit_only_when_enabled(monkeypatch, capsys):
    monkeypatch.delenv(progress.ENV, raising=False)
    progress.emit("x", 1, 2)
    assert capsys.readouterr().out == ""
    monkeypatch.setenv(progress.ENV, "1")
    progress.emit("geometry", 3, 10, "station X05")
    out = capsys.readouterr().out
    assert out.startswith(progress.PREFIX) and '"done": 3' in out


def test_state_parses_markers_and_dynesty():
    s = progress.State()
    s.feed(progress.PREFIX + '{"stage": "nested sampling", "done": null, "total": null, "note": ""}\n')
    # plain and tqdm forms of the dynesty status, separated by carriage returns
    s.feed("\riter: 100 | +0 | bound: 0 | nc: 1 | ncall: 1200 | eff(%):  8.3 | loglstar: -inf | "
           "logz: -900.1 | dlogz: 812.345 >  0.500")
    s.feed("\r5000it [01:00, 80it/s, bound: 4 | nc: 2 | ncall: 65432 | eff(%):  7.6 | loglstar: -1.2 | "
           "logz: -50.0 | dlogz:  3.250 >  0.500]")
    assert s.ncall == 65432 and s.dlogz == pytest.approx(3.25) and s.dlogz0 == pytest.approx(812.345)
    f = s.nested_fraction()
    assert 0.6 < f < 0.8
    d = s.describe()
    assert d.startswith("nested sampling  ~[") and "65,432 calls" in d and "dlogz 3.25 -> 0.5" in d
    s.feed(progress.PREFIX + '{"stage": "posterior", "done": null, "total": null, "note": ""}\n')
    assert s.ncall is None and s.describe() == "posterior"


def test_reporter_modes():
    buf = io.StringIO()
    r = progress.Reporter("lines", interval=1e9, stream=buf)
    r.status("a 1", key="a")
    r.status("a 2", key="a")            # same stage within the interval: not repeated
    r.status("b 1", key="b")
    r.message("done")
    assert buf.getvalue().splitlines() == ["a 1", "b 1", "done"]
    q = io.StringIO()
    rq = progress.Reporter("quiet", stream=q)
    rq.status("x")
    rq.message("y")
    assert q.getvalue() == ""


def test_batch_run_reports_steps(tmp_path):
    import batch_shapes as bs
    script = tmp_path / "step.py"
    script.write_text(
        "import os, sys, time\n"
        "sys.path.insert(0, %r)\n"
        "from lcinv import progress\n"
        "assert os.environ.get(progress.ENV)\n"
        "for i in range(3):\n"
        "    progress.emit('geometry', i, 3, f'station {i}')\n"
        "    time.sleep(0.4)\n"
        "sys.stderr.write('\\riter: 9 | ncall: 99 | dlogz: 1.000 > 0.500')\n" % os.getcwd())
    log = tmp_path / "pipeline.log"
    buf = io.StringIO()
    rep = progress.Reporter("lines", interval=0.0, stream=buf)
    bs._run([sys.executable, str(script)], str(log), reporter=rep, prefix="[T] step 1/1 test")
    out = buf.getvalue()
    assert "[T] step 1/1 test" in out and "geometry" in out
    assert "[batch] exit 0" in log.read_text()
    with pytest.raises(bs.StepFailed):
        bs._run([sys.executable, "-c", "raise SystemExit(3)"], str(log))
