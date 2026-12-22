"""The MuSiQue runner builds one store per question; each must cap Kuzu's buffer pool."""

import src.pipeline
from evals import run_eval


def test_smoke_run_caps_each_store_buffer_pool(monkeypatch, tmp_path):
    real = src.pipeline.MultiHopGraphRAGSystem
    pools = []

    def recording(*args, **kwargs):
        pools.append(kwargs.get("buffer_pool_size", 0))
        return real(*args, **kwargs)

    monkeypatch.setattr(src.pipeline, "MultiHopGraphRAGSystem", recording)
    run_eval.main(["--smoke", "--out-dir", str(tmp_path), "--run-name", "memtest"])

    assert pools, "the runner built no stores"
    assert all(p == run_eval.STORE_BUFFER_POOL_BYTES for p in pools)
    assert 0 < run_eval.STORE_BUFFER_POOL_BYTES <= 256 * 1024 * 1024
