"""Three UI sections can reuse one BGE-M3 allocation on a laptop GPU."""

from unittest.mock import Mock

from rag_pdf import inference_runtime as runtime


def test_shared_weights_normalize_batch_sizes_and_respect_first_download_policy(monkeypatch):
    construct = Mock(return_value=object())
    monkeypatch.setattr(runtime, "LocalEmbeddingModel", construct)
    runtime._embedder.clear()
    try:
        document = runtime.shared_embedder("BAAI/bge-m3", "cuda", 64)
        usek = runtime.shared_embedder("BAAI/bge-m3", "cuda", 64, local_files_only=True)
        gazette = runtime.shared_embedder("BAAI/bge-m3", "cuda", 16, local_files_only=True)
        assert document is usek is gazette
        construct.assert_called_once_with("BAAI/bge-m3", "cuda", 16, local_files_only=False)
    finally:
        runtime._embedder.clear()


def test_first_prepared_caller_does_not_download_and_device_is_in_cache_key(monkeypatch):
    construct = Mock(side_effect=lambda *args, **kwargs: object())
    monkeypatch.setattr(runtime, "LocalEmbeddingModel", construct)
    runtime._embedder.clear()
    try:
        gpu = runtime.shared_embedder("BAAI/bge-m3", "cuda", 16, local_files_only=True)
        cpu = runtime.shared_embedder("BAAI/bge-m3", "cpu", 16, local_files_only=True)
        assert gpu is not cpu
        assert construct.call_count == 2
        assert all(c.kwargs["local_files_only"] for c in construct.call_args_list)
    finally:
        runtime._embedder.clear()
