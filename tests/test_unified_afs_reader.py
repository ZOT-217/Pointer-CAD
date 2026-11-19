import importlib.util, json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch


class LocalReaderTest(unittest.TestCase):
    def test_direct_range_and_missing_are_local(self):
        path = Path(__file__).resolve().parents[1] / "scripts/mixed500k_asset_reader.py"
        spec = importlib.util.spec_from_file_location("local_reader", path)
        reader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reader)
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            pack = root / "pack"
            pack.write_bytes(b"__mapped__")
            mapping = root / "map.json"
            mapping.write_text(
                json.dumps(
                    {
                        "files": {
                            "direct": {"archive": str(pack), "offset": 2, "size": 6}
                        },
                        "ranges": {
                            "archive": {
                                "123:6": {"archive": str(pack), "offset": 2, "size": 6}
                            }
                        },
                    }
                )
            )
            with patch.dict(
                "os.environ",
                {"CAD_MLLM_AOSS_MIRROR": t, "CAD_MLLM_LOCAL_ASSET_MAP": str(mapping)},
            ):
                self.assertEqual(
                    reader.read_bytes({"path": "/mnt/aoss/direct"}), b"mapped"
                )
                self.assertEqual(
                    reader.read_bytes(
                        {"archive": "/mnt/aoss/archive", "offset": 123, "size": 6}
                    ),
                    b"mapped",
                )
                with self.assertRaises(FileNotFoundError):
                    reader.read_bytes({"path": "/mnt/aoss/missing"})
                with self.assertRaises(ValueError):
                    reader.read_bytes({"path": "/mnt/aoss/../escape"})

    def test_compiled_flat_and_local_container_match_and_short_read_fails(self):
        import gzip
        from scripts.unified_local_compiled import read_compiled, _locations

        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            path = root / "train/records/a.json.gz"
            path.parent.mkdir(parents=True)
            payload = {
                "format": "unified-cad-10bit-v1-numeric-r2",
                "value_ids": [0, 1, 2],
                "entity_refs": [None, None, None],
            }
            data = gzip.compress(json.dumps(payload).encode())
            path.write_bytes(data)
            self.assertEqual(read_compiled(path), payload)
            archive = root / "data.tar"
            archive.write_bytes(b"padding" + data)
            mapping = root / "compiled-locations.json"
            ref = {"archive": str(archive), "offset": 7, "size": len(data)}
            mapping.write_text(json.dumps({"train/records/a.json.gz": ref}))
            path.unlink()
            self.assertEqual(read_compiled(path), payload)
            archive.write_bytes(b"padding")
            with self.assertRaises(EOFError):
                read_compiled(path)
            _locations.cache_clear()
