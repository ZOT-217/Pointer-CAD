import importlib.util,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch

class LocalReaderTest(unittest.TestCase):
    def test_direct_range_and_missing_are_local(self):
        path=Path(__file__).resolve().parents[1]/'scripts/mixed500k_asset_reader.py'
        spec=importlib.util.spec_from_file_location('local_reader',path)
        reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);pack=root/'pack';pack.write_bytes(b'__mapped__')
            mapping=root/'map.json';mapping.write_text(json.dumps({'files':{'direct':{'archive':str(pack),'offset':2,'size':6}},'ranges':{'archive':{'123:6':{'archive':str(pack),'offset':2,'size':6}}}}))
            with patch.dict('os.environ',{'CAD_MLLM_AOSS_MIRROR':t,'CAD_MLLM_LOCAL_ASSET_MAP':str(mapping)}):
                self.assertEqual(reader.read_bytes({'path':'/mnt/aoss/direct'}),b'mapped')
                self.assertEqual(reader.read_bytes({'archive':'/mnt/aoss/archive','offset':123,'size':6}),b'mapped')
                with self.assertRaises(FileNotFoundError):reader.read_bytes({'path':'/mnt/aoss/missing'})
                with self.assertRaises(ValueError):reader.read_bytes({'path':'/mnt/aoss/../escape'})
