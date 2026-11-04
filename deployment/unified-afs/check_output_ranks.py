"""Two-rank CPU check of the actual nested output setup; no model load."""
import ast,json,sys
from pathlib import Path
from types import SimpleNamespace
from scripts.token_v1_distributed import Distributed
source=Path(__file__).resolve().parents[2]/'scripts/train_unified_v1.py'
tree=ast.parse(source.read_text());fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='prepare_output')
a=SimpleNamespace(output=Path(sys.argv[1]),resume=None);d=Distributed('cpu')
try:
 ns={'a':a};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec'),ns)
 d.on_zero(ns['prepare_output']);assert a.output.is_dir()
 try:d.on_zero(ns['prepare_output'])
 except RuntimeError as e:assert 'FileExistsError' in str(e)
 else:raise AssertionError('existing output was accepted')
 a.resume='checkpoint';d.on_zero(ns['prepare_output'])
 print(json.dumps({'rank':d.rank,'fresh_once':True,'existing_rejected_all_ranks':True,'resume_accepted':True}),flush=True)
finally:d.close()
