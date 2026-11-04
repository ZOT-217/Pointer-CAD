"""New supervision + existing immutable Native/RGB, one materialized record/rank."""
import gzip,json,io,shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import torch
from PIL import Image
from scripts.mixed500k_asset_reader import AssetReader,read_json,read_bytes
from scripts.pointer_v06_batching import oversized_action_entry
from scripts.unified_local_compiled import read_compiled
from .native_v05 import CertifiedPointerV05Corpus,CertifiedRecordV05
from .token_v1 import VERSION

class CompiledActions:
    def __init__(self,root,processor,model,cache_root,max_tokens,topology_root=None):
        self.root=Path(root);self.processor=processor;self.model=model;self.max_tokens=max_tokens
        self.rows=[json.loads(l) for l in (self.root/'records.jsonl').read_text().splitlines()]
        if any(r['status']!='compiled' for r in self.rows):raise ValueError('failed compilation rows cannot enter training')
        self.actions=[(i,a) for i,r in enumerate(self.rows) for a in range(r['actions'])]
        self.cache_root=Path(cache_root);self.cache_root.mkdir(parents=True,exist_ok=True);self.cache=None;self.cache_id=None;self.last_skip=None
        self.topology_root=Path(topology_root) if topology_root else None
    def item(self,record_index,action,*,rank=0,epoch=0,step=0):
        self.last_skip=None
        if self.cache_id!=record_index:
            self.close();row=self.rows[record_index]
            p=read_compiled(self.root/row['path'])
            if p['format']!=VERSION or p['record_key']!=row['record_key']:raise ValueError('new supervision identity differs')
            self.cache=(p,None);self.cache_id=record_index
        p,prepared=self.cache;s=p['supervision'];prefix=p['prefix'];identity=tuple(p['identity'])
        # Preserve historical zero-loss sampler-slot policy with NEW measured lengths.
        seq=SimpleNamespace(conditioning_end=len(prefix['input_ids']),input_ids=torch.empty(len(s['value_ids'])),
            action_boundaries=tuple(SimpleNamespace(**b) for b in s['action_boundaries']))
        b=s['action_boundaries'][action];n=len(prefix['input_ids'])+b['end']-b['start']
        self.last_skip=oversized_action_entry(seq,(identity,action),self.max_tokens,rank=rank,epoch=epoch,step=step)
        if self.last_skip is not None:return (None,None,None,None,None,None),n
        if prepared is None:
            assets=p['asset_references'];images=[]
            for ref in sorted(assets['rgb'],key=lambda x:x['view_index']):
                with Image.open(io.BytesIO(read_bytes(ref))) as im:images.append(im.convert('RGB'))
            processed=self.processor.image_processor(images,return_tensors='pt')
            if processed['image_grid_thw'].tolist()!=prefix['image_grid_thw']:raise ValueError('reused image prefix/grid differs')
            temp=TemporaryDirectory(prefix='record-',dir=self.cache_root);native_root=Path(temp.name)
            with AssetReader(assets['native_v2']['record.pack']) as src,(native_root/'record.pack').open('wb') as dst:shutil.copyfileobj(src,dst,8<<20)
            overlay=read_json(assets['existing_bplus']);original=overlay['supervision'];pack_hash=dict(overlay['evidence']['anchor']['files'])['record.pack']
            corpus=object.__new__(CertifiedPointerV05Corpus);corpus.records={identity:CertifiedRecordV05(identity,original,overlay,native_root,{'record_pack_sha256':pack_hash,'execution_id':original['execution']['execution_id']})}
            corpus._pack=None;corpus._pack_identity=None;corpus._use_published_overlay=True
            with torch.no_grad():visual=self.model.encode_visual(processed['pixel_values'],processed['image_grid_thw']).detach()
            prepared=(temp,corpus,visual);self.cache=(p,prepared)
        temp,corpus,visual=prepared;state,brep=corpus.state_for(identity,action)
        if self.topology_root:
            receipt=self.topology_root/identity[0]/identity[1]/f'step-{action:06d}.json'
            if receipt.is_file():
                from .token_v1_selection import receipt_resolver
                evidence=json.loads(receipt.read_text())
                if evidence['identity']!=list(identity) or evidence['source_pack_sha256']!=corpus.records[identity].entry['record_pack_sha256']:
                    raise ValueError('topology receipt source identity/Native pack mismatch')
                state.pointer_topology_resolver=receipt_resolver(evidence,state)
        return (prefix,s,action,state,brep,visual),n
    def close(self):
        if self.cache and self.cache[1] is not None:
            temp,corpus,_=self.cache[1];corpus.close();temp.cleanup()
        self.cache=None;self.cache_id=None
