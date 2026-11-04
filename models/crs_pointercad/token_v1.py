"""Unified CAD v1: pure Python, one discrete token plus optional CandidateKey.

The decoder expands compact productions into the existing executable Action IR
syntax. It consumes only generated tokens/references, never source descriptors.
All continuous numbers are single 10-bit values. Counts are base-1024 integers.
"""
from collections import Counter, defaultdict
from copy import deepcopy
import math
import re

NUMERIC_CONTRACT = 'unified-cad-10bit-v1-numeric-r2'
VERSION = NUMERIC_CONTRACT + '-vocab-r3'
# Numeric roles used implicitly remain in ROLES; only reachable explicit markers
# belong in the Label/Value vocabulary. No quantizer or geometric change.
EXPLICIT_ROLES = ('length', 'direction', 'scalar', 'positive', 'weight', 'knot')
REMOVED_TOKENS = frozenset(('LOOP', 'NURBS_2', 'NURBS_3',
    'KNOT_UNIFORM_CLAMPED', 'KNOT_CUSTOM', 'NUM_ANGLE', 'NUM_GAP',
    'NUM_DELTA', 'NUM_BULGE', 'NUM_UNIT_GAP', '<cp>', '<nurbs>',
    '<body_ptr>', '<edge_ptr>', '<face_ptr>', '<profile_ptr>',
    '<sketch_reference_ptr>', '<resolved_geometry_ptr>'))
POINTERS = ('EDGE', 'FACE', 'BODY', 'PROFILE', 'SKETCH_REFERENCE', 'RESOLVED_GEOMETRY')
# Fixed SI ranges, chosen after the seven-record bounded distribution inspection.
# Signed encodings contain exact zero and both range endpoints.
ROLES = {'length': ('asinh', .005, 4.), 'angle': ('linear', 1., 2*math.pi),
         'direction': ('linear', 1., 1.000000000000001), 'scalar': ('asinh', 1., 1024.),
         'positive': ('log', 1e-9, 10.), 'gap': ('log', 1e-12, 1e6),
         'weight': ('log2', 1., 16.), 'knot': ('asinh', 1., 1e6),
         'delta': ('asinh', 1e-9, 8.), 'bulge': ('log', 1e-12, 1e12),
         'unit_gap': ('log', 1e-15, 1.)}
SPECIAL = ['BOS', 'UINT', 'UINT_END', 'AUTO_REFERENCE', 'TEXT', 'TEXT_END',
           'LOOP_END', 'LINE_I', 'ARC_I', 'POLY_I', 'NURBS_I',
           'UNIT_WEIGHTS', 'WEIGHTS', 'FRAME_XY', 'LOOP_DELTA', 'ARC_BULGE_I',
           'KNOT_UNIT_CLAMPED', 'KNOT_UNIT_GAPS', 'ANGLE_TURNS', 'POSITIVE', 'NEGATIVE',
           'NURBS_DELTA_2', 'NURBS_DELTA_3']

def make_vocabulary(legacy):
    labels = [t for t in legacy if t not in REMOVED_TOKENS] + SPECIAL + ['NUM_'+r.upper() for r in EXPLICIT_ROLES] + ['PTR_'+r for r in POINTERS]
    if len(labels) != len(set(labels)): raise ValueError('duplicate vocabulary')
    return labels + ['BIN_'+str(i) for i in range(1024)]


def validate_vocabulary(vocabulary):
    bins = ['BIN_'+str(i) for i in range(1024)]
    tail = SPECIAL + ['NUM_'+r.upper() for r in EXPLICIT_ROLES] + ['PTR_'+r for r in POINTERS] + bins
    if (len(vocabulary) != len(set(vocabulary)) or set(vocabulary) & REMOVED_TOKENS
            or list(vocabulary[-len(tail):]) != tail):
        raise ValueError('incompatible finalized vocabulary')
    return vocabulary


def quantize(value, role):
    value = float(value)
    if not math.isfinite(value): raise ValueError(f'nonfinite {role}: {value}')
    mode, scale, bound = ROLES[role]
    if mode == 'log':
        if not scale <= value <= bound: raise ValueError(f'out of range {role}: {value} [{scale}, {bound}]')
        return round(math.log(value/scale)/math.log(bound/scale)*1023)
    if mode == 'log2':
        if not 2**(-bound) <= value <= 2**bound: raise ValueError(f'out of range {role}: {value}')
        v = math.log2(value)/bound
    else:
        if abs(value) > bound: raise ValueError(f'out of range {role}: {value} +/-{bound}')
        v = math.asinh(value/scale)/math.asinh(bound/scale) if mode == 'asinh' else value/bound
    return 511 + round(v*(511 if v < 0 else 512))


def dequantize(index, role):
    if type(index) is not int or not 0 <= index < 1024: raise ValueError('not a 10-bit value')
    mode, scale, bound = ROLES[role]
    if mode == 'log':
        if index==0:return scale
        if index==1023:return bound
        return scale*math.exp(index/1023*math.log(bound/scale))
    if mode!='log2' and index in (0,1023):return -bound if index==0 else bound
    v = (index-511)/(511 if index < 511 else 512)
    if mode == 'log2': return 2**(v*bound)
    return scale*math.sinh(v*math.asinh(bound/scale)) if mode == 'asinh' else v*bound


def uint_tokens(value):
    if type(value) is not int or value < 0: raise ValueError('unsigned exact integer required')
    digits = [value % 1024]
    while value >= 1024:
        value //= 1024
        digits.append(value % 1024)
    return ['UINT'] + ['BIN_'+str(v) for v in reversed(digits)] + ['UINT_END']


def numeric_role(d):
    path = d.get('json_path', '')
    component = d.get('component') or ''
    role = d.get('role') or ''
    if d['numeric_kind'] == 'INTEGER': return 'integer'
    if 'weights[' in component or '.weights[' in path: return 'weight'
    if 'knots[' in component or '.knots[' in path: return 'knot'
    if d['numeric_kind'] == 'ANGLE': return 'angle'
    if d['numeric_kind'] == 'LENGTH':
        if 'radius' in component or role in ('ChamferDistance', 'FilletRadius'): return 'positive'
        return 'length'
    if any(x in component or x in path for x in ('axis.', 'normal.', 'direction.')): return 'direction'
    return 'scalar'


def local_point(values):
    return ['<lv>', repr(values[0]), '<lv>', repr(values[1])]


def distance(a,b): return math.sqrt(sum((x-y)**2 for x,y in zip(a,b)))

def endpoints(curve):
    kind, data = curve
    if kind in ('<line>', '<arc>'): return data['points'][0], data['points'][1]
    if kind == '<polyline>': return data['points'][0], data['points'][-1]
    if kind == '<nurbs>' and clamped(data): return data['points'][0], data['points'][-1]
    return None


def ordered_loop(curves,with_order=False):
    """Order connected certified curves, reversing exact geometry when necessary.

    No vertices are snapped. Non-unique/disconnected endpoint graphs stay explicit.
    The first source edge fixes traversal; loop orientation remains declared CRS data.
    """
    original=(curves,[(i,False) for i in range(len(curves))]) if with_order else curves
    if not curves or any(endpoints(c) is None for c in curves):return original
    result=[deepcopy(curves[0])];remaining=list(enumerate(curves[1:],1));order=[(0,False)]
    while remaining:
        end=endpoints(result[-1])[1];matches=[]
        for at,(index,c) in enumerate(remaining):
            a,b=endpoints(c)
            if distance(end,a)<=1e-12:matches.append((at,index,False))
            elif distance(end,b)<=1e-12:matches.append((at,index,True))
        if len(matches)!=1:return original
        at,index,reverse=matches[0];_,c=remaining.pop(at);kind,d=deepcopy(c)
        if reverse:
            if kind=='<arc>':
                d['points'][:2]=reversed(d['points'][:2]);d['orientation']='CW' if d['orientation']=='CCW' else 'CCW'
            else:d['points'].reverse()
            if kind=='<nurbs>':
                d['weights'].reverse();lo,hi=d['knots'][0],d['knots'][-1]
                d['knots']=[lo+hi-k for k in reversed(d['knots'])]
        result.append((kind,d));order.append((index,reverse))
    if distance(endpoints(result[-1])[1],endpoints(result[0])[0])>1e-12:return original

    return (result,order) if with_order else result


def clamped(d):
    p,n,k = d['degree'],len(d['points']),d['knots']
    return (not d['periodic'] and len(k)==n+p+1 and k[:p+1]==[k[0]]*(p+1)
            and k[-p-1:]==[k[-1]]*(p+1) and k[0]<k[-1])


def validate_nurbs(d):
    p,n,k,w = d['degree'],len(d['points']),d['knots'],d['weights']
    if p<1 or n<=p or len(w)!=n or any(v<=0 or not math.isfinite(v) for v in w):
        raise ValueError('NURBS degree/control point/weight inconsistency')
    if len(k)<2 or any(a>b for a,b in zip(k,k[1:])) or k[0]>=k[-1]: raise ValueError('NURBS knot ordering')
    multiplicities=Counter(k)
    if max(multiplicities.values())>p+1: raise ValueError('NURBS multiplicity exceeds degree+1')
    if not d['periodic'] and len(k)!=n+p+1: raise ValueError('nonperiodic knot/control count relation')
    # CRS/OCC periodic convention: sum multiplicities minus first multiplicity == poles.
    if d['periodic'] and (len(k)-multiplicities[k[0]]!=n or multiplicities[k[0]]!=multiplicities[k[-1]]):
        raise ValueError('periodic knot/control count relation')


class Atoms:
    def __init__(self, tokens, position=0): self.tokens=tokens; self.i=position
    def take(self):
        if self.i>=len(self.tokens): raise ValueError('truncated production')
        v=self.tokens[self.i]; self.i+=1; return v
    def expect(self,t):
        if self.take()!=t: raise ValueError('expected '+t)
    def number(self,m): self.expect(m); return float(self.take())
    def point(self,local=True):
        if local: return [self.number('<lv>'), self.number('<lv>')]
        self.expect('<pt>'); return [float(self.take()) for _ in range(3)]
    def curve(self,local=True):
        if local: self.expect('<sx>')
        kind=self.take(); d={}
        if kind in ('<line>', '<arc>') and local:
            d['points']=[self.point() for _ in range(2 if kind=='<line>' else 3)]
            if kind=='<arc>': self.expect('<or>'); d['orientation']=self.take()
        elif kind=='<polyline>':
            n=int(self.number('<iv>')); d['points']=[]
            for _ in range(n):
                if local:self.expect('<pt>')
                d['points'].append(self.point(local))
        elif kind=='<nurbs>':
            d['degree']=int(self.number('<iv>')); n=int(self.number('<iv>')); d['points']=[]
            for _ in range(n):
                if local:self.expect('<cp>')
                d['points'].append(self.point(local))
            nknots=int(self.number('<iv>'));d['knots']=[self.number('<sv>') for _ in range(nknots)]
            d['weights']=[self.number('<sv>') for _ in range(n)]
            self.expect('<bool>'); d['periodic']=self.take()=='true';validate_nurbs(d)
        else: raise ValueError('not an implicit curve: '+kind)
        return kind,d


class Writer:
    def __init__(self):
        self.tokens=[];self.entities=[];self.errors=defaultdict(list);self.coordinate_state=None
    def put(self,t,entity=None): self.tokens.append(t);self.entities.append(entity)
    def many(self,ts):
        for t in ts:self.put(t)
    def integer(self,v):self.many(uint_tokens(v))
    def num(self,v,role):
        q=quantize(v,role);self.put('BIN_'+str(q));self.errors[role].append(abs(dequantize(q,role)-v))
    def point(self,p):
        # One 10-bit predictive delta/component. Quantization uses decoded prior
        # coordinates, preventing cumulative drift. The anchor translation is shared
        # across every loop in this profile; no source coordinate reaches the reader.
        if self.coordinate_state is None:
            for v in p:self.num(v,'length')
            return
        state=self.coordinate_state
        if not state:
            for v in p:self.num(v,'length')
            q=[dequantize(quantize(v,'length'),'length') for v in p]
            state.update(origin=list(p),anchor=q,previous=q)
        else:
            target=[a+v-o for a,v,o in zip(state['anchor'],p,state['origin'])]
            ds=[v-a for v,a in zip(target,state['previous'])]
            for v in ds:self.num(v,'delta')
            state['previous']=[a+dequantize(quantize(v,'delta'),'delta') for a,v in zip(state['previous'],ds)]
    def angle(self,v):
        # Complete turns are exact integers; never modulo-discard twist revolutions.
        turns=math.floor(abs(v)/(2*math.pi));remainder=abs(v)-turns*2*math.pi
        self.put('ANGLE_TURNS');self.put('NEGATIVE' if v<0 else 'POSITIVE');self.integer(turns);self.num(remainder,'angle')
    def nurbs(self,d,implicit=False):
        validate_nurbs(d);p,n,k=d['degree'],len(d['points']),d['knots']
        self.integer(p);self.integer(n)
        for pt in d['points'][:-1] if implicit else d['points']:self.point(pt)
        distinct=list(dict.fromkeys(k)); mult=Counter(k)
        uniform=clamped(d) and all(mult[x]==1 for x in distinct[1:-1]) and all(
            abs(x-(k[0]+i*(k[-1]-k[0])/(len(distinct)-1))) <= 1e-14*max(1.,abs(x)) for i,x in enumerate(distinct))
        if uniform:
            self.put('KNOT_UNIT_CLAMPED')
        else:
            self.put('KNOT_UNIT_GAPS');self.integer(len(distinct));self.integer(mult[distinct[0]])
            span=k[-1]-k[0]
            for a,b in zip(distinct,distinct[1:]):self.num((b-a)/span,'unit_gap');self.integer(mult[b])
        if all(v==1 for v in d['weights']):self.put('UNIT_WEIGHTS')
        else:
            self.put('WEIGHTS')
            for v in d['weights']:self.num(v,'weight')
        self.put('true' if d['periodic'] else 'false')


def choose_loop_start(curves,state):
    """Choose between source start and placing the largest chord at closure.

    This encoder-only cyclic permutation changes no source geometry. Minimize
    relative vertex displacement so a long initial jump cannot reverse tiny edges.
    There is no decoder repair or extra precision, and no look-ahead model input.
    """
    if any(k not in ('<line>','<polyline>') for k,d in curves):return curves
    start=(max(range(len(curves)),key=lambda i:distance(*endpoints(curves[i])))+1)%len(curves)
    if start==0:return curves
    candidates=[curves,curves[start:]+curves[:start]]
    def score(cs):
        w=Writer();w.coordinate_state=deepcopy(state) if state is not None else {}
        points=[p for k,d in cs for p in (d['points'][:1] if k in ('<line>','<arc>') else d['points'][:-1])]
        ratios=[]
        for i,p in enumerate(points):
            w.point(p);st=w.coordinate_state
            target=[a+v-o for a,v,o in zip(st['anchor'],p,st['origin'])]
            local=min((x for x in (distance(p,points[i-1]),distance(p,points[(i+1)%len(points)])) if x>1e-12),default=1.)
            ratios.append(distance(target,st['previous'])/local)
        return max(ratios,default=0)
    return min(candidates,key=score)


def compile_record(supervision):
    """Compile original certified B+ atoms and use-sites. No OCC or GT decoder sidecar."""
    s=supervision;cmd=s['command'];ts=cmd['tokens'];ds={d['position']:d for d in cmd['emission_descriptors']}
    if s.get('sketch_version'): raise ValueError('compile from original certified B+, not a lossy intermediate')
    writer=Writer();pointers={t['position']:t for t in s['pointer_targets']};mapped=[];boundaries={0:0}
    layouts={x['position']:x for x in cmd['record_layouts']};implicit_count=0;fallbacks=[]
    i=0
    while i<len(ts):
        boundaries[i]=len(writer.tokens);t=ts[i];d=ds.get(i,{})
        if t in ('<es>','<sp>'):writer.coordinate_state=None
        # A whole continuous loop is one production. Every endpoint occurs once.
        if t=='<sl>':
            start=i; c=Atoms(ts,i+1);orientation=None
            if c.tokens[c.i]=='<or>':c.i+=1;orientation=c.take()
            curves=[]
            try:
                while c.tokens[c.i]=='<sx>':curves.append(c.curve())
                curves=ordered_loop(curves)
                ends=[endpoints(x) for x in curves]
                continuous=bool(curves) and all(x is not None for x in ends) and all(distance(a[1],b[0])<=1e-12 for a,b in zip(ends,ends[1:]+ends[:1]))
            except ValueError:continuous=False
            if continuous:
                # A source arc whose endpoints do not lie on one circle needs
                # its explicit general production; never silently move its center.
                for kind,data in curves:
                    if kind=='<arc>':
                        a,b,o=data['points']
                        if abs(distance(a,o)-distance(b,o))>1e-12 or distance(a,b)<=1e-14:continuous=False
            if continuous:
                curves=choose_loop_start(curves,writer.coordinate_state)
                writer.put('LOOP_DELTA');writer.put(orientation or 'NoneLoopOrientation')
                if writer.coordinate_state is None:writer.coordinate_state={}
                for kind,data in curves:
                    if kind=='<line>':writer.put('LINE_I');writer.point(data['points'][0])
                    elif kind=='<arc>':
                        a,b,o=data['points'];sign=-1 if data['orientation']=='CW' else 1
                        ax,ay=a[0]-o[0],a[1]-o[1];bx,by=b[0]-o[0],b[1]-o[1]
                        angle=sign*((sign*math.atan2(ax*by-ay*bx,ax*bx+ay*by))%(2*math.pi))
                        if not angle or distance(a,b)<=1e-14:raise ValueError('full-circle arc requires explicit circle/general curve')
                        if 0<abs(dequantize(quantize(angle,'angle'),'angle'))<2*math.pi:
                            writer.put('ARC_I');writer.point(a);writer.num(angle,'angle')
                        else:
                            writer.put('ARC_BULGE_I');writer.point(a)
                            writer.put('CCW' if angle>0 else 'CW');writer.num(abs(math.tan(angle/4)),'bulge')
                    elif kind=='<polyline>':
                        writer.put('POLY_I');writer.integer(len(data['points']))
                        for pt in data['points'][:-1]:writer.point(pt)
                    else:writer.put('NURBS_I');writer.nurbs(data,True)
                writer.put('LOOP_END');implicit_count+=1;i=c.i;continue
            fallbacks.append({'position':start,'reason':'general curve or noncontinuous loop; explicit valid geometry retained'})
        if t in ('<sx>','<nurbs>') and (t=='<nurbs>' or ts[i+1]=='<nurbs>'):
            local=t=='<sx>';c=Atoms(ts,i);kind,data=c.curve(local)
            saved_state=writer.coordinate_state;writer.coordinate_state={}
            writer.put('NURBS_DELTA_2' if local else 'NURBS_DELTA_3');writer.nurbs(data);writer.coordinate_state=saved_state;i=c.i;continue
        # Frames encode independent x/y axes. Reject source shears rather than changing geometry.
        if t=='<frame>':
            c=Atoms(ts,i+1);origin=c.point(False);axes=[]
            for _ in range(3):c.expect('<dir>');axes.append([float(c.take()) for _ in range(3)])
            x,y,z=axes;cross=[x[1]*y[2]-x[2]*y[1],x[2]*y[0]-x[0]*y[2],x[0]*y[1]-x[1]*y[0]]
            if max(abs(sum(v*v for v in a)-1) for a in axes)<1e-10 and distance(cross,z)<1e-10:
                writer.put('FRAME_XY');writer.point(origin)
                for v in x+y:writer.num(v,'direction')
                i=c.i;continue
        if i in pointers:
            target=deepcopy(pointers[i]);target['legacy_position']=i;target['position']=len(writer.tokens)
            target['legacy_span']=target['span'];target['span']={'start':target['position'],'end':target['position']+1}
            bank=s['candidate_banks'][target['candidate_bank']]
            if bank['snapshot_step']!=target['action_index'] or bank['candidates'][target['target_index']]['creation_action_index']>=target['action_index']:
                raise ValueError('future candidate leakage')
            writer.put('PTR_'+target['kind'],deepcopy(target['target_candidate']));mapped.append(target)
        elif d.get('category')=='numeric':
            role=numeric_role(d);v=float(t)
            if role=='integer':writer.integer(int(t))
            elif role=='angle':writer.angle(v)
            else:writer.put('NUM_'+role.upper());writer.num(v,role)
        elif d.get('category')=='deterministic_id':writer.put('AUTO_REFERENCE')
        elif d.get('category')=='text':
            writer.put('TEXT')
            for byte in t.encode('utf8'):writer.put('BIN_'+str(byte))
            writer.put('TEXT_END')
        else:writer.put(t)
        i+=1
    boundaries[len(ts)]=len(writer.tokens)
    vocab=make_vocabulary(s['grammar_vocabulary']);ids={t:i for i,t in enumerate(vocab)}
    result={'format':VERSION,'vocabulary':vocab,'value_ids':[ids[t] for t in writer.tokens],
            'entity_refs':writer.entities,'pointer_targets':mapped,'candidate_banks':s['candidate_banks'],
            'action_boundaries':[{**b,'start':boundaries[b['start']],'end':boundaries[b['end']]} for b in cmd['action_boundaries']],
            'implicit_loops':implicit_count,'explicit_loop_fallbacks':fallbacks,
            'quantization':{r:{'count':len(e),'mae':sum(e)/len(e),'max':max(e)} for r,e in writer.errors.items()}}
    # Include the generated final terminator in the final action's CE targets.
    result['action_boundaries'][-1]['end']=len(writer.tokens)
    return result


class Reader(Atoms):
    def __init__(self,tokens,entities):
        super().__init__(tokens);self.entities=entities;self.reference_count=0;self.pointer_rows=[];self.out=[];self.coordinate_state=None
    def bin(self):
        t=self.take()
        if not t.startswith('BIN_') or not t[4:].isdigit() or not 0<=int(t[4:])<1024:raise ValueError('expected 10-bit bin')
        return int(t[4:])
    def uint(self):
        self.expect('UINT');value=self.bin();first=value;n=1
        while self.tokens[self.i]!='UINT_END':value=value*1024+self.bin();n+=1
        self.expect('UINT_END')
        if n>1 and first==0:raise ValueError('noncanonical integer')
        return value
    def num(self,role):return dequantize(self.bin(),role)
    def pointn(self,n=2):
        if self.coordinate_state is None:return [self.num('length') for _ in range(n)]
        state=self.coordinate_state
        point=([self.num('length') for _ in range(n)] if not state else
               [a+self.num('delta') for a in state['previous']])
        state['previous']=point
        return point
    def nurbs(self,dim,implicit=False):
        p,n=self.uint(),self.uint()
        if p<1 or n<=p or n>len(self.tokens)-self.i:raise ValueError('invalid NURBS count')
        points=[self.pointn(dim) for _ in range(n-1 if implicit else n)]
        template=self.take()
        if template=='KNOT_UNIT_CLAMPED':
            knots=[0.]*(p+1)+[i/(n-p) for i in range(1,n-p)]+[1.]*(p+1)
        elif template=='KNOT_UNIT_GAPS':
            count=self.uint()
            if count<2 or count>len(self.tokens)-self.i:raise ValueError('invalid distinct knot count')
            values=[0.];mults=[self.uint()]
            for _ in range(count-1):values.append(values[-1]+self.num('unit_gap'));mults.append(self.uint())
            if any(not 1<=m<=p+1 for m in mults):raise ValueError('invalid knot multiplicity')
            values=[v/values[-1] for v in values]
            if any(a>=b for a,b in zip(values,values[1:])):raise ValueError('knot gap lost in floating point')
            knots=[v for v,m in zip(values,mults) for _ in range(m)]
        else:raise ValueError('unknown knot structure')
        mode=self.take()
        if mode=='UNIT_WEIGHTS':weights=[1.]*n
        elif mode=='WEIGHTS':weights=[self.num('weight') for _ in range(n)]
        else:raise ValueError('unknown weight mode')
        periodic=self.take()
        if periodic not in ('true','false'):raise ValueError('missing periodicity')
        d={'degree':p,'points':points,'knots':knots,'weights':weights,'periodic':periodic=='true'}
        if not implicit:validate_nurbs(d)
        return d
    def emit_nurbs(self,d,dim):
        validate_nurbs(d);out=(['<sx>'] if dim==2 else [])+['<nurbs>','<iv>',str(d['degree']),'<iv>',str(len(d['points']))]
        for pt in d['points']:out+=['<cp>']+local_point(pt) if dim==2 else ['<pt>']+list(map(repr,pt))
        out+=['<iv>',str(len(d['knots']))]
        for v in d['knots']+d['weights']:out+=['<sv>',repr(v)]
        return out+['<bool>','true' if d['periodic'] else 'false']
    def loop(self):
        orientation=self.take();curves=[]
        if orientation not in ('NoneLoopOrientation','CounterclockwiseLoopOrientation','ClockwiseLoopOrientation'):raise ValueError('loop orientation')
        while self.tokens[self.i]!='LOOP_END':
            kind=self.take()
            if kind=='NURBS_I':d=self.nurbs(2,True)
            elif kind=='POLY_I':
                n=self.uint()
                if n<2 or n>len(self.tokens)-self.i:raise ValueError('polyline count')
                d={'points':[self.pointn() for _ in range(n-1)]}
            elif kind in ('LINE_I','ARC_I','ARC_BULGE_I'):
                d={'points':[self.pointn()]}
                if kind=='ARC_I':d['angle']=self.num('angle')
                elif kind=='ARC_BULGE_I':
                    sign=self.take()
                    if sign not in ('CCW','CW'):raise ValueError('arc orientation')
                    d['bulge']=self.num('bulge')*(1 if sign=='CCW' else -1)
            else:raise ValueError('unknown implicit curve '+kind)
            curves.append((kind,d))
        self.expect('LOOP_END')
        if not curves:raise ValueError('empty loop')
        out=['<sl>','<or>',orientation]
        for (kind,d),(_,following) in zip(curves,curves[1:]+curves[:1]):
            a=d['points'][0];b=following['points'][0]
            if kind in ('LINE_I','ARC_I','ARC_BULGE_I'):
                if distance(a,b)==0:raise ValueError('quantization collapsed curve endpoints')
                out+=['<sx>','<line>' if kind=='LINE_I' else '<arc>']+local_point(a)+local_point(b)
                if kind in ('ARC_I','ARC_BULGE_I'):
                    angle=d.get('angle',4*math.atan(d.get('bulge',0)))
                    if not 0<abs(angle)<2*math.pi:raise ValueError('invalid implicit arc sweep')
                    factor=(1-d['bulge']**2)/(4*d['bulge']) if kind=='ARC_BULGE_I' else .5/math.tan(angle/2)
                    center=[(a[0]+b[0])/2-(b[1]-a[1])*factor,(a[1]+b[1])/2+(b[0]-a[0])*factor]
                    out+=local_point(center)+['<or>','CCW' if angle>0 else 'CW']
            elif kind=='POLY_I':
                points=d['points']+[b];out+=['<sx>','<polyline>','<iv>',str(len(points))]
                for pt in points:out+=['<pt>']+local_point(pt)
            else:
                d['points'].append(b)
                if not clamped(d):raise ValueError('implicit NURBS must interpolate endpoints')
                out+=self.emit_nurbs(d,2)
        return out
    def decode(self):
        while self.i<len(self.tokens):
            pos=self.i;t=self.take();entity=self.entities[pos]
            if t.startswith('PTR_'):
                kind=t[4:]
                if kind not in POINTERS or not isinstance(entity,dict) or entity.get('kind')!=kind:raise ValueError('pointer kind/reference mismatch')
                self.pointer_rows.append({'position':len(self.out),'token_position':pos,'key':entity})
                self.out.append('<'+kind.lower()+'_ptr>');continue
            if entity is not None:raise ValueError('inactive pointer must have null sentinel')
            if t in REMOVED_TOKENS:raise ValueError('obsolete token '+t)
            if t=='LOOP_DELTA':
                if self.coordinate_state is None:self.coordinate_state={}
                self.out+=self.loop()
            elif t in ('NURBS_DELTA_2','NURBS_DELTA_3'):
                saved_state=self.coordinate_state;self.coordinate_state={}
                dim=int(t[-1]);self.out+=self.emit_nurbs(self.nurbs(dim),dim);self.coordinate_state=saved_state
            elif t=='ANGLE_TURNS':
                sign=self.take()
                if sign not in ('POSITIVE','NEGATIVE'):raise ValueError('angle sign')
                turns=self.uint();fraction=self.num('angle')
                if not 0<=fraction<=2*math.pi:raise ValueError('turn fraction')
                self.out.append(repr((turns*2*math.pi+fraction)*(1 if sign=='POSITIVE' else -1)))
            elif t=='FRAME_XY':
                origin=self.pointn(3);x=[self.num('direction') for _ in range(3)];y=[self.num('direction') for _ in range(3)]
                def unit(a):
                    n=math.sqrt(sum(v*v for v in a))
                    if n<1e-8:raise ValueError('degenerate frame')
                    return [v/n for v in a]
                x=unit(x);dot=sum(a*b for a,b in zip(x,y));y=unit([b-dot*a for a,b in zip(x,y)])
                z=[x[1]*y[2]-x[2]*y[1],x[2]*y[0]-x[0]*y[2],x[0]*y[1]-x[1]*y[0]]
                self.out+=['<frame>','<pt>']+list(map(repr,origin))
                for a in (x,y,z):self.out+=['<dir>']+list(map(repr,a))
            elif t.startswith('NUM_'):
                if t[4:].lower() not in EXPLICIT_ROLES:raise ValueError('unknown explicit numeric role '+t)
                self.out.append(repr(self.num(t[4:].lower())))
            elif t=='UINT':self.i-=1;self.out.append(str(self.uint()))
            elif t=='AUTO_REFERENCE':self.reference_count+=1;self.out.append('reference_'+str(self.reference_count).zfill(6))
            elif t=='TEXT':
                value=[]
                while self.tokens[self.i]!='TEXT_END':
                    b=self.bin()
                    if b>255:raise ValueError('invalid UTF8 byte')
                    value.append(b)
                self.expect('TEXT_END');self.out.append(bytes(value).decode('utf8'))
            elif t in SPECIAL or t.startswith('BIN_'):raise ValueError('unexpected token '+t)
            else:
                self.out.append(t)
                if t in ('<es>','<sp>'):self.coordinate_state=None
        return self.out,self.pointer_rows


def decode(value_ids, entity_refs, vocabulary, *, reference_count=0):
    validate_vocabulary(vocabulary)
    if len(value_ids)!=len(entity_refs):raise ValueError('token/entity length differs')
    if any(type(i) is not int or not 0<=i<len(vocabulary) for i in value_ids):raise ValueError('unknown value ID')
    tokens=[vocabulary[i] for i in value_ids]
    # Validate the sentinel at every position, including inside compact productions.
    for t,e in zip(tokens,entity_refs):
        if (e is not None)!=t.startswith('PTR_'):raise ValueError('pointer activation/sentinel mismatch')
    r=Reader(tokens,entity_refs);r.reference_count=reference_count
    return r.decode()
