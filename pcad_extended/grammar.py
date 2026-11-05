"""One bidirectional production registry for visible tokens and pointer slots.

Tree values are decoded parameters, not hidden fields: the tree is completely
recoverable from the token stream and actual selected candidate keys.
"""
from dataclasses import dataclass
from .numeric import quantize, dequantize

LABELS = tuple('<'+s+'>' for s in '''ss se sr sw slo sm sh sf sc sb st spl
sp sl ref end es res em pe pd ln arc cir ell ear nu pl pt axis plane kn uw w
xp xn yp yn zp zn cw ccw new join cut int yes no raw base offset from one two sym
dist thru to pos neg both tap tw ang ch eq td tol glue move rot perp para right
round trf ruled smooth rev sharp rounded top bottom all con fi proj'''.split())
VOCABULARY = LABELS + tuple(f'BIN_{i}' for i in range(1024))
TOKEN_ID = {s:i for i,s in enumerate(VOCABULARY)}
OP_NAMES = dict(zip(('<ss>','<se>','<sr>','<sw>','<slo>','<sm>','<sh>','<sf>','<sc>','<sb>','<st>','<spl>'),
                    ('Sketch','ExtrudeFeature','RevolveFeature','SweepFeature','LoftFeature','MirrorFeature','ShellFeature','FilletFeature','ChamferFeature','BooleanFeature','TransformFeature','SplitFeature')))
# Nodes: fixed label, Q, pointer, record, choice, terminated list, optional, named.
def Q(slot, n=1): return ('q', slot, n)
def P(slot): return ('pointer', slot)
def R(**fields): return ('record', tuple(fields.items()))
def C(**branches): return ('choice', {'<'+k+'>':v for k,v in branches.items()})
def E(*labels): return ('enum', tuple('<'+s+'>' for s in labels))
def L(node, minimum=0): return ('list', node, minimum)
def O(label, node=None): return ('optional', '<'+label+'>', node)
def N(name): return ('named', name)
EMPTY = R()
AXES = E('xp','xn','yp','yn','zp','zn')
PLANE = C(plane=R(origin=Q('pos',3), normal=Q('dir',3), x_axis=Q('dir',3)))
AXIS = C(axis=R(origin=Q('pos',3), direction=Q('dir',3)))

def choice_ref(slot, direct, world=False):
    return ('reference', slot, direct, world)

def nurbs(dim):
    return R(degree=Q('degree'), poles=L(Q('uv' if dim==2 else 'pos',dim),1),
             knots=R(marker='<kn>', values=L(Q('knot'),1)),
             weights=C(uw=EMPTY,w=R(values=L(Q('weight'),1))))

CURVE2 = C(ln=R(start=Q('uv',2)), arc=R(start=Q('uv',2),sweep=Q('sweep'),winding=E('cw','ccw')),
    cir=R(center=Q('uv',2),radius=Q('len')),
    ell=R(center=Q('uv',2),major_axis=Q('dir',2),major_radius=Q('len'),minor_radius=Q('len')),
    ear=R(center=Q('uv',2),major_axis=Q('dir',2),major_radius=Q('len'),minor_radius=Q('len'),start_angle=Q('sweep'),sweep=Q('sweep')),
    nu=nurbs(2), pl=R(points=L(Q('uv',2),1)))
CURVE3 = C(ln=R(start=Q('pos',3),end=Q('pos',3)),arc=R(start=Q('pos',3),mid=Q('pos',3),end=Q('pos',3)),
    cir=R(center=Q('pos',3),normal=Q('dir',3),radius=Q('len')),
    ell=R(center=Q('pos',3),normal=Q('dir',3),major_axis=Q('dir',3),major_radius=Q('len'),minor_radius=Q('len')),
    ear=R(center=Q('pos',3),normal=Q('dir',3),major_axis=Q('dir',3),major_radius=Q('len'),minor_radius=Q('len'),start_angle=Q('sweep'),sweep=Q('sweep')),
    nu=nurbs(3),pl=R(points=L(Q('pos',3),1)))
REGISTRY = {
    'PlaneChoice': choice_ref('PLANE',PLANE), 'AxisChoice': choice_ref('AXIS',AXIS,True),
    'EntityChoice': choice_ref('ENTITY',PLANE),
    'Profile': C(sp=R(loops=L(C(sl=R(curves=L(CURVE2,1))),1))),
    'SketchReference': C(ref=R(geometry=('choice',{**CURVE3[1],**PLANE[1],'<pt>':R(point=Q('pos',3))}),
        roles=L(E('con','fi','proj'),1), projection=('projection',))),
    'Combine': C(new=EMPTY,join=R(bodies=L(P('BODY'),1)),cut=R(bodies=L(P('BODY'),1)),int=R(bodies=L(P('BODY'),1))),
    'Start': C(base=EMPTY,offset=R(value=Q('disp')),from_=EMPTY),
    'ExtrudeSide': C(dist=R(distance=Q('len'),taper=O('tap',Q('taper')),direction=('optional_enum',('<pos>','<neg>'))),
        thru=R(direction=E('pos','neg','both'),taper=O('tap',Q('taper'))),
        to=R(entity=N('EntityChoice'),chained=O('ch'),offset=O('offset',Q('disp')))),
    'RevolveSide': C(ang=R(angle=Q('angle')),to=R(entity=N('EntityChoice'),chained=O('ch'),offset=O('offset',Q('disp')))),
}
REGISTRY['Start'][1].pop('<from_>')
REGISTRY['Start'][1]['<from>']=R(entity=N('EntityChoice'),offset=O('offset',Q('disp')))
REGISTRY['ExtrudeExtents']=C(one=R(first=N('ExtrudeSide')),two=R(first=N('ExtrudeSide'),second=N('ExtrudeSide')),
    sym=R(marker='<dist>',distance=Q('len'),taper=O('tap',Q('taper'))))
REGISTRY['RevolveExtents']=C(one=R(first=N('RevolveSide')),two=R(first=N('RevolveSide'),second=N('RevolveSide')),
    sym=R(marker='<ang>',angle=Q('angle')))
REGISTRY['Action']=C(
    ss=R(plane=N('PlaneChoice'),direction=AXES,origin=Q('cs_origin',2),rotation=Q('rot'),scale=Q('scale'),profiles=L(N('Profile')),references=L(N('SketchReference'))),
    se=R(profiles=L(P('PROFILE'),1),combine=N('Combine'),start=N('Start'),extents=N('ExtrudeExtents'),twist=O('tw',Q('angle')),raw=O('raw')),
    sr=R(profiles=L(P('PROFILE'),1),axis=N('AxisChoice'),combine=N('Combine'),extents=N('RevolveExtents'),raw=O('raw')),
    sw=R(profiles=L(P('PROFILE'),1),path=L(R(entity=P('PATH'),reverse=O('rev')),1),orientation=E('perp','para'),transition=E('right','round','trf'),combine=N('Combine'),raw=O('raw')),
    slo=R(profiles=L(P('PROFILE'),1),interpolation=E('smooth','ruled'),combine=N('Combine'),raw=O('raw')),
    sm=R(bodies=L(P('BODY'),1),plane=N('PlaneChoice'),combine=E('yes','no')),
    sh=R(bodies=L(P('BODY')),faces=L(P('FACE')),inside=Q('len'),outside=Q('len'),style=E('sharp','rounded')),
    sf=R(radius=Q('len'),edges=L(P('EDGE'),1)),
    sc=C(eq=R(distance=Q('len'),edges=L(P('EDGE'),1)),td=R(distance_one=Q('len'),distance_two=Q('len'),pairs=L(R(edge=P('EDGE'),face=P('FACE')),1))),
    sb=R(operation=E('join','cut','int'),targets=L(P('BODY'),1),tools=L(P('BODY')),tolerance=O('tol',Q('len')),glue=O('glue'),raw=O('raw')),
    st=R(bodies=L(P('BODY'),1),transform=C(move=R(vector=Q('disp',3)),rot=R(axis=N('AxisChoice'),angle=Q('angle')))),
    spl=R(body=P('BODY'),plane=N('PlaneChoice'),keep=E('top','bottom','all')))
REGISTRY['Terminal']=C(res=R(bodies=L(P('RESULT_BODY'),1),end='<em>'))

@dataclass(frozen=True)
class Decision:
    category: str
    choices: tuple = ()
    slot: str | None = None

class ParseError(ValueError): pass


def production(node, context=None):
    """Incremental coroutine; each send consumes precisely one visible decision."""
    if isinstance(node,str):
        yield Decision('label',(node,)); return node
    kind=node[0]
    if kind=='named': return (yield from production(REGISTRY[node[1]],context))
    if kind=='q':
        values=[]
        for _ in range(node[2]): values.append((yield Decision('numeric',slot=node[1])))
        return values[0] if node[2]==1 else values
    if kind=='pointer':
        yield Decision('label',('<pe>',))
        return (yield Decision('pointer',slot=node[1]))
    if kind=='enum': return (yield Decision('label',node[1]))
    if kind=='choice':
        tag=yield Decision('label',tuple(node[1]))
        return {'tag':tag,'value':(yield from production(node[1][tag],context))}
    if kind=='record':
        result={}
        for field,child in node[1]: result[field]=yield from production(child,result)
        return result
    if kind=='list':
        items=[]
        while True:
            tag=yield Decision('peek',('<end>',))
            if tag=='<end>':
                yield Decision('label',('<end>',))
                if len(items)<node[2]: raise ParseError('empty_required_list')
                return items
            items.append((yield from production(node[1],context)))
    if kind=='optional':
        tag=yield Decision('peek',(node[1],))
        if tag!=node[1]: return False if node[2] is None else None
        yield Decision('label',(node[1],))
        return True if node[2] is None else (yield from production(node[2],context))
    if kind=='optional_enum':
        tag=yield Decision('peek',node[1])
        return (yield Decision('label',node[1])) if tag in node[1] else None
    if kind=='reference':
        choices=('<pe>','<pd>')+(AXES[1] if node[3] else ())
        tag=yield Decision('label',choices)
        if tag=='<pe>': return {'tag':tag,'value':(yield Decision('pointer',slot=node[1]))}
        if tag=='<pd>': return {'tag':tag,'value':(yield from production(node[2],context))}
        return {'tag':tag,'value':{}}
    if kind=='projection':
        roles=context['roles']
        if len(roles)!=len(set(roles)) or roles!=sorted(roles,key=('<con>','<fi>','<proj>').index):
            raise ParseError('invalid_reference_roles')
        if '<proj>' in roles: return (yield from production(R(source=P('PROJECT_SOURCE'),direction=Q('dir',3))))
        return None
    raise AssertionError(node)


def stream(terminal=False):
    result=yield from production(N('Terminal' if terminal else 'Action'))
    if not terminal: yield Decision('label',('<es>',))
    return result


def parse(tokens, selected, *, terminal=False, bind=None):
    """Selected maps token positions to keys. No slot sidecar is consumed."""
    gen=stream(terminal); decision=next(gen); pos=0; events=[]; used=set()
    try:
        while True:
            if decision.category=='pointer':
                pointer_pos=pos-1
                if pointer_pos not in selected: raise ParseError(f'missing_pointer:{pointer_pos}')
                key=selected[pointer_pos]; used.add(pointer_pos)
                value=bind(decision.slot,key) if bind else key
                events.append({'position':pointer_pos,'slot':decision.slot,'key':key})
            else:
                if pos>=len(tokens): raise ParseError(f'incomplete:{decision}')
                token=tokens[pos]
                if decision.category=='peek': value=token
                elif decision.category=='numeric':
                    value=dequantize(token,decision.slot);pos+=1
                else:
                    if token not in decision.choices: raise ParseError(f'expected:{decision.choices}:got:{token}')
                    value=token;pos+=1
            decision=gen.send(value)
    except StopIteration as done:
        if pos!=len(tokens) or used!=set(selected): raise ParseError('trailing_tokens_or_pointer_bindings')
        return done.value,events


def emit(node,value,tokens,selected,context=None):
    if isinstance(node,str): tokens.append(node);return
    kind=node[0]
    if kind=='named': return emit(REGISTRY[node[1]],value,tokens,selected,context)
    if kind=='q':
        values=[value] if node[2]==1 else value
        if len(values)!=node[2]: raise ValueError('numeric_arity')
        tokens.extend(quantize(x,node[1]) for x in values);return
    if kind=='pointer': selected[len(tokens)]=value;tokens.append('<pe>');return
    if kind=='enum':
        if value not in node[1]: raise ValueError('enum')
        tokens.append(value);return
    if kind=='record':
        allowed={k for k,_ in node[1]}
        if set(value)-allowed: raise ValueError('unrepresented_fields:'+str(set(value)-allowed))
        for field,child in node[1]: emit(child,value.get(field),tokens,selected,value)
        return
    if kind=='choice':
        tag=value['tag'];tokens.append(tag);emit(node[1][tag],value['value'],tokens,selected,context);return
    if kind=='list':
        if len(value)<node[2]: raise ValueError('empty_required_list')
        for item in value: emit(node[1],item,tokens,selected,context)
        tokens.append('<end>');return
    if kind=='optional':
        if value is None or value is False: return
        tokens.append(node[1])
        if node[2] is not None: emit(node[2],value,tokens,selected,context)
        return
    if kind=='optional_enum':
        if value is not None: emit(('enum',node[1]),value,tokens,selected,context)
        return
    if kind=='reference':
        tag=value['tag'];tokens.append(tag)
        if tag=='<pe>': selected[len(tokens)-1]=value['value']
        elif tag=='<pd>': emit(node[2],value['value'],tokens,selected,context)
        elif not node[3] or tag not in AXES[1]: raise ValueError('invalid_reference_branch')
        return
    if kind=='projection':
        if '<proj>' in context['roles']: emit(R(source=P('PROJECT_SOURCE'),direction=Q('dir',3)),value,tokens,selected)
        elif value is not None: raise ValueError('projection_without_role')
        return
    raise AssertionError(node)


def encode(tree, *, terminal=False):
    tokens=[];selected={}
    emit(N('Terminal' if terminal else 'Action'),tree,tokens,selected)
    if not terminal: tokens.append('<es>')
    # Shared parser validates branches and computes slots from visible grammar.
    decoded,events=parse(tokens,selected,terminal=terminal)
    ids=[len(LABELS)+t if type(t) is int else TOKEN_ID[t] for t in tokens]
    return {'value_ids':ids,'pointer_values':align_pointers(ids,selected),'pointer_targets':events},decoded


def tokens_from_ids(ids):
    result=[]
    for i in ids:
        if type(i) is not int or not 0<=i<len(VOCABULARY): raise ParseError('invalid_token_id')
        result.append(LABELS[i] if i<len(LABELS) else i-len(LABELS))
    return result


# Parallel pointer lane only: not a Label/Value vocabulary class or candidate.
POINTER_NA = '<na>'


def align_pointers(ids, selected):
    values=[selected.get(i,POINTER_NA) for i in range(len(ids))]
    restored=pointer_selections(ids,values)
    if restored!=selected: raise ParseError('pointer_position_out_of_range')
    return values


def pointer_selections(ids, values):
    """Decode an equal-length pointer lane without introducing null candidates."""
    if len(ids)!=len(values): raise ParseError('pointer_lane_length_mismatch')
    selected={}
    for i,(token,value) in enumerate(zip(tokens_from_ids(ids),values)):
        if token=='<pe>':
            if not isinstance(value,dict): raise ParseError('pe_requires_candidate')
            selected[i]=value
        elif value!=POINTER_NA: raise ParseError('non_pe_requires_na')
    return selected
