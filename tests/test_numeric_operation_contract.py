import math
import pytest
from scripts.sketch_v22_codec import operation_role,positive_encode,positive_decode,nonnegative_encode,nonnegative_decode

def test_operation_sign_semantics_and_roundtrip():
    for name in ['ChamferDistance','FilletRadius']:
        assert operation_role(name)=='positive_length'
        for x in [1e-9,.001,.2]:assert positive_decode(positive_encode(x,.1),.1)==pytest.approx(x,rel=1e-14)
    for name in ['ShellThickness','AlongDistance','AgainstDistance','BooleanTolerance']:
        assert operation_role(name)=='nonnegative_length'
        for x in [0.,1e-9,.02,2.]:assert nonnegative_decode(nonnegative_encode(x))==pytest.approx(x,rel=1e-14,abs=1e-16)
    for name in ['Offset','Translation','TaperAngle','RevolveAngle']:assert operation_role(name) is None
    for x in [-1.,float('nan')]:
        with pytest.raises(ValueError):nonnegative_encode(x)
    for z in [-10.,0.,10.]:assert nonnegative_decode(z)>=0

def test_causal_operation_roles():
    import sys
    sys.path.insert(0,'/mnt/afs/L202500475/cadquery2crs-b3-v06-crs-byte-identity-20261021/src')
    from scripts.sketch_v22_grammar import ActionReaderV22,SketchCursorV22,legacy
    from cadquery2crs.representation.ir import ParameterKind
    for name in ['ChamferDistance','FilletRadius','ShellThickness','AlongDistance','AgainstDistance','BooleanTolerance','Offset']:
        reader=object.__new__(ActionReaderV22);reader.c=SketchCursorV22(['<lv>'])
        with pytest.raises(legacy._DecisionRequired) as e:reader.parameter('value',ParameterKind.LENGTH,name)
        assert e.value.decision.structured_context['role']==(operation_role(name) or 'signed_length')
