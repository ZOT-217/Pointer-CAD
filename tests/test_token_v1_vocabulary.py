import pytest
from models.crs_pointercad.token_v1 import (make_vocabulary, REMOVED_TOKENS,
    validate_vocabulary, Reader, EXPLICIT_ROLES, numeric_role, ROLES)


def test_obsolete_labels_are_rejected_without_removing_implicit_numeric_roles():
    v=make_vocabulary(['<ss>','<nurbs>','<cp>','<edge_ptr>','<es>'])
    assert not (set(v)&REMOVED_TOKENS)
    assert sum(x.startswith('BIN_') for x in v)==1024
    assert set(EXPLICIT_ROLES)<set(ROLES)
    validate_vocabulary(v)
    for token in REMOVED_TOKENS:
        with pytest.raises(ValueError,match='obsolete'):
            Reader([token],[None]).decode()
    with pytest.raises(ValueError,match='vocabulary'):validate_vocabulary(['LOOP']+v)


def test_generic_surface_roles_and_open_text_still_supported():
    for component,role in [('u_knots[0]','knot'),('weights[0][0]','weight')]:
        assert numeric_role({'numeric_kind':'SCALAR','component':component})==role
    tokens=['TEXT']+['BIN_'+str(c) for c in '"arbitrary projection mode"'.encode()]+['TEXT_END']
    assert Reader(tokens,[None]*len(tokens)).decode()[0]==['"arbitrary projection mode"']
