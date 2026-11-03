"""Exact selected-EDGE incidence on committed CRS state; no Native rebuild."""


def adjacent_face_keys(state, edge_key):
    from cadquery2crs.representation.ir import RefKind
    from cadquery2crs.runtime import CandidateKey
    if edge_key['kind'] != 'EDGE':
        raise ValueError('topology request requires an EDGE CandidateKey')
    key = CandidateKey(RefKind.EDGE, edge_key['owner'], edge_key['local_index'])
    edges = [c for c in state.candidates(RefKind.EDGE, include_historical=True) if c.key == key]
    if len(edges) != 1 or edges[0].kernel_entity is None:
        raise ValueError('selected EDGE has no unique committed kernel entity')
    owner = state.context.bodies[key.owner]
    # OCC identity, not geometry distance or descriptor similarity. Graph
    # deduplication can omit a manifold edge sharing another edge's FACE pair.
    incident = edges[0].kernel_entity.ancestors(owner, 'Face').Faces()
    faces = [c for c in state.candidates(RefKind.FACE, include_historical=True) if c.key.owner == key.owner]
    result = []
    for face in incident:
        matches = [c for c in faces if c.kernel_entity.isSame(face)]
        if len(matches) != 1:
            raise ValueError('incident FACE lacks an exact unique source CandidateKey')
        k = matches[0].key
        item = dict(kind=k.kind.value, owner=k.owner, local_index=k.local_index)
        if item not in result: result.append(item)
    if len(result) != 2:
        raise ValueError('TwoDistances requires two distinct incident FACEs')
    return result
