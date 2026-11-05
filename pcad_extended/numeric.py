"""The frozen 1024-bin numeric contract; never clip input values."""
import math

RANGES = {
    'uv': (0., 1.), 'cs_origin': (-1., 1.), 'rot': (0., 2*math.pi),
    'pos': (-1., 1.), 'dir': (-1., 1.), 'len': (0., 2.),
    'disp': (-2., 2.), 'scale': (0., 2.), 'angle': (-2*math.pi, 2*math.pi),
    'sweep': (0., 2*math.pi), 'taper': (-math.pi/2, math.pi/2),
    'knot': (0., 1.), 'weight': (0., 1.),
}


def quantize(x, slot):
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f'nonfinite:{slot}')
    if slot == 'degree':
        if x != int(x) or not 1 <= x <= 7:
            raise ValueError('unsupported:degree')
        return int(x)-1
    a, b = RANGES[slot]
    if not a <= x <= b:
        raise ValueError(f'out_of_range:{slot}:{x}')
    if a == -b:
        return 512 + round((512 if x < 0 else 511)*x/b)
    return round((x-a)*1023/(b-a))


def dequantize(q, slot):
    if type(q) is not int or not 0 <= q < 1024:
        raise ValueError('invalid_bin')
    if slot == 'degree':
        if q > 6:
            raise ValueError('invalid_degree_bin')
        return q+1
    a, b = RANGES[slot]
    if a == -b:
        return (q-512)*b/(512 if q <= 512 else 511)
    return a+(b-a)*q/1023
