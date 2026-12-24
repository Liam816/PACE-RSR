"""Final unpowered centering stroke for the narrow 05 carton."""
from .full_square import stroke


def square(m, i, x, y, a):
    return stroke(m, i, x, y, a, z=.190, offset=.059, dx=.002, finish=1.334,
                  angle=-3., early=18., trim=1.26, head=.17, extra=.0003,
                  retract=[-28,-50,10,-68,91,9,-20])
