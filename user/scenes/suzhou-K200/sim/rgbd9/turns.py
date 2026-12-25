"""Passive side strokes for the near and far shipping panels."""
import numpy as np
from build import TABLE
from motion import goal
from turn_box import arms
from turn_box.varied import command
from . import full, full_square


def align(m, x, y, a, *, end=.22, cx=1.285, start_x=1.232, z=.193, dip=25., angle=-85., trim=-94., load=.009):
    """The left hand brings the visible short panel into right-arm range."""
    B = m.geom('carton_collision').size[1]
    p = arms.Segment(m, 'L')
    ready = np.deg2rad([20, -43, -12, -84, -89, 7, 29])
    p.joint(1.64, ready)
    def target(u, gap):
        yaw = angle + (trim-angle)*u
        px = start_x + (cx-start_x)*u
        py = y + (end-y)*u + B + gap - load
        return goal(px,py,yaw,hand='L',height=TABLE+z,dip=dip,invert=True)
    pos, rot = target(0.,.086)
    p.at(2.9,(pos+[-.035,0,.145],rot))
    p.at(4.,target(0.,.06))
    for f in np.linspace(.005,1.,200):
        u=arms.joint_roll(f,1.,.17)*1.2-.2
        p.at(4.+4.5*f,target(max(0.,u),max(-u,0.)*.30))
    p.arc(9.7,lambda u:target(1.,.08*u),24)
    p.joint(11.8,ready)
    p.home(14.3)
    return command(m,p)


# Faces are local to the actual collision body. In plan view, with the
# infeed on the right and robot below, these are left, up, right and down.
FACES = ('+X','+Y','-X','+Y','-X','+Y','-Y','-X','+Y')


def stages(ev):
    """Ordered (stage, arm) pairs, shared by contact checks and reporting."""
    if 'strokes' in ev:
        return [(row['stage'], row['hand']) for row in ev['strokes']]
    order = [('push_i',0), ('corner_i',0), ('relay_i',1), ('repush_i',0),
             ('recorner_i',0), ('square_i',1)]
    return [(name,hand) for name,hand in order if name in ev]


def nearing(m,i,pose,*,adaptive=False):
    x,y,a = pose
    if adaptive:
        # Leave a short run-up for a final correction. Scale with the
        # remaining rotation rather than sending every carton far right.
        end = .482 - np.clip(.054+.004*abs(a),.063,.112)
        if i in (2,6,9):
            return align(m,x,y,a,cx=1.264,start_x=1.260,z=.133,dip=24.,
                         end=end,angle=-90.,trim=-93.)
        return align(m,x,y,a,cx=1.252,start_x=1.245,z=.189,end=end,angle=-91.,trim=-94.)
    if i in (2, 6, 9):
        # Leave room on the deck for the long diagonal and keep the left
        # cup array below the top edge on the shallower cartons.
        return align(m, x, y, a, cx=1.264, start_x=1.260, z=.133, dip=24.,
                     end=.345, angle=-90., trim=-93.)
    return align(m,x,y,a,cx=1.252,start_x=1.245,z=.189,end=.275,angle=-91,trim=-97.)


def square_near(m,i,pose,*,slipped=False):
    x,y,a = pose
    if i in (2, 6, 9):
        # The right wrist would approach full extension at the usual
        # contact point. Approach farther inboard and turn the pad through
        # the remaining angle to square the box with the vacuum off.
        return full_square.stroke(m, i, x, y, 90.+a, target_yaw=0., z=.130,
                                  offset=-.072, dx=-.003, finish=1.339,
                                  angle=-1., early=15., trim=7.7 if i == 9 else 8.6,
                                  head=.44, extra=-.008, dip=-23.)
    offset = -.009 if i in (4,8) else -.027
    if slipped:
        # A short powered turn leaves the front corner farther from the
        # shoulder. Aim inboard to keep the correction out of full extension.
        offset = min(offset,1.305-x)
    return full_square.stroke(m,i,x,y,90.+a,target_yaw=0.,z=.165,offset=offset,
                             dx=-.003,finish=1.339,angle=-1.,early=17.,trim=1.25 if i in (4,8) else 1.65,
                             head=.29,extra=.0002)


def extend(m, i, pose, stage):
    """Repeat a handover in the next quarter of a continuous physical turn."""
    x, y, a = pose
    if stage == 'relay_i':
        return full_square.stroke(m,i,x,y,a,z=.165,offset=.019,dx=.007,finish=1.321,
                                  angle=-4.,early=16.,trim=.24,head=.20,extra=.0002,
                                  target_y=.524)[0]
    if stage == 'repush_i':
        p, _ = full.left(m,x,y,a-90.,sideways=True,dx=.025,b=68.,over=.061,dy=.132,curve=.02)
    elif stage == 'recorner_i':
        p, _ = full.second(m,x,y,a-90.,sideways=True,over=.086,alpha=-84.,beta=-103.,
                           tilt=26.,z=.19,dx=-.036)
    else:
        raise ValueError(stage)
    return command(m,p)


def square_far(m, i, pose):
    x, y, a = pose
    return full_square.stroke(m, i, x, y, (a-90.)%180., z=.165, offset=.016, dx=-.02,
                              finish=1.315, angle=-5., early=20., trim=.47, head=.21,
                              extra=.0002, target_yaw=180.)
