"""Move back onto the working area for the second turn of an opposite-face box."""
import numpy as np

from build import Z
from motion import goal
from . import arms
from .square import high_approach


def relay(m,x,y,a,style):
    p = arms.Segment(m,'R')
    # Re-establish the same contact geometry used for a long-side handoff.
    # This is an unpowered push. The carton is never attached or repositioned.
    dx = .021 + (1.294-x)
    dy = .553-y
    length = round(5.25+.3*style,3)

    def target(u,gap=0.):
        blend=.11
        f=(u+blend)**2/(4.*blend) if abs(u)<blend else max(u,0.)
        b=np.radians(a+(82.-a)*f)
        c,s=np.cos(b),np.sin(b)
        corner=np.array([-arms.A*c-.008*s,-arms.A*s+.008*c])
        angle=91.-11.85*u
        normal=np.array([np.cos(np.radians(angle)),np.sin(np.radians(angle))])
        point=np.array([x+dx*u+.002*np.sin(np.pi*u),y+dy*u])+corner+(.006-gap)*normal
        return goal(*point,angle,height=Z+.056,dip=-26,invert=True)

    high_approach(p,target(-.21))
    for t in np.linspace(.01,1,100):
        u=arms.joint_roll(t,1,.13)*1.21-.21
        p.at(4.+t*(length+.8),target(u))
    back=round(6.+length,3)
    p.arc(back,lambda u:target(1,u*.08),24)
    p.joint(back+2.26,np.radians([-17,-54,10,-68,91,9,-20]))
    p.home(back+4.50)
    return p,back
