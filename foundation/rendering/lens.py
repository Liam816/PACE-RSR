"""Optical ray directions at an arbitrary sensor grid, including fisheye masks."""
import numpy as np

AXES = np.diag([1., -1., -1.])  # OpenGL to OpenCV

def pose(d, name):
    T = np.eye(4)
    T[:3, :3] = d.cam(name).xmat.reshape(3, 3) @ AXES
    T[:3, 3] = d.cam(name).xpos
    return T

def angular_radius(theta, coef):
    k1, k2, k3, k4 = coef
    t = theta**2
    return theta * (1 + t * (k1 + t * (k2 + t * (k3 + t * k4))))

def unproject(k, u, v):
    """Unit directions in the optical frame. Zero vectors mark the lens mask."""
    x, y = (u-k['cx'])/k['fx'], (v-k['cy'])/k['fy']
    if k['projection'] == 'perspective':
        if k.get('lens')=='rs_inverse_brown_conrady':
            # Match librealsense rs2_deproject_pixel_to_point for this profile.
            k1,k2,p1,p2,k3=k['distortion']
            x0,y0=x,y
            for _ in range(10):
                r=x*x+y*y
                a=1+r*(k1+r*(k2+r*k3))
                xx,yy=x*a,y*a
                x=(x0-2*p1*xx*yy-p2*(r+2*xx**2))/a
                y=(y0-2*p2*xx*yy-p1*(r+2*yy**2))/a
        elif any(k.get('distortion', ())):
            import cv2
            K = np.array([[k['fx'], 0., k['cx']], [0., k['fy'], k['cy']], [0., 0., 1.]])
            uv = np.stack(np.broadcast_arrays(u,v), -1).astype(float).reshape(-1,1,2)
            xy = cv2.undistortPoints(uv, K, np.array(k['distortion'], float))
            x,y = np.moveaxis(xy.reshape(*np.broadcast(u,v).shape, 2),-1,0)
        z = 1 / np.sqrt(1 + x*x + y*y)
        return np.stack([x*z, y*z, z], -1)
    if k['projection'] != 'fisheye':
        raise ValueError(f"Unsupported lens projection {k['projection']!r}")
    # Invert the Kannala-Brandt model on its monotone part, before the aperture.
    ax, ay, a = k['aperture_cx_cy_radius']
    valid = (u-ax)**2 + (v-ay)**2 <= a*a
    theta = np.linspace(0, np.pi, 65537)
    rad = angular_radius(theta, k['distortion'])
    cut = np.flatnonzero(np.diff(rad) <= 0)
    n = cut[0]+1 if len(cut) else len(rad)
    rho = np.hypot(x,y)
    if (rho[valid] > rad[n-1]).any():
        raise ValueError('Non-invertible fisheye within aperture')
    angle = np.interp(rho, rad[:n], theta[:n])
    s = np.sin(angle)/np.maximum(rho, 1e-12)
    return np.stack([x*s, y*s, np.cos(angle)], -1) * valid[...,None]

def lens(k, samples=1):
    w,h = k['resolution']
    grid = np.empty((h,w,samples,3),np.float32)
    v,u = np.ogrid[:h,:w]
    for i in range(samples):
        dx = (i+.5)/samples
        dy = (dx*(3 if samples == 4 else 5)) % 1
        grid[:,:,i] = unproject(k,u+dx-.5,v+dy-.5)
    return grid
