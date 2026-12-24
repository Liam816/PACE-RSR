"""MuJoCo visual geometry upload and shared CPU ray tracing buffers."""
import ctypes as C
import sys
import weakref
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np


Vec = C.c_void_p
I, F = C.c_int, C.c_float


def ptr(a):
    return Vec(a.ctypes.data) if a is not None else None


def float32(a):
    return np.ascontiguousarray(a, np.float32)


def linear(a):
    return np.where(a < .04045, a/12.92, ((a+.055)/1.055)**2.4)


def _primitive(kind, size):
    """Convert MJCF primitives to triangles in their local coordinates."""
    if kind == mj.mjtGeom.mjGEOM_BOX:
        faces = []
        for axis in range(3):
            for sign in [-1,1]:
                n = np.eye(3)[axis]*sign
                a = np.eye(3)[(axis+1)%3]
                b = np.cross(n,a)
                faces.extend((n-a-b,n+a-b,n+a+b,n-a-b,n+a+b,n-a+b))
        v=np.array(faces)*size
    elif kind == mj.mjtGeom.mjGEOM_CYLINDER:
        radius,height=size[:2]
        faces=[]
        top=np.array([0.,0.,height])
        t=np.arange(49)*np.pi/24.
        ring=np.column_stack([np.cos(t),np.sin(t),np.zeros(49)])*radius
        for a,b in zip(ring,ring[1:]):
            faces.extend([a-top,b-top,b+top, a-top,b+top,a+top, top,a+top,b+top, -top,b-top,a-top])
        v=np.array(faces)
    elif kind in (mj.mjtGeom.mjGEOM_SPHERE, mj.mjtGeom.mjGEOM_ELLIPSOID, mj.mjtGeom.mjGEOM_CAPSULE):
        from trimesh import creation

        if kind == mj.mjtGeom.mjGEOM_CAPSULE:
            mesh = creation.capsule(radius=size[0], height=2 * size[1])
        else:
            mesh = creation.icosphere()
            mesh.apply_scale(size if kind == mj.mjtGeom.mjGEOM_ELLIPSOID else size[0])
        return mesh.vertices, mesh.vertex_normals, None, mesh.faces, mesh.faces, None
    else:
        raise ValueError(f'Unsupported visual primitive {kind}')
    n=np.cross(v[1::3]-v[::3],v[2::3]-v[::3])
    n/=np.maximum(1e-12,np.linalg.norm(n,axis=1,keepdims=True))
    idx=np.arange(len(v),dtype=np.int32).reshape(-1,3)
    return v,np.repeat(n,3,axis=0),None,idx,idx,None


def _mesh(m, k):
    """Preserve independently indexed OBJ vertex normals and texture coordinates."""
    def span(adr,num):
        return slice(adr[k],adr[k]+num[k])
    faces=span(m.mesh_faceadr,m.mesh_facenum)
    v=m.mesh_vert[span(m.mesh_vertadr,m.mesh_vertnum)]
    n=m.mesh_normal[span(m.mesh_normaladr,m.mesh_normalnum)]
    uv,ti=None,None
    if m.mesh_texcoordnum[k]:
        st=m.mesh_texcoord[span(m.mesh_texcoordadr,m.mesh_texcoordnum)]
        uv=np.column_stack([st,np.zeros(len(st),np.float32)])
        ti=m.mesh_facetexcoord[faces]
    return v,n,uv,m.mesh_face[faces],m.mesh_facenormal[faces],ti


def _surface(m, i, finish):
    """Resolve MJCF colors and optional scene-specific material defaults."""
    mid = int(m.geom_matid[i])
    rgba = m.geom_rgba[i]
    name = m.geom(i).name
    if mid >= 0:
        if np.array_equal(rgba, [.5, .5, .5, 1.]):
            rgba = m.mat_rgba[mid]
        name += '_' + m.material(mid).name
    if rgba[3] < .025:
        return None

    emissive = mid >= 0 and m.mat_emission[mid] > .02
    if finish is None:
        metal, rough, kind = .055, .30, 3 if emissive else 0
    else:
        metal, rough, kind = finish(name, emissive)
    if mid >= 0:
        if m.mat_metallic[mid] >= 0:
            metal = m.mat_metallic[mid]
        if m.mat_roughness[mid] >= 0:
            rough = m.mat_roughness[mid]
    return float32([*linear(rgba[:3]), metal, rough, kind])


def _library(library_dir, wrist):
    ext = 'dylib' if sys.platform == 'darwin' else 'so'
    name = 'camera-wrist' if wrist else 'camera'
    path = Path(library_dir).resolve() / f'{name}.{ext}'
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. Build it with foundation/rendering/compile.sh.')
    lib = C.CDLL(str(path))
    for fn, args, result in [
        (lib.startScene,[Vec],Vec),
        (lib.add,[Vec,Vec,Vec,Vec,I,Vec,Vec,Vec,I,Vec,Vec,Vec,Vec,I,I,I],None),
        (lib.refitSkin,[Vec,I],None),
        (lib.paintRays,[Vec,I,I,Vec,F,I,I,Vec,Vec,Vec,I],None),
        (lib.endScene,[Vec],None),
    ]:
        fn.argtypes,fn.restype=args,result
    return lib


class Studio:
    """Upload a MuJoCo model once and refit its moving parts for each frame.

    The optional finish(name, emissive) callback maps geom and material names
    to (metallic, roughness, shader tag). Explicit MJCF values take priority.
    Planes use the native shader's analytical floor at z=0.
    """

    def __init__(self, m, *, library_dir='work', environment=None, environment_blur=9.,
                 wrist=False, finish=None, groups=None):
        self.m = m
        self.lib = _library(library_dir, wrist)
        self.hdr = None
        if environment is not None:
            env = cv2.imread(str(environment), cv2.IMREAD_UNCHANGED)
            if env is None or env.shape != (1024, 2048, 3):
                raise ValueError(f'Invalid HDR map at {environment}')
            env = cv2.GaussianBlur(np.minimum(env, 4.), (0, 0), environment_blur)
            self.hdr = float32(env[:, :, ::-1])
        self.scene = self.lib.startScene(ptr(self.hdr))
        self._close = weakref.finalize(self, self.lib.endScene, self.scene)
        self.refs = []
        self.ids = []
        self._init_geometries(groups, finish)

    def _init_geometries(self, groups, finish):
        m=self.m
        cache={}
        self.bind=mj.MjData(m)
        mj.mj_forward(m,self.bind)
        for i in range(m.ngeom):
            typ=int(m.geom_type[i])
            # The sole ground plane is evaluated analytically in camera.cpp.
            if typ == mj.mjtGeom.mjGEOM_PLANE or (groups is not None and m.geom_group[i] not in groups):
                continue
            mat = _surface(m, i, finish)
            if mat is None:
                continue
            if typ==mj.mjtGeom.mjGEOM_MESH:
                key = int(m.geom_dataid[i])
                if key not in cache:
                    cache[key]=_mesh(m,key)
                geom=cache[key]
            else:
                geom=_primitive(typ,m.geom_size[i])
            self._add(i,*geom,mat)
        self.ids=np.asarray(self.ids,np.int32)
        if m.nskin:
            self._init_skins()
        self.poses=np.tile(np.eye(3,4,dtype=np.float32),(len(self.refs),1,1))

    def _init_skins(self):
        """Batch deformable surfaces by material and share the MuJoCo vertex buffers."""
        m=self.m
        self.skin_scene=mj.MjvScene(m,maxgeom=m.ngeom+m.nsite+m.nskin+100)
        self.skin_options=mj.MjvOption()
        self.skin_camera=mj.MjvCamera()
        self.bones=np.unique(m.skin_bonebodyid)
        self._update_skin_buffers(self.bind)
        # MuJoCo indexes faces locally within each skin.
        faces=m.skin_face+np.repeat(m.skin_vertadr,m.skin_facenum)[:,None]
        v=self.skin_scene.skinvert.reshape(-1,3)
        n=self.skin_scene.skinnormal.reshape(-1,3)
        batches = {}
        for i, mid in enumerate(m.skin_matid):
            if mid >= 0:
                rgba = m.mat_rgba[mid]
                metal, rough = m.mat_metallic[mid], m.mat_roughness[mid]
            else:
                rgba = m.skin_rgba[i]
                metal, rough = 0., .5
            mat = (*linear(rgba[:3]), max(0., metal), rough if rough >= 0 else .5, 0)
            start = m.skin_faceadr[i]
            batches.setdefault(mat, []).append(faces[start:start + m.skin_facenum[i]])
        for mat, parts in batches.items():
            indices = np.concatenate(parts)
            self._add(None, v, n, None, indices, indices, None, float32(mat))

    def _update_skin_buffers(self,d):
        # Use the same skeletal deformation and surface normals as native
        # MuJoCo. Reuse one result across the cameras at the same time step.
        pose=np.column_stack((d.xpos[self.bones],d.xquat[self.bones]))
        if np.array_equal(pose,getattr(self,'skin_pose',None)):
            return False
        mj.mjv_updateScene(self.m,d,self.skin_options,None,self.skin_camera,
                           mj.mjtCatBit.mjCAT_ALL,self.skin_scene)
        self.skin_pose=pose
        return True

    def update(self,d):
        rigid=self.poses[:len(self.ids)]
        rigid[:,:,:3]=d.geom_xmat[self.ids].reshape(-1,3,3)
        rigid[:,:,3]=d.geom_xpos[self.ids]
        if self.m.nskin and self._update_skin_buffers(d):
            for index in range(len(self.ids), len(self.refs)):
                self.lib.refitSkin(self.scene, index)

    def _add(self,i,v,n,uv,f,ni,ti,mat):
        m=self.m
        static = i is not None and m.body_weldid[m.geom_bodyid[i]]==0
        if static:
            R=self.bind.geom_xmat[i].reshape(3,3)
            v=v@R.T+self.bind.geom_xpos[i]
            n=n@R.T
        v,n=float32(v),float32(n)
        if uv is not None:uv=float32(uv)
        vi,ni,ti=[None if a is None else np.ascontiguousarray(a,np.int32) for a in (f,ni,ti)]
        for ids,buf in ((vi,v),(ni,n),(ti,uv)):
            if ids is not None and (ids.shape!=vi.shape or ids.min()<0 or ids.max()>=len(buf)):
                raise ValueError('Invalid mesh attribute on '+(m.geom(i).name if i is not None else 'skin'))
        tex=[None]*3
        w=h=0
        mid=m.geom_matid[i] if i is not None else -1
        if mid>=0 and uv is not None:
            role=mj.mjtTextureRole
            for slot,ch in enumerate([role.mjTEXROLE_RGB,role.mjTEXROLE_ORM,role.mjTEXROLE_NORMAL]):
                idx=m.mat_texid[mid,ch]
                if idx<0:continue
                width,height=m.tex_width[idx],m.tex_height[idx]
                if w and (w!=width or h!=height):raise ValueError('Mismatched texture maps')
                w,h=int(width),int(height)
                nchan=m.tex_nchannel[idx]
                start=m.tex_adr[idx]
                rgb=m.tex_data[start:start+w*h*nchan].reshape(h,w,nchan)
                if nchan < 3:
                    rgb = np.repeat(rgb[:, :, :1], 3, axis=2)
                tex[slot]=np.ascontiguousarray(rgb[:,:,:3],np.uint8)
        # Embree and the C++ shader share these buffers for the life of the scene.
        self.refs.append((v,n,uv,vi,ni,ti,tex))
        if i is not None:
            self.ids.append(i)
        self.lib.add(self.scene,ptr(v),ptr(n),ptr(uv),len(v),ptr(vi),ptr(ni),ptr(ti),len(vi),
                     ptr(mat),*(ptr(image) for image in tex),w,h,int(static) if i is not None else -1)
