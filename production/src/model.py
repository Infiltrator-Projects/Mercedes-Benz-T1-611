"""HAL commercial geometry. Evaluate the project dimensions and assembly
recipes from analytic surfaces. Nothing here reads a mesh, drawing or raster.
The physical axes are X across the chassis, Y up and Z forward, in metres.
"""
from design import *
from codec import save,decoded
from collections import defaultdict
from math import pi,cos,sin,sqrt,acos
import numpy as np
A=np.asarray
def norm(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-16)

def grid(tex,us,vs,point,normal,uv=None,smooth=True):
    # Pick the short diagonal on curved panels, with alternating ties.
    us,vs=tuple(us),tuple(vs)
    samples=[(u,v) for v in vs for u in us]
    xyz=np.array([point(*q) for q in samples],float)
    x,y,w,h=AT[tex]
    charts=np.array([uv(*q) if uv else q for q in samples],float)
    coords=(charts*(w,h)+(x,y))/1024
    idx=np.arange(len(samples)).reshape(len(vs),len(us))
    a,b,c,d=[z.ravel() for z in (idx[:-1,:-1],idx[:-1,1:],idx[1:,1:],idx[1:,:-1])]
    ac=np.sum((xyz[a]-xyz[c])**2,axis=1)
    bd=np.sum((xyz[b]-xyz[d])**2,axis=1)
    invert=np.where(abs(ac-bd)<1e-12,(a+a//len(us))%2,bd<ac)
    quad=np.where(invert[:,None],np.column_stack((b,c,d,a)),np.column_stack((a,b,c,d)))
    faces=quad[:,[0,1,2,2,3,0]].reshape(-1,3)
    verts=xyz[faces]
    cross=np.cross(verts[:,1]-verts[:,0],verts[:,2]-verts[:,0])
    use=np.linalg.norm(cross,axis=1)>1.e-10
    faces=faces[use]
    if not len(faces):return
    unit=norm(cross[use])
    outward=normal(verts[use].mean(1)) if callable(normal) else normal
    rev=np.einsum('ij,ij->i',unit,np.broadcast_to(outward,unit.shape))<0
    faces[rev]=faces[rev,::-1]
    unit[rev]*=-1
    if smooth and len(faces)>2:
        # Angle weighting keeps the highlights stable on long thin coachwork.
        acc=np.zeros_like(xyz)
        for j in range(3):
            origin=xyz[faces[:,j]]
            s=norm(xyz[faces[:,(j+1)%3]]-origin)
            t=norm(xyz[faces[:,(j+2)%3]]-origin)
            scale=np.array([acos(v) for v in np.clip(np.sum(s*t,axis=1),-1,1)])
            np.add.at(acc,faces[:,j],unit*scale[:,None])
        for left,right in [(idx[:,0],idx[:,-1]),(idx[0],idx[-1])]:
            if np.max(abs(xyz[left]-xyz[right]))<1e-8:
                acc[left]=acc[right]=acc[left]+acc[right]
        normals=norm(acc)[faces]
        bad=np.sum(normals*unit[:,None],axis=2)<.55
        normals=np.where(bad[:,:,None],unit[:,None],normals)
    else:normals=np.broadcast_to(unit[:,None],(len(faces),3,3))
    # Discard sub-nanounit numerical noise and negative zero before export.
    normals=np.round(normals,10)+0.0
    groups[group].append((xyz[faces],coords[faces],normals))

S=(0.,1.)
def steps(k,l):return np.linspace(0,1,1+(l if far else k))
def box(p,size,tex,decals=None):
    # Inset six planar faces and close the twelve bevels and eight corners.
    # Mounting faces remain on the specified planes. Keep trim and switchgear sharp.
    p=A(p,float);h=A(size,float)*.5
    chamfer=0.
    if not far and min(h)>.032 and (max(h)>.46 or decals or tex in ('amber','rubber','red','chrome')):
        used=sum(sum(len(t[0]) for t in sub) for sub in groups.values())
        if used<3600:chamfer=min(.023,min(h)*.18)
    span=h-chamfer
    for i in range(3):
        for sign in (-1,1):
            outward=np.eye(3)[i]*sign
            u=np.eye(3)[2 if i!=2 else 0]*(-sign if i==0 else sign if i==2 else 1)
            v=np.eye(3)[0 if i==1 else 1]
            centre=p+outward*h[i]
            grid((decals or {}).get((i,sign),tex),S,S,lambda a,b:centre+span*((2*a-1)*u+(1-2*b)*v),outward,smooth=False)
    if not chamfer:return
    for i in range(3):
        for s in (-1,1):
            for t in (-1,1):
                u=np.eye(3)[(i+1)%3]*s
                v=np.eye(3)[(i+2)%3]*t
                def edge(a,b):
                    return p+(u+v+np.eye(3)[i]*(2*a-1))*span+chamfer*((1-b)*u+b*v)
                grid(tex,S,S,edge,u+v,smooth=False)
    for i in range(8):
        signs=np.array([1 if i&(1<<j) else -1 for j in range(3)])
        pts=p+span*signs+np.diag(signs*chamfer)
        grid(tex,S,S,lambda a,b:pts[2 if b else int(a)],signs,smooth=False)
def rod(a,b,r,tex='rubber',k=6,ends=False):
    a=A(a,float);b=A(b,float)
    axis=norm(b-a)
    u=norm(np.cross(axis,np.eye(3)[abs(axis).argmin()]))
    v=np.cross(axis,u)
    samples=np.linspace(0.,1.,k+1)
    def ray(t):return r*(u*cos(2*pi*t)+v*sin(2*pi*t))
    def normal(pts):
        d=pts-a
        return d-(d@axis)[:,None]*axis
    grid(tex,samples,S,lambda t,z:a+(b-a)*z+ray(t),normal)
    if ends:
        for centre,d in [(a,-axis),(b,axis)]:
            grid(tex,samples,S,lambda t,s:centre+s*ray(t),d,lambda t,s:(.5+.49*s*cos(t*2*pi),.5-.49*s*sin(t*2*pi)),False)
def roadwheel(side,z,r,x,segments,rear,inside=False,coach=False):
    # Radial section. Raised rim bead, recessed rear hub, curved sidewall,
    # front and rear tyre shoulders, and a separate inboard closing disc.
    half=.202 if coach else .211
    dish=.088 if rear else .19
    if inside:
        profile=[(0,.169),(.84,.209),(1,half)]
    elif far:
        profile=[(0,.293),(.572,.225),(.87,.27),(1,half)]
    else:
        profile=[(0,.316),(.168,.317),(.213,.288),(.265,dish+.049),
                 (.413,dish),(.486,.194),(.531,.272),(.566,.28),(.61,.245),
                 (.711,.282),(.840,.285),(.932,.269),(.98,.232),(1,half)]
    def vertex(a,d,q):
        return side*(x+r*q),r*(1+d*sin(a)),z+r*d*cos(a)
    def wheel_uv(a,d):return .5-.498*side*d*cos(a),.5-.498*d*sin(a)
    angles=np.linspace(0,2*pi,segments+1)
    grid('wheel',angles,range(len(profile)),lambda a,j:vertex(a,*profile[j]),(side,0,0),lambda a,j:wheel_uv(a,profile[j][0]))
    band=[(1,half),(1,-half)] if far or inside else [(1,half),(1,-.169),(.968,-.218)]
    grid('tread',angles,range(len(band)),lambda a,j:vertex(a,*band[j]),lambda q:(q-[0,r,z])*[0,1,1],lambda a,j:(j/(len(band)-1),a/(2*pi)))
    grid('tire',angles,S,lambda a,d:vertex(a,d*band[-1][0],band[-1][1]),(-side,0,0),wheel_uv)
    if not far and not inside and coach:
        for a in np.arange(10)*pi/5:
            y=r*(1+.31*sin(a));s=z+r*.31*cos(a)
            rod((side*(x+.102*r),y,s),(side*(x+.256*r),y,s),.014,'chrome',6,True)

def count():return sum(len(t[0]) for sub in groups.values() for t in sub)

def wheels(ax,r,w,dual=True):
    global group
    twins=dual and not far
    weight=(16 if far else 60)*len(ax)+(12*(len(ax)-1) if twins else 0)
    target=1560 if far else 8580
    n=max(8 if far else 16,4*round((target-count())/(weight*4)))
    if tiny:n=8
    for i,z in enumerate(ax):
        group=f'tire{i+1}Shape'
        for side in (-1,1):
            roadwheel(side,z,r,w-.365*r,n,i>0)
            if i and twins:roadwheel(side,z,r,w-.897*r,n,True,True)
    group='body'


def slab(a,b,h,H,w,tex,sides=None,x=0):
    assert b>a and H>h and w>0
    box((x,(H+h)/2,(a+b)/2),(2*w,H-h,b-a),tex,sides)

def sides(tex):return {(0,d):tex for d in (-1,1)}

def eaves(a,b,y,h,w,tex):
    # Rolled roof edge following an elliptical quadrant at both gutters
    r=min(.17,w*.15);n=2 if far else 7
    slab(a,b,y,y+h,w-r,tex)
    for d in [-1,1]:
        def point(u,v):return (d*(w-r+r*cos(u)),y+h*sin(u),a+v*(b-a))
        angles=np.linspace(0,pi/2,n+1)
        grid(tex,angles,S,point,lambda p:(p-[d*(w-r),y,0])*[1,1,0],lambda u,v:(u*2/pi,v))
        for v in S:
            c=A([d*(w-r),y,a+v*(b-a)])
            grid(tex,angles,S,lambda u,t:c+t*(A(point(u,v))-c),(0,0,2*v-1),lambda u,t:(.5+.47*t*cos(u),.5+.47*t*sin(u)))

def wings(ax,r,w,colour='ruby'):
    for z in ax:
        for d in [-1,1]:
            a=np.linspace(-.12,pi+.12,7 if far else 21)
            def pos(t,u,v):return (d*(w+.012-.7*r*v),r+r*(1.105+.115*u)*sin(t),z+r*(1.105+.115*u)*cos(t))
            grid(colour,a,S,lambda t,u:pos(t,u,0),(d,0,0),lambda t,u:(.5+.28*t,u))
            for u in [1] if far else S:
                grid(colour if u else 'rubber',a,S,lambda t,v:pos(t,u,v),lambda p:(p-[0,r,z])*[0,1,1]*(2*u-1),lambda t,v:(.5+.28*t,v))
            if not far:
                for t in (a[0],a[-1]):grid(colour,S,S,lambda u,v:pos(t,u,v),(0,-1,0))
                slab(z-r*1.23,z-r*1.17,.18,r,.29*r,'rubber',x=d*(w-.32*r))

def skirts(a,b,ax,r,w):
    z=a
    for x in sorted(ax):
        if x+r<a or x-r>b:continue
        if x-r*1.15>z:slab(z,x-r*1.15,r*.96,2.17*r,w,'ruby',sides('panel'))
        z=x+r*1.15
    if b>z:slab(z,b,r*.96,2.17*r,w,'ruby',sides('panel'))

def chassis(a,b,ax,r,w):
    for d in [-1,1]:
        slab(a,b,r*1.22,r*1.69,.077,'iron',x=d*.425)
    if far:return
    for zz in ax:
        rod((-.75*w,r,zz),(.75*w,r,zz),r*.19,'iron',12)
        rod((-.18,r,zz),(.18,r,zz),r*.37,'iron',12,True)
        for d in [-1,1]:
            for i in range(3):slab(zz-.58+i*.09,zz+.58-i*.09,r*1.23-i*.026,r*1.23-i*.026+.024,.058,'steel',x=d*.48)
    for z in np.linspace(a+.15,b-.15,6):box((0,1.4*r,z),(.9,.13,.09),'iron')
    rod((.38,r*.78,a-.04),(.38,r*.78,b-.54),.047,'steel',10,True)

def mirrors(z,h,w):
    for d in [-1,1]:
        x=d*(w+.177)
        box((x,h,z),(.16,.306,.07),'rubber',{(2,-1):'mirror'})
        if not far:
            for dy in [-.114,.114]:
                rod((d*(w-.07),h+1.5*dy,z-.12),(x,h+dy,z),.017,'iron')

def lights(a,b,r,w,h,front=True):
    for d in [-1,1]:
        x=d*w*.81
        if front:
            box((x,h,b+.026),(.232,.229,.106),'chrome',{(2,1):'head'})
            box((x,h+.157,b+.014),(.134,.065,.06),'amber')
        box((x,r*1.47,a-.02),(.191,.14,.068),'rubber',{(2,-1):'red'})
        if not far:
            box((x,r*1.47+.094,a-.022),(.163,.048,.065),'amber')
            box((x,r*1.47-.094,a-.022),(.163,.041,.065),'white')
    for d,z in [(-1,a)]+([(1,b)] if front else []):
        box((0,r*.88,z+d*.052),(2*w+.044,.171,.144),'chrome' if old else 'rubber')
        box((0,r*.88,z+d*.132),(.48,.115,.024),'black',{(2,d):'plate'})

def nosing(z,b,lo,y,w,r,light):
    # Crown slopes down to the radiator. The bonnet, hinges and side louvres are separate.
    half=w*(.625 if old else .945)
    f=y-(.125 if old else .235)
    slab(z,b,lo,f,half,'ruby',sides('vents') if old else None)
    grid('ruby',steps(12,3),S,lambda u,v:((2*u-1)*half,f+(y-f)*(1-v)+.043*sin(u*pi),z+(b-z)*v),(0,1,0))
    for d in [-1,1]:
        grid('ruby',S,S,lambda u,v:(d*half,f+(1-u)*(y-f)*v,z+(b-z)*u),(d,0,0))
    if old and not far:
        # Raised centre hinge, torpedo lamp bowls and a swept front apron
        for d in [-1,1]:
            x=d*w*.81
            rod((x,light,b-.154),(x,light,b+.011),.123,'iron',16,True)
            rod((x,light,b+.007),(x,light,b+.069),.142,'chrome',20,True)
            rod((x,light-.024,b-.081),(d*w*.73,r*1.09,b-.109),.032,'iron')
            rod((d*half*.89,f,b+.025),(d*half*.89,r*1.124,b+.025),.021,'chrome')
            box((d*w*.74,r*1.079,b-.102),(.49,.067,.309),'ruby')
        rod((0,f+.02,b-.04),(0,f+.161,b-.04),.014,'chrome')
        for j in range(12):
            def ring(i):return (.085*cos(i*pi/6),f+.207+.085*sin(i*pi/6),b-.04)
            rod(ring(j),ring(j+1),.009,'chrome',5)
        for i in [1,5,9]:rod((0,f+.207,b-.04),ring(i),.008,'chrome',5)
    h=r*1.14
    slab(b-.016,b+.029,h,f,half*(.89 if old else .69),'chrome',{(2,1):'grille'})
    size=min(.29,(f-h)*.75)
    box((0,(h+f)*.5,b+.045),(size,size,.037),'black',{(2,1):'badge'})
    if not far:
        if old:
            rod((0,y+.01,z),(0,f+.009,b),.011,'chrome')
            for d in [-1,1]:
                rod((d*half,light,b-.18),(d*w*.81,light,b+.012),.035,'chrome')
                for zz in [z+.12,b-.14]:box((d*half,f-.11,zz),(.021,.127,.023),'steel')
        else:box((0,y-.014,z+.09),(half*1.63,.03,.15),'iron',{(1,1):'vents'})

def cabin(a,b,w,y,h,first,passengers=True,openroof=False,trailer=False):
    # Front glazing leans in at the roof. Side bays follow the door pitch.
    rake=.083 if old else .223
    z=b-rake
    if trailer:z=b
    upper='ivory' if passengers and not van else 'ruby'
    if not openroof:slab(a,z,y,h,w-.025,upper)
    else:slab(z-first,z,y,h,w-.025,upper)
    for d in [-1,1]:
        x=d*(w-.022)
        for zz in ([z-first] if not trailer else []):
            slab(zz,z,y,h,.012,upper,sides('cab'),x)
            slab(zz,z,y-.483,y,.027,'ruby',sides('door'),x)
            if not far:
                box((x,y-.153,z-first+.177),(.078,.037,.185),'chrome')
                for off in [.12,.4]:box((x,y-off,z-.023),(.078,.068,.047),'chrome')
        end=z-(first if not trailer else 0)
        if end-a>.215:
            door=.76 if passengers and d<0 and end-a>2.2 else 0
            exit=.74 if door and ('city' in key and 'intercity' not in key or trailer) else 0
            for start,length in [(end-door,door),(a,exit)]:
                if length:
                    slab(start,start+length,y,h,.026,'ruby',sides('bay'),x)
                    slab(start,start+length,y-.6,y,.033,'ruby',sides('door'),x)
                    box((x,y-.745,start+.5*length),(.179,.084,length),'steel')
            n=max(1,round((end-door-a-exit)/(.99 if 'express' not in key else 1.36)))
            for u,v in zip(np.linspace(a+exit,end-door,n+1),np.linspace(a+exit,end-door,n+1)[1:]):
                if openroof:
                    if d==1:
                        slab(u+.1,u+.25,y-.14,y+.34,w*.83,'planks')
                        slab(u+.246,u+.326,y-.066,y+.267,w*.81,'iron')
                        if not far:
                            for x in [-w*.823,0,w*.823]:
                                rod((x,y+.313,u+.174),(x,y+.313,u+.574),.024,'chrome')
                                rod((x,y-.122,u+.574),(x,y+.313,u+.574),.024,'chrome')
                        slab(u+.08,u+.59,y-.162,y-.068,w*.83,'rubber')
                    continue
                slab(u,v,y,h,.014,upper,sides('bay' if passengers else 'panel'),x)
    if passengers and old and not openroof:
        for d in [-1,1]:
            box((d*w,y-.233,(a+z)*.5),(.026,.057,z-a),'ivory')
            if not far:
                for zz in [a+.189,z-.274]:
                    box((d*w,h-.104,zz),(.058,.063,.127),'amber')
    if not trailer:
        grid('screen',steps(10,2),S,lambda u,v:((2*u-1)*(w-.024),h-v*(h-y),z+v*rake+.025*sin(pi*u)),(0,0,1))
        for d in [-1,1]:
            grid(upper,S,S,lambda t,v:(d*(w-.024),h-v*(h-y),z+t*v*rake),(d,0,0))
        mirrors(z-.08,(y+h)*.5,w)
    if not openroof:
        for d,zz in [(-1,a)]+([(1,b)] if trailer else []):
            box((0,(h+y)*.5,zz+.01*d),((w-.09)*2,h-y,.037),upper,{(2,d):'bay' if passengers else 'panel'})
        eaves(a-.026,z+.044,h,.154,w+.02,upper)
        if passengers:
            for zz in np.linspace(a+.86,z-.87,2 if van else 3):
                slab(zz-.289,zz+.289,h+.15,h+.224,.427,'steel',{(1,1):'shutter'})
    else:eaves(z-first,z+.04,h,.151,w,'ivory')
    for d in [-1,1]:
        if not far:
            box((d*w,y-.014,(z+a)*.5),(.048,.037,z-a),'chrome')
            rod((d*w*.36,y+.019,b+.031),(d*w*.82,y+.31,b-.015),.013,'rubber')

def survey(k,tr):
    r,w,length,wb,over,bonnet,y,h={
    'O309D':(.367,1.04,6.34,3.5,1.09,.55,1.44,2.377),
    'O3500':(.48,1.19,8.45,4.2,1.38,1.51,1.65,2.58),
    'O4500':(.506,1.235,9.41 if 'l302' in k else 9.77,5.2 if 'l302' in k else 5.45,1.44,1.70,1.76,2.71)
    }.get(K,(.429,1.105,7.32 if '2000' in k else 7.85,3.77 if '2000' in k else 4.21,1.06,1.37,1.56,2.44))
    if K.startswith('L60'):
        if '_lo' in k:length-=.253;wb-=.143
        if '1939' in k:length+=.241;h+=.074
        if 'city' in k:h+=.097
        if 'express' in k:h-=.081
    if tr:length,wb,over,bonnet=5.55,3.43,1.06,0
    b=length*.5;z=b-over
    return -b,b,[z,z-wb],r,w,bonnet,y,h

def bus(tr):
    a,b,ax,r,w,bn,y,h=survey(key,tr)
    z=b-bn;low=r*2.17;light=r*2
    chassis(a,b,ax,r,w)
    slab(a,z,low,y,w,'ruby',sides('belt')|{(2,-1):'panel'})
    skirts(a,z,ax,r,w-.02)
    wings(ax,r,w)
    cabin(a,z,w,y,h,1.04,True,'open_coach' in key,tr)
    if tr:
        for d in [-1,1]:rod((.65*d,.672,b-.16),(0,.67,b+.768),.054,'iron')
    else:nosing(z,b,r*1.12,y,w,r,light)
    lights(a,b,r,w,light,not tr)
    for d in [-1,1]:
        box((d*(w-.057),r*.83,ax[0]-r*1.24-.49),(.232,.082,.976),'steel')
        if not far:
            for j in range(3):box((d*(w+.015-.05*j),r*.83+.044,ax[0]-r*1.24-.49),(.021,.015,.923),'rubber')
            for x in ax:
                for zz in [x-r*1.27,x+r*1.27]:
                    box((d*w,r*1.12,zz),(.04,.053,.124),'amber')
            box((d*(w-.06),(y if 'open_coach' in key else h)-.067,a-.012),(.072,.054,.04),'red')
    wheels(ax,r,w,not van)

def role(k):
    if not van and ('bus' in k or 'coach' in k):return 'bus'
    if van and not K.endswith('611') and 'flatbed' not in k:return 'people' if any(i in k for i in ('passenger','minibus','police')) else 'van'
    if 'polizei' in k:return 'people'
    if 'timber' in k:return 'logs'
    if any(i in k for i in ('ladder','_dl')):return 'ladder'
    if any(i in k for i in ('fire','_tlf','_lf')):return 'fire'
    if 'mixer' in k:return 'mix'
    if 'snow' in k:return 'plough'
    if 'crane' in k or 'rkw' in k:return 'crane'
    if 'skip' in k:return 'skip'
    if 'refuse' in k or k.endswith('_m'):return 'refuse'
    if 'tank' in k or 'water' in k or k.endswith('_ko'):return 'tank'
    if any(i in k for i in ('reefer','cold','refrigerated')):return 'cold'
    if 'box' in k:return 'box'
    if 'tipper' in k or ('_k' in k and 'koegel' not in k):return 'tip'
    if 'tilt' in k or 'covered' in k or k.endswith('_train_c'):return 'tilt'
    return 'stake' if k.endswith('_stake') else 'bed'

def plan(k,tr=False):
    style=role(k);semi='_sa' in k;crew=style in ('fire','ladder') or 'koegel' in k
    # Radius, half width, axle spacing, forward overhang, bonnet, cab length, cowl, roof spring
    if van:
        high=K.endswith('611')
        r,w,wb,ov,bn,cd,y,h=(.361,1.027,4.1 if 'long' in k else 3.7,.94,.631,1.194,1.364,2.19) if high else (.341,.99,3.35,.921,.597,1.173,1.309,2.069)
        if 'ambulance' in k or 'service' in k:h+=.194
        if 'minibus' in k:wb+=.341;h+=.132
        if 'police' in k:wb+=.142
        if '310d' in k or '410d' in k:bn+=.036
    elif flat:
        r,w,wb,ov,bn,cd,y,h=(.532,1.24,3.69,1.409,0,2.086,1.927,2.922) if K=='SK2629' else (.493,1.225,4.2,1.36,0,2.81,1.834,2.878)
    elif K=='322-Series':
        r,w,wb,ov,bn,cd,y,h=.495,1.188,3.6 if style=='tip' else 4.2 if '322_l322' in k else 4.53,1.26,.977,1.48,1.685,2.476
    elif K=='L6600':
        r,w,wb,ov,bn,cd,y,h=.552,1.234,4.6 if '_46' in k or style in ('tip','mix','refuse') else 5.2,1.486,1.75,1.384,1.823,2.656
    elif K=='L5000':
        r,w,wb,ov,bn,cd,y,h=.52,1.195,4.6,1.39,1.598,1.33,1.773,2.537
    elif K=='L3500':
        r,w,wb,ov,bn,cd,y,h=.473,1.122,3.2 if 'k32' in k else 3.6 if '36' in k or style=='tip' else 4.2,1.151,1.414,1.31,1.621,2.42
        if k.startswith('la'):r+=.022;y+=.08;h+=.08
    else:
        r,w,wb,ov,bn,cd,y,h=.417,1.016,3.44 if '2000' in k else 3.8 if '2500' in k else 4.03,1.034,1.374,1.174,1.502,2.297
        if '_lo' in k:wb+=.205
        if '1938' in k:bn+=.079
    if crew and not flat and not van:cd+=.797
    if semi:wb=3.32 if K=='L3500' else 3.76
    tandem=K=='SK2629'
    rear=.77 if semi else 1.19 if style=='tip' else 1.29 if van else 1.691 if w<1.14 else 1.932
    if '6p45' in k or '5p65' in k or '5p35' in k:rear+=.24
    b=(wb+ov+rear+(1.39 if tandem else 0))*.5;a=-b
    ax=[b-ov,b-ov-wb]
    if tandem:ax.append(ax[-1]-1.39)
    c=b-bn-cd
    if tr:
        b=3.57 if semi else 2.784;a=-b;c=b+.07
        ax=[a+1.967,a+.74] if semi else [b-.962,a+.962]
        if 'logs'==style:style='stake'
    elif semi:style='tractor'
    return style,a,b,ax,r,w,bn,c,y,h

def beacon(k,h,z,w):
    if V[k]['siren']:
        for d in [-1,1]:
            x=d*w*.584
            box((x,h+.189,z),(.19,.081,.194),'iron')
            rod((x,h+.226,z),(x,h+.376,z),.082,'blue',6 if far else 16,True)
            if not far:rod((x,h+.368,z),(x,h+.379,z),.081,'chrome',12,True)

def cabover(c,b,r,w,y,h):
    slab(c,b,2.17*r,y,w-.014,'ruby',sides('door')|{(2,1):'panel'})
    skirts(c,b,axles,r,w-.05)
    cabin(c,b,w,y,h,1.272,'NG' in K)
    slab(b-.018,b+.051,r*1.225,y-.21,w*.69,'iron',{(2,1):'grille'})
    box((0,(y+r)*.5,b+.073),(.351,.351,.056),'iron',{(2,1):'badge'})
    box((0,y-.117,b+.021),(w*1.55,.121,.06),'black',{(2,1):'vents'})
    if not far:
        for d in [-1,1]:
            box((w*d,y-.255,b-.926),(.067,.048,.211),'rubber')
            for j in range(2):
                box((d*(w-.113),.306+j*.193,b-.303),(.26,.076,.501),'steel')
            box((d*w*.889,y-.069,b+.014),(.155,.14,.109),'amber')
        if K=='SK2629':
            slab(c+.154,b-.801,h+.148,h+.336,.911,'ruby')
            box((0,h+.342,b-.906),(1.864,.075,.128),'iron')

def platform(a,b,t,w,style):
    # The deck is the reference plane for both visible cargo and vehicle loading.
    global group
    if style=='tip' or key=='sk_2629_flatbed':group='deck'
    slab(a,b,t-.142,t,w,'iron',{(1,1):'planks'}|sides('steel'))
    if style=='tractor':
        rod((0,t,axles[-1]),(0,t+.049,axles[-1]),.388,'iron',10 if far else 24,True)
        return
    if style in ('mix','crane','skip','tank','fire','ladder','box','cold','refuse'):return
    height=.774 if style=='tip' else .478
    if style!='logs':
        for d in [-1,1]:
            slab(a,b,t,t+height,.042,'ruby',sides('timber' if style!='tip' else 'panel'),d*(w-.04))
            if not far:
                for zz in np.linspace(a+.038,b-.038,max(3,round(b-a)+1)):
                    box((d*w,t+height*.46,zz),(.047,height*1.09,.066),'steel')
                    box((d*w,t-.053,zz),(.062,.054,.159),'iron')
                for zz in [a+.23,b-.23]:box((d*(w+.034),t+.125,zz),(.022,.069,.117),'amber')
        for zz in [a+.032,b-.032]:
            box((0,t+height*.5,zz),(2*w-.073,height,.067),'ruby',{(2,j):'timber' if style!='tip' else 'panel' for j in [-1,1]})
    if style=='tip':
        for d in [-1,1]:
            box((d*(w-.067),t+height,(a+b)*.5),(.14,.083,b-a+.047),'ruby')
            if not far:
                for zz in np.linspace(a+.058,b-.085,5):
                    box((d*w,t+.39,zz),(.091,.756,.122),'ruby')
        slab(b-.119,b+.086,t+height,t+height+.354,w,'ruby')
        slab(b-.13,b+.32,t+height+.344,t+height+.429,w,'ruby')
        group='body'
    if style=='bed' and not far:
        for x in (-w+.06,w-.06):
            box((x,t+.814,b-.051),(.09,.728,.106),'ruby')
        for y in [t+.641,t+.953,t+1.119]:
            box((0,y,b-.051),(2*w-.114,.102,.081),'planks')
    if style in ('stake','logs'):
        for d in [-1,1]:
            for zz in np.linspace(a+.109,b-.109,4):
                box((d*(w-.044),t+.828,zz),(.094,1.753,.09),'iron')
                if not far:box((d*(w-.044),t+1.675,zz),(.104,.076,.104),'amber')
    if style=='tilt':
        H=t+(1.576 if van else 1.832)
        slab(a+.025,b-.025,t+height,H,w-.032,'canvas')
        eaves(a+.02,b-.02,H,.15,w-.032,'canvas')
        if not far:
            for d in [-1,1]:
                for z in np.linspace(a+.066,b-.066,9):
                    rod((d*w,t+.296,z-.098),(d*w,t+.543,z),.011,'rubber',4)
                    rod((d*w,t+.543,z),(d*w,t+.296,z+.098),.011,'rubber',4)

def cabinet(a,b,t,w,style):
    high='high' in key
    top=t+(1.78 if van else 1.944)+(.33 if high else 0)
    if style=='ladder':top=t+.824
    fire=style in ('fire','ladder')
    slab(a,b,t,top,w-.025,'ruby',sides('panel')|{(2,-1):'shutter' if fire else 'panel'})
    slab(a-.022,b+.021,top,top+.084,w,'steel' if fire else 'ivory')
    for d in [-1,1]:
        x=d*(w-.019)
        if fire:
            n=2 if b-a<3 else 3
            for u,z in zip(np.linspace(a,b,n+1),np.linspace(a,b,n+1)[1:]):
                slab(u+.06,z-.06,t+.123,top-.125,.027,'iron',sides('shutter'),x)
        box((x,t+.094,(a+b)/2),(.053,.075,b-a),'white' if fire else 'chrome')
        if not far:
            for zz in [a+.026,b-.026]:box((x,(t+top)*.5,zz),(.061,top-t,.063),'chrome')
            for zz in np.linspace(a+.21,b-.21,4):box((d*(w+.012),t-.039,zz),(.025,.057,.094),'amber')
            box((d*w*.213,(top+t)*.5,a-.052),(.04,top-t-.19,.052),'chrome')
            for y in [t+.29,top-.27]:box((d*w*.82,y,a-.035),(.246,.069,.047),'steel')
    if style=='cold':
        slab(b-.317,b+.064,top-.42,top+.136,.624,'ivory',{(2,1):'shutter'})
        for x in [-.31,.31]:
            rod((x,top+.135,b-.141),(x,top+.18,b-.141),.141,'iron',8 if far else 20,True)
    if fire:
        if not far:
            for i in range(3):
                x=.37+i*.164
                rod((x,t+.16,a-.022),(x,t+.16,a-.134),.071,'chrome',10,True)
                rod((x,t+.16,a-.14),(x,t+.16,a-.15),.048,'black',10,True)
            for x in (-.86,-.51):
                rod((x,t-.131,a-.113),(x,top+.27,a-.113),.022,'chrome')
            for y in np.arange(t,top+.24,.23):box((-.685,y,a-.113),(.39,.031,.042),'steel')
        if style=='ladder':
            rod((0,top+.08,a+.946),(0,top+.64,a+.946),.641,'ruby',8 if far else 24,True)
            ladder(a+.145,front-.083,top+.671,.41,0,3)
        else:
            ladder(a+.09,b-.069,top+.15,.24,.352,1)
            slab(a+.203,b-.22,top+.083,top+.283,.304,'iron',sides('shutter'),-.421)

def ladder(a,b,t,w,x,n):
    for j in range(n):
        h=t+.14*j
        for d in [-1,1]:
            box((x+d*(w-j*.034),h,(a+b)*.5),(.061,.102,b-a),'chrome')
        if not far or j==n-1:
            for zz in np.arange(a+.062,b-.042,.44 if far else .236):
                box((x,h,zz),(w*2-j*.068,.046,.048),'steel')

def truck(tr,level):
    global axles,front,group
    style,a,b,ax,r,w,bn,c,y,h=plan(key,tr)
    axles=ax;front=b
    t=2.17*r+.129
    semi=tr and '_sa' in key
    chassis(a,b-1.93 if semi else b,ax,r,w)
    # Longitudinal bearers and rear crossmember with lamp carriers
    for d in [-1,1]:
        slab(a+.043,b-(1.93 if semi else .114),r*1.635,t-.131,.079,'iron',x=d*.424)
        slab(a-.007,a+.105,r*.853,t-.133,.058,'iron',x=d*w*.81)
        if not far:
            if d==1:slab(a+.126,a+.175,r*1.518,t-.136,w*.89,'steel')
            for zz in ax:
                rod((d*.391,r*1.58,zz),(d*(w-.148),2.126*r,zz),.043,'iron')
    box((0,r*1.47,a+.061),(w*1.79,.181,.137),'iron')
    wings(ax,r,w,'iron' if old else 'ruby')
    if tr:
        if '_sa' not in key:
            for d in [-1,1]:rod((.69*d,.66,b-.42),(0,.66,b+.89),.05,'iron')
        else:
            t+=.191
            rod((0,t-.215,b-.902),(0,t-.109,b-.902),.085,'iron',12,True)
            for d in [-1,1]:
                slab(a+.121,b-1.93,r*1.647,t-.13,.067,'iron',x=d*.417)
                box((.71*d,.827,b-2.27),(.12,.81,.12),'iron')
                box((.71*d,.402,b-2.27),(.26,.052,.23),'steel')
    else:
        if flat:cabover(c,b,r,w,y,h)
        else:
            if style in ('people','van'):c=a
            slab(c,b-bn,2.17*r,y,w-.027,'ruby',sides('belt')|{(2,-1):'panel'})
            skirts(c,b-bn,ax,r,w-.04)
            cabin(c,b-bn,w-.015,y,h,1.061,style in ('fire','ladder','people'))
            nosing(b-bn,b,r*1.11,y,w,r,r*2)
            for d in [-1,1]:
                box((d*(w-.057),r*.81,ax[0]-1.041),(.286,.089,.817),'steel')
                for zz in [ax[0]-1.312,ax[0]-.772]:
                    rod((d*(w-.103),r*.81,zz),(d*.417,1.49*r,zz),.036,'iron',5)
                if not far:
                    for j in [-1,0,1]:box((d*(w-.061+j*.071),r*.81+.049,ax[0]-1.041),(.026,.011,.788),'iron')
                    if style=='van':
                        for z in [a+.21,b-bn-1.274]:
                            box((d*w,y-.187,z),(.062,.053,.176),'chrome')
        beacon(key,h,b-bn-.48,w)
        if 'ambulance' in key:
            for d in [-1,1]:
                x=d*w;z=(a+b-bn-1.11)/2
                box((x,h-.42,z),(.033,.66,.66),'white')
                for j in range(3):
                    ang=j*pi/3
                    rod((d*(w+.03),h-.42-.248*cos(ang),z-.248*sin(ang)),(d*(w+.03),h-.42+.248*cos(ang),z+.248*sin(ang)),.054,'blue',6,True)
        if style=='van' and 'service' in key:ladder(a+.17,b-bn-.34,h+.208,.22,0,1)
        if 'police' in key:
            for d in [-1,1]:
                box((d*w,y-.19,(a+b-bn)*.5),(.047,.139,b-bn-a),'white')
            box((0,h+.211,b-bn-.48),(w*1.063,.091,.157),'white')
        if style=='people' and not far:
            for x in [-.399,.399]:box((x,y-.29,a-.056),(.052,.47,.048),'iron')
    lights(a,b,r,w,r*2,not tr)
    if not tr and any(s.startswith('$JOINT ') for s in V[key]['script']) and '_sa' not in key:
        rod((0,.672,a+.104),(0,.672,a-.213),.071,'iron',6 if far else 12,True)
    if style not in ('van','people'):
        l=a+.043;u=c-.069
        platform(l,u,t,w,style)
        group='body'
        if style in ('box','cold','ladder','fire'):cabinet(l,u,t,w,style)
        if style in ('tank','mix','refuse','crane','skip','plough','logs'):equipment(l,u,t,w,style,level)
        if not tr and not far:
            fuel=ax[0]-1.674
            box((w-.412,.713,fuel),(.447,.393,.917),'steel')
            for z in [fuel-.31,fuel+.31]:box((w-.412,.713,z),(.458,.404,.057),'iron')
            slab(fuel-.36,fuel+.36,.48,.91,.206,'iron',sides('shutter'),-w+.35)
    wheels(ax,r,w,not van or K.endswith('611'))

def base_shape(k,v,level):
    global group,far,groups,tiny,key
    group='body';groups=defaultdict(list);key=k
    far=level.startswith('lod');tiny=level=='lod2'
    if role(k)=='bus':bus('joint' in level)
    elif level=='crane_dynamic':jib(0,0,True)
    else:truck('joint' in level,level)
    return groups

def fittings_ini(k,v):
    if role(k)=='bus':a,b,ax,r,w,bn,y,h=survey(k,False)
    else:style,a,b,ax,r,w,bn,c,y,h=plan(k)
    rear=plan(k,True)[1] if any(s.startswith('$JOINT ') for s in v['script']) else a
    f=[f'$LIGHT_FORWARD {d*w*.81:.4f} {r*2:.4f} {b+.079:.4f}' for d in (-1,1)]+[f'$LIGHT_BACKWARD {d*w*.81:.4f} {r*1.47:.4f} {rear-.054:.4f}' for d in (-1,1)]+[f'$PARTICLE_MOVEMENT vehicle_medium 0.38 {r*.78:.4f} {a-.04:.4f}']
    if v['siren']:f.extend(f'$SIREN_POINT {w*d*.584:.4f} {h+.321:.4f} {b-bn-.48:.4f}' for d in [-1,1])
    return f

def jib(t,m,raised):
    # Crane operator cab and telescoping boom, measured from turntable.
    slab(m-.884,m+.902,t,t+.346,1.037,'ruby',sides('vents'))
    slab(m-.81,m+.24,t+.343,t+.766,.467,'ruby',x=.569)
    slab(m-.81,m+.24,t+.766,t+1.551,.461,'iron',sides('cab')|{(2,1):'screen'},.569)
    slab(m-.841,m+.289,t+1.551,t+1.628,.491,'ruby',x=.569)
    box((-.138,t+.657,m-.525),(.62,.777,.564),'iron')
    ang=1.021 if raised else .213
    base=A([-.184,t+.893,m-.526])
    def p(l):return base+[0,l*sin(ang),l*cos(ang)]
    for j in range(3):
        x=j*(2.871 if raised else .536)
        rod(p(x),p(x+3.29),.239-.042*j,'ruby' if not j else 'steel',6 if far else 12,True)
        rod(p(x+3.18),p(x+3.30),.261-.041*j,'iron',6 if far else 12,True)
    rod((-.184,t+.192,m+.697),p(2.052),.089,'chrome',8)
    tip=p(x+3.31);tail=tip-[0,3.6 if raised else .472,0]
    rod(tip,tail,.022,'black');box(tail,(.138,.197,.163),'amber')

def equipment(a,b,t,w,kind,level):
    global group
    mid=(a+b)/2;length=b-a;n=10 if far else 28
    if kind=='mix':
        c=A([0,t+.863,b-.369]);d=A([0,t+1.584,a+.365])
        axis=norm(d-c);vv=np.cross([1,0,0],axis)
        for loc in (c,d):
            box((0,(loc[1]+t)*.5,loc[2]),(.519,loc[1]-t,.336),'steel')
        rod((0,t+1.357,a+.208),(.77,t+.597,a-.216),.156,'iron',n,True)
        if not far:
            for x in [.574,.864]:rod((x,t+.018,a+.197),(x,t+2.068,a+.197),.028,'steel')
            for i in range(8):box((.719,t+.175+i*.24,a+.197),(.341,.028,.056),'chrome')
        group='drum'
        profile=[(0,0),(.002,.386),(.227,.886),(.334,.972),(.559,.975),(.807,.636),(.981,.452),(1,.461),(1,.373),(.934,.331),(.919,0)]
        for j,((u,r),(v,s)) in enumerate(zip(profile,profile[1:])):
            grid('ivory' if j in [1,3,5,7] else 'ruby' if j<8 else 'iron',steps(28,10),S,lambda x,y:c+(u+(v-u)*y)*(d-c)+(r+(s-r)*y)*(vv*sin(x*2*pi)+[cos(x*2*pi),0,0]),(-axis if j==0 else axis if j in (7,9) else lambda p:(p-c)-((p-c)@axis)[:,None]*axis))
        group='body'
    if kind in ('tank','refuse'):
        radius=w*.807
        y=t+radius+.069
        lo=a+(.704 if kind=='refuse' else .162);hi=b-.163
        rod((0,y,lo),(0,y,hi),radius,'ruby',n,True)
        for zz in (lo+.205,hi-.205):
            box((0,t+.102,zz),(radius*1.66,.205,.171),'iron')
            for d in [-1,1]:rod((d*radius*.79,t+.08,zz),(d*radius*.658,t+.398,zz),.079,'steel',6)
        for d in [-1,1]:
            for zz in (lo+.205,hi-.205):box((d*(w-.102),t+.063,zz),(.159,.133,.115),'iron')
        for z in np.linspace(lo+.114,hi-.114,4):rod((0,y,z-.038),(0,y,z+.038),radius+.027,'steel',n)
        for d in [-1,1]:
            box((d*radius,y,(lo+hi)/2),(.036,.138,hi-lo),'ivory')
            rod((d*(w-.089),t+.156,lo),(d*(w-.089),t+.156,hi),.088,'iron',n,True)
        if kind=='refuse':
            slab(a,lo+.11,t,y+.514,w-.167,'ruby',sides('panel')|{(2,-1):'shutter'})
            slab(a-.263,a+.103,t+.059,t+.289,w-.176,'iron')
            for d in [-1,1]:
                rod((d*(w-.221),t+.182,a-.134),(d*(w-.221),y+.387,lo),.069,'steel')
        else:
            for z in np.linspace(lo+.54,hi-.54,3):
                rod((0,y+radius-.034,z),(0,y+radius+.119,z),.224,'chrome',n,True)
            if not far:
                for x in [-.635,-.307]:rod((x,t-.183,a+.071),(x,y+radius+.187,a+.071),.022,'chrome')
                for h in np.arange(t,y+radius+.093,.209):box((-.471,h,a+.071),(.374,.04,.036),'steel')
            if 'sewage' in key:
                for h in [t+.231,t+.453]:
                    rod((w-.062,h,lo-.107),(w-.062,h,hi),.107,'rubber',n,True)
                slab(a-.082,a+.221,t,t+.45,.269,'steel',x=.37)
                rod((.37,t+.23,a-.167),(.37,t+.23,a+.066),.109,'iron',n,True)
            if 'fuel' in key:
                for d in [-1,1]:
                    for z in [lo+.412,hi-.412]:box((d*(radius+.027),y,z),(.036,.246,.388),'amber')
            if key.endswith('_ko'):
                rod((-1.32,.363,front+.216),(1.32,.363,front+.216),.068,'steel',10,True)
                for x in [-1,-.5,0,.5,1]:rod((x,.363,front+.216),(x,.211,front+.396),.033,'iron')
                for x in [-.41,.41]:rod((x,.363,front+.216),(x,.64,front-.079),.048,'steel')
    if kind=='crane':
        rod((0,t,mid),(0,t+.207,mid),.804,'iron',n,True)
        deployed=level=='main_aberto'
        for zz in [a+.171,b-.177]:
            for d in [-1,1]:
                x=d*(2.1 if deployed else 1.106)
                box((x*.5,t-.137,zz),(abs(x),.169,.167),'iron')
                rod((x,0 if deployed else t-.437,zz),(x,t+.309,zz),.086,'steel',n,True)
        if not deployed:jib(t+.207,mid,False)
    if kind=='skip':
        for d in [-1,1]:
            rod((d*1.011,t,a+.523),(d*1.011,t+1.747,mid+.099),.131,'ruby',n,True)
            rod((d*1.011,t,b-.25),(d*1.011,t+1.13,mid-.355),.069,'steel',n,True)
        group='kontejner'
        slab(a+.372,b-.379,t+.046,t+.636,.861,'ruby',sides('panel'))
        slab(a+.212,b-.213,t+.636,t+1.288,.924,'ruby',sides('panel')|{(1,1):'iron'})
        slab(a+.166,b-.166,t+1.287,t+1.35,.964,'steel',{(1,1):'iron'})
        group='body'
    if kind=='plough':
        slab(a+.141,b-.254,t,t+.797,w-.255,'ruby',sides('timber'))
        for d in [-1,1]:rod((d*.309,.533,front),(d*.661,.487,front+.711-d*.135),.086,'iron')
        for j in range(3):
            grid(['amber','ruby','iron'][j],steps(9,3),steps(5,2),lambda x,v:((x-.5)*2.91,.06+j*.307+.307*v,front+.727-.588*(x-.5)-.127*sin((j+v)*pi/3)),(0,0,1))
    if kind=='logs':
        rod((0,t,b-.312),(0,t+1.698,b-.312),.181,'iron',n,True)
        rod((0,t+1.698,b-.312),(.524,t+2.087,mid),.129,'ruby',n,True)
        rod((.524,t+2.087,mid),(.633,t+.912,b-.738),.082,'steel',n,True)
        for d in [-1,1]:rod((.633,t+.912,b-.738),(.633+d*.271,t+.493,b-.738),.062,'iron',6)

def construct(k, v, level):
    from refit import refit
    return refit(k, level, base_shape(k, v, level))
