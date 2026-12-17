"""Christmas-tree QR, v3: hollow tiers, visible trunk, gifts, detailed ornaments, snow.
Geometry is perspective-compensated for a camera DES mm above the base, straight over the star."""
import sys,json,os,pickle,numpy as np,manifold3d as m3d,trimesh,segno
URL='https://buzlumuzlu.github.io/bouquet-of-black-roses/'
P=dict(MOD=3.5,QUIET=3,BASE=2.0,DES=450.0,Rt=14.0,N=5,Zb=55.0,Ha=165.0,T=3.0,CAP=1.2,FLOOR=1.6,
       RTR=3.0,STAR=11.0,ORN=0.6,seed=7,out='/tmp/w3/m')
P.update(json.loads(sys.argv[1]) if len(sys.argv)>1 else {})
OUT=P['out']; os.makedirs(OUT,exist_ok=True)
MOD,Q,B,DES,Rt,N,Zb,Ha,T,CAP=[P[k] for k in 'MOD QUIET BASE DES Rt N Zb Ha T CAP'.split()]
rng=np.random.default_rng(P['seed'])
q=segno.make(URL,error='h',boost_error=False)
M=np.array([[1 if v else 0 for v in row] for row in q.matrix],np.uint8); n=M.shape[0]; c=(n-1)/2
ii,jj=np.mgrid[0:n,0:n]; d=np.hypot(ii-c,jj-c)
r=np.array([Rt*((k+1)/N)**0.85 for k in range(N)])
Zedge=np.array([Zb+(Ha-Zb)*(1-(k+1)/N) for k in range(N)])
Ztop=Zedge+0.55*(Ha-Zb)/N; Ztop[0]=Ha
tier=np.full((n,n),-1)
for k in range(N-1,-1,-1): tier[d<=r[k]]=k
finder=np.zeros((n,n),int)   # 1 ring, 2 inner light ring, 3 centre
for (a,b) in [(0,0),(0,n-7),(n-7,0)]:
    finder[a:a+7,b:b+7]=1; finder[a+1:a+6,b+1:b+6]=2; finder[a+2:a+5,b+2:b+5]=3
h=np.zeros((n,n))
for i in range(n):
  for j in range(n):
    k=tier[i,j]
    if k<0: h[i,j]={0:P['FLOOR'],1:4.0,2:P['FLOOR'],3:10.0}[finder[i,j]] if (M[i,j] or finder[i,j]) else 0.0
    else:
        r0=r[k-1] if k>0 else 0.0; t=np.clip((d[i,j]-r0)/(r[k]-r0),0,1)
        h[i,j]=Ztop[k]+(Zedge[k]-Ztop[k])*t**0.8
side=(n+2*Q)*MOD; off=Q*MOD; CC=side/2
sc=lambda z:(DES-z)/DES
def P3(x,y,z): s=sc(z); return [CC+(x-CC)*s, CC+(y-CC)*s, B+z]
def C(i,j): return off+(j+.5)*MOD, off+(n-1-i+.5)*MOD
def hull_levels(i,j,levels):  # levels: list of (inset,z); octagonal rounded corners when inset>0
    x0=off+j*MOD; y0=off+(n-1-i)*MOD; pts=[]
    for ins,z,rc in levels:
        a0,b0,a1,b1=x0+ins,y0+ins,x0+MOD-ins,y0+MOD-ins
        if rc<=0: ring=[(a0,b0),(a1,b0),(a1,b1),(a0,b1)]
        else: ring=[(a0+rc,b0),(a1-rc,b0),(a1,b0+rc),(a1,b1-rc),(a1-rc,b1),(a0+rc,b1),(a0,b1-rc),(a0,b0+rc)]
        pts+= [P3(x,y,z) for x,y in ring]
    return m3d.Manifold.hull_points(pts)
def frustum(i,j,z0,z1): return hull_levels(i,j,[(0,z0,0),(0,z1,0)])
def box(x0,y0,z0,x1,y1,z1): return m3d.Manifold.cube([x1-x0,y1-y0,z1-z0]).translate([x0,y0,z0])
def sph(x,y,z,rad,sz=1.0,seg=20): return m3d.Manifold.sphere(rad,seg).scale([1,1,sz]).translate([x,y,z])
parts={k:[] for k in ['beyaz','yesil','kirmizi','sari','kahverengi']}
RAS=[]   # raster stamps for the top-view test: (kind,params)
parts['beyaz'].append(box(0,0,0,side,side,B))
MER={}
DROOP=rng.uniform(1.5,5.0,(n,n))*(rng.random((n,n))<0.7)
# ---------------- tree columns (hollow tiers) ----------------
for i in range(n):
  for j in range(n):
    k=tier[i,j]
    if k<0: continue
    iv=[]
    for kk in range(k,N):
        slope=P.get('LS',1.0) if kk==N-1 else 1.0
        bot=max(Zedge[kk]-T-(r[kk]-d[i,j])*MOD*slope,0.0)
        if kk==N-1 and kk==k and d[i,j]>r[kk]-1.6: bot=max(bot-DROOP[i,j],0.0)
        top=h[i,j] if kk==k else Ztop[kk]
        if d[i,j]<P['RTR']: top=max(top,0)   # inside trunk zone
        if top-bot>0.4: iv.append([bot,top])
    iv.sort(); mer=[]
    for a,b in iv:
        if mer and a<=mer[-1][1]+0.3: mer[-1][1]=max(mer[-1][1],b)
        else: mer.append([a,b])
    MER[(i,j)]=[list(x) for x in mer]
    for a,b in mer[:-1]: parts['yesil'].append(frustum(i,j,a,b))
    a,b=mer[-1]
    if M[i,j]: parts['yesil'].append(frustum(i,j,a,b))
    else:
        parts['yesil'].append(frustum(i,j,a,b-CAP))
        # pillow-shaped snow cap
        parts['beyaz'].append(hull_levels(i,j,[(0,b-CAP,0.35),(0.05,b-0.35,0.6),(0.55,b+0.25,0.6)]))
# ---------------- trunk ----------------
rt=P['RTR']*MOD; zt=Zedge[-1]-T-(r[-1]-P['RTR'])*MOD*P.get('LS',1.0)+3
assert zt>10, f'trunk too short {zt}'
trunk=m3d.Manifold.cylinder(zt,rt,rt*0.85,48).translate([CC,CC,B])
# bark: vertical ridges with slight irregularity
ribs=[]
for a in np.arange(0,360,30)+rng.uniform(-5,5,12):
    w=rng.uniform(1.0,1.5); L=zt*rng.uniform(0.75,1.0)
    rb=m3d.Manifold.cube([w,1.1,L]).translate([-w/2,0,0])
    rb=rb.translate([0,rt*0.92,0]).rotate([0,0,a]).translate([CC,CC,B])
    ribs.append(rb)
roots=[m3d.Manifold.cylinder(rt*0.95,rt*0.5,0.8,14).rotate([0,58,a]).translate([CC,CC,B+2.6]) for a in np.arange(0,360,60)+15]
trunk=m3d.Manifold.batch_boolean([trunk]+ribs,m3d.OpType.Add)
parts['kahverengi'] += [m3d.Manifold.batch_boolean([trunk]+roots,m3d.OpType.Add)^box(-1,-1,B,side+1,side+1,B+400)]
print('trunk visible height ~',round(zt-3,1),'mm')
# ---------------- gifts under the tree (hidden from above by the lowest tier) ----------------
def gift(cx,cy,w,dpt,ht,body,rib,rot=0,snow=True):
    g=[]
    bx=m3d.Manifold.cube([w,dpt,ht]).translate([-w/2,-dpt/2,0])
    rw=min(w,dpt)*0.18; e=0.35
    r1=m3d.Manifold.cube([w+2*e,rw,ht+e]).translate([-w/2-e,-rw/2,0])
    r2=m3d.Manifold.cube([rw,dpt+2*e,ht+e]).translate([-rw/2,-dpt/2-e,0])
    bow=[m3d.Manifold.sphere(rw*1.1,16).scale([1.6,0.7,0.9]).rotate([0,-30,0]).translate([rw*1.0,0,ht+rw*0.8]),
         m3d.Manifold.sphere(rw*1.1,16).scale([1.6,0.7,0.9]).rotate([0,30,0]).translate([-rw*1.0,0,ht+rw*0.8]),
         m3d.Manifold.sphere(rw*0.7,12).translate([0,0,ht+rw*0.6])]
    tr=lambda m:m.rotate([0,0,rot]).translate([cx,cy,B])
    parts[body].append(tr(bx-r1-r2)); parts[rib] += [tr(r1),tr(r2)]+[tr(b) for b in bow]
gifts=[('yesil','kirmizi'),('kirmizi','yesil'),('beyaz','yesil'),('yesil','sari'),('kirmizi','beyaz'),('yesil','kirmizi')]
rmax=(r[-1]-1.2)*MOD
for gi,ang in enumerate(np.linspace(0,360,7)[:-1]+rng.uniform(-12,12,6)):
    dist=rt+9+rng.uniform(0,7); a=np.radians(ang)
    w=rng.uniform(8,12); dp=rng.uniform(7,11)
    if dist+max(w,dp)*0.75>rmax: dist=rmax-max(w,dp)*0.75
    under=Zedge[-1]-T-(r[-1]-(dist+max(w,dp)*0.7)/MOD)*MOD*P.get('LS',1.0)
    ht=min(rng.uniform(7,11),under-5)
    if ht<4: continue
    gift(CC+dist*np.cos(a),CC+dist*np.sin(a),w,dp,ht,*gifts[gi%6],rot=rng.uniform(0,90))
# ---------------- finder boxes: wreath ring, snowy ring, gift in the centre ----------------
for (a0,b0) in [(0,0),(0,n-7),(n-7,0)]:
    x0=off+b0*MOD; y1=off+(n-a0)*MOD; x1=x0+7*MOD; y0=y1-7*MOD; xm=(x0+x1)/2; ym=(y0+y1)/2
    for i in range(a0,a0+7):
      for j in range(b0,b0+7):
        f=finder[i,j]
        if f==1: parts['yesil'].append(frustum(i,j,0,3.0))
        if f==2: pass
    # leafy bumps + berries on the wreath ring
    for i in range(a0,a0+7):
      for j in range(b0,b0+7):
        if finder[i,j]!=1: continue
        cx,cy=C(i,j)
        for _ in range(2):
            ox,oy=rng.uniform(-0.8,0.8,2); parts['yesil'].append(sph(cx+ox,cy+oy,B+3.0,1.3,0.6,12))
        if rng.random()<0.45: parts['kirmizi'].append(sph(cx+rng.uniform(-0.7,0.7),cy+rng.uniform(-0.7,0.7),B+3.6,0.7,1,10))
    # snow lumps on the light ring
    for i in range(a0,a0+7):
      for j in range(b0,b0+7):
        if finder[i,j]==2 and rng.random()<0.6:
            cx,cy=C(i,j); parts['beyaz'].append(sph(cx+rng.uniform(-.6,.6),cy+rng.uniform(-.6,.6),B,1.2,0.7,12))
    # centre gift: red box with green ribbon & bow (all dark tones -> still a QR finder)
    gx0,gx1=x0+2*MOD+0.3,x0+5*MOD-0.3; gy0,gy1=y0+2*MOD+0.3,y0+5*MOD-0.3; H=9.0
    w=gx1-gx0; rw=2.2
    parts['yesil'].append(box(gx0,gy0,B,gx1,gy1,B+H)-box(xm-rw/2,gy0-1,B,xm+rw/2,gy1+1,B+H+1)-box(gx0-1,ym-rw/2,B,gx1+1,ym+rw/2,B+H+1))
    parts['yesil'] += [box(xm-rw/2,gy0,B,xm+rw/2,gy1,B+H+0.4),box(gx0,ym-rw/2,B,gx1,ym+rw/2,B+H+0.4),
        sph(xm+2.0,ym,B+H+1.2,1.6,0.7).rotate([0,0,0]),sph(xm-2.0,ym,B+H+1.2,1.6,0.7)]
    parts['kirmizi'].append(sph(xm,ym,B+H+1.0,1.0,0.8))
    RAS.append(('rect',gx0,gy0,gx1,gy1,B+H+1.5,(190,20,30)))
# ---------------- floor QR modules: little hedge blocks; snow lumps on light floor ----------------
for i in range(n):
  for j in range(n):
    if tier[i,j]>=0 or finder[i,j]: continue
    cx,cy=C(i,j)
    if M[i,j]:
        parts['yesil'].append(hull_levels(i,j,[(0,0,0),(0,P['FLOOR']*0.6,0.3),(0.35,P['FLOOR'],0.5)]))
    elif rng.random()<0.25:
        parts['beyaz'].append(sph(cx+rng.uniform(-.7,.7),cy+rng.uniform(-.7,.7),B,1.1,0.6,10))
# snow drifts on the floor under the tree (hidden from above)
for _ in range(40):
    a=rng.uniform(0,2*np.pi); dd=rng.uniform(rt+2,(r[-1]-1)*MOD)
    parts['beyaz'].append(sph(CC+dd*np.cos(a),CC+dd*np.sin(a),B,rng.uniform(1.5,3.5),0.45,14))
# ---------------- ornaments on the tree ----------------
def star_poly(R1,R0,pts=5,rot=np.pi/2):
    a=rot+np.arange(2*pts)*np.pi/pts; rr=np.where(np.arange(2*pts)%2==0,R1,R0)
    return np.c_[rr*np.cos(a),rr*np.sin(a)].tolist()
def upright(poly,cx,cy,z,thick,axis):
    e=m3d.Manifold.extrude(m3d.CrossSection([poly]),thick).translate([0,0,-thick/2]).rotate([90,0,0])
    if axis=='y': e=e.rotate([0,0,90])
    s=sc(z); x,y,zz=P3(cx,cy,z); return e.scale([s,s,s]).translate([x,y,zz])
def cane(cx,cy,z,axis,L,R,w,nseg=8):
    path=[(0,0),(0,L)]+[(R-R*np.cos(t),L+R*np.sin(t)) for t in np.linspace(0,np.pi,10)[1:]]
    path=np.array(path); seg=np.r_[0,np.cumsum(np.hypot(*np.diff(path,axis=0).T))]
    S=np.linspace(0,seg[-1],nseg*2+1); pp=np.c_[np.interp(S,seg,path[:,0])-R/2,np.interp(S,seg,path[:,1])]
    for q_ in range(len(pp)-1):
        a,b=pp[q_],pp[q_+1]; dv=b-a; nv=np.array([-dv[1],dv[0]])/np.linalg.norm(dv)*w/2
        ext=dv/np.linalg.norm(dv)*0.15
        poly=[(a-nv-ext).tolist(),(b-nv+ext).tolist(),(b+nv+ext).tolist(),(a+nv-ext).tolist()]
        parts['kirmizi' if q_%2==0 else 'beyaz'].append(upright(poly,cx,cy,z,1.1,axis))
def ball(cx,cy,z,rad,col,capcol):
    s=sc(z+rad); x,y,zz=P3(cx,cy,z); R_=rad*s
    parts[col].append(m3d.Manifold.sphere(R_,24).translate([x,y,zz+R_*0.7]))
    parts[capcol].append(m3d.Manifold.cylinder(0.7,R_*0.32,R_*0.32,12).translate([x,y,zz+R_*1.6]))
    parts[capcol].append(m3d.Manifold.sphere(R_*0.18,8).translate([x,y,zz+R_*1.75+0.5]))
used=np.zeros((n,n),bool)
def outward(cx,cy): return np.degrees(np.arctan2(cy-CC,cx-CC))
CNT={'bow':0,'skull':0,'cane':0,'bonbon':0}
def bonbon(cx,cy,z,axis):
    Rb=MOD*0.38
    body=m3d.Manifold.sphere(Rb,20).scale([1.25,1,1])
    for sx in (-1,1):
        body=body+m3d.Manifold.cylinder(Rb*0.9,0.25,Rb*0.75,6).rotate([0,90*sx,0]).translate([sx*Rb*1.05,0,0])
    body=body.translate([0,0,Rb])
    if axis=='y': body=body.rotate([0,0,90])
    s_=sc(z); x,y,zz=P3(cx,cy,z)
    parts['kirmizi'].append(body.scale([s_,s_,s_]).translate([x,y,zz-0.2]))
    # white swirl stripe around middle
    st=m3d.Manifold.cylinder(Rb*0.35,Rb*1.02,Rb*1.02,20).rotate([0,90,0]).translate([-Rb*0.17,0,Rb])-m3d.Manifold.cylinder(Rb*0.4,Rb*0.7,Rb*0.7,20).rotate([0,90,0]).translate([-Rb*0.2,0,Rb])
    if axis=='y': st=st.rotate([0,0,90])
    parts['beyaz'].append(st.scale([s_,s_,s_]).translate([x,y,zz-0.2]))
def skull(cx,cy,z,W):
    CNT['skull']+=1
    # W = width in mm; faces outward
    cr=m3d.Manifold.sphere(W*0.5,24).scale([1.0,0.95,0.9]).translate([0,0,W*0.62])
    jaw=m3d.Manifold.hull_points([[x,y,zz] for x in (-W*0.3,W*0.3) for y in (W*0.05,W*0.42) for zz in (0.0,W*0.3)]).translate([0,0,W*0.05])
    sk=cr+jaw
    for sx in (-1,1):
        sk=sk-m3d.Manifold.sphere(W*0.15,12).scale([1,0.8,1.1]).translate([sx*W*0.19,W*0.43,W*0.5])
    sk=sk-m3d.Manifold.hull_points([[0,W*0.5,W*0.36],[-W*0.06,W*0.5,W*0.27],[W*0.06,W*0.5,W*0.27],[0,W*0.3,W*0.3]])
    for tx in (-0.15,-0.05,0.05,0.15):
        sk=sk-m3d.Manifold.cube([W*0.03,W*0.12,W*0.12]).translate([tx*W-W*0.015,W*0.38,W*0.08])
    ang=outward(cx,cy)-90
    s=sc(z+W); x,y,zz=P3(cx,cy,z)
    parts['beyaz'].append(sk.rotate([0,0,ang]).scale([s,s,s]).translate([x,y,zz-0.3]))
def bow(cx,cy,z,size,axis,col='kirmizi'):
    S_=size; th=1.2
    loopL=m3d.CrossSection.circle(S_*0.32,24).scale([1.0,0.6]).rotate(18).translate([-S_*0.36,S_*0.12])
    loopR=m3d.CrossSection.circle(S_*0.32,24).scale([1.0,0.6]).rotate(-18).translate([S_*0.36,S_*0.12])
    knot=m3d.CrossSection.circle(S_*0.13,16)
    tl=m3d.CrossSection([[[-S_*0.08,0],[ -S_*0.02,-S_*0.05],[-S_*0.25,-S_*0.7],[-S_*0.38,-S_*0.6]]])
    tr=m3d.CrossSection([[[S_*0.08,0],[S_*0.38,-S_*0.6],[S_*0.25,-S_*0.7],[S_*0.02,-S_*0.05]]])
    cs=loopL+loopR+knot+tl+tr
    e=m3d.Manifold.extrude(cs,th).translate([0,0,-th/2]).rotate([90,0,0])
    if axis=='y': e=e.rotate([0,0,90])
    s=sc(z); x,y,zz=P3(cx,cy,z+S_*0.7)
    parts[col].append(e.scale([s,s,s]).translate([x,y,zz]))
    L=S_*0.7; RAS.append(('line',cx,cy,L,0.7,axis,B+z+S_*0.9,(95,10,22)))
# big balls (red / black) on 2x2 dark blocks, big skulls on 2x2 light blocks
for k in range(N):
    for i in range(n-1):
        for j in range(n-1):
            blk=(slice(i,i+2),slice(j,j+2))
            if not ((tier[blk]==k).all() and d[blk].max()>r[k]-1.8) or used[max(i-1,0):i+3,max(j-1,0):j+3].any(): continue
            cx,cy=off+(j+1)*MOD, off+(n-1-i)*MOD; z=h[blk].mean()
            if M[blk].all() and rng.random()<0.75:
                used[blk]=True; col='kirmizi' if rng.random()<0.55 else 'yesil'
                ball(cx,cy,z,MOD*0.88,col,'sari'); RAS.append(('disc',cx,cy,MOD*0.88,B+z+MOD*1.5,(95,10,22) if col=='kirmizi' else (20,20,24)))
            elif (M[blk]==0).all() and k>0 and rng.random()<0.9:
                used[blk]=True; skull(cx,cy,h[blk].max(),MOD*1.6); RAS.append(('disc',cx,cy,MOD*0.8,B+z+MOD*1.6,(240,240,244)))
# bows on dark rims (2-wide dark runs), small skulls / silver balls on light modules, red/black balls on dark
for k in range(N):
    cand=[(i,j) for i in range(n) for j in range(n) if tier[i,j]==k and k>0]
    rng.shuffle(cand)
    for (i,j) in cand:
        rim=d[i,j]>r[k]-1.3
        if rng.random()>(P['ORN'] if rim else P['ORN']*0.25): continue
        if used[max(i-1,0):i+2,max(j-1,0):j+2].any(): continue
        cx,cy=C(i,j); z=h[i,j]; ax='x' if abs(cx-CC)<=abs(cy-CC) else 'y'
        if M[i,j]:
            # bow needs dark neighbours along its axis
            nb=(M[i,j-1] and M[i,j+1]) if ax=='x' else (M[i-1,j] and M[i+1,j])
            if nb and rng.random()<(0.85 if rim else 0.5):
                used[i,j]=True; bow(cx,cy,z,MOD*2.4,ax); CNT['bow']+=1; continue
            used[i,j]=True
            if rng.random()<0.35:
                bonbon(cx,cy,z,ax); CNT['bonbon']+=1; RAS.append(('line',cx,cy,MOD*0.9,MOD*0.35,ax,B+z+MOD*0.8,(95,10,22))); continue
            col='kirmizi' if rng.random()<0.6 else 'yesil'
            ball(cx,cy,z,MOD*0.45,col,'sari'); RAS.append(('disc',cx,cy,MOD*0.45,B+z+MOD*0.8,(95,10,22) if col=='kirmizi' else (20,20,24)))
        else:
            used[i,j]=True
            rr_=rng.random()
            if rr_<0.4:
                skull(cx,cy,z,MOD*0.95); RAS.append(('disc',cx,cy,MOD*0.48,B+z+MOD,(240,240,244)))
            elif rr_<0.72:
                cane(cx,cy,z-0.3,ax,MOD*1.5,MOD*0.38,1.0); CNT['cane']+=1; RAS.append(('line',cx,cy,MOD*0.55,0.55,ax,B+z+MOD*2,(95,10,22)))
            else:
                ball(cx,cy,z,MOD*0.42,'sari','yesil'); RAS.append(('disc',cx,cy,MOD*0.42,B+z+MOD*0.8,(190,190,198)))
# ---------------- top star ----------------
ci=n//2; best=min([(int(M[ci,ci-3:ci+4].sum()),'x'),(int(M[ci-3:ci+4,ci].sum()),'y')])[1]
S=P['STAR']; topz=h.max()
star=m3d.Manifold.extrude(m3d.CrossSection([star_poly(S,S*0.42)]),3.0).translate([0,0,-1.5]).rotate([90,0,0])
if best=='y': star=star.rotate([0,0,90])
def star3d(R,t,np_=8):
    sp=[]
    for q_ in range(2*np_):
        main=q_%2==0; Rq=R if main else R*0.55; a_=np.pi/2+q_*np.pi/np_; w_=np.pi/np_*(0.55 if main else 0.5)
        r0=R*0.22; tq=t if main else t*0.7
        pts=[[Rq*np.cos(a_),0,Rq*np.sin(a_)],[0,tq,0],[0,-tq,0],
             [r0*np.cos(a_-w_),0,r0*np.sin(a_-w_)],[r0*np.cos(a_+w_),0,r0*np.sin(a_+w_)]]
        sp.append(m3d.Manifold.hull_points(pts))
    core=m3d.Manifold.sphere(R*0.24,24).scale([1,t/(R*0.24),1])
    return m3d.Manifold.batch_boolean(sp+[core],m3d.OpType.Add)
SR=P.get('STAR',11.0)
def star5(R,t):
    sp=[]; ri=R*0.5
    for q_ in range(5):
        a_=np.pi/2+q_*2*np.pi/5; w_=np.pi/5
        pts=[[R*np.cos(a_),0,R*np.sin(a_)],[0,t,0],[0,-t,0],
             [ri*np.cos(a_-w_),0,ri*np.sin(a_-w_)],[ri*np.cos(a_+w_),0,ri*np.sin(a_+w_)],
             [R*0.9*np.cos(a_),t*0.25,R*0.9*np.sin(a_)],[R*0.9*np.cos(a_),-t*0.25,R*0.9*np.sin(a_)]]
        sp.append(m3d.Manifold.hull_points(pts))
    return m3d.Manifold.batch_boolean(sp+[m3d.Manifold.sphere(ri*1.05,24).scale([1,t/(ri*1.05),1])],m3d.OpType.Add)
st=star5(SR,3.2)
if best=='y': st=st.rotate([0,0,90])
zc=B+topz+SR*0.65
parts['kirmizi'] += [st.translate([CC,CC,zc]), m3d.Manifold.cylinder(zc-(B+topz)+2,3.0,2.2,24).translate([CC,CC,B+topz-2])]
RAS.append(('line',CC,CC,SR*0.95,3.2,best,zc+SR,(150,15,25)))
RAS.append(('disc',CC,CC,3.0,zc,(150,15,25)))
print(CNT)

# ---------------- hanging baubles under the tier rims ----------------
def fancy_ball(x,y,z,R_,col):
    # z = centre height (abs). ball + silver band + bottom finial + cap
    parts[col].append(m3d.Manifold.sphere(R_,28).translate([x,y,z]))
    band=m3d.Manifold.cylinder(R_*0.22,R_*1.04,R_*1.04,32).translate([x,y,z-R_*0.11])-m3d.Manifold.cylinder(R_*0.3,R_*0.7,R_*0.7,24).translate([x,y,z-R_*0.15])
    parts['sari'].append(band)
    parts['sari'].append(m3d.Manifold.cylinder(R_*0.3,R_*0.3,R_*0.3,16).translate([x,y,z+R_*0.85]))
    parts[col].append(m3d.Manifold.cylinder(R_*0.55,R_*0.25,0.05,16).rotate([180,0,0]).translate([x,y,z-R_*0.92]))
hung=0; hused=np.zeros((n,n),bool)
for k in range(N):
    cand=[(i,j) for i in range(n) for j in range(n) if tier[i,j]==k and M[i,j] and d[i,j]>r[k]-1.6]
    rng.shuffle(cand)
    for (i,j) in cand:
        if hused[max(i-2,0):i+3,max(j-2,0):j+3].any() or rng.random()>P.get('HANG',0.55): continue
        mer=MER[(i,j)]; gtop=mer[-1][0]; gbot=mer[-2][1] if len(mer)>1 else 0.0
        R_=MOD*(0.75 if k==N-1 else 0.6); string=rng.uniform(1.5,4.5) if k==N-1 else 1.2
        if gtop-gbot < 2*R_+string+2.5: continue
        hused[i,j]=True; hung+=1
        cx,cy=C(i,j); zc=gtop-string-R_*1.15
        x1,y1,z1=P3(cx,cy,gtop+0.5); x0,y0,z0=P3(cx,cy,zc)
        parts['sari'].append(m3d.Manifold.hull_points([[x1+dx,y1+dy,z1] for dx in(-.4,.4) for dy in(-.4,.4)]+[[x0+dx,y0+dy,z0] for dx in(-.4,.4) for dy in(-.4,.4)]))
        fancy_ball(x0,y0,z0,R_*sc(zc-B),'kirmizi' if rng.random()<0.6 else 'yesil')
print('hanging',hung)
# ---------------- export ----------------
for k,v in parts.items():
    mm=m3d.Manifold.batch_boolean(v,m3d.OpType.Add).to_mesh()
    tm=trimesh.Trimesh(mm.vert_properties[:,:3],mm.tri_verts,process=False)
    tm.export(f'{OUT}/{k}.stl'); print(k,len(tm.faces),tm.bounds.round(1).tolist(),flush=True)
pickle.dump(dict(P=P,M=M,h=h,tier=tier,finder=finder,n=n,side=side,RAS=RAS),open(f'{OUT}/g.pkl','wb'))
