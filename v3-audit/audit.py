"""V3 independent audit. Python >=3.9, NumPy. No network or V2 imports.
Run python audit.py [directory_with_unpacked_V2] to write checks.csv here.
"""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
import math as m, csv, sys
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import Legendre,leggauss
here=Path(__file__).resolve().parent
L,B,M,g,rho,nu=.20,.25,.080,9.81,1.20,1.5e-5
A=M*g*L/2
I=M*L**2/3
K=rho*B*L**4/16
q0=.15
def ritz(n,p,d,beta):
    # Unit square coordinates x=z/L and s=y/B. Natural condition at x=0.
    # x basis vanishes at x=1; s basis even about midline, zero at both ends.
    t,w=leggauss(2*n+5)
    x=(1+t)/2; w=w/2
    def basis(jump):
        f=[Legendre.basis(jump*i)-Legendre.basis(jump*(i+1)) for i in range(n)]
        return np.array([a(t) for a in f]),np.array([2*a.deriv()(t) for a in f])
    X,X1=basis(1);Y,Y1=basis(2)
    k=w*(x+d)**p
    stiffness=np.kron((X1*k)@X1.T,(Y*w)@Y.T)+np.kron((X*k)@X.T,(Y1*w)@Y1.T)/beta**2
    load=np.kron(X@(w*x),Y@w)
    moment=load@np.linalg.solve(stiffness,load)
    u,v=leggauss(80)
    z=(u+1)/2
    sealed=np.dot(v,z**4/(z+d)**p)/8
    return float(moment/sealed)
def speed(q):
    # Integrate v^2 by Gaussian quadrature, retaining cos(q). No time stepping.
    t,w=leggauss(48);a=(q0-q)/2;s=q+a*(1+t)
    return m.sqrt(2*A/I*a*np.dot(w,np.cos(s)*(1+K/(I*s))**2)/(1+K/(I*q))**3)
def acceleration(q,v):
    return (A*m.cos(q)-1.5*K*(v/q)**2)/(I+K/q)
def peak():
    l,r=.01,q0
    for _ in range(50):
        q=(l+r)/2
        if acceleration(q,speed(q))>0:r=q
        else:l=q
    return q,speed(q)
def local(q,z,v):
    h=z*q;u=v*z/(2*q)
    Re=u*h/nu
    R=Re*h/z
    Tinv=abs(acceleration(q,v)/v+v/q)
    return h,u,Re,R,h*h*Tinv/nu
def main():
    rows=[]
    def emit(target,unit,value):
        rows.append((target,unit,format(value,'.10g')))
    # V2 published refined values, delta = h0/(L*theta).
    refs={(1,.1):.38798638,(3,.1):.55738297,(1,0):.41208529}
    if len(sys.argv)>1:
        root=Path(sys.argv[1])
        with (root/'sides.csv').open(encoding='utf-8-sig') as f:
            data=list(csv.DictReader(f))
        for (p,d),val in refs.items():
            r,=[r for r in data if float(r['power'])==p and float(r['delta'])==d and float(r['beta'])==B/L]
            assert abs(float(r['refined'])-val)<1e-8
        with (root/'air.csv').open(encoding='utf-8-sig') as f:
            curve=list(csv.DictReader(f))
        err=max(abs(speed(float(r['theta_rad']))-float(r['v_rad_s'])) for r in curve[::20]+[curve[-1]])
        print('max sampled V2 speed error',err)
        assert err<1e-7
    for (p,d),ref in refs.items():
        prev=0
        for n in (4,8,12,16):
            val=ritz(n,p,d,B/L)
            assert prev<=val<=1
            prev=val
            emit(f'ratio_p{p}_delta{d}_n{n}','1',val)
        assert abs(val-ref)<2e-5
        if d==0:emit('initial_open','rad/s2',A*m.cos(q0)/(I+val*K/q0))
    emit('initial_closed','rad/s2',A*m.cos(q0)/(I+K/q0))
    q,v=peak()
    assert abs(v-2.6301641)<1e-6
    for event,angle in [('peak',q),('threshold',.01)]:
        v=speed(angle)
        emit(event+'_angle','rad',angle);emit(event+'_speed','rad/s',v)
        for frac in [1,.5,.1]:
            h,u,re,r,s=local(angle,L*frac,v)
            assert abs(re-v*(L*frac)**2/(2*nu))<1e-8
            for key,unit,value in zip(('h','u','Re_h','R_conv','R_time'),('m','m/s','1','1','1'),(h,u,re,r,s)):
                emit(f'{event}_x{frac}_{key}',unit,value)
        emit(event+'_fraction_Rconv_lt_one','1',min(1,m.sqrt(2*nu/(v*angle))/L))
    # Shoulder near release: v=0, no ratio involving 1/v evaluated.
    # Large delta -> h almost uniform, both exponents must agree.
    for p in (1,3):emit(f'flat_p{p}','1',ritz(10,p,1e6,B/L))
    assert abs(float(rows[-1][2])-float(rows[-2][2]))<1e-6
    with (here/'checks.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.writer(f);writer.writerow(('quantity','unit','prediction'));writer.writerows(rows)
    print('OK:',len(rows),'model values. NumPy',np.__version__)
if __name__=='__main__':main()
