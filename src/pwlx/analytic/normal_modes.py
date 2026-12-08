"""Known eigenvectors of uniform spatial ladders and signed equal-mutual winding groups."""
import numpy as np
import pwlsim as P


def ladder_modes(count):
    angle = (2*np.arange(count)+1)*np.pi/(2*count+1)
    basis = np.sqrt(4/(2*count+1))*np.sin(np.arange(1,count+1)[:,None]*angle)
    return angle,basis


def winding_group(count, coupling):
    inductance, resistance = 0.12,1.7
    sign = np.where(np.arange(count)%3==1,-1.,1.)
    matrix = inductance*((1-coupling)*np.eye(count)+coupling*np.outer(sign,sign))
    drive = np.linspace(2.1,-0.6,count)
    initial = 0.3*np.cos(np.arange(count)+0.4)
    c = P.Circuit()
    for j in range(count):
        c.V(f"E{j}",f"p{j}","0",drive[j])
        c.R(f"R{j}",f"p{j}",f"x{j}",resistance)
        c.L(f"L{j}",f"x{j}","0",inductance,i0=initial[j])
    c.K("K",[f"L{j}" for j in range(count)],matrix)
    projection = np.outer(sign,sign)/count
    mutual = matrix[0,1]*sign[0]*sign[1]
    return c,drive,initial,resistance,projection,matrix[0,0]+(count-1)*mutual,matrix[0,0]-mutual
