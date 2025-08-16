import numpy as np

def evaluate_stab_ImEx222(ze , zi): 
    GAMMA = (2-np.sqrt(2))/2
    DELTA = 1 - 1/(2*GAMMA)
    u1 = (1 + GAMMA * ze)/(1 - GAMMA * zi) 
    u2 = (1 + (1-GAMMA) * zi * u1 + DELTA * ze + (1-DELTA) * ze * u1) / (1 - GAMMA * zi)
    return np.abs(u2)

def evaluate_stab_ImEx232(ze,zi) : 
    GAMMA = (2-np.sqrt(2))/2
    DELTA = -2 * np.sqrt(2) / 3
    u1 = (1 + GAMMA * ze)/ (1 - GAMMA * zi)
    u2 = (1 + DELTA * ze + (1-DELTA) * ze *u1 + (1-GAMMA) * zi * u1) / (1 - GAMMA*zi)
    u_fin = 1 + (1-GAMMA)*zi*u1 + GAMMA*zi*u2 + (1-GAMMA)*ze*u1 + GAMMA*ze*u2
    return np.abs(u_fin)

def evaluate_stab_RKE2(ze,zi) : 
    z = ze+zi
    return np.abs(1+z+(z**2)/2)

def evaluate_stab_RKI2(ze,zi) : 
    ze = ze/2
    GAMMA=1 - np.sqrt(2)/2
    z = ze+zi
    u1 = 1/(1-GAMMA*z)
    u2 = (1 + (1-2*GAMMA)*z*u1)/(1-GAMMA*z)
    return np.abs(1+.5*z*(u1 + u2))


def evaluate_stab_SplittingRK2(ze,zi):
    R_e = evaluate_stab_RKE2(ze,0)
    R_i = evaluate_stab_RKI2(0,zi)
    return np.maximum(R_e,R_i)

def compute_vp_Laplacien(LEVEL , n ) : return (2 - 2 * np.cos(  n * np.pi / (2**LEVEL + 1)))
class context_nagumo() : 
    def __init__(self,D=1,k=1,level=10,domain_length=20,dt=1e-4,time_ratio_Diff=1,time_ratio_Reac=1):
        self.D = D
        self.k = k
        self.level = level
        self.domain_length = domain_length
        self.dt = dt
        self.dx = self.domain_length / (2**self.level)
        self.time_ratio_Diff = time_ratio_Diff
        self.time_ratio_Reac = time_ratio_Reac
    def change_param_eq(self,D,k) : 
        self.k = k
        self.D = D
    def change_level(self,level) :
        self.level = level
        self.dx = self.domain_length / (2**self.level)
    def change_dt(self,dt):
        self.dt = dt  
    def get_spectral_indicies(self , grid = True) : 
        z_L = (self.dt*self.time_ratio_Diff) * (self.D/self.dx)**2  * compute_vp_Laplacien(self.level , np.arange(1,2**self.level + 1))
        u_temp = np.linspace(0,1,50)
        z_R = (self.dt*self.time_ratio_Reac)*self.k * u_temp *(2 - 3*u_temp)
        grid_vpS_lapalcien, grid_vpS_React =  np.meshgrid(z_L,z_R)
        if grid : return grid_vpS_React,grid_vpS_lapalcien
        else : return z_R , z_L 
import os

os.makedirs("graph", exist_ok=True)
