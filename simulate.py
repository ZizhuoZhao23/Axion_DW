import numpy as np
import pyopencl as cl
import pyopencl.array as cla
import pystella as ps
import time
from mpi4py import MPI

import setup
import field_init
import leap_frog_evolve as LP_evolve

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
nranks = comm.Get_size()
#==============================================
grid_shape = setup.grid_shape
proc_shape = setup.proc_shape
rank_shape = tuple(Ni // pi for Ni, pi in zip(grid_shape,proc_shape))
grid_size = np.product(grid_shape)
halo_shape = setup.halo_shape
pencil_shape = tuple(ni + 2 * halo_shape for ni in rank_shape)

#=============================================
potential = setup.potential
alpha = setup.alpha

fa = setup.fa
v = setup.v
NDW = setup.NDW

find_T = setup.find_T_from_eta
find_a = setup.find_a
find_Hubble = setup.find_Hubble
find_m = setup.find_m

ai = setup.ai
Hi = setup.Hi
Ti = setup.Ti

fstar = setup.fstar
wstar = setup.wstar

a0 = ai
Hubble0 = ai * Hi / wstar # dimensionless conformal Hubble

#=============================================
dx = setup.dx
dk = setup.dk
dt = setup.dt
L = setup.L
box_dim = setup.box_dim
volume = np.product(box_dim)

gw_step_interval = setup.gw_step_interval
energy_step_interval = setup.energy_step_interval
gw_begin = setup.gw_begin

save_step_interval = setup.step_interval

start_time = setup.start_time
end_step = setup.end_step

init = 1

#=============================================
dtype = setup.dtype

Stepper = ps.LowStorageRK54
gravitational_waves = True

ctx = ps.choose_device_and_make_context()
queue = cl.CommandQueue(ctx)

decomp = ps.DomainDecomposition(proc_shape, halo_shape, rank_shape)
fft = ps.DFT(decomp, ctx, queue, grid_shape, dtype)
if halo_shape == 0:
    derivs = ps.SpectralCollocator(fft, dk)
else:
    derivs = ps.FiniteDifferencer(decomp, halo_shape, dx, rank_shape=rank_shape)

projector = ps.Projector(fft, halo_shape, dk, dx)
spectra = ps.PowerSpectra(decomp, fft, dk, volume)

if decomp.rank == 0:
    from pystella.output import OutputFile
    out = OutputFile(ctx=ctx, runfile=__file__)
else:
    out = None

#=============================================
if gravitational_waves:
    gw_sector = ps.TensorPerturbationSector()
    sectors = [gw_sector]

    stepper = Stepper(sectors, halo_shape=halo_shape, rank_shape=rank_shape, dt=dt)
    stepper_2 = Stepper(sectors, halo_shape=halo_shape, rank_shape=rank_shape, dt=dt)

#==============================================
s1 = slice(halo_shape,halo_shape+rank_shape[0])
s2 = slice(halo_shape,halo_shape+rank_shape[1])
s3 = slice(halo_shape,halo_shape+rank_shape[2])
normal_s = (s1, s2, s3)

LP_evo = LP_evolve.Evolution(queue, decomp, grid_size, grid_shape, pencil_shape, rank_shape, dtype, dx, dt, dk,
                            start_time, v, NDW, alpha, a0, Hubble0, wstar, fstar, normal_s)
 

if gravitational_waves:
    hij = cla.empty(queue, (2,)+(6,)+pencil_shape, dtype)
    dhijdt = cla.empty(queue, (2,)+(6,)+pencil_shape, dtype)
    lap_hij = cla.empty(queue, (2,)+(6,)+rank_shape, dtype)

else:
    hij, dhijdt, lap_hij = None, None, None


f = np.zeros(pencil_shape, dtype=np.float64)
dfdt = np.zeros(pencil_shape, dtype=np.float64)

A = np.zeros((3,)+pencil_shape, dtype=np.float64)
E = np.zeros((3,)+pencil_shape, dtype=np.float64)
B = np.zeros((3,)+pencil_shape, dtype=np.float64)

a = a0
Hubble = Hubble0
T = Ti

#=============================================
def adjust_slices(axis, offset=0, s=None):
    if s == None:
        slices = list(normal_s)
    else:
        slices = list(s)

    target_slice = slices[axis]
    adjusted_slice = slice(target_slice.start + offset,
                            target_slice.stop + offset)
    slices[axis] = adjusted_slice
    return tuple(slices)

def epsilon(*indices):
        if len(indices) != len(set(indices)):
            return 0
        return int(np.sign(np.linalg.det(np.eye(len(indices))[:, indices])))


#=============================================
initialization = field_init.initialization(decomp, queue, rank_shape, pencil_shape, grid_shape, proc_shape,
                                            fft, dk, dx, volume, normal_s, seed=49279*(decomp.rank+1))

sub_k = list(x.get() for x in fft.sub_k.values())
kvecs = np.meshgrid(*sub_k, indexing="ij", sparse=False)
kmags = np.sqrt(sum((dki * ki)**2 for dki, ki in zip(dk, kvecs)))
mask = kmags <= 1

if init == 0:
    phase = np.random.uniform(-np.pi, np.pi, size=f.shape)
    f += phase
    decomp.share_halos(queue, f)
    
    f_k = np.zeros(kmags.shape, dtype=np.complex128)
    fft.dft(f, f_k)
    f_k *= mask / grid_size
    fft.idft(f_k, f)
    decomp.share_halos(queue, f)
    
else:
    # 1) 随机相位
    phase = np.random.uniform(0, 2*np.pi, size=f.shape)
    f += phase
    decomp.share_halos(queue, f)

    # 2) u = cos + i sin，用两个实场承载
    c = np.cos(f).astype(np.float64, copy=False)
    s = np.sin(f).astype(np.float64, copy=False)
    decomp.share_halos(queue, c); decomp.share_halos(queue, s)

    # 3) 实→复 DFT（半谱），与原先相同的 k 网格与掩膜
    Ck = np.zeros(kmags.shape, dtype=np.complex128)
    Sk = np.zeros_like(Ck)

    fft.dft(c, Ck)
    fft.dft(s, Sk)

    # 低通 + 归一化（保持你之前的 /grid_size 规则）
    Ck *= mask / grid_size
    Sk *= mask / grid_size

    # 4) 复→实 iDFT 回到坐标空间
    fft.idft(Ck, c)    # complex -> real
    fft.idft(Sk, s)

    # 5) 单位化并回到相位 (-pi, pi]
    norm = (c*c + s*s)**0.5 + 1e-12
    c /= norm;  s /= norm
    #f[...] = np.arctan2(s, c)
    f[...] = np.mod(np.arctan2(s, c), 2*np.pi)

    decomp.share_halos(queue, f)


axion = f * v
B0 = 10**(19) / wstar / a0 * 0.0175371 * 1.2 / 1.39 * 3.35

A, E = initialization.init_gauge_field(A, E, axion, B0, alpha, v, 2, a0)
for i in range(3):
    decomp.share_halos(queue, A[i])
    decomp.share_halos(queue, E[i])

for i in range(3):
    for j in range(3):
        s_shift_jp = adjust_slices(j,1)
        s_shift_jm = adjust_slices(j,-1)
        for k in range(3):
            B[i][normal_s] += epsilon(i,j,k) * (A[k][s_shift_jp]-A[k][normal_s])/dx[0] / a0**2
    decomp.share_halos(queue, B[i])


m = find_m(Ti)
LP_evo.energy_polarization(fft, m, B0=B, a0=a0)
if decomp.rank == 0:
    out.output('B_energy', energy_B_spectrum=LP_evo.energy_B_spectrum)

#====================================================
V = L**3
kshape = fft.shape(True)
cdtype = fft.cdtype
sub_k = list(x.get() for x in fft.sub_k.values())
kvecs = np.meshgrid(*sub_k, indexing="ij", sparse=False)
kmags = np.sqrt(sum((dki * ki)**2 for dki, ki in zip(dk, kvecs)))
if decomp.nranks > 1:
    from mpi4py import MPI
    max_k = decomp.allreduce(np.max(kmags), MPI.MAX)
else:
    max_k = np.max(kmags)

# --- 修改开始 ---
dk0 = min(dk)
num_bins = int(max_k / dk0 + .5) + 1
bins_edges = np.arange(-0.5, num_bins + 0.5) * dk0
# --- 修改结束 ---

tmp_B = B.copy()
tmp_B = cla.to_device(queue, tmp_B)
B_k = cla.empty(queue, (3,)+kshape, cdtype, allocator=None)
for d in range(3):
    fft.dft(B[d], B_k[d])
B_k = B_k.get()

energy_B = 1/(2*V) * (np.abs(B_k[0])**2 + np.abs(B_k[1])**2 + np.abs(B_k[2])**2)
tmp_kvecs = np.array(np.meshgrid(*sub_k, indexing="ij", sparse=False))
counts = 2. * np.ones_like(kmags)
counts[tmp_kvecs[2] == 0] = 1.
counts[tmp_kvecs[2] == (grid_shape[-1]//2)] = 1.
energy_B *= counts

kmags_flat = kmags.flatten()
energy_B_flat = energy_B.flatten()

bin_indices = np.digitize(kmags_flat, bins_edges) - 1
bin_num = np.bincount(bin_indices, minlength=num_bins)

I_energy_B = np.bincount(bin_indices, weights=energy_B_flat, minlength=num_bins)
square_mean_energy_B = np.divide(I_energy_B, bin_num, out=np.zeros_like(I_energy_B), where=bin_num!=0)

k_centers = 0.5 * (bins_edges[:-1] + bins_edges[1:])
num = np.sum(I_energy_B[1:] / k_centers[1:])
den = np.sum(I_energy_B[1:])
lambda_corr = decomp.allreduce(num) / decomp.allreduce(den)
if decomp.rank == 0:
    print('lambda_B:', lambda_corr, 'lambda_B/dx', lambda_corr/dx[0], 'lambda_B*H', lambda_corr * Hubble0)
    print('wstar:', wstar, 'fstar:', fstar)
    print()

Mpl = 2.4 * 10**(18)
rho_c = Hi**2 * (3*Mpl**2)

rho_axion = 0
for d in range(3):
    s_shift_dp = adjust_slices(d,1)
    rho_axion += (f[s_shift_dp] - f[normal_s])**2
rho_axion *= 1/2 * 1/dx[0]**2 * wstar**2 * fstar**2 / a**2
rho_axion = np.sum(decomp.allreduce(rho_axion)) / grid_size

rho_B = 1/2 * (B[0]**2 + B[1]**2 + B[2]**2) * wstar**4
rho_B = np.sum(decomp.allreduce(rho_B)) / grid_size
if decomp.rank == 0:
    print('rho_c:', rho_c, 'rho_axion', rho_axion, 'rho_B', rho_B, 'rho_B/rho_c', rho_B/rho_c)




tmp_phi = f.copy()
tmp_phi = cla.to_device(queue, tmp_phi)
phi_k = cla.empty(queue, kshape, cdtype, allocator=None)
fft.dft(f, phi_k)
phi_k = phi_k.get()

energy_phi = 1/(2*V) * kmags**2 * np.abs(phi_k)**2
tmp_kvecs = np.array(np.meshgrid(*sub_k, indexing="ij", sparse=False))
counts = 2. * np.ones_like(kmags)
counts[tmp_kvecs[2] == 0] = 1.
counts[tmp_kvecs[2] == (grid_shape[-1]//2)] = 1.
energy_phi *= counts

kmags_flat = kmags.flatten()
energy_phi_flat = energy_phi.flatten()

bin_indices = np.digitize(kmags_flat, bins_edges) - 1
bin_num = np.bincount(bin_indices, minlength=num_bins)

I_energy_phi = np.bincount(bin_indices, weights=energy_phi_flat, minlength=num_bins)
square_mean_energy_phi = np.divide(I_energy_phi, bin_num, out=np.zeros_like(I_energy_phi), where=bin_num!=0)

k_centers = 0.5 * (bins_edges[:-1] + bins_edges[1:])
num = np.sum(I_energy_phi[1:] / k_centers[1:])
den = np.sum(I_energy_phi[1:])
lambda_corr = decomp.allreduce(num) / decomp.allreduce(den)
if decomp.rank == 0:
    print('lambda_a1:', lambda_corr, 'lambda_a1/dx', lambda_corr/dx[0], 'lambda_a1*H', lambda_corr * Hubble0)
    print()




# 1) 由相位得到 cos/sin 两个实场
c = np.cos(f).astype(np.float64, copy=False)
s = np.sin(f).astype(np.float64, copy=False)
decomp.share_halos(queue, c); decomp.share_halos(queue, s)

# 2) 实→复 DFT（与你现在的 fft.dft 一样的接口；若是半谱，注意后面的加权）
Ck = cla.empty(queue, kshape, cdtype)   # FFT(c)
Sk = cla.empty(queue, kshape, cdtype)   # FFT(s)
fft.dft(c, Ck)
fft.dft(s, Sk)

# 3) 组合成 U_k = Ck + i Sk，并取功率谱 P_u = |U_k|^2 / V
# （如果 dft 返回在设备端，先 .get() 到主机再做后续 numpy 操作）
Ck = Ck.get()
Sk = Sk.get()
Uk = Ck + 1j*Sk
P_u = np.abs(Uk)**2 / V

tmp_kvecs  = np.array(np.meshgrid(*sub_k, indexing="ij", sparse=False))
counts = 2. * np.ones_like(kmags)
counts[tmp_kvecs[2] == 0] = 1.
counts[tmp_kvecs[2] == (grid_shape[-1]//2)] = 1.
P_u *= counts

# 4) 分箱并计算圆相关意义下的关联长度
P_u_flat = P_u.flatten()
bin_indices = np.digitize(kmags.flatten(), bins_edges) - 1
I_u = np.bincount(bin_indices, weights=P_u_flat, minlength=num_bins)

k_centers = 0.5 * (bins_edges[:-1] + bins_edges[1:])
num = np.sum(I_u[1:] / k_centers[1:])   # 跳过 k=0 bin
den = np.sum(I_u[1:])
lambda_circ = decomp.allreduce(num) / decomp.allreduce(den)

if decomp.rank == 0:
    print('lambda_circ:', lambda_circ, 'lambda_circ/dx', lambda_circ/dx[0], 'lambda_circ*H', lambda_circ * Hubble0)

#==============================================
LP_evo.initialization(f, dfdt, A, E, B, a0)

a_old = a0
a_half_m, a_half_p = a0, a0
t = start_time
step_count = 0
axion_bar = 0


while step_count < end_step and (1-np.isnan(axion_bar)):
    time_begin = time.time()
    #-----------------------------------
    t += dt
    step_count += 1
    
    if step_count > 1:
        a_old = a
        T = find_T(t)
        T_half_m, T_half_p = find_T(t-dt/2), find_T(t+dt/2)
        a_half_m, a_half_p = find_a(T_half_m), find_a(T_half_p)
        a = find_a(T)
        Hubble = a * find_Hubble(T, Hi) / wstar
    
    m = find_m(T)
    #-----------------------------------
    LP_evo.alpha_evolve(step_count)
    LP_evo.gauge_evolve(a, a_old, step_count)
    LP_evo.mu_evolve(a_half_m, a_half_p, m)
    LP_evo.Gauss_constraint()
    
    LP_evo.energy_calculate(potential, Hubble, m)
    LP_evo.energy_polarization(fft, m)
    
    LP_evo.gw_terms()

    LP_evo.helicity_calculation(fft)

    #----------------------------------
    if gravitational_waves and t > gw_begin:
        for s in range(stepper.num_stages):
            stepper(s, queue=queue, hubble=np.array(Hubble),
                    scalar=LP_evo.scalar_gw, gauge=LP_evo.gauge_gw, 
                    hijs=hij[0], dhijsdt=dhijdt[0], lap_hijs=lap_hij[0],
                    hijg=hij[1], dhijgdt=dhijdt[1], lap_hijg=lap_hij[1], filter_args=True)
            derivs(queue, fx=hij, lap=lap_hij)

        Hnow = np.array(Hubble).astype(dtype)
        spec_out = {}
        spec_out['gw_scalar'] = spectra.gw(dhijdt[0], projector, Hnow)
        spec_out['gw_gauge'] = spectra.gw(dhijdt[1], projector, Hnow)
        spec_out['gw_all'] = spectra.gw(dhijdt[0]+dhijdt[1], projector, Hnow)

        if decomp.rank == 0:
            out.output('spectra', t=t, a=a, **spec_out)
    
    #------------------------------------------------
    if step_count % energy_step_interval == 0:
        axion_sum = decomp.allreduce(LP_evo.axion[normal_s])
        axion_bar = np.sum(axion_sum)/grid_size

        axion_abs_sum = decomp.allreduce(np.abs(LP_evo.axion[normal_s]))
        axion_abs_bar = np.sum(axion_abs_sum)/grid_size
        

        Gauss, Gauss_amp = decomp.allreduce(LP_evo.Gauss), decomp.allreduce(LP_evo.Gauss_amp)
        test_1, test_2 = decomp.allreduce(LP_evo.test_1), decomp.allreduce(LP_evo.test_2)
        if np.sum(Gauss_amp) != 0:
            Gauss_constraint = np.sum(Gauss) / np.sum(Gauss_amp)
        else:
            Gauss_constraint = np.sum(Gauss)
        
        Gauss = np.sum(Gauss) / grid_size
        Gauss_amp = np.sum(Gauss_amp) / grid_size

        test_1 = np.sum(test_1) / grid_size
        test_2 = np.sum(test_2) / grid_size

        Mpl = 2.4 * 10**(18)
        rho_c = find_Hubble(T, Hi)**2 * (3*Mpl**2)
        rho_B = LP_evo.electric_gauge_bar + LP_evo.magnetic_gauge_bar

    #---------------------------------------------- 
    time_end = time.time()
    
    if step_count % save_step_interval == 1:
        all_axion = np.zeros(grid_shape)
        decomp.gather_array(queue, LP_evo.axion, all_axion, 0)

        all_gauge_coupling = np.zeros(grid_shape)
        decomp.gather_array(queue, LP_evo.gauge_coupling, all_gauge_coupling, 0)

       
    if decomp.rank == 0:
        out.output('axion', t=t, axion=axion_bar, axion_abs=axion_abs_bar)
        out.output('a', t=t, a=a, Hubble=Hubble)

        out.output('Gauss', t=t, Gauss=Gauss, Gauss_constraint=Gauss_constraint)
        out.output('energy', t=t, kinetic=LP_evo.kinetic_scalar_bar, gradient=LP_evo.gradient_scalar_bar,
                            potential=LP_evo.energy_potential_bar,
                            rho_c=rho_c, rho_B=rho_B, ratio=rho_c/rho_B,
                            electric=LP_evo.electric_gauge_bar, magnetic=LP_evo.magnetic_gauge_bar)
        out.output('particle_energy', t=t, energy_axion_spectrum=LP_evo.energy_axion_spectrum, energy_B_spectrum=LP_evo.energy_B_spectrum)
        out.output('gw_source', t=t, scalar=LP_evo.scalar_gw_bar, gauge=LP_evo.gauge_gw_bar)
        out.output('helicity', t=t, h_x=LP_evo.H_x, h_k=LP_evo.H_k, h_PH=LP_evo.H_from_PH,
                                f_total=LP_evo.f_total, CS=LP_evo.CS)

        if step_count % save_step_interval == 1:
            out.output('field', t=t, axion=all_axion, gauge_coupling=all_gauge_coupling)
            
        
        print('step:',step_count, 't:', t)
        print('a:', a, 'Hubble:', Hubble)
        print()
        print('axion:', axion_bar/v, 'axion abs:', axion_abs_bar/v)
        print()
        print('Gauss constraint:', Gauss_constraint)
        print('Gauss:', Gauss, 'Gauss_amp:', Gauss_amp)
        print('test_1:', test_1, 'test_2:', test_2)
        print()
        print('energy kinetic:', LP_evo.kinetic_scalar_bar, 'energy gradient:', LP_evo.gradient_scalar_bar, 'energy potential:', LP_evo.energy_potential_bar)
        print('energy electric:', LP_evo.electric_gauge_bar, 'energy magnetic:', LP_evo.magnetic_gauge_bar)
        print('rho_B:', rho_B, 'rho_c:', rho_c, 'rho_B/rho_c:', rho_B / rho_c)
        print()
        print('h_x:', LP_evo.H_x, 'h_k:', LP_evo.H_k, 'h_PH:', LP_evo.H_from_PH, 'f_total:', LP_evo.f_total)
        print()
        print('time:', time_end-time_begin)
        print('===============================================')
        print()
    
    
