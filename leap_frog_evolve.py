import numpy as np
import pyopencl.array as cla

def tensor_index(i, j):
    a = i if i <= j else j
    b = j if i <= j else i
    return (7 - a) * a // 2 - 4 + b

#================================
class Evolution():
    def __init__(self, queue, decomp, grid_size, grid_shape, pencil_shape, rank_shape, dtype, dx, dt, dk, 
                start_time, v, NDW, alpha, a0, Hubble0, wstar, fstar, normal_s):
        self.queue = queue
        self.decomp = decomp
        self.grid_size = grid_size
        self.grid_shape = grid_shape
        self.pencil_shape = pencil_shape
        self.rank_shape = rank_shape
        self.dtype = dtype
        self.start_time = start_time

        self.dx, self.dt = dx, dt
        self.dk = dk
        self.v = v
        self.NDW, self.alpha = NDW, alpha
        self.a0, self.Hubble0 = a0, Hubble0
        self.wstar, self.fstar = wstar, fstar
        
        self.normal_s = normal_s

    #============================
    def adjust_slices(self, axis, offset=0, s=None):
        if s == None:
            slices = list(self.normal_s)
        else:
            slices = list(s)

        target_slice = slices[axis]
        adjusted_slice = slice(target_slice.start + offset,
                               target_slice.stop + offset)
        slices[axis] = adjusted_slice
        return tuple(slices)
    
    #============================
    def epsilon(self, *indices):
        if len(indices) != len(set(indices)):
            return 0
        return int(np.sign(np.linalg.det(np.eye(len(indices))[:, indices])))

    #============================
    def initialization(self, f, dfdt, A, E, B, a0):
        self.A, self.E, self.B = A, E, B
        self.A_dot = self.E.copy() * a0**2
        self.B_old = self.B.copy()

        self.f, self.dfdt = f, dfdt
        self.axion = self.f * self.v
        self.axion_old = self.axion.copy()

        self.a0 = a0
        #---------------------------------------
        self.B_4, self.E_2, self.A_2 = [], [], []
        for i in range(3):
            all_index = [0,1,2]
            all_index.remove(i)
            j, k = min(all_index), max(all_index)
            s_shift_jm = self.adjust_slices(j, -1)
            s_shift_km = self.adjust_slices(k, -1)
            s_shift_jm_km = self.adjust_slices(j,-1, self.adjust_slices(k, -1))

            tmp_B_4 = 1/4 * (self.B[i][self.normal_s] + self.B[i][s_shift_jm] + 
                             self.B[i][s_shift_km] + self.B[i][s_shift_jm_km])

            tmp_B_4_large = np.zeros(self.B[i].shape)
            tmp_B_4_large[self.normal_s] = tmp_B_4
            self.decomp.share_halos(self.queue, tmp_B_4_large)
            self.B_4.append(tmp_B_4_large)

            s_shift_im = self.adjust_slices(i, -1)

            tmp_E_2 = 1/2 * (self.E[i][self.normal_s] + self.E[i][s_shift_im])
            tmp_E_2_large = np.zeros(self.E[i].shape)
            tmp_E_2_large[self.normal_s] = tmp_E_2
            self.decomp.share_halos(self.queue, tmp_E_2_large)
            self.E_2.append(tmp_E_2_large)

            tmp_A_2 = 1/2 * (self.A[i][self.normal_s] + self.A[i][s_shift_im])
            tmp_A_2_large = np.zeros(self.A[i].shape)
            tmp_A_2_large[self.normal_s] = tmp_A_2
            self.decomp.share_halos(self.queue, tmp_A_2_large)
            self.A_2.append(tmp_A_2_large)


        self.B_4_old = self.B_4.copy()
        self.E_2_old = self.E_2.copy()
        self.A_2_old = self.A_2.copy()


    #==================================================
    def gauge_evolve(self, a, a_old, step_count):
        self.a = a
        self.a_old = a_old
        self.step_count = step_count

        #---------------------------------------
        term1 = []
        term1_large = []
        for i in range(3):
            tmp_term = 0
            for j in range(3):
                s_shift_jm = self.adjust_slices(j,-1)
                for k in range(3):
                    tmp_term += self.epsilon(i,j,k) * (self.B[k][self.normal_s]-self.B[k][s_shift_jm])/self.dx[0]
            
            tmp_term_large = np.zeros(self.axion.shape)
            tmp_term_large[self.normal_s] += tmp_term
            self.decomp.share_halos(self.queue, tmp_term_large)

            term1.append(tmp_term)
            term1_large.append(tmp_term_large)
        
        #---------------------------------------
        d_axion_dt = (self.axion - self.axion_old) / self.dt
        term2 = []
        for i in range(3):
            s_shift_ip = self.adjust_slices(i, 1)
            tmp_term = d_axion_dt[self.normal_s] * self.B_4[i][self.normal_s] + d_axion_dt[s_shift_ip] * self.B_4[i][s_shift_ip]
            tmp_term *= self.alpha/self.v / 2
            term2.append(tmp_term)

        #---------------------------------------
        K = []
        for i in range(3):
            tmp_term = 0
            for j in range(3):
                s_shift_jp = self.adjust_slices(j,1)
                s_shift_jm = self.adjust_slices(j,-1)
                for k in range(3):
                    tmp_term += self.epsilon(i,j,k) * (self.axion_old[s_shift_jp]-self.axion_old[self.normal_s])/self.dx[0] * self.E_2[k][s_shift_jp]
                    tmp_term += self.epsilon(i,j,k) * (self.axion_old[self.normal_s]-self.axion_old[s_shift_jm])/self.dx[0] * self.E_2[k][s_shift_jm]
            tmp_term *= self.alpha/self.v / 2 

            tmp_term_large = np.zeros(self.axion.shape)
            tmp_term_large[self.normal_s] += tmp_term
            self.decomp.share_halos(self.queue, tmp_term_large)
            
            K.append(tmp_term_large)
        
        term3 = []
        for i in range(3):
            s_shift_ip = self.adjust_slices(i, 1)
            tmp_term = (K[i][self.normal_s] + K[i][s_shift_ip]) / 2
            term3.append(tmp_term)
        
        #---------------------------------------
        self.B_old = self.B.copy()
        self.E_old = self.E.copy()

        self.B_4_old = self.B_4.copy()
        self.E_2_old = self.E_2.copy()
        self.A_2_old = self.A_2.copy()
        
        
        if self.step_count > 1:
            for i in range(3):
                self.A_dot[i][self.normal_s] += self.dt * self.a_old**2 * (-term1[i] + term2[i] - term3[i])
                self.decomp.share_halos(self.queue, self.A_dot[i])

        for i in range(3):
            self.A[i] += self.dt * self.A_dot[i]
        
        self.E = self.A_dot / self.a**2
        for i in range(3):
            self.B[i] *= 0
            for j in range(3):
                s_shift_jp = self.adjust_slices(j,1)
                s_shift_jm = self.adjust_slices(j,-1)
                for k in range(3):
                    self.B[i][self.normal_s] += 1/self.a**2 * self.epsilon(i,j,k) * (self.A[k][s_shift_jp]-self.A[k][self.normal_s])/self.dx[0]
            self.decomp.share_halos(self.queue, self.B[i])

        #---------------------------------------
        self.B_4, self.E_2, self.A_2 = [], [], []
        for i in range(3):
            all_index = [0,1,2]
            all_index.remove(i)
            j, k = min(all_index), max(all_index)
            s_shift_jm = self.adjust_slices(j, -1)
            s_shift_km = self.adjust_slices(k, -1)
            s_shift_jm_km = self.adjust_slices(j,-1, self.adjust_slices(k, -1))

            tmp_B_4 = 1/4 * (self.B[i][self.normal_s] + self.B[i][s_shift_jm] + 
                             self.B[i][s_shift_km] + self.B[i][s_shift_jm_km])

            tmp_B_4_large = np.zeros(self.B[i].shape)
            tmp_B_4_large[self.normal_s] = tmp_B_4
            self.decomp.share_halos(self.queue, tmp_B_4_large)
            self.B_4.append(tmp_B_4_large)

            s_shift_im = self.adjust_slices(i, -1)

            tmp_E_2 = 1/2 * (self.E[i][self.normal_s] + self.E[i][s_shift_im])
            tmp_E_2_large = np.zeros(self.E[i].shape)
            tmp_E_2_large[self.normal_s] = tmp_E_2
            self.decomp.share_halos(self.queue, tmp_E_2_large)
            self.E_2.append(tmp_E_2_large)

            tmp_A_2 = 1/2 * (self.A[i][self.normal_s] + self.A[i][s_shift_im])
            tmp_A_2_large = np.zeros(self.A[i].shape)
            tmp_A_2_large[self.normal_s] = tmp_A_2
            self.decomp.share_halos(self.queue, tmp_A_2_large)
            self.A_2.append(tmp_A_2_large)

        
    #==================================================
    def mu_evolve(self, a_half_m, a_half_p, m):
        #---------------------------------------
        term1 = 0
        for i in range(3):
            s_shift_ip, s_shift_im = self.adjust_slices(i,1), self.adjust_slices(i,-1)
            term1 += (self.f[s_shift_ip] + self.f[s_shift_im] - 2*self.f[self.normal_s]) / self.dx[0]**2

        #---------------------------------------
        if self.step_count > 1:
            self.F_term_old = self.F_term.copy()

        self.F_term = 0
        for i in range(3):
            self.F_term += 1/2 * self.E_2[i][self.normal_s] * (self.B_4[i][self.normal_s] + self.B_4_old[i][self.normal_s])

        if self.step_count == 1:
            self.F_term_old = self.F_term.copy()
        
        term2 = self.F_term.copy() * self.alpha * self.wstar**4

        #---------------------------------------
        term3 = m**2 * self.v**2 / self.NDW * np.sin(self.NDW * self.f[self.normal_s])

        #---------------------------------------
        term1 *= self.a**2
        term2 *= self.a**4 / (self.wstar**2*self.fstar**2)
        term3 *= self.a**4 / (self.wstar**2*self.fstar**2)

        self.dfdt_old = self.dfdt.copy()
        if self.step_count > 1:
            self.dfdt[self.normal_s] = self.dfdt[self.normal_s] * (a_half_m/a_half_p)**2 + self.dt/a_half_p**2 * (term1 - term2 - term3)
            self.decomp.share_halos(self.queue, self.dfdt)

        #---------------------------------------
        self.gauge_coupling = self.F_term.copy()
        
    #==================================================
    def alpha_evolve(self, step_count):
        self.axion_old = self.axion.copy()
        self.f_old = self.f.copy()

        if step_count > 1:
            self.f[self.normal_s] += self.dt * self.dfdt[self.normal_s]
            self.decomp.share_halos(self.queue, self.f)
        self.axion = self.f * self.v

    #==================================================
    def Gauss_constraint(self):
        test_1, test_2 = 0, 0
        for i in range(3):
            s_shift_ip = self.adjust_slices(i, 1)
            s_shift_im = self.adjust_slices(i, -1)

            partial_im_axion = (self.axion[self.normal_s] - self.axion[s_shift_im]) / self.dx[0]
            partial_ip_axion = (self.axion[s_shift_ip] - self.axion[self.normal_s]) / self.dx[0]

            test_1 += (self.A_dot[i][self.normal_s] - self.A_dot[i][s_shift_im]) / self.dx[0]
            
            for j in range(3):
                s_shift_jp = self.adjust_slices(j, 1)
                s_shift_jm = self.adjust_slices(j, -1)

                for k in range(3):
                    if self.epsilon(i,j,k) == 0:
                        continue

                    partial_jm_A_old = (self.A_2_old[k][self.normal_s] - self.A_2_old[k][s_shift_jm]) / self.dx[0]
                    partial_jp_A_old = (self.A_2_old[k][s_shift_jp] - self.A_2_old[k][self.normal_s]) / self.dx[0]

                    partial_jm_A_old_large = np.zeros(self.axion.shape)
                    partial_jm_A_old_large[self.normal_s] += partial_jm_A_old
                    self.decomp.share_halos(self.queue, partial_jm_A_old_large)
                    partial_jp_A_old_large = np.zeros(self.axion.shape)
                    partial_jp_A_old_large[self.normal_s] += partial_jp_A_old
                    self.decomp.share_halos(self.queue, partial_jp_A_old_large)

                    
                    test_2 += 1/4 * self.epsilon(i,j,k) * partial_im_axion * (partial_jp_A_old_large[s_shift_im] + partial_jm_A_old_large[s_shift_im])
                    test_2 += 1/4 * self.epsilon(i,j,k) * partial_ip_axion * (partial_jp_A_old_large[s_shift_ip] + partial_jm_A_old_large[s_shift_ip])

        test_2 *= self.alpha/self.v
        
        self.Gauss = np.abs(test_1 - test_2)
        self.Gauss_amp = np.abs(test_1) + np.abs(test_2)

        self.test_1 = np.abs(test_1)
        self.test_2 = np.abs(test_2)


    #============================
    def gw_terms(self):
        #---------------------------------------
        self.F = np.zeros((6,)+self.rank_shape)
        for i in range(1,4):
            for j in range(i,4):
                index = tensor_index(i, j)
                s_shift_jp = self.adjust_slices(j-1,1)
                s_shift_ip = self.adjust_slices(i-1,1)
                Fij = (self.A[j-1][s_shift_ip] - self.A[j-1][self.normal_s])/self.dx[0] - (self.A[i-1][s_shift_jp] - self.A[i-1][self.normal_s])/self.dx[0]
                self.F[index] = Fij
        
        #---------------------------------------
        self.gauge_gw = np.zeros((6,)+self.rank_shape)
        for i in range(1,4):
            for j in range(i,4):
                index = tensor_index(i, j)
                self.gauge_gw[index] -= self.E[i-1][self.normal_s] * self.E[j-1][self.normal_s] * self.a**2
                for k in range(1,4):
                    index_11, index_12 = tensor_index(i, k), tensor_index(k, i)
                    index_21, index_22 = tensor_index(k, j), tensor_index(j, k)

                    F1 = self.F[index_11] if k>=i else -self.F[index_12]
                    F2 = self.F[index_21] if j>=k else -self.F[index_22]
                    self.gauge_gw[index] -= 1/self.a**2 * F1 * F2
        
        #---------------------------------------
        self.scalar_gw = np.zeros((6,)+self.rank_shape)
        for i in range(1,4):
            for j in range(i,4):
                index = tensor_index(i, j)
                s_shift_ip = self.adjust_slices(i-1,1)
                s_shift_jp = self.adjust_slices(j-1,1)
                
                dphi_i = (self.f[s_shift_ip] - self.f[self.normal_s]) / self.dx[0]
                dphi_j = (self.f[s_shift_jp] - self.f[self.normal_s]) / self.dx[0]
                self.scalar_gw[index] += dphi_i * dphi_j

        #---------------------------------------
        self.gauge_gw *= self.wstar**2
        self.scalar_gw *= self.fstar**2

        self.gauge_gw_bar = self.decomp.allreduce(self.gauge_gw)
        self.gauge_gw_bar = np.sum(self.gauge_gw_bar) / self.grid_size
        self.scalar_gw_bar = self.decomp.allreduce(self.scalar_gw)
        self.scalar_gw_bar = np.sum(self.scalar_gw_bar) / self.grid_size

        self.gauge_gw = cla.to_device(self.queue, self.gauge_gw)
        self.scalar_gw = cla.to_device(self.queue, self.scalar_gw)


    #============================
    def energy_calculate(self, potential, Hubble, m):
        #---------------------------------------
        rho_grad_old = 0
        for d in range(3):
            s_shift_dp = self.adjust_slices(d,1)
            rho_grad_old += (self.f_old[s_shift_dp] - self.f_old[self.normal_s])**2
        rho_grad_old *= 1/2 * 1/self.dx[0]**2 * self.wstar**2 * self.fstar**2 / self.a_old**2

        rho_grad = 0
        for d in range(3):
            s_shift_dp = self.adjust_slices(d,1)
            rho_grad += (self.f[s_shift_dp] - self.f[self.normal_s])**2
        rho_grad *= 1/2 * 1/self.dx[0]**2 * self.wstar**2 * self.fstar**2 / self.a**2
        

        rho_kine_old = self.dfdt_old[self.normal_s]**2
        rho_kine_old *= 1/2 * self.wstar**2 * self.fstar**2 / self.a_old**2

        rho_kine = self.dfdt[self.normal_s]**2
        rho_kine *= 1/2 * self.wstar**2 * self.fstar**2 / self.a**2

        
        kinetic_scalar_old_all = self.decomp.allreduce(rho_kine_old)
        gradient_scalar_old_all = self.decomp.allreduce(rho_grad_old)
        self.kinetic_scalar_bar_old = np.sum(kinetic_scalar_old_all) / self.grid_size
        self.gradient_scalar_bar_old = np.sum(gradient_scalar_old_all) / self.grid_size

        kinetic_scalar_all = self.decomp.allreduce(rho_kine)
        gradient_scalar_all = self.decomp.allreduce(rho_grad)
        self.kinetic_scalar_bar = np.sum(kinetic_scalar_all) / self.grid_size
        self.gradient_scalar_bar = np.sum(gradient_scalar_all) / self.grid_size


        self.energy_potential = potential(self.f, m)[self.normal_s]
        energy_potential_all = self.decomp.allreduce(self.energy_potential)
        self.energy_potential_bar = np.sum(energy_potential_all) / self.grid_size
        
        #------------------------------------
        electric_gauge, magnetic_gauge = 0, 0
        for i in range(3):
            electric_gauge += (self.E[i][self.normal_s])**2
            magnetic_gauge += (self.B[i][self.normal_s])**2
        electric_gauge /= 2
        magnetic_gauge /= 2

        electric_gauge *= self.wstar**4
        magnetic_gauge *= self.wstar**4

        self.energy_gauge = electric_gauge + magnetic_gauge

        electric_gauge_all = self.decomp.allreduce(electric_gauge)
        magnetic_gauge_all = self.decomp.allreduce(magnetic_gauge)
        self.electric_gauge_bar = np.sum(electric_gauge_all) / self.grid_size
        self.magnetic_gauge_bar = np.sum(magnetic_gauge_all) / self.grid_size


    #============================
    def energy_polarization(self, fft, m, B0=None, a0=None):
        tmp_a = self.a if a0==None else a0
        
        N = self.grid_shape[0]
        kshape = fft.shape(True)
        cdtype = fft.cdtype

        sub_k = list(x.get() for x in fft.sub_k.values())
        kvecs = np.meshgrid(*sub_k, indexing="ij", sparse=False)
        kmags = np.sqrt(sum((dki * ki)**2 for dki, ki in zip(self.dk, kvecs)))
        
        if self.decomp.nranks > 1:
            from mpi4py import MPI
            max_k = self.decomp.allreduce(np.max(kmags), MPI.MAX)
        else:
            max_k = np.max(kmags)
        num_bins = int(max_k / min(self.dk) + .5) + 1
        bins = np.arange(-.5, num_bins + .5) * min(self.dk)
        k_bins = np.array([i*min(self.dk) for i in range(num_bins)])
        k_bins[0] += 0.0001 * self.dk[0]

        kmags_flat = kmags.flatten()
        bin_indices = np.digitize(kmags_flat, bins) - 1
        bin_num = np.bincount(bin_indices, minlength=num_bins)


        if B0 is None:
            period, center = 2 * np.pi / self.NDW, np.pi / self.NDW
            mask = np.abs(np.mod(self.f, period) - center) / center
            
            E_axion = self.dfdt.copy()
            E_axion *= mask
            E_axion = cla.to_device(self.queue, E_axion)

            E_axion_k = cla.empty(self.queue, kshape, cdtype, allocator=None)
            fft.dft(E_axion, E_axion_k)
        
            tmp_E_axion_k = E_axion_k.get()
            scalar_axion = tmp_E_axion_k * tmp_E_axion_k.conj() * self.fstar**2 * self.wstar**2 / tmp_a**2
            scalar_axion = np.real(scalar_axion)
            scalar_axion_flat = scalar_axion.flatten()

            I_scalar_axion = np.bincount(bin_indices, weights=scalar_axion_flat, minlength=num_bins)
            square_mean_scalar_axion =  np.divide(I_scalar_axion, bin_num, out=np.zeros_like(I_scalar_axion), where=bin_num!=0)

            I_local = np.bincount(bin_indices, weights=scalar_axion_flat, minlength=num_bins)
            n_local = np.bincount(bin_indices, minlength=num_bins)

            I_global = self.decomp.allreduce(I_local)
            n_global = self.decomp.allreduce(n_local)
            
            square_mean_scalar_axion = np.divide(I_global, n_global, out=np.zeros_like(I_global), where=n_global!=0)
            drhodk = k_bins**2 * square_mean_scalar_axion * 1/(2*np.pi**2) * (self.dx[0]/N)**3

            self.energy_axion_spectrum = drhodk



        tmp_B = self.B.copy() if B0 is None else B0.copy()
        tmp_B = cla.to_device(self.queue, tmp_B)

        B_k = cla.empty(self.queue, (3,)+kshape, cdtype, allocator=None)
        for d in range(3):
            fft.dft(tmp_B[d], B_k[d])

        tmp_B_k = B_k.get()
        B_energy = tmp_B_k[0]*tmp_B_k[0].conj() + tmp_B_k[1]*tmp_B_k[1].conj() + tmp_B_k[2]*tmp_B_k[2].conj()
        B_energy *= self.wstar**4 / 2
        B_energy = np.real(B_energy)
        B_energy_flat = B_energy.flatten()

        I_local = np.bincount(bin_indices, weights=B_energy_flat, minlength=num_bins)
        n_local = np.bincount(bin_indices, minlength=num_bins)

        I_global = self.decomp.allreduce(I_local)
        n_global = self.decomp.allreduce(n_local)
        
        square_mean_B_energy = np.divide(I_global, n_global, out=np.zeros_like(I_global), where=n_global!=0)

        I_B_energy = np.bincount(bin_indices, weights=B_energy_flat, minlength=num_bins)
        square_mean_B_energy =  np.divide(I_B_energy, bin_num, out=np.zeros_like(I_B_energy), where=bin_num!=0)

        drho_Bdk = k_bins**2 * square_mean_B_energy * 1/(2*np.pi**2) * (self.dx[0]/N)**3

        self.energy_B_spectrum = drho_Bdk
        

    #============================
    def helicity_calculation(self, fft):
        # ---- k 几何 ----
        sub_k = [x.get() for x in fft.sub_k.values()]
        kidx  = np.array(np.meshgrid(*sub_k, indexing="ij", sparse=False))
        kvecs = kidx * self.dk[0]
        kmag2 = np.sum(kvecs**2, axis=0)
        kmag  = np.sqrt(kmag2)
        nz    = kmag > 0

        # ---- FFT(A) ----
        Ak = np.zeros_like(kvecs, dtype=np.complex128)
        for i in range(3):
            fft.dft(self.A[i], Ak[i])

        Bk = np.zeros_like(kvecs, dtype=np.complex128)
        for i in range(3):
            fft.dft(self.B[i], Bk[i])

        
        cell = self.dx[0]**3
        self.H_x = (self.A[0]*self.B[0] + self.A[1]*self.B[1] + self.A[2]*self.B[2]) * cell * self.a**2
        self.H_x = np.sum(self.decomp.allreduce(self.H_x[self.normal_s]))

        self.CS = (self.E[0]*self.B[0] + self.E[1]*self.B[1] + self.E[2]*self.B[2]) * cell * self.a**3
        self.CS = np.sum(self.decomp.allreduce(self.CS[self.normal_s]))

        tmp_kvecs  = np.array(np.meshgrid(*sub_k, indexing="ij", sparse=False))
        counts = 2. * np.ones_like(kmag)
        counts[tmp_kvecs[2] == 0] = 1.
        counts[tmp_kvecs[2] == (self.grid_shape[-1]//2)] = 1.

        self.H_k = np.real(Ak[0]*np.conj(Bk[0]) + Ak[1]*np.conj(Bk[1]) + Ak[2]*np.conj(Bk[2])) * cell * self.a**2 / self.grid_size
        self.H_k *= counts
        self.H_k = self.decomp.allreduce(np.sum(self.H_k))

        
        khat  = np.zeros_like(kvecs, dtype=np.complex128)
        for a in range(3):
            khat[a][nz] = kvecs[a][nz] / kmag[nz]

        # ---- 单模量 ----
        e_k = 0.5*(np.abs(Bk[0])**2 + np.abs(Bk[1])**2 + np.abs(Bk[2])**2) * self.a**4
        Cx = Bk[1]*np.conj(Bk[2]) - Bk[2]*np.conj(Bk[1])
        Cy = Bk[2]*np.conj(Bk[0]) - Bk[0]*np.conj(Bk[2])
        Cz = Bk[0]*np.conj(Bk[1]) - Bk[1]*np.conj(Bk[0])
        h_k = (1j*(khat[0]*Cx + khat[1]*Cy + khat[2]*Cz)).real
        h_k *= self.a**4 / (kmag+10**(-10))

        
        if self.decomp.nranks > 1:
            from mpi4py import MPI
            max_k = self.decomp.allreduce(np.max(kmag), MPI.MAX)
        else:
            max_k = np.max(kmag)
        nbins = int(max_k / self.dk[0]  + .5) + 1

        # ---- 分箱（用“加权计数”）----
        mask = kmag > 0
        nb = nbins
        edges   = np.linspace(0.0, max_k+1e-15, nb+1)
        centers = 0.5*(edges[:-1]+edges[1:])
        idx = np.clip(np.digitize(kmag[mask], edges)-1, 0, nb-1)

        counts_flat = counts[mask]
        e_k_flat = e_k[mask]
        h_k_flat = h_k[mask]

        W_shell   = np.bincount(idx, weights=counts_flat, minlength=nb).astype(float)
        sumE_w    = np.bincount(idx, weights=counts_flat*e_k_flat, minlength=nb).astype(float)
        sumH_w    = np.bincount(idx, weights=counts_flat*h_k_flat, minlength=nb).astype(float)
        denom_w   = np.bincount(idx, weights=counts_flat*(2.0/(kmag[mask]+1e-300))*e_k_flat, minlength=nb).astype(float)

        sumE_w = self.decomp.allreduce(sumE_w)
        sumH_w = self.decomp.allreduce(sumH_w)
        W_shell = self.decomp.allreduce(W_shell)
        denom_w = self.decomp.allreduce(denom_w)

        
        self.P_B   = sumE_w / (W_shell+10**(-10))
        self.P_H   = 0.5 * (sumH_w / (W_shell+10**(-10)))
        self.f_h = sumH_w / (denom_w+10**(-10))    

        # ---- 用“计数”式重建 H（离散一致性）----
        self.H_from_PH = (self.dx[0]**3 / self.grid_size) * np.sum(sumH_w) 

        # ==== 全局相对螺旋度（集合） ====
        self.f_total = np.sum(sumH_w) / (np.sum(denom_w) + 1e-10)