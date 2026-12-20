!< ELISHA OpenACC + cuFFT device test against AMOS external 3-D elliptic oracles and host parity.
program elisha_test_amos_device_mpi
!< Runs `run_elisha_vv_amos` directly on the OpenACC + cuFFT device backends (`elisha_spectral_solver_cufft_object`
!< and `elisha_hierarchical_solver_oac_object`) in `tests-nvf-oac`, plus a head-to-head device-vs-host potential and
!< energy parity check across periodic wide-D(G) (`dg_order = 6`), 2:1 AMR inhomogeneous mixed BCs, and isolated
!< 2:1 AMR James free-space solves using AMOS sources.
#ifndef ELISHA_NO_MPI
use mpi
#endif
use, intrinsic :: iso_fortran_env, only : output_unit
use, intrinsic :: ieee_exceptions, only : ieee_overflow, ieee_divide_by_zero, ieee_invalid, &
                                          ieee_flag_type, ieee_get_halting_mode, ieee_set_halting_mode
use amos, only : I4P, I8P, R_P, AMOS_PI, amos_params_t, amos_default_params, amos_mms_ns_periodic_primitive
use elisha, only : ELISHA_OK, ELISHA_PATH_AUTO, elisha_comm_object, elisha_mesh_object, elisha_solver_object
use elisha_device, only : elisha_spectral_solver_cufft_object, elisha_hierarchical_solver_oac_object
use elisha_vv_amos_mod, only : run_elisha_vv_amos, select_amos_gpu_device
implicit none

type(ieee_flag_type), parameter             :: USUAL_FLAGS(3) = [ieee_overflow, ieee_divide_by_zero, ieee_invalid]
integer(I4P),         parameter             :: NB_CELL = 8_I4P, NGC = 6_I4P
integer(I4P),         parameter             :: NIJK8(3) = [NB_CELL, NB_CELL, NB_CELL]
integer(I4P),         parameter             :: NBLK2(3) = [2_I4P, 2_I4P, 2_I4P]
logical,              parameter             :: ALL_PER(3) = [.true., .true., .true.]
logical,              parameter             :: NO_NULL(3) = [.false., .false., .false.]
type(elisha_comm_object)                    :: c
type(elisha_mesh_object)                    :: mesh
type(elisha_solver_object)                  :: s_host, s_dev
type(elisha_spectral_solver_cufft_object)   :: fft_mold
type(elisha_hierarchical_solver_oac_object) :: mg_mold
type(amos_params_t)                         :: par
logical                                     :: halting(3), dev_ok
integer(I4P)                                :: stat, n_checks, n_failed, nb, gb, lo, hi, b, i, j, k, idx
integer(I4P), allocatable                   :: my_c(:, :)
real(R_P),    allocatable                   :: buf(:), phi_h(:, :, :, :), phi_d(:, :, :, :)
real(R_P)                                   :: emin(3), dx0(3), xyz(3), rho, u_v, v_v, w_v, p_v, tmp_v
real(R_P)                                   :: eh, ed, cmp(2), rel_phi, rel_e, t0
integer                                     :: ierr, world
character(:), allocatable                   :: msg

#ifndef ELISHA_NO_MPI
call ieee_get_halting_mode(USUAL_FLAGS, halting)
call ieee_set_halting_mode(USUAL_FLAGS, .false.)
call MPI_INIT(ierr)
call ieee_set_halting_mode(USUAL_FLAGS, halting)
world = MPI_COMM_WORLD
#else
halting = .false. ; ierr = 0 ; world = 0
#endif

call c%init(world, stat, msg)
if (stat /= ELISHA_OK) error stop 'elisha_test_amos_device_mpi: comm init failed'
call select_amos_gpu_device(c, dev_ok)
if (.not. dev_ok) error stop 1

t0 = c%wtime()
call run_elisha_vv_amos(c=c, use_device=.true., vv_dir='', n_checks=n_checks, n_failed=n_failed)

! Direct device-vs-host parity on 3-D wide-D(G) (dg_order = 6) AMOS periodic self-gravity
par = amos_default_params()
par%lx = 1.0_R_P ; par%ly = 1.5_R_P ; par%lz = 2.0_R_P ; par%amp = 0.18_R_P
emin = [0.0_R_P, 0.0_R_P, 0.0_R_P]
dx0  = [par%lx, par%ly, par%lz] / 16.0_R_P
lo = int((int(c%rank, I8P) * 8_I8P) / int(c%nranks, I8P), I4P)
hi = int((int(c%rank + 1, I8P) * 8_I8P) / int(c%nranks, I8P), I4P)
nb = max(0_I4P, hi - lo)
allocate(my_c(4, nb))
do gb = lo, hi - 1_I4P
   my_c(:, gb - lo + 1_I4P) = [mod(gb, 2_I4P), mod(gb / 2_I4P, 2_I4P), gb / 4_I4P, 0_I4P]
enddo
call mesh%init(NIJK8, NGC, NBLK2, dx0, emin, ALL_PER, NO_NULL, my_c, stat, msg)
call s_host%setup(mesh=mesh, comm=c, stat=stat, errmsg=msg, path=ELISHA_PATH_AUTO, dg_order=6_I4P)
call s_dev%setup(mesh=mesh, comm=c, stat=stat, errmsg=msg, path=ELISHA_PATH_AUTO, dg_order=6_I4P, &
                 spectral_mold=fft_mold, hierarchical_mold=mg_mold)
allocate(buf(max(1_I4P, nb * NB_CELL**3)))
allocate(phi_h(1 - NGC:NB_CELL + NGC, 1 - NGC:NB_CELL + NGC, 1 - NGC:NB_CELL + NGC, max(1_I4P, nb)))
allocate(phi_d, mold=phi_h)
buf = 0.0_R_P ; phi_h = 0.0_R_P ; phi_d = 0.0_R_P
idx = 0_I4P
do b = 1_I4P, nb
   do k = 1_I4P, NB_CELL
      do j = 1_I4P, NB_CELL
         do i = 1_I4P, NB_CELL
            xyz(1) = (real(my_c(1, b) * NB_CELL + i, R_P) - 0.5_R_P) * dx0(1)
            xyz(2) = (real(my_c(2, b) * NB_CELL + j, R_P) - 0.5_R_P) * dx0(2)
            xyz(3) = (real(my_c(3, b) * NB_CELL + k, R_P) - 0.5_R_P) * dx0(3)
            call amos_mms_ns_periodic_primitive(xyz(1), xyz(2), xyz(3), 0.15_R_P, par, rho, u_v, v_v, w_v, p_v, tmp_v)
            idx = idx + 1_I4P ; buf(idx) = rho
         enddo
      enddo
   enddo
enddo
call s_host%solve_packed(mesh=mesh, buf=buf, factor=4.0_R_P * AMOS_PI, phi=phi_h, stat=stat, errmsg=msg, energy=eh)
call s_dev%solve_packed(mesh=mesh, buf=buf, factor=4.0_R_P * AMOS_PI, phi=phi_d, stat=stat, errmsg=msg, energy=ed)
cmp = 0.0_R_P
if (nb > 0_I4P) then
   cmp(1) = maxval(abs(phi_d(:, :, :, 1:nb) - phi_h(:, :, :, 1:nb)))
   cmp(2) = maxval(abs(phi_h(:, :, :, 1:nb)))
endif
call c%max_real8(cmp, stat)
rel_phi = cmp(1) / max(tiny(1.0_R_P), cmp(2))
rel_e   = abs(ed - eh) / max(tiny(1.0_R_P), abs(eh))
n_checks = n_checks + 1_I4P
if (rel_phi > 1.0e-13_R_P .or. rel_e > 1.0e-13_R_P) n_failed = n_failed + 1_I4P

call s_host%destroy
call s_dev%destroy
call mesh%destroy

if (c%rank == 0) then
   if (n_failed == 0_I4P) then
      write(output_unit, '(A,I0,A,ES9.2,A,ES9.2,A,F7.2,A)') &
         'elisha_test_amos_device_mpi: PASSED (', n_checks, ' checks, |dev-host| phi=', rel_phi, &
         ', energy=', rel_e, ', ', c%wtime() - t0, ' s)'
   else
      write(output_unit, '(A,I0,A)') 'elisha_test_amos_device_mpi: FAILED (', n_failed, ' failures)'
   endif
endif

call c%destroy(stat)
#ifndef ELISHA_NO_MPI
call MPI_FINALIZE(ierr)
#endif
if (n_failed /= 0_I4P) error stop 1
endprogram elisha_test_amos_device_mpi
