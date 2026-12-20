!< ELISHA external-oracle V&V suite: 3-D spectral, wide-D(G), 2:1 AMR, and free-space verification against AMOS & GIDEON.
module elisha_vv_amos_mod
!< External-oracle Verification & Uncertainty Quantification routines exercising ELISHA's public facade
!< (`elisha_solver_object`), spectral solver (`elisha_spectral_solver_object`), and 2:1-balanced octree AMR
!< hierarchical solver (`elisha_hierarchical_solver_object`) against AMOS analytical/manufactured 3-D solutions
!< and GIDEON spatial operators across CPU (MPI + serial) and GPU (cuFFT + OpenACC) backends.
#ifndef ELISHA_NO_MPI
use mpi
#endif
#ifdef _CUFFT
use openacc
use elisha_device, only : elisha_spectral_solver_cufft_object, elisha_hierarchical_solver_oac_object
#endif
use, intrinsic :: iso_fortran_env, only : output_unit
use amos, only : I4P, I8P, R_P, AMOS_PI, AMOS_SQRT2, AMOS_CAVITY_COIL_COMPACT_C5, &
                 amos_params_t, amos_default_params, amos_mms_ns_periodic_primitive, &
                 amos_mms_mhd_gravity_potential, amos_em_frame_3d, amos_em_pec_cavity_coil_abj, &
                 amos_levelset_ellipsoid
use elisha, only : ELISHA_OK, ELISHA_BC_PERIODIC, ELISHA_BC_DIRICHLET, ELISHA_BC_NEUMANN, &
                   ELISHA_BC_DIRICHLET_GHOST, ELISHA_BC_FREE_GHOSTS, &
                   ELISHA_PATH_AUTO, ELISHA_PATH_SPECTRAL, ELISHA_PATH_HIERARCHICAL, &
                   elisha_status_name, elisha_comm_object, elisha_mesh_object, &
                   elisha_spectral_solver_object, elisha_hierarchical_solver_object, &
                   elisha_solver_object, elisha_diagnostics_object
use gideon_operators_3d, only : gideon_fd_gradient_c2, gideon_fd_gradient_c4, &
                                gideon_fd_gradient_c6, gideon_fd_gradient_c8, &
                                gideon_fd_divergence_c2, gideon_fd_divergence_c4, &
                                gideon_fd_divergence_c6, gideon_fd_divergence_c8, &
                                gideon_fd_curl_c2, gideon_fd_curl_c4
implicit none
private

public :: run_elisha_vv_amos
#ifdef _CUFFT
public :: select_amos_gpu_device
#endif

integer(I4P), parameter :: NB_CELL = 8_I4P
integer(I4P), parameter :: DG_ORDERS(5) = [0_I4P, 2_I4P, 4_I4P, 6_I4P, 8_I4P]
real(R_P),    parameter :: DG_MIN_P(5)  = [1.90_R_P, 1.90_R_P, 3.85_R_P, 5.75_R_P, 7.50_R_P]
integer(I4P), parameter :: COIL_ORDERS(2) = [0_I4P, 4_I4P]
real(R_P),    parameter :: COIL_MIN_P(2)  = [1.85_R_P, 3.70_R_P]
logical,      parameter :: NO_NULL(3)  = [.false., .false., .false.]
logical,      parameter :: ALL_PER(3)  = [.true., .true., .true.]
logical,      parameter :: NO_PER(3)   = [.false., .false., .false.]
integer(I4P), parameter :: NIJK8(3)    = [NB_CELL, NB_CELL, NB_CELL]
integer(I4P), parameter :: NBLK1(3)    = [1_I4P, 1_I4P, 1_I4P]

contains
#ifdef _CUFFT
   subroutine select_amos_gpu_device(c, ok)
   !< Bind each MPI rank to its node-local NVIDIA GPU for OpenACC + cuFFT runs.
   type(elisha_comm_object), intent(in)  :: c
   logical,                  intent(out) :: ok
   integer                               :: nd, dev_id
#ifndef ELISHA_NO_MPI
   integer                               :: local_comm, local_rank, ierr
#endif

   nd = acc_get_num_devices(acc_device_nvidia)
   if (nd <= 0) then
      if (c%rank == 0) write(output_unit, '(A)') '  FAIL: no NVIDIA GPU visible for --device'
      ok = .false.
      return
   endif
#ifndef ELISHA_NO_MPI
   call MPI_COMM_SPLIT_TYPE(c%comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, local_comm, ierr)
   call MPI_COMM_RANK(local_comm, local_rank, ierr)
   call MPI_COMM_FREE(local_comm, ierr)
   dev_id = mod(local_rank, nd)
#else
   dev_id = 0
#endif
   call acc_set_device_num(dev_id, acc_device_nvidia)
   call acc_init(acc_device_nvidia)
   ok = .true.
   endsubroutine select_amos_gpu_device
#endif

   subroutine setup_facade(solver, mesh, cc, use_device, stat, msg, path, isolated, bc, dg_order, &
                           tolerance, max_iterations, free_direct)
   !< Set up `elisha_solver_object` on either the host or the cuFFT/OpenACC device backends.
   type(elisha_solver_object), intent(inout) :: solver
   type(elisha_mesh_object),   intent(inout) :: mesh
   type(elisha_comm_object),   intent(in)    :: cc
   logical,                    intent(in)    :: use_device
   integer(I4P),               intent(out)   :: stat
   character(:), allocatable,  intent(out)   :: msg
   integer(I4P), optional,     intent(in)    :: path
   logical,      optional,     intent(in)    :: isolated
   integer(I4P), optional,     intent(in)    :: bc(2, 3)
   integer(I4P), optional,     intent(in)    :: dg_order
   real(R_P),    optional,     intent(in)    :: tolerance
   integer(I4P), optional,     intent(in)    :: max_iterations
   logical,      optional,     intent(in)    :: free_direct
#ifdef _CUFFT
   type(elisha_spectral_solver_cufft_object)   :: fft_mold
   type(elisha_hierarchical_solver_oac_object) :: mg_mold
#endif

   if (use_device) then
#ifdef _CUFFT
      call solver%setup(mesh=mesh, comm=cc, stat=stat, errmsg=msg, path=path, isolated=isolated, bc=bc, &
                        dg_order=dg_order, tolerance=tolerance, max_iterations=max_iterations, &
                        spectral_mold=fft_mold, hierarchical_mold=mg_mold, free_direct=free_direct)
#else
      stat = -1_I4P
      msg = 'built without _CUFFT'
#endif
   else
      call solver%setup(mesh=mesh, comm=cc, stat=stat, errmsg=msg, path=path, isolated=isolated, bc=bc, &
                        dg_order=dg_order, tolerance=tolerance, max_iterations=max_iterations, &
                        free_direct=free_direct)
   endif
   endsubroutine setup_facade

   subroutine run_elisha_vv_amos(c, use_device, vv_dir, n_checks, n_failed)
   !< Run all five AMOS external-oracle elliptic V&V campaigns (`AM1a`, `AM1b`, `AM2a`, `AM2b`, `AM2c`).
   type(elisha_comm_object), intent(in)  :: c
   logical,                  intent(in)  :: use_device
   character(*),             intent(in)  :: vv_dir
   integer(I4P),             intent(out) :: n_checks
   integer(I4P),             intent(out) :: n_failed

   n_checks = 0_I4P
   n_failed = 0_I4P

   call run_am1a_periodic_dg(c=c, use_device=use_device, vv_dir=vv_dir, n_checks=n_checks, n_failed=n_failed)
   call run_am1b_pec_coil(c=c, use_device=use_device, vv_dir=vv_dir, n_checks=n_checks, n_failed=n_failed)
   call run_am2a_amr_inhomogeneous(c=c, use_device=use_device, vv_dir=vv_dir, n_checks=n_checks, n_failed=n_failed)
   call run_am2b_isolated_gaussian(c=c, use_device=use_device, vv_dir=vv_dir, n_checks=n_checks, n_failed=n_failed)
   call run_am2c_roache_gci(c=c, use_device=use_device, vv_dir=vv_dir, n_checks=n_checks, n_failed=n_failed)
   endsubroutine run_elisha_vv_amos

   subroutine record_check(c, label, passed, detail, n_checks, n_failed)
   !< Record and print one check outcome on rank 0.
   type(elisha_comm_object), intent(in)    :: c
   character(*),             intent(in)    :: label
   logical,                  intent(in)    :: passed
   character(*),             intent(in)    :: detail
   integer(I4P),             intent(inout) :: n_checks
   integer(I4P),             intent(inout) :: n_failed

   n_checks = n_checks + 1_I4P
   if (.not. passed) n_failed = n_failed + 1_I4P
   if (c%rank == 0) then
      if (passed) then
         write(output_unit, '(A)') '  [PASS] ' // trim(label) // ' (' // trim(detail) // ')'
      else
         write(output_unit, '(A)') '  [FAIL] ' // trim(label) // ' (' // trim(detail) // ')'
      endif
   endif
   endsubroutine record_check

   subroutine uniform_lattice_blocks(nbl, level, rank, nranks, all_c, my_c)
   !< Build all blocks of a uniform `[nbl(1), nbl(2), nbl(3)]` lattice at `level` and deal contiguous chunks to ranks.
   integer(I4P),              intent(in)    :: nbl(3)
   integer(I4P),              intent(in)    :: level
   integer,                   intent(in)    :: rank
   integer,                   intent(in)    :: nranks
   integer(I4P), allocatable, intent(inout) :: all_c(:, :)
   integer(I4P), allocatable, intent(inout) :: my_c(:, :)
   integer(I4P)                             :: ntot, gb, lo, hi

   ntot = nbl(1) * nbl(2) * nbl(3)
   if (allocated(all_c)) deallocate(all_c)
   if (allocated(my_c)) deallocate(my_c)
   allocate(all_c(4, ntot))
   do gb = 0_I4P, ntot - 1_I4P
      all_c(:, gb + 1_I4P) = [mod(gb, nbl(1)), mod(gb / nbl(1), nbl(2)), gb / (nbl(1) * nbl(2)), level]
   enddo
   lo = int((int(rank, I8P) * int(ntot, I8P)) / int(nranks, I8P), I4P)
   hi = int((int(rank + 1, I8P) * int(ntot, I8P)) / int(nranks, I8P), I4P)
   allocate(my_c(4, max(0_I4P, hi - lo)))
   if (hi > lo) my_c = all_c(:, lo + 1_I4P:hi)
   endsubroutine uniform_lattice_blocks

   subroutine amr_octree_blocks(base_level, refine_mode, emin, lb, rank, nranks, nleaf, my_c)
   !< Build a 2:1-balanced octree at `base_level` with interior/corner blocks refined to `base_level + 1`.
   integer(I4P),              intent(in)    :: base_level
   integer(I4P),              intent(in)    :: refine_mode !< 1: central box [1/4, 3/4]^3; 2: low corner [0, 1/2]^3.
   real(R_P),                 intent(in)    :: emin(3)
   real(R_P),                 intent(in)    :: lb(3)
   integer,                   intent(in)    :: rank
   integer,                   intent(in)    :: nranks
   integer(I4P),              intent(out)   :: nleaf
   integer(I4P), allocatable, intent(inout) :: my_c(:, :)
   integer(I4P), allocatable                :: leaves(:, :)
   integer(I4P)                             :: nb0, nmax, ib, jb, kb, oct, cx, cy, cz, lo, hi
   real(R_P)                                :: bdx(3), bcen(3), rel(3)
   logical                                  :: do_ref

   nb0 = 2_I4P**base_level
   bdx = lb / real(nb0, R_P)
   nmax = 8_I4P * nb0 * nb0 * nb0
   allocate(leaves(4, nmax))
   nleaf = 0_I4P
   do kb = 0_I4P, nb0 - 1_I4P
      do jb = 0_I4P, nb0 - 1_I4P
         do ib = 0_I4P, nb0 - 1_I4P
            bcen(1) = emin(1) + (real(ib, R_P) + 0.5_R_P) * bdx(1)
            bcen(2) = emin(2) + (real(jb, R_P) + 0.5_R_P) * bdx(2)
            bcen(3) = emin(3) + (real(kb, R_P) + 0.5_R_P) * bdx(3)
            rel = (bcen - emin) / lb
            if (refine_mode == 1_I4P) then
               do_ref = all(rel > 0.25_R_P .and. rel < 0.75_R_P)
            else
               do_ref = all(rel < 0.50_R_P)
            endif
            if (do_ref) then
               do oct = 0_I4P, 7_I4P
                  cx = 2_I4P * ib + ibits(oct, 0, 1)
                  cy = 2_I4P * jb + ibits(oct, 1, 1)
                  cz = 2_I4P * kb + ibits(oct, 2, 1)
                  nleaf = nleaf + 1_I4P
                  leaves(:, nleaf) = [cx, cy, cz, base_level + 1_I4P]
               enddo
            else
               nleaf = nleaf + 1_I4P
               leaves(:, nleaf) = [ib, jb, kb, base_level]
            endif
         enddo
      enddo
   enddo
   lo = int((int(rank, I8P) * int(nleaf, I8P)) / int(nranks, I8P), I4P)
   hi = int((int(rank + 1, I8P) * int(nleaf, I8P)) / int(nranks, I8P), I4P)
   if (allocated(my_c)) deallocate(my_c)
   allocate(my_c(4, max(0_I4P, hi - lo)))
   if (hi > lo) my_c = leaves(:, lo + 1_I4P:hi)
   deallocate(leaves)
   endsubroutine amr_octree_blocks

   pure function block_cell_xyz(emin, dx0, nijk, c4, i, j, k) result(xyz)
   !< Compute physical cell-centre coordinates `(x, y, z)` of cell `(i, j, k)` in block `c4 = [bx, by, bz, level]`.
   real(R_P),    intent(in) :: emin(3)
   real(R_P),    intent(in) :: dx0(3)
   integer(I4P), intent(in) :: nijk(3)
   integer(I4P), intent(in) :: c4(4)
   integer(I4P), intent(in) :: i, j, k
   real(R_P)                :: xyz(3)
   real(R_P)                :: cdx(3), bmin(3)

   cdx = dx0 / real(2_I4P**c4(4), R_P)
   bmin(1) = emin(1) + real(c4(1) * nijk(1), R_P) * cdx(1)
   bmin(2) = emin(2) + real(c4(2) * nijk(2), R_P) * cdx(2)
   bmin(3) = emin(3) + real(c4(3) * nijk(3), R_P) * cdx(3)
   xyz(1) = bmin(1) + (real(i, R_P) - 0.5_R_P) * cdx(1)
   xyz(2) = bmin(2) + (real(j, R_P) - 0.5_R_P) * cdx(2)
   xyz(3) = bmin(3) + (real(k, R_P) - 0.5_R_P) * cdx(3)
   endfunction block_cell_xyz

   pure subroutine eval_gideon_grad(order, ngc, ni, nj, nk, phi_b, cdx, i, j, k, grad)
   !< Evaluate centred FD gradient of order `2, 4, 6, 8` via GIDEON using contiguous local 1-D stencils.
   integer(I4P), intent(in)  :: order, ngc, ni, nj, nk, i, j, k
   real(R_P),    intent(in)  :: phi_b(1 - ngc:ni + ngc, 1 - ngc:nj + ngc, 1 - ngc:nk + ngc)
   real(R_P),    intent(in)  :: cdx(3)
   real(R_P),    intent(out) :: grad(3)
   real(R_P)                 :: sx1(-1:1), sy1(-1:1), sz1(-1:1)
   real(R_P)                 :: sx2(-2:2), sy2(-2:2), sz2(-2:2)
   real(R_P)                 :: sx3(-3:3), sy3(-3:3), sz3(-3:3)
   real(R_P)                 :: sx4(-4:4), sy4(-4:4), sz4(-4:4)
   integer(I4P)              :: o

   select case (order)
   case (0_I4P, 2_I4P)
      do o = -1_I4P, 1_I4P
         sx1(o) = phi_b(i + o, j, k)
         sy1(o) = phi_b(i, j + o, k)
         sz1(o) = phi_b(i, j, k + o)
      enddo
      call gideon_fd_gradient_c2(sx1, sy1, sz1, cdx, grad)
   case (4_I4P)
      do o = -2_I4P, 2_I4P
         sx2(o) = phi_b(i + o, j, k)
         sy2(o) = phi_b(i, j + o, k)
         sz2(o) = phi_b(i, j, k + o)
      enddo
      call gideon_fd_gradient_c4(sx2, sy2, sz2, cdx, grad)
   case (6_I4P)
      do o = -3_I4P, 3_I4P
         sx3(o) = phi_b(i + o, j, k)
         sy3(o) = phi_b(i, j + o, k)
         sz3(o) = phi_b(i, j, k + o)
      enddo
      call gideon_fd_gradient_c6(sx3, sy3, sz3, cdx, grad)
   case (8_I4P)
      do o = -4_I4P, 4_I4P
         sx4(o) = phi_b(i + o, j, k)
         sy4(o) = phi_b(i, j + o, k)
         sz4(o) = phi_b(i, j, k + o)
      enddo
      call gideon_fd_gradient_c8(sx4, sy4, sz4, cdx, grad)
   case default
      grad = 0.0_R_P
   endselect
   endsubroutine eval_gideon_grad

   pure subroutine eval_gideon_div(order, ng_g, ni, nj, nk, gx, gy, gz, cdx, i, j, k, div_val)
   !< Evaluate centred FD divergence of order `2, 4, 6, 8` via GIDEON using contiguous local 1-D stencils.
   integer(I4P), intent(in)  :: order, ng_g, ni, nj, nk, i, j, k
   real(R_P),    intent(in)  :: gx(1 - ng_g:ni + ng_g, 1 - ng_g:nj + ng_g, 1 - ng_g:nk + ng_g)
   real(R_P),    intent(in)  :: gy(1 - ng_g:ni + ng_g, 1 - ng_g:nj + ng_g, 1 - ng_g:nk + ng_g)
   real(R_P),    intent(in)  :: gz(1 - ng_g:ni + ng_g, 1 - ng_g:nj + ng_g, 1 - ng_g:nk + ng_g)
   real(R_P),    intent(in)  :: cdx(3)
   real(R_P),    intent(out) :: div_val
   real(R_P)                 :: sx1(-1:1), sy1(-1:1), sz1(-1:1)
   real(R_P)                 :: sx2(-2:2), sy2(-2:2), sz2(-2:2)
   real(R_P)                 :: sx3(-3:3), sy3(-3:3), sz3(-3:3)
   real(R_P)                 :: sx4(-4:4), sy4(-4:4), sz4(-4:4)
   integer(I4P)              :: o

   select case (order)
   case (2_I4P)
      do o = -1_I4P, 1_I4P
         sx1(o) = gx(i + o, j, k)
         sy1(o) = gy(i, j + o, k)
         sz1(o) = gz(i, j, k + o)
      enddo
      call gideon_fd_divergence_c2(sx1, sy1, sz1, cdx, div_val)
   case (4_I4P)
      do o = -2_I4P, 2_I4P
         sx2(o) = gx(i + o, j, k)
         sy2(o) = gy(i, j + o, k)
         sz2(o) = gz(i, j, k + o)
      enddo
      call gideon_fd_divergence_c4(sx2, sy2, sz2, cdx, div_val)
   case (6_I4P)
      do o = -3_I4P, 3_I4P
         sx3(o) = gx(i + o, j, k)
         sy3(o) = gy(i, j + o, k)
         sz3(o) = gz(i, j, k + o)
      enddo
      call gideon_fd_divergence_c6(sx3, sy3, sz3, cdx, div_val)
   case (8_I4P)
      do o = -4_I4P, 4_I4P
         sx4(o) = gx(i + o, j, k)
         sy4(o) = gy(i, j + o, k)
         sz4(o) = gz(i, j, k + o)
      enddo
      call gideon_fd_divergence_c8(sx4, sy4, sz4, cdx, div_val)
   case default
      div_val = 0.0_R_P
   endselect
   endsubroutine eval_gideon_div

   pure subroutine eval_gideon_curl(order, ngc, ni, nj, nk, ax, ay, az, cdx, i, j, k, curl_v)
   !< Evaluate centred FD curl of order `2` or `4` via GIDEON using contiguous local 1-D stencils.
   integer(I4P), intent(in)  :: order, ngc, ni, nj, nk, i, j, k
   real(R_P),    intent(in)  :: ax(1 - ngc:ni + ngc, 1 - ngc:nj + ngc, 1 - ngc:nk + ngc)
   real(R_P),    intent(in)  :: ay(1 - ngc:ni + ngc, 1 - ngc:nj + ngc, 1 - ngc:nk + ngc)
   real(R_P),    intent(in)  :: az(1 - ngc:ni + ngc, 1 - ngc:nj + ngc, 1 - ngc:nk + ngc)
   real(R_P),    intent(in)  :: cdx(3)
   real(R_P),    intent(out) :: curl_v(3)
   real(R_P)                 :: vyx1(-1:1), vzx1(-1:1), vxy1(-1:1), vzy1(-1:1), vxz1(-1:1), vyz1(-1:1)
   real(R_P)                 :: vyx2(-2:2), vzx2(-2:2), vxy2(-2:2), vzy2(-2:2), vxz2(-2:2), vyz2(-2:2)
   integer(I4P)              :: o

   if (order == 4_I4P) then
      do o = -2_I4P, 2_I4P
         vyx2(o) = ay(i + o, j, k) ; vzx2(o) = az(i + o, j, k)
         vxy2(o) = ax(i, j + o, k) ; vzy2(o) = az(i, j + o, k)
         vxz2(o) = ax(i, j, k + o) ; vyz2(o) = ay(i, j, k + o)
      enddo
      call gideon_fd_curl_c4(vyx2, vzx2, vxy2, vzy2, vxz2, vyz2, cdx, curl_v)
   else
      do o = -1_I4P, 1_I4P
         vyx1(o) = ay(i + o, j, k) ; vzx1(o) = az(i + o, j, k)
         vxy1(o) = ax(i, j + o, k) ; vzy1(o) = az(i, j + o, k)
         vxz1(o) = ax(i, j, k + o) ; vyz1(o) = ay(i, j, k + o)
      enddo
      call gideon_fd_curl_c2(vyx1, vzx1, vxy1, vzy1, vxz1, vyz1, cdx, curl_v)
   endif
   endsubroutine eval_gideon_curl

   ! -----------------------------------------------------------------------------------------------------------------
   ! AM1a: 3-D Anisotropic Periodic Self-Gravity & Wide-D(G) Spectral Convergence (p = 0, 2, 4, 6, 8)
   ! -----------------------------------------------------------------------------------------------------------------
   subroutine run_am1a_periodic_dg(c, use_device, vv_dir, n_checks, n_failed)
   type(elisha_comm_object), intent(in)    :: c
   logical,                  intent(in)    :: use_device
   character(*),             intent(in)    :: vv_dir
   integer(I4P),             intent(inout) :: n_checks
   integer(I4P),             intent(inout) :: n_failed
   integer(I4P), parameter                 :: NGC = 8_I4P
   integer(I4P), parameter                 :: NG_G = 4_I4P
   real(R_P),    parameter                 :: G_STAR = 0.85_R_P
   real(R_P),    parameter                 :: T_EVAL = 0.15_R_P
   type(amos_params_t)                     :: par
   real(R_P)                               :: lb(3), emin(3), dx0(3), cdx(3), xyz(3), factor
   real(R_P)                               :: rho, u_v, v_v, w_v, p_v, tmp_v
   real(R_P)                               :: phi_ex, gx_ex, gy_ex, gz_ex, gr(3), div_g, lap7
   real(R_P)                               :: e_phi_inf(3), e_phi_l2(3), e_g_inf(3), e_clos(3)
   real(R_P)                               :: loc_max(4), loc_sum(2), p_phi, p_grad
   integer(I4P), allocatable               :: all_c(:, :), my_c(:, :)
   real(R_P),    allocatable               :: buf(:), phi(:, :, :, :)
   real(R_P),    allocatable               :: gx_f(:, :, :), gy_f(:, :, :), gz_f(:, :, :)
   type(elisha_mesh_object)                :: mesh
   type(elisha_solver_object)              :: solver
   integer(I4P)                            :: io, il, level, dgo, ord_fd, s_half, nbl(3), nb, stat
   integer(I4P)                            :: b, i, j, k, idx, nx_g, rank_bits
   character(:), allocatable               :: msg
   character(96)                           :: detail
   integer                                 :: csv_u, ios
   logical                                 :: write_csv, ok_ord, ok_clos

   if (c%rank == 0) write(output_unit, '(A)') 'AM1a: 3-D anisotropic periodic self-gravity & wide-D(G) spectral ladders'
   par = amos_default_params()
   par%lx = 1.0_R_P ; par%ly = 1.5_R_P ; par%lz = 2.0_R_P ; par%amp = 0.18_R_P
   lb = [par%lx, par%ly, par%lz]
   emin = [0.0_R_P, 0.0_R_P, 0.0_R_P]
   dx0 = lb / real(NIJK8, R_P)
   factor = 4.0_R_P * AMOS_PI * G_STAR

   write_csv = (c%rank == 0 .and. len_trim(vv_dir) > 0 .and. .not. use_device)
   if (write_csv) then
      open(newunit=csv_u, file=trim(vv_dir)//'/amos_spectral_dg.csv', status='replace', action='write', iostat=ios)
      if (ios == 0) then
         write(csv_u, '(A)') 'dg_order,nx,ny,nz,err_phi_inf,err_phi_l2,err_g_inf,err_dg_closure,rank_bits_diff'
      else
         write_csv = .false.
      endif
   endif

   allocate(gx_f(1 - NG_G:NB_CELL + NG_G, 1 - NG_G:NB_CELL + NG_G, 1 - NG_G:NB_CELL + NG_G))
   allocate(gy_f(1 - NG_G:NB_CELL + NG_G, 1 - NG_G:NB_CELL + NG_G, 1 - NG_G:NB_CELL + NG_G))
   allocate(gz_f(1 - NG_G:NB_CELL + NG_G, 1 - NG_G:NB_CELL + NG_G, 1 - NG_G:NB_CELL + NG_G))

   do io = 1_I4P, size(DG_ORDERS)
      dgo = DG_ORDERS(io)
      ord_fd = max(2_I4P, dgo)
      s_half = ord_fd / 2_I4P
      rank_bits = 0_I4P
      do il = 1_I4P, 3_I4P
         level = il
         nx_g = NB_CELL * (2_I4P**level)
         nbl = [2_I4P**level, 2_I4P**level, 2_I4P**level]
         call uniform_lattice_blocks(nbl=nbl, level=level, rank=c%rank, nranks=c%nranks, all_c=all_c, my_c=my_c)
         nb = size(my_c, dim=2, kind=I4P)
         call mesh%init(NIJK8, NGC, NBLK1, dx0, emin, ALL_PER, NO_NULL, my_c, stat, msg)
         if (stat /= ELISHA_OK) error stop 'AM1a mesh init failed'
         call setup_facade(solver=solver, mesh=mesh, cc=c, use_device=use_device, stat=stat, msg=msg, &
                           path=ELISHA_PATH_AUTO, dg_order=dgo)
         if (stat /= ELISHA_OK) error stop 'AM1a solver setup failed'

         if (allocated(buf)) deallocate(buf)
         if (allocated(phi)) deallocate(phi)
         allocate(buf(max(1_I4P, nb * NB_CELL * NB_CELL * NB_CELL)))
         allocate(phi(1 - NGC:NB_CELL + NGC, 1 - NGC:NB_CELL + NGC, 1 - NGC:NB_CELL + NGC, max(1_I4P, nb)))
         buf = 0.0_R_P ; phi = 0.0_R_P
         idx = 0_I4P
         do b = 1_I4P, nb
            do k = 1_I4P, NB_CELL
               do j = 1_I4P, NB_CELL
                  do i = 1_I4P, NB_CELL
                     xyz = block_cell_xyz(emin, dx0, NIJK8, my_c(:, b), i, j, k)
                     call amos_mms_ns_periodic_primitive(xyz(1), xyz(2), xyz(3), T_EVAL, par, &
                                                         rho, u_v, v_v, w_v, p_v, tmp_v)
                     idx = idx + 1_I4P
                     buf(idx) = rho
                  enddo
               enddo
            enddo
         enddo

         call solver%solve_packed(mesh=mesh, buf=buf, factor=factor, phi=phi, stat=stat, errmsg=msg)
         if (stat /= ELISHA_OK) error stop 'AM1a solve_packed failed'

         cdx = dx0 / real(2_I4P**level, R_P)
         loc_max = 0.0_R_P
         loc_sum = 0.0_R_P
         do b = 1_I4P, nb
            gx_f = 0.0_R_P ; gy_f = 0.0_R_P ; gz_f = 0.0_R_P
            do k = 1_I4P - s_half, NB_CELL + s_half
               do j = 1_I4P - s_half, NB_CELL + s_half
                  do i = 1_I4P - s_half, NB_CELL + s_half
                     call eval_gideon_grad(ord_fd, NGC, NB_CELL, NB_CELL, NB_CELL, phi(:, :, :, b), cdx, i, j, k, gr)
                     gx_f(i, j, k) = gr(1)
                     gy_f(i, j, k) = gr(2)
                     gz_f(i, j, k) = gr(3)
                  enddo
               enddo
            enddo
            do k = 1_I4P, NB_CELL
               do j = 1_I4P, NB_CELL
                  do i = 1_I4P, NB_CELL
                     xyz = block_cell_xyz(emin, dx0, NIJK8, my_c(:, b), i, j, k)
                     call amos_mms_ns_periodic_primitive(xyz(1), xyz(2), xyz(3), T_EVAL, par, &
                                                         rho, u_v, v_v, w_v, p_v, tmp_v)
                     call amos_mms_mhd_gravity_potential(xyz(1), xyz(2), xyz(3), T_EVAL, par, G_STAR, &
                                                         phi_ex, gx_ex, gy_ex, gz_ex)
                     loc_max(1) = max(loc_max(1), abs(phi(i, j, k, b) - phi_ex))
                     loc_sum(1) = loc_sum(1) + (phi(i, j, k, b) - phi_ex)**2
                     loc_sum(2) = loc_sum(2) + 1.0_R_P
                     loc_max(2) = max(loc_max(2), abs(-gx_f(i, j, k) - gx_ex), &
                                                  abs(-gy_f(i, j, k) - gy_ex), &
                                                  abs(-gz_f(i, j, k) - gz_ex))
                     if (dgo == 0_I4P) then
                        lap7 = (phi(i + 1, j, k, b) - 2.0_R_P * phi(i, j, k, b) + phi(i - 1, j, k, b)) / (cdx(1)**2) + &
                               (phi(i, j + 1, k, b) - 2.0_R_P * phi(i, j, k, b) + phi(i, j - 1, k, b)) / (cdx(2)**2) + &
                               (phi(i, j, k + 1, b) - 2.0_R_P * phi(i, j, k, b) + phi(i, j, k - 1, b)) / (cdx(3)**2)
                        loc_max(3) = max(loc_max(3), abs(lap7 - factor * (rho - 1.0_R_P)))
                     else
                        call eval_gideon_div(ord_fd, NG_G, NB_CELL, NB_CELL, NB_CELL, gx_f, gy_f, gz_f, cdx, &
                                             i, j, k, div_g)
                        loc_max(3) = max(loc_max(3), abs(div_g - factor * (rho - 1.0_R_P)))
                     endif
                     loc_max(4) = max(loc_max(4), abs(factor * (rho - 1.0_R_P)))
                  enddo
               enddo
            enddo
         enddo

         call c%max_real8(loc_max, stat)
         call c%sum_real8(loc_sum, stat)
         e_phi_inf(il) = loc_max(1)
         e_phi_l2(il)  = sqrt(loc_sum(1) / max(1.0_R_P, loc_sum(2)))
         e_g_inf(il)   = loc_max(2)
         e_clos(il)    = loc_max(3) / max(tiny(1.0_R_P), loc_max(4))

         if (il == 2_I4P .and. c%nranks > 1 .and. .not. use_device) then
            call check_slab_rank_invariance(c=c, all_c=all_c, my_c=my_c, dx0=dx0, emin=emin, dgo=dgo, &
                                            par=par, t_eval=T_EVAL, factor=factor, bits_diff=rank_bits)
         endif

         if (write_csv) then
            write(csv_u, '(I0,3(",",I0),4(",",ES16.9),",",I0)') &
               dgo, nx_g, nx_g, nx_g, e_phi_inf(il), e_phi_l2(il), e_g_inf(il), e_clos(il), rank_bits
         endif

         call solver%destroy
         call mesh%destroy
      enddo

      p_phi  = log(e_phi_inf(2) / e_phi_inf(3)) / log(2.0_R_P)
      p_grad = log(e_g_inf(2) / e_g_inf(3)) / log(2.0_R_P)
      ok_ord  = (p_phi >= DG_MIN_P(io) .and. p_grad >= DG_MIN_P(io))
      ok_clos = (maxval(e_clos) <= 1.0e-11_R_P .and. rank_bits == 0_I4P)
      write(detail, '(A,I0,A,F6.3,A,F6.3,A,ES9.2)') &
         'dg_order=', dgo, ', p_phi=', p_phi, ', p_g=', p_grad, ', closure=', maxval(e_clos)
      call record_check(c, 'AM1a periodic self-gravity order & GIDEON closure', ok_ord .and. ok_clos, &
                        detail, n_checks, n_failed)
   enddo

   deallocate(gx_f, gy_f, gz_f)
   if (write_csv) close(csv_u)
   endsubroutine run_am1a_periodic_dg

   subroutine check_slab_rank_invariance(c, all_c, my_c, dx0, emin, dgo, par, t_eval, factor, bits_diff)
   !< Verify that multi-rank distributed slab FFT produces a bit-identical transform array to rank 0 solving alone.
   type(elisha_comm_object), intent(in)  :: c
   integer(I4P),             intent(in)  :: all_c(:, :)
   integer(I4P),             intent(in)  :: my_c(:, :)
   real(R_P),                intent(in)  :: dx0(3), emin(3), t_eval, factor
   integer(I4P),             intent(in)  :: dgo
   type(amos_params_t),      intent(in)  :: par
   integer(I4P),             intent(out) :: bits_diff
   integer(I4P), parameter               :: NGC = 4_I4P
   type(elisha_mesh_object)              :: m_par, m_solo
   type(elisha_spectral_solver_object)   :: s_par, s_solo
   type(elisha_comm_object)              :: solo
   real(R_P), allocatable                :: b_par(:), p_par(:, :, :, :), g_par(:, :, :)
   real(R_P), allocatable                :: b_solo(:), p_solo(:, :, :, :), g_solo(:, :, :)
   real(R_P)                             :: xyz(3), rho, u_v, v_v, w_v, p_v, tmp_v
   integer(I4P)                          :: nb, ntot, b, i, j, k, idx, stat, iv(1)
   character(:), allocatable             :: msg

   nb = size(my_c, dim=2, kind=I4P)
   call m_par%init(NIJK8, NGC, NBLK1, dx0, emin, ALL_PER, NO_NULL, my_c, stat, msg)
   call s_par%setup(m_par, c, stat, msg, dg_order=dgo)
   allocate(b_par(max(1_I4P, nb * NB_CELL**3)))
   allocate(p_par(1 - NGC:NB_CELL + NGC, 1 - NGC:NB_CELL + NGC, 1 - NGC:NB_CELL + NGC, max(1_I4P, nb)))
   b_par = 0.0_R_P ; p_par = 0.0_R_P
   idx = 0_I4P
   do b = 1_I4P, nb
      do k = 1_I4P, NB_CELL
         do j = 1_I4P, NB_CELL
            do i = 1_I4P, NB_CELL
               xyz = block_cell_xyz(emin, dx0, NIJK8, my_c(:, b), i, j, k)
               call amos_mms_ns_periodic_primitive(xyz(1), xyz(2), xyz(3), t_eval, par, rho, u_v, v_v, w_v, p_v, tmp_v)
               idx = idx + 1_I4P ; b_par(idx) = rho
            enddo
         enddo
      enddo
   enddo
   call s_par%solve_packed(m_par, b_par, factor, p_par, stat, msg)
   call s_par%global_potential(g_par, stat)
   call s_par%destroy
   call m_par%destroy

   iv(1) = 0_I4P
   if (c%rank == 0) then
#ifndef ELISHA_NO_MPI
      call solo%init(MPI_COMM_SELF, stat, msg)
#else
      call solo%init(0, stat, msg)
#endif
      ntot = size(all_c, dim=2, kind=I4P)
      call m_solo%init(NIJK8, NGC, NBLK1, dx0, emin, ALL_PER, NO_NULL, all_c, stat, msg)
      call s_solo%setup(m_solo, solo, stat, msg, dg_order=dgo)
      allocate(b_solo(ntot * NB_CELL**3))
      allocate(p_solo(1 - NGC:NB_CELL + NGC, 1 - NGC:NB_CELL + NGC, 1 - NGC:NB_CELL + NGC, ntot))
      idx = 0_I4P
      do b = 1_I4P, ntot
         do k = 1_I4P, NB_CELL
            do j = 1_I4P, NB_CELL
               do i = 1_I4P, NB_CELL
                  xyz = block_cell_xyz(emin, dx0, NIJK8, all_c(:, b), i, j, k)
                  call amos_mms_ns_periodic_primitive(xyz(1), xyz(2), xyz(3), t_eval, par, &
                                                      rho, u_v, v_v, w_v, p_v, tmp_v)
                  idx = idx + 1_I4P ; b_solo(idx) = rho
               enddo
            enddo
         enddo
      enddo
      call s_solo%solve_packed(m_solo, b_solo, factor, p_solo, stat, msg)
      call s_solo%global_potential(g_solo, stat)
      do k = 1_I4P, size(g_par, dim=3, kind=I4P)
         do j = 1_I4P, size(g_par, dim=2, kind=I4P)
            do i = 1_I4P, size(g_par, dim=1, kind=I4P)
               if (transfer(g_par(i, j, k), 0_I8P) /= transfer(g_solo(i, j, k), 0_I8P)) iv(1) = iv(1) + 1_I4P
            enddo
         enddo
      enddo
      call s_solo%destroy
      call m_solo%destroy
      call solo%destroy(stat)
   endif
   call c%max_i4(iv, stat)
   bits_diff = iv(1)
   endsubroutine check_slab_rank_invariance

   ! -----------------------------------------------------------------------------------------------------------------
   ! AM1b: 3-D Rectangular PEC-Cavity Magnetostatic Coil Across Mixed Homogeneous Face BCs (N/N D/D D/D, D/D N/N D/D)
   ! -----------------------------------------------------------------------------------------------------------------
   subroutine run_am1b_pec_coil(c, use_device, vv_dir, n_checks, n_failed)
   type(elisha_comm_object), intent(in)    :: c
   logical,                  intent(in)    :: use_device
   character(*),             intent(in)    :: vv_dir
   integer(I4P),             intent(inout) :: n_checks
   integer(I4P),             intent(inout) :: n_failed
   integer(I4P), parameter                 :: NGC = 4_I4P
   integer(I4P), parameter                 :: NBL_LIST(3) = [2_I4P, 3_I4P, 4_I4P]
   type(amos_params_t)                     :: par
   integer(I4P)                            :: bc_ax(2, 3), bc_ay(2, 3), nblk0(3)
   integer(I4P), allocatable               :: all_c(:, :), my_c(:, :)
   real(R_P),    allocatable               :: jx_buf(:), jy_buf(:), ax_f(:, :, :, :), ay_f(:, :, :, :)
   real(R_P),    allocatable               :: az_zero(:, :, :), ax_mg(:, :, :, :)
   real(R_P)                               :: lb(3), emin(3), dx0(3), xyz(3), a_ex(3), b_ex(3), j_ex(3), b_num(3)
   real(R_P)                               :: e_a(3), e_b(3), loc_m(4), p_a, p_b, mg_diff
   type(elisha_mesh_object)                :: mesh
   type(elisha_solver_object)              :: s_ax, s_ay, s_mg
   type(elisha_diagnostics_object)         :: diag
   integer(I4P)                            :: io, il, dgo, ord_c, nb_axis, nb, nx_g, b, i, j, k, idx, stat, mg_it
   character(:), allocatable               :: msg
   character(96)                           :: detail
   integer                                 :: csv_u, ios
   logical                                 :: write_csv, ok

   if (c%rank == 0) write(output_unit, '(A)') 'AM1b: 3-D PEC-cavity volumetric coil across mixed N/N & D/D face BCs'
   par = amos_default_params()
   par%mode_id = AMOS_CAVITY_COIL_COMPACT_C5
   par%lx = 1.0_R_P ; par%ly = 1.2_R_P ; par%lz = 1.4_R_P
   par%cx = 0.0_R_P ; par%cy = 0.0_R_P ; par%cz = 0.0_R_P
   par%gx = 0.06_R_P ; par%gy = -0.05_R_P ; par%gz = 0.04_R_P
   par%geom_a = 0.36_R_P ; par%geom_c = 0.38_R_P
   par%amp = 1.0_R_P ; par%mu0_em = 1.25_R_P
   lb = [par%lx, par%ly, par%lz]
   emin = [0.0_R_P, 0.0_R_P, 0.0_R_P]

   bc_ax = reshape([ELISHA_BC_NEUMANN,   ELISHA_BC_NEUMANN, &
                    ELISHA_BC_DIRICHLET, ELISHA_BC_DIRICHLET, &
                    ELISHA_BC_DIRICHLET, ELISHA_BC_DIRICHLET], [2, 3])
   bc_ay = reshape([ELISHA_BC_DIRICHLET, ELISHA_BC_DIRICHLET, &
                    ELISHA_BC_NEUMANN,   ELISHA_BC_NEUMANN, &
                    ELISHA_BC_DIRICHLET, ELISHA_BC_DIRICHLET], [2, 3])

   write_csv = (c%rank == 0 .and. len_trim(vv_dir) > 0 .and. .not. use_device)
   if (write_csv) then
      open(newunit=csv_u, file=trim(vv_dir)//'/amos_pec_coil.csv', status='replace', action='write', iostat=ios)
      if (ios == 0) then
         write(csv_u, '(A)') 'dg_order,nx,ny,nz,err_a_inf,err_b_inf,mg_vs_fft_rel,mg_iters'
      else
         write_csv = .false.
      endif
   endif

   allocate(az_zero(1 - NGC:NB_CELL + NGC, 1 - NGC:NB_CELL + NGC, 1 - NGC:NB_CELL + NGC))
   az_zero = 0.0_R_P

   do io = 1_I4P, size(COIL_ORDERS)
      dgo = COIL_ORDERS(io)
      ord_c = max(2_I4P, dgo)
      do il = 1_I4P, 3_I4P
         nb_axis = NBL_LIST(il)
         nblk0 = [nb_axis, nb_axis, nb_axis]
         nx_g = nb_axis * NB_CELL
         dx0 = lb / real(nx_g, R_P)
         call uniform_lattice_blocks(nbl=nblk0, level=0_I4P, rank=c%rank, nranks=c%nranks, all_c=all_c, my_c=my_c)
         nb = size(my_c, dim=2, kind=I4P)
         call mesh%init(NIJK8, NGC, nblk0, dx0, emin, NO_PER, NO_NULL, my_c, stat, msg)
         if (stat /= ELISHA_OK) error stop 'AM1b mesh init failed'

         call setup_facade(solver=s_ax, mesh=mesh, cc=c, use_device=use_device, stat=stat, msg=msg, &
                           path=ELISHA_PATH_SPECTRAL, bc=bc_ax, dg_order=dgo)
         if (stat /= ELISHA_OK) error stop 'AM1b s_ax setup failed'
         call setup_facade(solver=s_ay, mesh=mesh, cc=c, use_device=use_device, stat=stat, msg=msg, &
                           path=ELISHA_PATH_SPECTRAL, bc=bc_ay, dg_order=dgo)
         if (stat /= ELISHA_OK) error stop 'AM1b s_ay setup failed'

         if (allocated(jx_buf)) deallocate(jx_buf, jy_buf, ax_f, ay_f)
         allocate(jx_buf(max(1_I4P, nb * NB_CELL**3)), jy_buf(max(1_I4P, nb * NB_CELL**3)))
         allocate(ax_f(1 - NGC:NB_CELL + NGC, 1 - NGC:NB_CELL + NGC, 1 - NGC:NB_CELL + NGC, max(1_I4P, nb)))
         allocate(ay_f(1 - NGC:NB_CELL + NGC, 1 - NGC:NB_CELL + NGC, 1 - NGC:NB_CELL + NGC, max(1_I4P, nb)))
         jx_buf = 0.0_R_P ; jy_buf = 0.0_R_P ; ax_f = 0.0_R_P ; ay_f = 0.0_R_P

         idx = 0_I4P
         do b = 1_I4P, nb
            do k = 1_I4P, NB_CELL
               do j = 1_I4P, NB_CELL
                  do i = 1_I4P, NB_CELL
                     xyz = block_cell_xyz(emin, dx0, NIJK8, my_c(:, b), i, j, k)
                     call amos_em_pec_cavity_coil_abj(xyz(1), xyz(2), xyz(3), par, a_ex, b_ex, j_ex)
                     idx = idx + 1_I4P
                     jx_buf(idx) = j_ex(1)
                     jy_buf(idx) = j_ex(2)
                  enddo
               enddo
            enddo
         enddo

         call s_ax%solve_packed(mesh=mesh, buf=jx_buf, factor=-par%mu0_em, phi=ax_f, stat=stat, errmsg=msg)
         if (stat /= ELISHA_OK) error stop 'AM1b s_ax solve failed'
         call s_ay%solve_packed(mesh=mesh, buf=jy_buf, factor=-par%mu0_em, phi=ay_f, stat=stat, errmsg=msg)
         if (stat /= ELISHA_OK) error stop 'AM1b s_ay solve failed'

         mg_diff = 0.0_R_P ; mg_it = 0_I4P
         if (dgo == 0_I4P) then
            call setup_facade(solver=s_mg, mesh=mesh, cc=c, use_device=use_device, stat=stat, msg=msg, &
                              path=ELISHA_PATH_HIERARCHICAL, bc=bc_ax, tolerance=1.0e-12_R_P, max_iterations=20_I4P)
            if (stat /= ELISHA_OK) error stop 'AM1b s_mg setup failed'
            if (allocated(ax_mg)) deallocate(ax_mg)
            allocate(ax_mg, mold=ax_f)
            ax_mg = 0.0_R_P
            call s_mg%solve_packed(mesh=mesh, buf=jx_buf, factor=-par%mu0_em, phi=ax_mg, stat=stat, errmsg=msg)
            if (stat /= ELISHA_OK) error stop 'AM1b s_mg solve failed'
            diag = s_mg%diagnostics()
            mg_it = diag%iterations
            loc_m = 0.0_R_P
            do b = 1_I4P, nb
               loc_m(1) = max(loc_m(1), maxval(abs(ax_mg(1:NB_CELL, 1:NB_CELL, 1:NB_CELL, b) - &
                                                   ax_f(1:NB_CELL, 1:NB_CELL, 1:NB_CELL, b))))
               loc_m(2) = max(loc_m(2), maxval(abs(ax_f(1:NB_CELL, 1:NB_CELL, 1:NB_CELL, b))))
            enddo
            call c%max_real8(loc_m(1:2), stat)
            mg_diff = loc_m(1) / max(tiny(1.0_R_P), loc_m(2))
            call s_mg%destroy
         endif

         loc_m = 0.0_R_P
         do b = 1_I4P, nb
            do k = 1_I4P, NB_CELL
               do j = 1_I4P, NB_CELL
                  do i = 1_I4P, NB_CELL
                     xyz = block_cell_xyz(emin, dx0, NIJK8, my_c(:, b), i, j, k)
                     call amos_em_pec_cavity_coil_abj(xyz(1), xyz(2), xyz(3), par, a_ex, b_ex, j_ex)
                     call eval_gideon_curl(ord_c, NGC, NB_CELL, NB_CELL, NB_CELL, &
                                           ax_f(:, :, :, b), ay_f(:, :, :, b), az_zero, dx0, i, j, k, b_num)
                     loc_m(1) = max(loc_m(1), abs(ax_f(i, j, k, b) - a_ex(1)), abs(ay_f(i, j, k, b) - a_ex(2)))
                     loc_m(2) = max(loc_m(2), abs(a_ex(1)), abs(a_ex(2)))
                     loc_m(3) = max(loc_m(3), maxval(abs(b_num - b_ex)))
                     loc_m(4) = max(loc_m(4), maxval(abs(b_ex)))
                  enddo
               enddo
            enddo
         enddo
         call c%max_real8(loc_m, stat)
         e_a(il) = loc_m(1) / max(tiny(1.0_R_P), loc_m(2))
         e_b(il) = loc_m(3) / max(tiny(1.0_R_P), loc_m(4))

         if (write_csv) then
            write(csv_u, '(I0,3(",",I0),3(",",ES16.9),",",I0)') &
               dgo, nx_g, nx_g, nx_g, e_a(il), e_b(il), mg_diff, mg_it
         endif

         call s_ax%destroy
         call s_ay%destroy
         call mesh%destroy
      enddo

      p_a = log(e_a(2) / e_a(3)) / log(real(NBL_LIST(3), R_P) / real(NBL_LIST(2), R_P))
      p_b = log(e_b(2) / e_b(3)) / log(real(NBL_LIST(3), R_P) / real(NBL_LIST(2), R_P))
      ok = (p_a >= COIL_MIN_P(io) .and. p_b >= COIL_MIN_P(io))
      if (dgo == 0_I4P) ok = ok .and. (mg_diff <= 1.0e-10_R_P .and. mg_it <= 1_I4P)
      write(detail, '(A,I0,A,F6.3,A,F6.3,A,ES9.2)') &
         'dg_order=', dgo, ', p_A=', p_a, ', p_B=', p_b, ', err_B(32)=', e_b(3)
      call record_check(c, 'AM1b PEC-cavity magnetostatic coil & curl(A)=B', ok, detail, n_checks, n_failed)
   enddo

   deallocate(az_zero)
   if (write_csv) close(csv_u)
   endsubroutine run_am1b_pec_coil

   ! -----------------------------------------------------------------------------------------------------------------
   ! AM2a: 2:1-Balanced Octree AMR Inhomogeneous Mixed Face BCs (Dirichlet, Neumann, Ghost-Dirichlet, Periodic)
   ! -----------------------------------------------------------------------------------------------------------------
   subroutine run_am2a_amr_inhomogeneous(c, use_device, vv_dir, n_checks, n_failed)
   type(elisha_comm_object), intent(in)    :: c
   logical,                  intent(in)    :: use_device
   character(*),             intent(in)    :: vv_dir
   integer(I4P),             intent(inout) :: n_checks
   integer(I4P),             intent(inout) :: n_failed
   integer(I4P), parameter                 :: NGC = 3_I4P
   real(R_P),    parameter                 :: G_STAR = 0.90_R_P
   real(R_P),    parameter                 :: T_EVAL = 0.22_R_P
   type(amos_params_t)                     :: par
   integer(I4P)                            :: bc_cfg(2, 3), icase, il, base_l, nleaf, nb, stat, nbnd
   logical                                 :: per_cfg(3), ok
   real(R_P)                               :: emin(3), lb(3), dx0(3), factor, xyz(3), cdx(3), v_cell
   real(R_P)                               :: rho, u_v, v_v, w_v, p_v, tmp_v
   real(R_P)                               :: phi_ex, gx_ex, gy_ex, gz_ex, g_vec(3)
   real(R_P)                               :: e_inf(3), e_l2(3), loc_m(2), loc_s(2), p_obs, sym_def, h_base
   integer(I4P)                            :: iters(3), b, i, j, k, idx, f_idx, d_ax
   integer(I4P), allocatable               :: my_c(:, :), b_kinds(:), b_dir(:)
   real(R_P),    allocatable               :: b_x(:, :), ghost_v(:), buf(:), phi(:, :, :, :)
   real(R_P),    allocatable               :: vx(:), vy(:)
   type(elisha_mesh_object)                :: mesh
   type(elisha_solver_object)              :: solver
   type(elisha_hierarchical_solver_object) :: mg_sym
   type(elisha_diagnostics_object)         :: diag
   character(:), allocatable               :: msg
   character(32)                           :: cname
   character(96)                           :: detail
   integer                                 :: csv_u, ios
   logical                                 :: write_csv

   if (c%rank == 0) write(output_unit, '(A)') 'AM2a: 2:1 octree AMR inhomogeneous mixed face BCs (D, N, G, P)'
   par = amos_default_params()
   par%lx = 1.0_R_P ; par%ly = 1.5_R_P ; par%lz = 2.0_R_P ; par%amp = 0.20_R_P
   factor = 4.0_R_P * AMOS_PI * G_STAR

   write_csv = (c%rank == 0 .and. len_trim(vv_dir) > 0 .and. .not. use_device)
   if (write_csv) then
      open(newunit=csv_u, file=trim(vv_dir)//'/amos_amr_bcs.csv', status='replace', action='write', iostat=ios)
      if (ios == 0) then
         write(csv_u, '(A)') 'case_name,base_level,nleaf,h_base,err_phi_inf,err_phi_l2,fcg_iters,residual,sym_defect'
      else
         write_csv = .false.
      endif
   endif

   do icase = 1_I4P, 2_I4P
      if (icase == 1_I4P) then
         cname = 'amr_cropped_DN_ND_GG'
         emin = [0.08_R_P, 0.12_R_P, 0.16_R_P]
         lb   = [0.84_R_P, 1.26_R_P, 1.68_R_P]
         per_cfg = NO_PER
         bc_cfg = reshape([ELISHA_BC_DIRICHLET,       ELISHA_BC_NEUMANN, &
                           ELISHA_BC_NEUMANN,         ELISHA_BC_DIRICHLET, &
                           ELISHA_BC_DIRICHLET_GHOST, ELISHA_BC_DIRICHLET_GHOST], [2, 3])
      else
         cname = 'amr_mixed_PP_DN_GG'
         emin = [0.0_R_P, 0.15_R_P, 0.20_R_P]
         lb   = [par%lx,  1.20_R_P, 1.60_R_P]
         per_cfg = [.true., .false., .false.]
         bc_cfg = reshape([ELISHA_BC_PERIODIC,        ELISHA_BC_PERIODIC, &
                           ELISHA_BC_DIRICHLET,       ELISHA_BC_NEUMANN, &
                           ELISHA_BC_DIRICHLET_GHOST, ELISHA_BC_DIRICHLET_GHOST], [2, 3])
      endif
      dx0 = lb / real(NIJK8, R_P)

      do il = 1_I4P, 3_I4P
         base_l = il
         h_base = dx0(1) / real(2_I4P**base_l, R_P)
         call amr_octree_blocks(base_level=base_l, refine_mode=2_I4P, emin=emin, lb=lb, &
                                rank=c%rank, nranks=c%nranks, nleaf=nleaf, my_c=my_c)
         nb = size(my_c, dim=2, kind=I4P)
         call mesh%init(NIJK8, NGC, NBLK1, dx0, emin, per_cfg, NO_NULL, my_c, stat, msg)
         if (stat /= ELISHA_OK) error stop 'AM2a mesh init failed'

         call setup_facade(solver=solver, mesh=mesh, cc=c, use_device=use_device, stat=stat, msg=msg, &
                           path=ELISHA_PATH_AUTO, bc=bc_cfg, tolerance=1.0e-11_R_P, max_iterations=80_I4P)
         if (stat /= ELISHA_OK) error stop 'AM2a solver setup failed'
         if (.not. solver%is_hierarchical()) error stop 'AM2a expected hierarchical path on 2:1 AMR'

         call solver%boundary_faces(kinds=b_kinds, dir=b_dir, x=b_x, stat=stat, errmsg=msg)
         if (stat /= ELISHA_OK) error stop 'AM2a boundary_faces failed'
         nbnd = size(b_kinds, kind=I4P)
         if (allocated(ghost_v)) deallocate(ghost_v)
         allocate(ghost_v(max(1_I4P, nbnd)))
         ghost_v = 0.0_R_P
         do f_idx = 1_I4P, nbnd
            call amos_mms_mhd_gravity_potential(b_x(1, f_idx), b_x(2, f_idx), b_x(3, f_idx), T_EVAL, par, G_STAR, &
                                                phi_ex, gx_ex, gy_ex, gz_ex)
            g_vec = [gx_ex, gy_ex, gz_ex]
            select case (b_kinds(f_idx))
            case (ELISHA_BC_DIRICHLET, ELISHA_BC_DIRICHLET_GHOST)
               ghost_v(f_idx) = phi_ex
            case (ELISHA_BC_NEUMANN)
               d_ax = abs(b_dir(f_idx))
               ghost_v(f_idx) = -real(sign(1_I4P, b_dir(f_idx)), R_P) * g_vec(d_ax)
            endselect
         enddo

         if (allocated(buf)) deallocate(buf, phi)
         allocate(buf(max(1_I4P, nb * NB_CELL**3)))
         allocate(phi(1 - NGC:NB_CELL + NGC, 1 - NGC:NB_CELL + NGC, 1 - NGC:NB_CELL + NGC, max(1_I4P, nb)))
         buf = 0.0_R_P ; phi = 0.0_R_P
         idx = 0_I4P
         do b = 1_I4P, nb
            do k = 1_I4P, NB_CELL
               do j = 1_I4P, NB_CELL
                  do i = 1_I4P, NB_CELL
                     xyz = block_cell_xyz(emin, dx0, NIJK8, my_c(:, b), i, j, k)
                     call amos_mms_ns_periodic_primitive(xyz(1), xyz(2), xyz(3), T_EVAL, par, &
                                                         rho, u_v, v_v, w_v, p_v, tmp_v)
                     idx = idx + 1_I4P
                     buf(idx) = rho - 1.0_R_P
                  enddo
               enddo
            enddo
         enddo

         call solver%solve_packed(mesh=mesh, buf=buf, factor=factor, phi=phi, stat=stat, errmsg=msg, ghost=ghost_v)
         if (stat /= ELISHA_OK) error stop 'AM2a solve_packed failed'
         diag = solver%diagnostics()
         iters(il) = diag%iterations

         sym_def = 0.0_R_P
         if (il == 1_I4P .and. .not. use_device) then
            call mg_sym%setup(mesh, c, stat, msg, bc=bc_cfg, tolerance=1.0e-11_R_P, max_iterations=80_I4P)
            allocate(vx(max(1_I4P, nb * NB_CELL**3)), vy(max(1_I4P, nb * NB_CELL**3)))
            do idx = 1_I4P, max(1_I4P, nb * NB_CELL**3)
               vx(idx) = sin(1.1_R_P * real(idx, R_P) + 0.5_R_P * real(c%rank, R_P))
               vy(idx) = cos(1.7_R_P * real(idx, R_P) - 0.3_R_P * real(c%rank, R_P))
            enddo
            sym_def = mg_sym%symmetry_defect(vx, vy, stat)
            deallocate(vx, vy)
            call mg_sym%destroy
         endif

         loc_m = 0.0_R_P ; loc_s = 0.0_R_P
         do b = 1_I4P, nb
            cdx = dx0 / real(2_I4P**my_c(4, b), R_P)
            v_cell = cdx(1) * cdx(2) * cdx(3)
            do k = 1_I4P, NB_CELL
               do j = 1_I4P, NB_CELL
                  do i = 1_I4P, NB_CELL
                     xyz = block_cell_xyz(emin, dx0, NIJK8, my_c(:, b), i, j, k)
                     call amos_mms_mhd_gravity_potential(xyz(1), xyz(2), xyz(3), T_EVAL, par, G_STAR, &
                                                         phi_ex, gx_ex, gy_ex, gz_ex)
                     loc_m(1) = max(loc_m(1), abs(phi(i, j, k, b) - phi_ex))
                     loc_m(2) = max(loc_m(2), abs(phi_ex))
                     loc_s(1) = loc_s(1) + v_cell * ((phi(i, j, k, b) - phi_ex)**2)
                     loc_s(2) = loc_s(2) + v_cell * (phi_ex**2)
                  enddo
               enddo
            enddo
         enddo
         call c%max_real8(loc_m, stat)
         call c%sum_real8(loc_s, stat)
         e_inf(il) = loc_m(1) / max(tiny(1.0_R_P), loc_m(2))
         e_l2(il)  = sqrt(loc_s(1) / max(tiny(1.0_R_P), loc_s(2)))

         if (write_csv) then
            write(csv_u, '(A,",",I0,",",I0,3(",",ES16.9),",",I0,2(",",ES16.9))') &
               trim(cname), base_l, nleaf, h_base, e_inf(il), e_l2(il), diag%iterations, diag%residual, sym_def
         endif

         call solver%destroy
         call mesh%destroy
      enddo

      p_obs = log(e_l2(2) / e_l2(3)) / log(2.0_R_P)
      ok = (p_obs >= 1.85_R_P .and. maxval(iters) <= 45_I4P .and. sym_def <= 1.0e-12_R_P)
      write(detail, '(A,A,A,F6.3,A,I0)') 'case=', trim(cname), ', p_L2=', p_obs, ', max_fcg_it=', maxval(iters)
      call record_check(c, 'AM2a 2:1 AMR inhomogeneous mixed BCs', ok, detail, n_checks, n_failed)
   enddo

   if (write_csv) close(csv_u)
   endsubroutine run_am2a_amr_inhomogeneous

   ! -----------------------------------------------------------------------------------------------------------------
   ! AM2b: 3-D Free-Space Isolated Gaussian Star Across Hockney-Eastwood, 2:1 AMR James Step, & Wide-D(G) Free Ghosts
   ! -----------------------------------------------------------------------------------------------------------------
   pure function gaussian_rho(xyz, sigma) result(rho_val)
   real(R_P), intent(in) :: xyz(3), sigma
   real(R_P)             :: rho_val, r2, norm_fac

   r2 = xyz(1) * xyz(1) + xyz(2) * xyz(2) + xyz(3) * xyz(3)
   norm_fac = 1.0_R_P / ((sqrt(2.0_R_P * AMOS_PI) * sigma)**3)
   rho_val = norm_fac * exp(-0.5_R_P * r2 / (sigma * sigma))
   endfunction gaussian_rho

   pure function gaussian_phi_exact(xyz, sigma) result(phi_val)
   !< Exact solution of `laplacian(phi) = 4 pi rho` with `phi -> 0` at infinity for unit-mass 3-D Gaussian.
   real(R_P), intent(in) :: xyz(3), sigma
   real(R_P)             :: phi_val, r

   r = sqrt(xyz(1) * xyz(1) + xyz(2) * xyz(2) + xyz(3) * xyz(3))
   if (r <= 1.0e-12_R_P) then
      phi_val = -sqrt(2.0_R_P / AMOS_PI) / sigma
   else
      phi_val = -erf(r / (AMOS_SQRT2 * sigma)) / r
   endif
   endfunction gaussian_phi_exact

   subroutine run_am2b_isolated_gaussian(c, use_device, vv_dir, n_checks, n_failed)
   type(elisha_comm_object), intent(in)    :: c
   logical,                  intent(in)    :: use_device
   character(*),             intent(in)    :: vv_dir
   integer(I4P),             intent(inout) :: n_checks
   integer(I4P),             intent(inout) :: n_failed
   integer(I4P), parameter                 :: NGC = 4_I4P
   integer(I4P), parameter                 :: FREE_NBL(3) = [2_I4P, 3_I4P, 4_I4P]
   real(R_P),    parameter                 :: SIGMA = 0.18_R_P
   real(R_P),    parameter                 :: HALF_L = 1.25_R_P
   real(R_P)                               :: emin(3), lb(3), dx0(3), factor, w_exact, e_num, xyz(3)
   real(R_P)                               :: err_he(3), err_w_he(3), err_amr(3), err_w_amr(3), err_fg(3)
   real(R_P)                               :: loc_m(3), p_he, p_amr, p_fg, fft_vs_dir, h_eff
   integer(I4P), allocatable               :: all_c(:, :), my_c(:, :)
   real(R_P),    allocatable               :: buf(:), phi(:, :, :, :), phi_dir(:, :, :, :)
   integer(I4P)                            :: bc_free(2, 3), nblk0(3), il, level, nbl(3), nb, nleaf, stat
   integer(I4P)                            :: b, i, j, k, idx, nx_g
   type(elisha_mesh_object)                :: mesh
   type(elisha_solver_object)              :: solver, s_dir
   type(elisha_diagnostics_object)         :: diag
   character(:), allocatable               :: msg
   character(96)                           :: detail
   integer                                 :: csv_u, ios
   logical                                 :: write_csv, ok

   if (c%rank == 0) write(output_unit, '(A)') 'AM2b: 3-D free-space Gaussian star (Hockney-Eastwood, AMR James, D(G) free ghosts)'
   emin   = [-HALF_L, -HALF_L, -HALF_L]
   lb     = [2.0_R_P * HALF_L, 2.0_R_P * HALF_L, 2.0_R_P * HALF_L]
   dx0    = lb / real(NIJK8, R_P)
   factor = 4.0_R_P * AMOS_PI
   w_exact = -1.0_R_P / (sqrt(AMOS_PI) * SIGMA)

   write_csv = (c%rank == 0 .and. len_trim(vv_dir) > 0 .and. .not. use_device)
   if (write_csv) then
      open(newunit=csv_u, file=trim(vv_dir)//'/amos_isolated_gaussian.csv', status='replace', action='write', iostat=ios)
      if (ios == 0) then
         write(csv_u, '(A)') 'method,level_or_n,nleaf,h_eff,err_phi_inf,err_energy_rel,aux_metric,iters'
      else
         write_csv = .false.
      endif
   endif

   ! 1) Spectral Hockney-Eastwood isolated=.true. on uniform 16^3, 32^3, 64^3
   do il = 1_I4P, 3_I4P
      level = il
      nx_g = NB_CELL * (2_I4P**level)
      h_eff = lb(1) / real(nx_g, R_P)
      nbl = [2_I4P**level, 2_I4P**level, 2_I4P**level]
      call uniform_lattice_blocks(nbl=nbl, level=level, rank=c%rank, nranks=c%nranks, all_c=all_c, my_c=my_c)
      nb = size(my_c, dim=2, kind=I4P)
      call mesh%init(NIJK8, NGC, NBLK1, dx0, emin, NO_PER, NO_NULL, my_c, stat, msg)
      call setup_facade(solver=solver, mesh=mesh, cc=c, use_device=use_device, stat=stat, msg=msg, &
                        path=ELISHA_PATH_SPECTRAL, isolated=.true.)
      if (stat /= ELISHA_OK) error stop 'AM2b Hockney-Eastwood setup failed'

      if (allocated(buf)) deallocate(buf, phi)
      allocate(buf(max(1_I4P, nb * NB_CELL**3)))
      allocate(phi(1 - NGC:NB_CELL + NGC, 1 - NGC:NB_CELL + NGC, 1 - NGC:NB_CELL + NGC, max(1_I4P, nb)))
      buf = 0.0_R_P ; phi = 0.0_R_P
      idx = 0_I4P
      do b = 1_I4P, nb
         do k = 1_I4P, NB_CELL
            do j = 1_I4P, NB_CELL
               do i = 1_I4P, NB_CELL
                  xyz = block_cell_xyz(emin, dx0, NIJK8, my_c(:, b), i, j, k)
                  idx = idx + 1_I4P
                  buf(idx) = gaussian_rho(xyz, SIGMA)
               enddo
            enddo
         enddo
      enddo
      call solver%solve_packed(mesh=mesh, buf=buf, factor=factor, phi=phi, stat=stat, errmsg=msg, energy=e_num)
      if (stat /= ELISHA_OK) error stop 'AM2b Hockney-Eastwood solve failed'

      loc_m = 0.0_R_P
      do b = 1_I4P, nb
         do k = 1_I4P, NB_CELL
            do j = 1_I4P, NB_CELL
               do i = 1_I4P, NB_CELL
                  xyz = block_cell_xyz(emin, dx0, NIJK8, my_c(:, b), i, j, k)
                  loc_m(1) = max(loc_m(1), abs(phi(i, j, k, b) - gaussian_phi_exact(xyz, SIGMA)))
                  loc_m(2) = max(loc_m(2), abs(gaussian_phi_exact(xyz, SIGMA)))
               enddo
            enddo
         enddo
      enddo
      call c%max_real8(loc_m(1:2), stat)
      err_he(il)   = loc_m(1) / loc_m(2)
      err_w_he(il) = abs(e_num - w_exact) / abs(w_exact)
      if (write_csv) then
         write(csv_u, '(A,",",I0,",",I0,4(",",ES16.9),",",I0)') &
            'hockney_eastwood', nx_g, size(all_c, dim=2), h_eff, err_he(il), err_w_he(il), 0.0_R_P, 0_I4P
      endif
      call solver%destroy
      call mesh%destroy
   enddo
   p_he = log(err_he(2) / err_he(3)) / log(2.0_R_P)
   ok = (p_he >= 1.90_R_P .and. err_w_he(3) <= 5.0e-3_R_P)
   write(detail, '(A,F6.3,A,ES9.2)') 'p_phi=', p_he, ', rel_err_W(64)=', err_w_he(3)
   call record_check(c, 'AM2b spectral Hockney-Eastwood isolated Gaussian', ok, detail, n_checks, n_failed)

   ! 2) Hierarchical 2:1 AMR James screening-charge step (base levels 2 and 3, central star box refined)
   do il = 1_I4P, 2_I4P
      level = il + 1_I4P ! base levels 2 and 3 -> boundary blocks stay at lmin!
      h_eff = dx0(1) / real(2_I4P**(level + 1_I4P), R_P)
      call amr_octree_blocks(base_level=level, refine_mode=1_I4P, emin=emin, lb=lb, &
                             rank=c%rank, nranks=c%nranks, nleaf=nleaf, my_c=my_c)
      nb = size(my_c, dim=2, kind=I4P)
      call mesh%init(NIJK8, NGC, NBLK1, dx0, emin, NO_PER, NO_NULL, my_c, stat, msg)
      call setup_facade(solver=solver, mesh=mesh, cc=c, use_device=use_device, stat=stat, msg=msg, &
                        path=ELISHA_PATH_AUTO, isolated=.true., tolerance=1.0e-11_R_P, max_iterations=80_I4P)
      if (stat /= ELISHA_OK) error stop 'AM2b AMR James setup failed'

      if (allocated(buf)) deallocate(buf, phi)
      allocate(buf(max(1_I4P, nb * NB_CELL**3)))
      allocate(phi(1 - NGC:NB_CELL + NGC, 1 - NGC:NB_CELL + NGC, 1 - NGC:NB_CELL + NGC, max(1_I4P, nb)))
      buf = 0.0_R_P ; phi = 0.0_R_P
      idx = 0_I4P
      do b = 1_I4P, nb
         do k = 1_I4P, NB_CELL
            do j = 1_I4P, NB_CELL
               do i = 1_I4P, NB_CELL
                  xyz = block_cell_xyz(emin, dx0, NIJK8, my_c(:, b), i, j, k)
                  idx = idx + 1_I4P
                  buf(idx) = gaussian_rho(xyz, SIGMA)
               enddo
            enddo
         enddo
      enddo
      call solver%solve_packed(mesh=mesh, buf=buf, factor=factor, phi=phi, stat=stat, errmsg=msg, energy=e_num)
      if (stat /= ELISHA_OK) error stop 'AM2b AMR James solve failed'
      diag = solver%diagnostics()

      loc_m = 0.0_R_P
      do b = 1_I4P, nb
         do k = 1_I4P, NB_CELL
            do j = 1_I4P, NB_CELL
               do i = 1_I4P, NB_CELL
                  xyz = block_cell_xyz(emin, dx0, NIJK8, my_c(:, b), i, j, k)
                  loc_m(1) = max(loc_m(1), abs(phi(i, j, k, b) - gaussian_phi_exact(xyz, SIGMA)))
                  loc_m(2) = max(loc_m(2), abs(gaussian_phi_exact(xyz, SIGMA)))
               enddo
            enddo
         enddo
      enddo
      call c%max_real8(loc_m(1:2), stat)
      err_amr(il)   = loc_m(1) / loc_m(2)
      err_w_amr(il) = abs(e_num - w_exact) / abs(w_exact)
      if (write_csv) then
         write(csv_u, '(A,",",I0,",",I0,4(",",ES16.9),",",I0)') &
            'amr_james_2to1', level, nleaf, h_eff, err_amr(il), err_w_amr(il), diag%residual, &
            diag%iterations0 + diag%iterations
      endif
      call solver%destroy
      call mesh%destroy
   enddo
   p_amr = log(err_amr(1) / err_amr(2)) / log(2.0_R_P)
   ok = (p_amr >= 1.85_R_P .and. err_w_amr(2) <= 2.0e-3_R_P)
   write(detail, '(A,F6.3,A,ES9.2)') 'p_phi=', p_amr, ', rel_err_W(AMR l3)=', err_w_amr(2)
   call record_check(c, 'AM2b 2:1 AMR James isolated Gaussian star', ok, detail, n_checks, n_failed)

   ! 3) PRISM wide-D(G) (dg_order = 4) free-space ghosts (ELISHA_BC_FREE_GHOSTS), N = 16, 24, 32 + FFT vs direct parity
   bc_free = ELISHA_BC_FREE_GHOSTS
   fft_vs_dir = 0.0_R_P
   do il = 1_I4P, 3_I4P
      nblk0 = [FREE_NBL(il), FREE_NBL(il), FREE_NBL(il)]
      nx_g  = FREE_NBL(il) * NB_CELL
      h_eff = lb(1) / real(nx_g, R_P)
      call uniform_lattice_blocks(nbl=nblk0, level=0_I4P, rank=c%rank, nranks=c%nranks, all_c=all_c, my_c=my_c)
      nb = size(my_c, dim=2, kind=I4P)
      call mesh%init(NIJK8, NGC, nblk0, lb / real(nx_g, R_P), emin, NO_PER, NO_NULL, my_c, stat, msg)
      call setup_facade(solver=solver, mesh=mesh, cc=c, use_device=use_device, stat=stat, msg=msg, &
                        path=ELISHA_PATH_SPECTRAL, bc=bc_free, dg_order=4_I4P)
      if (stat /= ELISHA_OK) error stop 'AM2b free_ghosts setup failed'

      if (allocated(buf)) deallocate(buf, phi)
      allocate(buf(max(1_I4P, nb * NB_CELL**3)))
      allocate(phi(1 - NGC:NB_CELL + NGC, 1 - NGC:NB_CELL + NGC, 1 - NGC:NB_CELL + NGC, max(1_I4P, nb)))
      buf = 0.0_R_P ; phi = 0.0_R_P
      idx = 0_I4P
      do b = 1_I4P, nb
         do k = 1_I4P, NB_CELL
            do j = 1_I4P, NB_CELL
               do i = 1_I4P, NB_CELL
                  xyz = block_cell_xyz(emin, lb / real(nx_g, R_P), NIJK8, my_c(:, b), i, j, k)
                  idx = idx + 1_I4P
                  buf(idx) = gaussian_rho(xyz, SIGMA)
               enddo
            enddo
         enddo
      enddo
      call solver%solve_packed(mesh=mesh, buf=buf, factor=factor, phi=phi, stat=stat, errmsg=msg, energy=e_num)
      if (stat /= ELISHA_OK) error stop 'AM2b free_ghosts solve failed'
      diag = solver%diagnostics()

      if (il == 1_I4P) then
         call setup_facade(solver=s_dir, mesh=mesh, cc=c, use_device=use_device, stat=stat, msg=msg, &
                           path=ELISHA_PATH_SPECTRAL, bc=bc_free, dg_order=4_I4P, free_direct=.true.)
         if (allocated(phi_dir)) deallocate(phi_dir)
         allocate(phi_dir, mold=phi)
         phi_dir = 0.0_R_P
         call s_dir%solve_packed(mesh=mesh, buf=buf, factor=factor, phi=phi_dir, stat=stat, errmsg=msg)
         loc_m = 0.0_R_P
         do b = 1_I4P, nb
            loc_m(1) = max(loc_m(1), maxval(abs(phi(1:NB_CELL, 1:NB_CELL, 1:NB_CELL, b) - &
                                                phi_dir(1:NB_CELL, 1:NB_CELL, 1:NB_CELL, b))))
            loc_m(2) = max(loc_m(2), maxval(abs(phi_dir(1:NB_CELL, 1:NB_CELL, 1:NB_CELL, b))))
         enddo
         call c%max_real8(loc_m(1:2), stat)
         fft_vs_dir = loc_m(1) / max(tiny(1.0_R_P), loc_m(2))
         call s_dir%destroy
      endif

      loc_m = 0.0_R_P
      do b = 1_I4P, nb
         do k = 1_I4P, NB_CELL
            do j = 1_I4P, NB_CELL
               do i = 1_I4P, NB_CELL
                  xyz = block_cell_xyz(emin, lb / real(nx_g, R_P), NIJK8, my_c(:, b), i, j, k)
                  loc_m(1) = max(loc_m(1), abs(phi(i, j, k, b) - gaussian_phi_exact(xyz, SIGMA)))
                  loc_m(2) = max(loc_m(2), abs(gaussian_phi_exact(xyz, SIGMA)))
               enddo
            enddo
         enddo
      enddo
      call c%max_real8(loc_m(1:2), stat)
      err_fg(il) = loc_m(1) / loc_m(2)
      if (write_csv) then
         write(csv_u, '(A,",",I0,",",I0,4(",",ES16.9),",",I0)') &
            'prism_free_ghosts_dg4', nx_g, size(all_c, dim=2), h_eff, err_fg(il), &
            abs(e_num - w_exact) / abs(w_exact), fft_vs_dir, diag%iterations
      endif
      call solver%destroy
      call mesh%destroy
   enddo
   p_fg = log(err_fg(2) / err_fg(3)) / log(real(FREE_NBL(3), R_P) / real(FREE_NBL(2), R_P))
   ok = (p_fg >= 3.55_R_P .and. fft_vs_dir <= 1.0e-12_R_P)
   write(detail, '(A,F6.3,A,ES9.2)') 'p_phi(dg4)=', p_fg, ', fft_vs_direct=', fft_vs_dir
   call record_check(c, 'AM2b PRISM wide-D(G) p=4 free-space ghosts', ok, detail, n_checks, n_failed)

   if (write_csv) close(csv_u)
   endsubroutine run_am2b_isolated_gaussian

   ! -----------------------------------------------------------------------------------------------------------------
   ! AM2c: 4-Grid (r = 2, N = 16, 32, 64, 128) Non-Tautological Roache GCI Solution Verification & Exact Coverage
   ! -----------------------------------------------------------------------------------------------------------------
   pure function rotated_ellipsoid_c5_rho(xyz, e1, e2, e3) result(rho_val)
   !< Smooth C^5 compactly supported rotated triaxial ellipsoid density cloud via `amos_levelset_ellipsoid`.
   real(R_P), intent(in) :: xyz(3), e1(3), e2(3), e3(3)
   real(R_P)             :: rho_val, xr, yr, zr, phi_ls, gp(3), nrm(3), gn, q, c_val

   xr = dot_product(xyz, e1)
   yr = dot_product(xyz, e2)
   zr = dot_product(xyz, e3)
   call amos_levelset_ellipsoid(x=xr, y=yr, z=zr, cx=0.04_R_P, cy=-0.03_R_P, cz=0.02_R_P, &
                                a=0.82_R_P, b=0.68_R_P, c=0.56_R_P, &
                                phi=phi_ls, grad_phi=gp, normal=nrm, grad_norm=gn)
   ! phi_ls = (x'/a)^2 + (y'/b)^2 + (z'/c)^2 - 1 <= 0 inside the ellipsoid
   if (phi_ls >= 0.0_R_P) then
      rho_val = 0.0_R_P
   else
      q = sqrt(max(0.0_R_P, 1.0_R_P + phi_ls))
      c_val = cos(0.5_R_P * AMOS_PI * q)
      rho_val = (c_val**6) * (1.0_R_P + 0.25_R_P * xr - 0.15_R_P * yr)
   endif
   endfunction rotated_ellipsoid_c5_rho

   subroutine roache_4grid_metrics(j_vals, p_obs, gci21_rel, r_asym)
   !< Compute non-tautological 4-grid (`r = 2`) observed order `p_obs = 0.5*(p_32 + p_21)`, fine-grid relative
   !< `GCI_21` (`F_s = 1.25`), and non-tautological asymptotic ratio `R_asym = r^(p_32 - p_21)` (signed negative if
   !< non-monotone).
   real(R_P), intent(in)  :: j_vals(4) !< Coarse `j_vals(1)` to fine `j_vals(4)`.
   real(R_P), intent(out) :: p_obs, gci21_rel, r_asym
   real(R_P), parameter   :: FS = 1.25_R_P, R = 2.0_R_P
   real(R_P)              :: e43, e32, e21, p32, p21, sgn

   e43 = j_vals(2) - j_vals(1)
   e32 = j_vals(3) - j_vals(2)
   e21 = j_vals(4) - j_vals(3)
   p32 = log(abs(e43) / max(tiny(1.0_R_P), abs(e32))) / log(R)
   p21 = log(abs(e32) / max(tiny(1.0_R_P), abs(e21))) / log(R)
   p_obs = 0.5_R_P * (p32 + p21)
   gci21_rel = (FS * abs(e21)) / (max(tiny(1.0_R_P), (R**max(0.25_R_P, p21) - 1.0_R_P)) * &
                                  max(tiny(1.0_R_P), abs(j_vals(4))))
   sgn = 1.0_R_P
   if (e43 * e32 <= 0.0_R_P .or. e32 * e21 <= 0.0_R_P) sgn = -1.0_R_P
   r_asym = sgn * (R**(p32 - p21))
   endsubroutine roache_4grid_metrics

   subroutine run_am2c_roache_gci(c, use_device, vv_dir, n_checks, n_failed)
   type(elisha_comm_object), intent(in)    :: c
   logical,                  intent(in)    :: use_device
   character(*),             intent(in)    :: vv_dir
   integer(I4P),             intent(inout) :: n_checks
   integer(I4P),             intent(inout) :: n_failed
   integer(I4P), parameter                 :: NGC = 3_I4P
   real(R_P),    parameter                 :: SIGMA = 0.22_R_P
   real(R_P),    parameter                 :: HALF_L = 1.35_R_P
   real(R_P)                               :: emin(3), lb(3), dx0(3), factor, e1(3), e2(3), e3(3), xyz(3)
   real(R_P)                               :: j_ell_w(4), j_ell_p(4), j_gau_w(4), j_gau_p(4), e_num
   real(R_P)                               :: p_obs, gci21, r_asym, w_exact, p_exact, true_rel, cov_ratio
   real(R_P)                               :: probe_pt(3), loc_p(1)
   integer(I4P), allocatable               :: all_c(:, :), my_c(:, :)
   real(R_P),    allocatable               :: buf(:), phi(:, :, :, :)
   type(elisha_mesh_object)                :: mesh
   type(elisha_solver_object)              :: solver
   integer(I4P)                            :: il, level, nbl(3), nb, b, i, j, k, idx, stat, n_list(4)
   character(:), allocatable               :: msg
   character(96)                           :: detail
   integer                                 :: csv_u, ios
   logical                                 :: write_csv, ok_sv, ok_cov

   if (c%rank == 0) write(output_unit, '(A)') 'AM2c: 4-grid (r = 2, N = 16..128) Roache GCI Solution Verification & coverage'
   emin   = [-HALF_L, -HALF_L, -HALF_L]
   lb     = [2.0_R_P * HALF_L, 2.0_R_P * HALF_L, 2.0_R_P * HALF_L]
   dx0    = lb / real(NIJK8, R_P)
   factor = 4.0_R_P * AMOS_PI
   call amos_em_frame_3d(0.42_R_P, 0.31_R_P, e1, e2, e3)
   ! Off-centre grid-aligned vertex (-0.50, +0.25, -0.25)*HALF_L: exact cell corner at every r=2 level N=16..128!
   probe_pt = [-0.50_R_P * HALF_L, 0.25_R_P * HALF_L, -0.25_R_P * HALF_L]

   write_csv = (c%rank == 0 .and. len_trim(vv_dir) > 0 .and. .not. use_device)
   if (write_csv) then
      open(newunit=csv_u, file=trim(vv_dir)//'/amos_roache_gci.csv', status='replace', action='write', iostat=ios)
      if (ios == 0) then
         write(csv_u, '(A)') 'case_name,observable,n1,n2,n3,n4,j1,j2,j3,j4,p_obs,gci21_rel,r_asym,true_err_rel,coverage_ratio'
      else
         write_csv = .false.
      endif
   endif

   do il = 1_I4P, 4_I4P
      level = il
      n_list(il) = NB_CELL * (2_I4P**level)
      nbl = [2_I4P**level, 2_I4P**level, 2_I4P**level]
      call uniform_lattice_blocks(nbl=nbl, level=level, rank=c%rank, nranks=c%nranks, all_c=all_c, my_c=my_c)
      nb = size(my_c, dim=2, kind=I4P)
      call mesh%init(NIJK8, NGC, NBLK1, dx0, emin, NO_PER, NO_NULL, my_c, stat, msg)
      call setup_facade(solver=solver, mesh=mesh, cc=c, use_device=use_device, stat=stat, msg=msg, &
                        path=ELISHA_PATH_SPECTRAL, isolated=.true.)
      if (stat /= ELISHA_OK) error stop 'AM2c setup failed'

      if (allocated(buf)) deallocate(buf, phi)
      allocate(buf(max(1_I4P, nb * NB_CELL**3)))
      allocate(phi(1 - NGC:NB_CELL + NGC, 1 - NGC:NB_CELL + NGC, 1 - NGC:NB_CELL + NGC, max(1_I4P, nb)))

      ! Solve 1: Rotated triaxial C^5 ellipsoid (no closed-form functional -> genuine Solution Verification)
      buf = 0.0_R_P ; phi = 0.0_R_P
      idx = 0_I4P
      do b = 1_I4P, nb
         do k = 1_I4P, NB_CELL
            do j = 1_I4P, NB_CELL
               do i = 1_I4P, NB_CELL
                  xyz = block_cell_xyz(emin, dx0, NIJK8, my_c(:, b), i, j, k)
                  idx = idx + 1_I4P
                  buf(idx) = rotated_ellipsoid_c5_rho(xyz, e1, e2, e3)
               enddo
            enddo
         enddo
      enddo
      call solver%solve_packed(mesh=mesh, buf=buf, factor=factor, phi=phi, stat=stat, errmsg=msg, energy=e_num)
      if (stat /= ELISHA_OK) error stop 'AM2c ellipsoid solve failed'
      j_ell_w(il) = 0.5_R_P * e_num
      call sample_vertex_trilinear(c=c, emin=emin, dx0=dx0, level=level, my_c=my_c, ngc=NGC, phi=phi, &
                                   pt=probe_pt, val=loc_p(1))
      j_ell_p(il) = loc_p(1)

      ! Solve 2: Isolated Gaussian star (closed-form energy & potential -> a posteriori Roache GCI coverage check)
      buf = 0.0_R_P ; phi = 0.0_R_P
      idx = 0_I4P
      do b = 1_I4P, nb
         do k = 1_I4P, NB_CELL
            do j = 1_I4P, NB_CELL
               do i = 1_I4P, NB_CELL
                  xyz = block_cell_xyz(emin, dx0, NIJK8, my_c(:, b), i, j, k)
                  idx = idx + 1_I4P
                  buf(idx) = gaussian_rho(xyz, SIGMA)
               enddo
            enddo
         enddo
      enddo
      call solver%solve_packed(mesh=mesh, buf=buf, factor=factor, phi=phi, stat=stat, errmsg=msg, energy=e_num)
      if (stat /= ELISHA_OK) error stop 'AM2c Gaussian solve failed'
      j_gau_w(il) = 0.5_R_P * e_num
      call sample_vertex_trilinear(c=c, emin=emin, dx0=dx0, level=level, my_c=my_c, ngc=NGC, phi=phi, &
                                   pt=probe_pt, val=loc_p(1))
      j_gau_p(il) = loc_p(1)

      call solver%destroy
      call mesh%destroy
   enddo

   ! 1) Non-tautological Solution Verification on rotated triaxial C^5 ellipsoid
   call roache_4grid_metrics(j_ell_w, p_obs, gci21, r_asym)
   ok_sv = (p_obs >= 1.80_R_P .and. p_obs <= 2.25_R_P .and. r_asym >= 0.80_R_P .and. r_asym <= 1.25_R_P)
   if (write_csv) then
      write(csv_u, '(A,",",A,4(",",I0),9(",",ES16.9))') &
         'triaxial_c5_ellipsoid', 'binding_energy_W', n_list, j_ell_w, p_obs, gci21, r_asym, -1.0_R_P, -1.0_R_P
   endif
   write(detail, '(A,F6.3,A,ES9.2,A,F6.4)') 'W_ell: p_obs=', p_obs, ', GCI21=', gci21, ', R_asym=', r_asym
   call record_check(c, 'AM2c Roache 4-grid SV (rotated triaxial ellipsoid W)', ok_sv, detail, n_checks, n_failed)

   call roache_4grid_metrics(j_ell_p, p_obs, gci21, r_asym)
   ok_sv = (p_obs >= 1.80_R_P .and. p_obs <= 2.25_R_P .and. r_asym >= 0.80_R_P .and. r_asym <= 1.25_R_P)
   if (write_csv) then
      write(csv_u, '(A,",",A,4(",",I0),9(",",ES16.9))') &
         'triaxial_c5_ellipsoid', 'off_axis_phi_probe', n_list, j_ell_p, p_obs, gci21, r_asym, -1.0_R_P, -1.0_R_P
   endif
   write(detail, '(A,F6.3,A,ES9.2,A,F6.4)') 'phi_ell: p_obs=', p_obs, ', GCI21=', gci21, ', R_asym=', r_asym
   call record_check(c, 'AM2c Roache 4-grid SV (rotated triaxial ellipsoid probe)', ok_sv, detail, n_checks, n_failed)

   ! 2) A posteriori exact coverage check on 4-grid Gaussian star
   w_exact = -0.5_R_P / (sqrt(AMOS_PI) * SIGMA)
   call roache_4grid_metrics(j_gau_w, p_obs, gci21, r_asym)
   true_rel  = abs(j_gau_w(4) - w_exact) / abs(w_exact)
   cov_ratio = (gci21 * abs(j_gau_w(4))) / max(tiny(1.0_R_P), abs(j_gau_w(4) - w_exact))
   ok_cov = (p_obs >= 1.85_R_P .and. cov_ratio >= 1.0_R_P)
   if (write_csv) then
      write(csv_u, '(A,",",A,4(",",I0),9(",",ES16.9))') &
         'isolated_gaussian_star', 'binding_energy_W', n_list, j_gau_w, p_obs, gci21, r_asym, true_rel, cov_ratio
   endif
   write(detail, '(A,F6.3,A,F6.3)') 'W_gauss: p_obs=', p_obs, ', GCI21/|E_true|=', cov_ratio
   call record_check(c, 'AM2c Roache GCI exact coverage (Gaussian W)', ok_cov, detail, n_checks, n_failed)

   p_exact = gaussian_phi_exact(probe_pt, SIGMA)
   call roache_4grid_metrics(j_gau_p, p_obs, gci21, r_asym)
   true_rel  = abs(j_gau_p(4) - p_exact) / abs(p_exact)
   cov_ratio = (gci21 * abs(j_gau_p(4))) / max(tiny(1.0_R_P), abs(j_gau_p(4) - p_exact))
   ok_cov = (p_obs >= 1.85_R_P .and. cov_ratio >= 1.0_R_P)
   if (write_csv) then
      write(csv_u, '(A,",",A,4(",",I0),9(",",ES16.9))') &
         'isolated_gaussian_star', 'off_axis_phi_probe', n_list, j_gau_p, p_obs, gci21, r_asym, true_rel, cov_ratio
   endif
   write(detail, '(A,F6.3,A,F6.3)') 'phi_gauss: p_obs=', p_obs, ', GCI21/|E_true|=', cov_ratio
   call record_check(c, 'AM2c Roache GCI exact coverage (Gaussian probe)', ok_cov, detail, n_checks, n_failed)

   if (write_csv) close(csv_u)
   endsubroutine run_am2c_roache_gci

   subroutine sample_vertex_trilinear(c, emin, dx0, level, my_c, ngc, phi, pt, val)
   !< Evaluate `phi` at a fixed grid-aligned block vertex `pt` by averaging the 8 surrounding cell centres (2nd-order,
   !< invariant point across all `r = 2` levels because ghost layers are filled on every block!).
   type(elisha_comm_object), intent(in)  :: c
   real(R_P),                intent(in)  :: emin(3), dx0(3), pt(3)
   integer(I4P),             intent(in)  :: level, my_c(:, :), ngc
   real(R_P),                intent(in)  :: phi(1 - ngc:, 1 - ngc:, 1 - ngc:, 1:)
   real(R_P),                intent(out) :: val
   real(R_P)                             :: cdx(3), bmin(3), bmax(3), acc(2)
   integer(I4P)                          :: nb, b, ivx(3), stat

   cdx = dx0 / real(2_I4P**level, R_P)
   nb  = size(my_c, dim=2, kind=I4P)
   acc = 0.0_R_P
   do b = 1_I4P, nb
      bmin(1) = emin(1) + real(my_c(1, b) * NB_CELL, R_P) * cdx(1)
      bmin(2) = emin(2) + real(my_c(2, b) * NB_CELL, R_P) * cdx(2)
      bmin(3) = emin(3) + real(my_c(3, b) * NB_CELL, R_P) * cdx(3)
      bmax    = bmin + real(NB_CELL, R_P) * cdx
      ! Match the unique block whose upper-or-interior box `[bmin, bmax)` contains `pt + 0.25*cdx`
      if (pt(1) + 0.25_R_P * cdx(1) >= bmin(1) .and. pt(1) + 0.25_R_P * cdx(1) < bmax(1) .and. &
          pt(2) + 0.25_R_P * cdx(2) >= bmin(2) .and. pt(2) + 0.25_R_P * cdx(2) < bmax(2) .and. &
          pt(3) + 0.25_R_P * cdx(3) >= bmin(3) .and. pt(3) + 0.25_R_P * cdx(3) < bmax(3)) then
         ivx = nint((pt - bmin) / cdx, kind=I4P)
         acc(1) = 0.125_R_P * ( &
            phi(ivx(1),     ivx(2),     ivx(3),     b) + phi(ivx(1) + 1, ivx(2),     ivx(3),     b) + &
            phi(ivx(1),     ivx(2) + 1, ivx(3),     b) + phi(ivx(1) + 1, ivx(2) + 1, ivx(3),     b) + &
            phi(ivx(1),     ivx(2),     ivx(3) + 1, b) + phi(ivx(1) + 1, ivx(2),     ivx(3) + 1, b) + &
            phi(ivx(1),     ivx(2) + 1, ivx(3) + 1, b) + phi(ivx(1) + 1, ivx(2) + 1, ivx(3) + 1, b))
         acc(2) = 1.0_R_P
         exit
      endif
   enddo
   call c%sum_real8(acc, stat)
   val = acc(1) / max(1.0_R_P, acc(2))
   endsubroutine sample_vertex_trilinear
endmodule elisha_vv_amos_mod
