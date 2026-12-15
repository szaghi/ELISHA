!< ELISHA benchmark: free-space ghosts (E3c) at production size, the FFT convolution (ELISHA #8) against the direct sum.
program elisha_bench_free_mpi
!< ELISHA benchmark: free-space ghosts (E3c) at production size, the FFT convolution (ELISHA #8) against the direct sum.
!<
!< One uniform lattice of `nblk` blocks of `nijk` cells, the wide D(G) of order `p` with free-space ghosts on every
!< face (PRISM's t0 solve of a field with open faces: a localized source, as a coil's current), solved through
!< `initialize_blocks` + `solve_blocks`, timed (`solve_blocks` wall, the slowest rank). The same solve with zero-ghost
!< faces gives the CG's share; the difference is the ghosts'. `--direct` takes the direct sum (O(ghost cells x cells):
!< only on small lattices), `--compare` both ways and their max difference relative to the potential. `--device` (the
!< device build only, `bench-free-nvf-oac`): the cuFFT backend.
!<
!< Usage: `mpirun -np N exe-bench-free/elisha_bench_free_mpi [--nblk a b c] [--nijk a b c] [--p p] [--gw g]
!<         [--direct | --compare] [--device]`
!< Default: 8 x 8 x 8 blocks of 17 x 17 x 22 cells (the magnetic nozzle of ADAM's PRISM at half resolution per axis),
!< p = 6, gw = 3.
#ifndef ELISHA_NO_MPI
use mpi
#endif
#ifdef _CUFFT
use openacc
use elisha_device, only : elisha_spectral_solver_cufft_object
#endif
use penf, only : I4P, str
use elisha, only : R_P, ELISHA_OK, ELISHA_BC_FREE_GHOSTS, ELISHA_BC_ZERO_GHOSTS, elisha_comm_object, &
                   elisha_spectral_solver_object
implicit none
type(elisha_comm_object)  :: c                !< Communication context.
integer(I4P)              :: nblk(3), nijk(3), p, gw, ncell(3), nbl, stat, a, b, i, j, k, cc, n_ !< Sizes, counters.
logical                   :: direct, compare, device !< Options.
integer(I4P), allocatable :: coords(:,:)      !< This rank's block coordinates.
real(R_P),    allocatable :: buf(:), out(:,:) !< Packed source, potentials.
real(R_P)                 :: dxyz(3), r2, t(3), e(2) !< Spacing, squared distance, times, difference.
character(256)            :: arg              !< Command argument.
character(:), allocatable :: msg              !< Message.
integer                   :: ierr, world      !< MPI.

nblk = [8, 8, 8] ; nijk = [17, 17, 22] ; p = 6 ; gw = 3 ; direct = .false. ; compare = .false. ; device = .false.
a = 0
do while (a < command_argument_count())
   a = a + 1
   call get_command_argument(a, arg)
   select case(trim(arg))
   case('--nblk') ; call next3(nblk)
   case('--nijk') ; call next3(nijk)
   case('--p')    ; a = a + 1 ; call get_command_argument(a, arg) ; read(arg, *) p
   case('--gw')   ; a = a + 1 ; call get_command_argument(a, arg) ; read(arg, *) gw
   case('--direct')  ; direct = .true.
   case('--compare') ; compare = .true.
   case('--device')  ; device = .true.
   case default
      print '(A)', 'elisha_bench_free_mpi: unknown argument "'//trim(arg)//'"' ; error stop 2
   endselect
enddo
#ifndef ELISHA_NO_MPI
call MPI_INIT(ierr)
world = MPI_COMM_WORLD
#else
ierr = 0 ; world = 0
#endif
#ifdef _CUFFT
if (device) call acc_set_device_num(mod(local_rank(), max(acc_get_num_devices(acc_device_nvidia), 1)), acc_device_nvidia)
#else
if (device) then
   print '(A)', 'elisha_bench_free_mpi: --device needs the device build' ; error stop 2
endif
#endif
call c%init(world, stat, msg)
ncell = nblk * nijk
dxyz = 1._R_P / maxval(ncell)
nbl = 0
do n_=0, product(nblk)-1
   if (mod(n_, c%nranks) == c%rank) nbl = nbl + 1
enddo
allocate(coords(3,max(nbl,1)))
b = 0
do n_=0, product(nblk)-1
   if (mod(n_, c%nranks) /= c%rank) cycle
   b = b + 1
   coords(:,b) = [mod(n_, nblk(1)), mod(n_ / nblk(1), nblk(2)), n_ / (nblk(1) * nblk(2))]
enddo
allocate(buf(max(nbl*product(nijk),1)), out(max(nbl*product(nijk+2*gw),1),2))
cc = 0
do b=1, nbl ! a ring of current off the centre: localized, as a coil's
   do k=1, nijk(3)
      do j=1, nijk(2)
         do i=1, nijk(1)
            cc = cc + 1
            associate(x=>(real(coords(:,b) * nijk + [i, j, k], R_P) - 0.5_R_P) * dxyz, h=>ncell * dxyz)
            r2 = (sqrt((x(1) - 0.5_R_P * h(1))**2 + (x(2) - 0.5_R_P * h(2))**2) - 0.1_R_P * h(1))**2 + &
                 (x(3) - 0.4_R_P * h(3))**2
            endassociate
            buf(cc) = exp(-r2 / (2._R_P * (3._R_P * dxyz(1))**2))
         enddo
      enddo
   enddo
enddo
if (c%rank == 0) print '(A)', 'elisha_bench_free_mpi: '//trim(str(ncell(1), .true.))//' x '//                   &
   trim(str(ncell(2), .true.))//' x '//trim(str(ncell(3), .true.))//' cells, '//trim(str(product(nblk), .true.))// &
   ' blocks, p = '//trim(str(p, .true.))//', gw = '//trim(str(gw, .true.))//', np '//trim(str(c%nranks, .true.))//  &
   merge(', device', '        ', device)
t(1) = run(ELISHA_BC_ZERO_GHOSTS, .false., 2)
if (c%rank == 0) print '(A,F10.2,A)', '   zero ghosts (the CG alone)         ', t(1), ' s'
if (compare .or. .not.direct) then
   t(2) = run(ELISHA_BC_FREE_GHOSTS, .false., 1)
   if (c%rank == 0) print '(A,F10.2,A,F10.2,A)', '   free ghosts, FFT                   ', t(2), ' s (ghosts ', &
      t(2) - t(1), ' s)'
endif
if (compare .or. direct) then
   t(3) = run(ELISHA_BC_FREE_GHOSTS, .true., 2)
   if (c%rank == 0) print '(A,F10.2,A,F10.2,A)', '   free ghosts, direct sum            ', t(3), ' s (ghosts ', &
      t(3) - t(1), ' s)'
endif
if (compare) then
   e = [maxval(abs(out(:,1) - out(:,2))), maxval(abs(out(:,2)))]
   call c%max_real8(e, stat)
   if (c%rank == 0) print '(A,ES10.3)', '   max |FFT - direct| / max |phi|     ', e(1) / e(2)
endif
#ifndef ELISHA_NO_MPI
call MPI_FINALIZE(ierr)
#endif
contains
   function run(kind, direct_, slot) result(wall)
   !< One setup and solve with `kind` on every face; the slowest rank's solve_blocks wall (s).
   integer(I4P), intent(in) :: kind    !< Face kind.
   logical,      intent(in) :: direct_ !< The direct sum.
   integer(I4P), intent(in) :: slot    !< Column of `out`.
   real(R_P)                :: wall    !< Wall time.
   class(elisha_spectral_solver_object), allocatable :: s !< Solver.
   integer(I4P)             :: bc(2,3) !< Kinds.
   real(R_P)                :: w(1)    !< Wall, reduced.
   logical, parameter       :: NO_NULL(3)=[.false., .false., .false.] !< No null axis.

#ifdef _CUFFT
   if (device) then
      allocate(elisha_spectral_solver_cufft_object :: s)
   else
      allocate(elisha_spectral_solver_object :: s)
   endif
#else
   allocate(elisha_spectral_solver_object :: s)
#endif
   bc = kind
   call s%initialize_blocks(nblk=nblk, nijk=nijk, ngc=gw, dxyz=dxyz, level=0_I4P, null_xyz=NO_NULL, isolated=.false., &
                            comm=c, stat=stat, errmsg=msg, bc=bc, dg_order=p)
   if (stat /= ELISHA_OK) then
      print '(A)', 'elisha_bench_free_mpi: initialize_blocks: '//msg ; error stop 1
   endif
   s%free_direct = direct_
   w = c%wtime()
   call s%solve_blocks(nbl=nbl, coords=coords, buf=buf, factor=1._R_P, gw=gw, out=out(:,slot), stat=stat, errmsg=msg)
   w = c%wtime() - w
   if (stat /= ELISHA_OK) then
      print '(A)', 'elisha_bench_free_mpi: solve_blocks: '//msg ; error stop 1
   endif
   if (c%rank == 0) print '(A,I0,A,ES10.3)', '      CG iterations ', s%iterations, ', residual ', s%residual
   call c%max_real8(w, stat)
   wall = w(1)
   call s%destroy
   endfunction run

   subroutine next3(v)
   !< The next three command arguments into v.
   integer(I4P), intent(out) :: v(3) !< Values.
   integer                   :: d    !< Counter.

   do d=1, 3
      a = a + 1 ; call get_command_argument(a, arg) ; read(arg, *) v(d)
   enddo
   endsubroutine next3

   function local_rank() result(r)
   !< The node-local rank (OMPI_COMM_WORLD_LOCAL_RANK, SLURM_LOCALID), 0 if neither is set.
   integer :: r       !< Rank.
   integer :: l, st   !< Length, status.
   character(16) :: v !< Value.

   r = 0
   call get_environment_variable('OMPI_COMM_WORLD_LOCAL_RANK', v, l, st)
   if (st /= 0) call get_environment_variable('SLURM_LOCALID', v, l, st)
   if (st == 0) read(v, *) r
   endfunction local_rank
endprogram elisha_bench_free_mpi
