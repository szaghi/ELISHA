program elisha_vv_amos_mpi
!< External-oracle AMOS V&V driver for ELISHA (MPI, serial `-DELISHA_NO_MPI`, and `--device` OpenACC/cuFFT).
#ifndef ELISHA_NO_MPI
use mpi
#endif
use, intrinsic :: iso_fortran_env, only : output_unit
use, intrinsic :: ieee_exceptions, only : ieee_overflow, ieee_divide_by_zero, ieee_invalid, &
                                          ieee_flag_type, ieee_get_halting_mode, ieee_set_halting_mode
use elisha, only : I4P, R_P, ELISHA_OK, elisha_comm_object
use elisha_vv_amos_mod, only : run_elisha_vv_amos
#ifdef _CUFFT
use elisha_vv_amos_mod, only : select_amos_gpu_device
#endif
implicit none

type(ieee_flag_type), parameter :: USUAL_FLAGS(3) = [ieee_overflow, ieee_divide_by_zero, ieee_invalid]
type(elisha_comm_object)        :: c
logical                         :: halting(3), use_device
integer(I4P)                    :: a, stat, n_checks, n_failed
integer                         :: ierr, world, env_len, env_stat
character(256)                  :: arg, vv_dir
character(:), allocatable       :: msg
real(R_P)                       :: t0
#ifdef _CUFFT
logical                         :: dev_ok
#endif

use_device = .false.
vv_dir = ''
call get_environment_variable('ELISHA_VV_DIR', vv_dir, length=env_len, status=env_stat)
if (env_stat /= 0 .or. env_len <= 0) vv_dir = ''

a = 0_I4P
do while (a < command_argument_count())
   a = a + 1_I4P
   call get_command_argument(a, arg)
   select case (trim(arg))
   case ('--device')
      use_device = .true.
   case ('--vv-dir')
      a = a + 1_I4P
      call get_command_argument(a, vv_dir)
   case default
      write(output_unit, '(A)') 'elisha_vv_amos_mpi: unknown argument "' // trim(arg) // '"'
      error stop 2
   endselect
enddo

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
if (stat /= ELISHA_OK) then
   write(output_unit, '(A)') 'elisha_vv_amos_mpi: comm init failed: ' // msg
   error stop 1
endif

if (use_device) then
#ifdef _CUFFT
   call select_amos_gpu_device(c, dev_ok)
   if (.not. dev_ok) error stop 1
#else
   if (c%rank == 0) write(output_unit, '(A)') 'elisha_vv_amos_mpi: --device requires tests-nvf-oac (-D_CUFFT)'
   call c%destroy(stat)
#ifndef ELISHA_NO_MPI
   call MPI_FINALIZE(ierr)
#endif
   error stop 2
#endif
endif

t0 = c%wtime()
call run_elisha_vv_amos(c=c, use_device=use_device, vv_dir=trim(vv_dir), n_checks=n_checks, n_failed=n_failed)

if (c%rank == 0) then
   if (n_failed == 0_I4P) then
      write(output_unit, '(A,I0,A,I0,A,F7.2,A)') &
         'elisha_vv_amos_mpi: PASSED (', n_checks, ' checks, np ', c%nranks, ', ', c%wtime() - t0, ' s)'
   else
      write(output_unit, '(A,I0,A,I0,A)') &
         'elisha_vv_amos_mpi: FAILED (', n_failed, ' of ', n_checks, ' checks failed)'
   endif
endif

call c%destroy(stat)
#ifndef ELISHA_NO_MPI
call MPI_FINALIZE(ierr)
#endif
if (n_failed /= 0_I4P) error stop 1
endprogram elisha_vv_amos_mpi
