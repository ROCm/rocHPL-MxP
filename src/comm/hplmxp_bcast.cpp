/* ---------------------------------------------------------------------
 * -- High Performance Computing Linpack Benchmark (HPL)
 *    HPL - 2.2 - February 24, 2016
 *    Antoine P. Petitet
 *    University of Tennessee, Knoxville
 *    Innovative Computing Laboratory
 *    (C) Copyright 2000-2008 All Rights Reserved
 *
 *    Modified by: Noel Chalmers
 *    (C) 2018-2022 Advanced Micro Devices, Inc.
 *    See the rocHPL/LICENCE file for details.
 *
 *    SPDX-License-Identifier: (BSD-3-Clause)
 * ---------------------------------------------------------------------
 */

#include "hplmxp.hpp"

template <typename T>
int HPLMXP_bcast(T*           SBUF,
                 int          SCOUNT,
                 int          ROOT,
                 MPI_Comm     COMM,
                 HPLMXP_T_TOP top) {
  /*
   * Purpose
   * =======
   *
   * HPLMXP_bcast is a simple wrapper around  MPI_Bcast.  Its  main  purpose is
   * to  allow for some  experimentation / tuning  of this simple routine.
   * Successful  completion  is  indicated  by  the  returned  error  code
   * HPLMXP_SUCCESS.  In the case of messages of length less than or equal to
   * zero, this function returns immediately.
   *
   * Arguments
   * =========
   *
   * SBUF    (local input)                 T *
   *         On entry, SBUF specifies the starting address of buffer to be
   *         broadcast.
   *
   * SCOUNT  (local input)                 int
   *         On entry,  SCOUNT  specifies  the number of  type T
   *         entries in SBUF. SCOUNT must be at least zero.
   *
   * ROOT    (local input)                 int
   *         On entry, ROOT specifies the rank of the origin process in
   *         the communication space defined by COMM.
   *
   * COMM    (local input)                 MPI_Comm
   *         The MPI communicator identifying the communication space.
   *
   * ---------------------------------------------------------------------
   */

  if(SCOUNT <= 0) return (HPLMXP_SUCCESS);

  int ierr;

  // roctxRangePush("HPLMXP_Bcast");

#ifdef HPLMXP_USE_COLLECTIVES

  ierr = MPI_Bcast(SBUF, SCOUNT, T2MPI<T>::type, ROOT, COMM);

#else

  switch(top) {
    case HPLMXP_1RING_M:
      ierr = HPLMXP_bcast_1rinM(SBUF, SCOUNT, ROOT, COMM);
      break;
    case HPLMXP_1RING:
      ierr = HPLMXP_bcast_1ring(SBUF, SCOUNT, ROOT, COMM);
      break;
    case HPLMXP_2RING_M:
      ierr = HPLMXP_bcast_2rinM(SBUF, SCOUNT, ROOT, COMM);
      break;
    case HPLMXP_2RING:
      ierr = HPLMXP_bcast_2ring(SBUF, SCOUNT, ROOT, COMM);
      break;
    case HPLMXP_BLONG_M:
      ierr = HPLMXP_bcast_blonM(SBUF, SCOUNT, ROOT, COMM);
      break;
    case HPLMXP_BLONG:
      ierr = HPLMXP_bcast_blong(SBUF, SCOUNT, ROOT, COMM);
      break;
    default: ierr = HPLMXP_FAILURE;
  }

#endif

  // roctxRangePop();

  return ((ierr == MPI_SUCCESS ? HPLMXP_SUCCESS : HPLMXP_FAILURE));
}

template int HPLMXP_bcast(double*, int, int, MPI_Comm, HPLMXP_T_TOP top);
template int HPLMXP_bcast(float*, int, int, MPI_Comm, HPLMXP_T_TOP top);
template int HPLMXP_bcast(__half*, int, int, MPI_Comm, HPLMXP_T_TOP top);

template <typename T>
int HPLMXP_bcast_large(T*           SBUF,
                       size_t       SCOUNT,
                       int          ROOT,
                       MPI_Comm     COMM,
                       HPLMXP_T_TOP top) {
  /* Broadcast a buffer whose element count may exceed INT_MAX by splitting
     it into pieces that fit an int count. */
  const size_t piece = static_cast<size_t>(1) << 30;
  while(SCOUNT > 0) {
    const size_t n    = (SCOUNT < piece) ? SCOUNT : piece;
    const int    ierr = HPLMXP_bcast(SBUF, static_cast<int>(n), ROOT, COMM, top);
    if(ierr != HPLMXP_SUCCESS) return ierr;
    SBUF += n;
    SCOUNT -= n;
  }
  return HPLMXP_SUCCESS;
}

template int HPLMXP_bcast_large(double*, size_t, int, MPI_Comm, HPLMXP_T_TOP);
template int HPLMXP_bcast_large(float*, size_t, int, MPI_Comm, HPLMXP_T_TOP);
template int HPLMXP_bcast_large(__half*, size_t, int, MPI_Comm, HPLMXP_T_TOP);

