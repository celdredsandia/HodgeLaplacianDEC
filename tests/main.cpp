// Test driver: PETSc (SLEPc when available, and with it Kokkos and MPI) wraps the whole run, and
// only rank 0 prints GoogleTest output.
#include <gtest/gtest.h>
#include <petscsys.h>
#ifdef HODGE_HAVE_SLEPC
#include <slepcsys.h>
#endif

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
#ifdef HODGE_HAVE_SLEPC
    if (SlepcInitialize(&argc, &argv, nullptr, nullptr)) return 1;
#else
    if (PetscInitialize(&argc, &argv, nullptr, nullptr)) return 1;
#endif
    PetscMPIInt rank;
    MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
    if (rank != 0) {
        auto& listeners = ::testing::UnitTest::GetInstance()->listeners();
        delete listeners.Release(listeners.default_result_printer());
    }
    int result = RUN_ALL_TESTS();
    // A failure on any rank fails the run.
    MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPI_INT, MPI_MAX, PETSC_COMM_WORLD);
#ifdef HODGE_HAVE_SLEPC
    SlepcFinalize();
#else
    PetscFinalize();
#endif
    return result;
}
