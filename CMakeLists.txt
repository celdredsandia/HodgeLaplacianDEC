cmake_minimum_required(VERSION 3.24)
project(HodgeLaplacianDEC VERSION 0.1.0 LANGUAGES C CXX)
cmake_policy(SET CMP0144 NEW) # find_package honours DECLIB_ROOT

option(HODGE_BUILD_LIBRARY "Build the C++ library and CLI (needs PETSc with Kokkos and DecLib)" ON)
option(HODGE_BUILD_TESTS "Build the C++ test suite" ON)
option(HODGE_BUILD_DOCS "Build the Sphinx documentation" OFF)
set(HODGE_WITH_SLEPC "AUTO" CACHE STRING "Use SLEPc for eigensolvers: AUTO, ON or OFF")
set_property(CACHE HODGE_WITH_SLEPC PROPERTY STRINGS AUTO ON OFF)
set(HODGE_MPIEXEC_PREFLAGS "" CACHE STRING "Extra flags for mpiexec in tests (for example --oversubscribe)")

if(HODGE_BUILD_LIBRARY)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)

  # PETSc (and SLEPc) through pkg-config: PKG_CONFIG_PATH=$PETSC_DIR/lib/pkgconfig.
  # Kokkos from the same installation: Kokkos_DIR=$PETSC_DIR/lib/cmake/Kokkos.
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(PETSc REQUIRED IMPORTED_TARGET PETSc)
  find_package(Kokkos REQUIRED)
  find_package(MPI REQUIRED COMPONENTS C CXX)

  if(NOT HODGE_WITH_SLEPC STREQUAL "OFF")
    if(HODGE_WITH_SLEPC STREQUAL "ON")
      pkg_check_modules(SLEPc REQUIRED IMPORTED_TARGET SLEPc)
    else()
      pkg_check_modules(SLEPc QUIET IMPORTED_TARGET SLEPc)
    endif()
  endif()

  list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)
  include(HodgeDecLib)

  add_library(hodge
    src/types.cpp
    src/form_basis.cpp
    src/problem_spec.cpp
    src/options.cpp
    src/mesh_factory.cpp
    src/bc_translator.cpp
    src/manufactured.cpp
    src/coefficient.cpp
    src/discrete_problem.cpp
    src/assembly.cpp
    src/output.cpp
    src/source_solver.cpp
    src/spectrum.cpp
    src/eigen_solver.cpp
  )
  add_library(Hodge::hodge ALIAS hodge)
  target_include_directories(hodge
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
  target_link_libraries(hodge PUBLIC DecLib::declib PkgConfig::PETSc Kokkos::kokkos MPI::MPI_CXX)
  if(TARGET PkgConfig::SLEPc)
    target_link_libraries(hodge PUBLIC PkgConfig::SLEPc)
    target_compile_definitions(hodge PUBLIC HODGE_HAVE_SLEPC=1)
    message(STATUS "HodgeLaplacianDEC: SLEPc ${SLEPc_VERSION} found")
  else()
    message(STATUS "HodgeLaplacianDEC: building without SLEPc (eigensolvers disabled)")
  endif()
  # The source revision, recorded in results files (taken at configure time).
  set(HODGE_REVISION "unknown")
  find_package(Git QUIET)
  if(GIT_FOUND AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/.git)
    execute_process(COMMAND ${GIT_EXECUTABLE} describe --always --dirty --abbrev=12
                    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                    OUTPUT_VARIABLE HODGE_REVISION OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(NOT HODGE_REVISION)
      set(HODGE_REVISION "unknown")
    endif()
  endif()
  set_property(SOURCE src/output.cpp APPEND PROPERTY COMPILE_DEFINITIONS
               HODGE_VERSION="${PROJECT_VERSION}" HODGE_REVISION="${HODGE_REVISION}")
  # Keep the deprecated MPI C++ bindings out (they only produce warnings).
  target_compile_definitions(hodge PUBLIC OMPI_SKIP_MPICXX=1 MPICH_SKIP_MPICXX=1)
  target_compile_options(hodge PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wno-unused-parameter>)

  add_executable(hodge-cli apps/hodge-cli.cpp)
  target_link_libraries(hodge-cli PRIVATE Hodge::hodge)

  include(GNUInstallDirs)
  install(TARGETS hodge hodge-cli)
  install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

  if(HODGE_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
  endif()
endif()

if(HODGE_BUILD_DOCS)
  add_subdirectory(docs)
endif()
