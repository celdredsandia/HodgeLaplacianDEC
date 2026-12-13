# Provides the target DecLib::declib, trying in order:
#
#  1. an exported CMake package (find_package(DecLib CONFIG)), once DecLib
#     installs one;
#  2. an installed DecLib under DECLIB_ROOT (CMake or environment variable):
#     DECLIB_ROOT/lib/libdeclib.{a,so} and DECLIB_ROOT/include/declib/;
#  3. a DecLib source tree: DECLIB_SOURCE_DIR, or a checkout of
#     HODGE_DECLIB_GIT_TAG fetched from GitHub, built as a subproject.
#
# DecLib currently installs its library and headers but no package file, so
# (2) is what cloud sessions and CI use after building DecLib once.

set(HODGE_DECLIB_GIT_REPOSITORY "https://github.com/celdredsandia/DecLib.git"
    CACHE STRING "DecLib repository fetched when no installed DecLib is found")
set(HODGE_DECLIB_GIT_TAG "main" CACHE STRING "DecLib branch, tag or commit to fetch")

find_package(DecLib CONFIG QUIET)

if(NOT TARGET DecLib::declib)
  if(NOT DECLIB_ROOT AND DEFINED ENV{DECLIB_ROOT})
    set(DECLIB_ROOT "$ENV{DECLIB_ROOT}")
  endif()
  if(DECLIB_ROOT)
    find_library(DECLIB_LIBRARY NAMES declib HINTS "${DECLIB_ROOT}" PATH_SUFFIXES lib lib64 NO_DEFAULT_PATH)
    find_path(DECLIB_INCLUDE_DIR declib/declib.hpp HINTS "${DECLIB_ROOT}" PATH_SUFFIXES include NO_DEFAULT_PATH)
  endif()
  if(DECLIB_LIBRARY AND DECLIB_INCLUDE_DIR)
    add_library(DecLib::declib UNKNOWN IMPORTED)
    set_target_properties(DecLib::declib PROPERTIES
      IMPORTED_LOCATION "${DECLIB_LIBRARY}"
      INTERFACE_INCLUDE_DIRECTORIES "${DECLIB_INCLUDE_DIR}"
      INTERFACE_LINK_LIBRARIES "PkgConfig::PETSc;Kokkos::kokkos;MPI::MPI_CXX")
    message(STATUS "HodgeLaplacianDEC: using installed DecLib ${DECLIB_LIBRARY}")
  else()
    include(FetchContent)
    set(DECLIB_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(DECLIB_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(DECLIB_BUILD_PYTHON OFF CACHE BOOL "" FORCE)
    set(DECLIB_BUILD_DOCS OFF CACHE BOOL "" FORCE)
    if(DECLIB_SOURCE_DIR)
      message(STATUS "HodgeLaplacianDEC: building DecLib from ${DECLIB_SOURCE_DIR}")
      add_subdirectory("${DECLIB_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/_deps/declib-build" EXCLUDE_FROM_ALL)
    else()
      message(STATUS "HodgeLaplacianDEC: fetching DecLib ${HODGE_DECLIB_GIT_TAG}")
      # A shallow clone can fetch a branch or tag but not a commit hash.
      set(_hodge_declib_shallow TRUE)
      if(HODGE_DECLIB_GIT_TAG MATCHES "^[0-9a-f]+$")
        set(_hodge_declib_shallow FALSE)
      endif()
      FetchContent_Declare(declib
        GIT_REPOSITORY "${HODGE_DECLIB_GIT_REPOSITORY}"
        GIT_TAG "${HODGE_DECLIB_GIT_TAG}"
        GIT_SHALLOW ${_hodge_declib_shallow})
      FetchContent_MakeAvailable(declib)
    endif()
  endif()
endif()
