# Use an installed GoogleTest when there is one, otherwise fetch it.
find_package(GTest 1.11 QUIET)
if(NOT GTest_FOUND)
  include(FetchContent)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    URL_HASH SHA256=7b42b4d6ed48810c5362c265a17faebe90dc2373c885e5216439d37927f02926
    DOWNLOAD_EXTRACT_TIMESTAMP ON)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
endif()

add_executable(hodge_tests
  main.cpp
  test_basis.cpp
  test_spec.cpp
  test_manufactured.cpp
  test_bc_plan.cpp
  test_bc_solve.cpp
  test_source.cpp
  test_output.cpp
  test_eigen.cpp
  test_mesh_factory.cpp
  test_coefficient.cpp
)
target_link_libraries(hodge_tests PRIVATE Hodge::hodge GTest::gtest)

# Every C++ test runs on 1, 2 and 4 ranks.
foreach(np 1 2 4)
  add_test(NAME hodge_tests_np${np}
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} ${HODGE_MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:hodge_tests>)
  set_tests_properties(hodge_tests_np${np} PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1" PROCESSORS ${np})
endforeach()

# The CLI runs end to end.
add_test(NAME cli_describe COMMAND hodge-cli -hodge_dim 2 -hodge_k 1 -hodge_bc_x_low essential -hodge_bc_x_high natural)
add_test(NAME cli_bc_table COMMAND hodge-cli -hodge_bc_table)
add_test(NAME cli_solve COMMAND hodge-cli -hodge_dim 2 -hodge_k 1 -hodge_orientation twisted
                                -hodge_bc_x_low essential -hodge_bc_x_high natural -hodge_cells 8 -hodge_levels 2 -hodge_solve)
if(DECLIB_PETSC_HAS_HDF5)
  add_test(NAME cli_output COMMAND hodge-cli -hodge_dim 2 -hodge_k 1 -hodge_bc_x essential -hodge_bc_y natural
                                  -hodge_bc_data inhomogeneous -hodge_cells 8 -hodge_levels 2 -hodge_solve
                                  -hodge_output cli_output.h5)
  set_tests_properties(cli_output PROPERTIES PASS_REGULAR_EXPRESSION "wrote cli_output.h5 and cli_output.xmf")
endif()
if(TARGET PkgConfig::SLEPc)
  add_test(NAME cli_eigen COMMAND hodge-cli -hodge_problem eigen -hodge_dim 2 -hodge_k 1 -hodge_formulation mixed
                                 -hodge_bc_x essential -hodge_bc_y periodic -hodge_cells 8 -hodge_levels 2
                                 -hodge_eigen_count 6 -hodge_solve)
  set_tests_properties(cli_eigen PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1" PASS_REGULAR_EXPRESSION "angle_r")
endif()
# hodge-flow (Python): unit tests, and end-to-end runs of hodge-cli when it can
# write results files and solve eigenproblems.
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_FOUND)
  execute_process(COMMAND ${Python3_EXECUTABLE} -c "import pytest, yaml, jsonschema, h5py, numpy, matplotlib"
                  RESULT_VARIABLE HODGE_FLOW_DEPS OUTPUT_QUIET ERROR_QUIET)
  if(HODGE_FLOW_DEPS EQUAL 0)
    # declib.post (field errors and field plots) is pure Python in DecLib's
    # python/ folder: use the DecLib source tree when it has it.
    set(HODGE_DECLIB_PYTHON_DIR "" CACHE PATH "DecLib's python/ folder (for declib.post); found from the DecLib sources if empty")
    set(hodge_declib_python "${HODGE_DECLIB_PYTHON_DIR}")
    if(NOT hodge_declib_python)
      foreach(dir "${DECLIB_SOURCE_DIR}" "${declib_SOURCE_DIR}")
        if(dir AND EXISTS "${dir}/python/declib/post/__init__.py")
          set(hodge_declib_python "${dir}/python")
          break()
        endif()
      endforeach()
    endif()
    set(hodge_flow_path "${PROJECT_SOURCE_DIR}/python")
    if(hodge_declib_python)
      string(APPEND hodge_flow_path ":${hodge_declib_python}")
      message(STATUS "HodgeLaplacianDEC: hodge-flow tests use declib.post from ${hodge_declib_python}")
    else()
      message(STATUS "HodgeLaplacianDEC: declib.post not found; hodge-flow field tests will be skipped "
                     "(set HODGE_DECLIB_PYTHON_DIR)")
    endif()
    set(hodge_flow_env "OMP_NUM_THREADS=1" "MPLBACKEND=Agg" "PYTHONPATH=${hodge_flow_path}")
    if(DECLIB_PETSC_HAS_HDF5 AND TARGET PkgConfig::SLEPc)
      list(APPEND hodge_flow_env "HODGE_CLI=$<TARGET_FILE:hodge-cli>")
    endif()
    add_test(NAME hodge_flow
             COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider ${PROJECT_SOURCE_DIR}/python/tests
             WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
    set_tests_properties(hodge_flow PROPERTIES ENVIRONMENT "${hodge_flow_env}")
  else()
    message(STATUS "HodgeLaplacianDEC: hodge-flow tests disabled "
                   "(needs pytest, pyyaml, jsonschema, h5py, numpy and matplotlib)")
  endif()
endif()

# Only the mesh factory may know about the structured backend (AGENTS.md).
add_test(NAME generic_layers_backend_free
         COMMAND ${CMAKE_COMMAND} -DROOT=${PROJECT_SOURCE_DIR} -P ${PROJECT_SOURCE_DIR}/cmake/check_backend_free.cmake)

add_test(NAME docs_bc_table_in_sync
         COMMAND ${CMAKE_COMMAND} -DCLI=$<TARGET_FILE:hodge-cli> -DREF=${PROJECT_SOURCE_DIR}/docs/theory/bc-table.md
                 -P ${PROJECT_SOURCE_DIR}/cmake/check_bc_table.cmake)
set_tests_properties(cli_describe cli_bc_table cli_solve docs_bc_table_in_sync PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
