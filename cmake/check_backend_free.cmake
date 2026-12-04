# Fails if a source or header other than the mesh factory names DecLib's
# structured backend (declib/stag headers or the declib::stag namespace), so
# the generic layers stay ready for an unstructured backend.
#   cmake -DROOT=<source dir> -P check_backend_free.cmake
cmake_policy(SET CMP0057 NEW)
file(GLOB files "${ROOT}/src/*.cpp" "${ROOT}/include/hodge/*.hpp" "${ROOT}/apps/*.cpp")
set(allowed "${ROOT}/src/mesh_factory.cpp")
set(bad "")
foreach(f IN LISTS files)
  if(f IN_LIST allowed)
    continue()
  endif()
  file(STRINGS "${f}" hits REGEX "declib/stag/|declib::stag|stag::")
  if(hits)
    list(APPEND bad "${f}: ${hits}")
  endif()
endforeach()
if(bad)
  list(JOIN bad "\n" msg)
  message(FATAL_ERROR "structured-backend code outside the mesh factory:\n${msg}")
endif()
message(STATUS "generic layers are backend-free (${ROOT})")
