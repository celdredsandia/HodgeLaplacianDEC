find_program(SPHINX_BUILD sphinx-build REQUIRED)
add_custom_target(docs
  COMMAND ${SPHINX_BUILD} -W --keep-going -b html ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR}/html
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  COMMENT "Building the Sphinx documentation"
  VERBATIM)
