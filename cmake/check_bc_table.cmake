# Fails if the committed boundary-condition table differs from the CLI output.
# Usage: cmake -DCLI=<hodge-cli> -DREF=<docs/theory/bc-table.md> -P check_bc_table.cmake
execute_process(COMMAND "${CLI}" -hodge_bc_table OUTPUT_VARIABLE out RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "hodge-cli -hodge_bc_table failed (${rc})")
endif()
file(READ "${REF}" ref)
if(NOT out STREQUAL ref)
  message(FATAL_ERROR "${REF} is out of date; regenerate it with: hodge-cli -hodge_bc_table > ${REF}")
endif()
