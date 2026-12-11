# Scan the CPU backend sources to prove they never reference AXCL.
# Fails the test if a forbidden token is found.

if(NOT DEFINED SCAN_DIRS)
  message(FATAL_ERROR "SCAN_DIRS not set")
endif()

set(_forbidden "axcl.h" "axclrt" "axclInit" "AXCL_")

foreach(_dir IN LISTS SCAN_DIRS)
  if(NOT EXISTS "${_dir}")
    message(FATAL_ERROR "scan dir missing: ${_dir}")
  endif()

  file(GLOB_RECURSE _files "${_dir}/*.c" "${_dir}/*.cc" "${_dir}/*.cpp"
                           "${_dir}/*.h" "${_dir}/*.hpp")

  foreach(_file IN LISTS _files)
    file(READ "${_file}" _contents)
    foreach(_token IN LISTS _forbidden)
      string(FIND "${_contents}" "${_token}" _pos)
      if(NOT _pos EQUAL -1)
        message(FATAL_ERROR "forbidden token '${_token}' in ${_file}")
      endif()
    endforeach()
  endforeach()
endforeach()

message(STATUS "no AXCL references in CPU backend sources")
