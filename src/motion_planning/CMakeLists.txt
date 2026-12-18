cmake_minimum_required(VERSION 3.8)
project(motion_planning)
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
ament_python_install_package(motion_planning)
install(PROGRAMS scripts/motion_planning DESTINATION lib/motion_planning)
install(FILES scripts/runtime.sh DESTINATION lib/motion_planning)
install(DIRECTORY config launch DESTINATION share/motion_planning PATTERN "__pycache__" EXCLUDE)
if(BUILD_TESTING)
  find_package(ament_cmake_test REQUIRED)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  ament_add_test(test_${PROJECT_NAME}
    COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/test/test_${PROJECT_NAME}.py" -v
    APPEND_ENV "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}"
    GENERATE_RESULT_FOR_RETURN_CODE_ZERO)
endif()
ament_package()
