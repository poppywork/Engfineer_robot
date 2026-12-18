cmake_minimum_required(VERSION 3.8)
project(grasp_generation)
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
ament_python_install_package(grasp_generation)
install(PROGRAMS scripts/grasp_generation DESTINATION lib/grasp_generation)
install(FILES scripts/runtime.sh DESTINATION lib/grasp_generation)
install(DIRECTORY config launch DESTINATION share/grasp_generation PATTERN "__pycache__" EXCLUDE)
if(BUILD_TESTING)
  find_package(ament_cmake_test REQUIRED)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  ament_add_test(test_${PROJECT_NAME}
    COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/test/test_${PROJECT_NAME}.py" -v
    APPEND_ENV "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}"
    GENERATE_RESULT_FOR_RETURN_CODE_ZERO)
endif()
ament_package()
