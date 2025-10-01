cmake_minimum_required(VERSION 3.10)
project(matrixifier_opencl)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find OpenCL
find_package(OpenCL REQUIRED)

# Find OpenCV and required components
find_package(OpenCV REQUIRED COMPONENTS core highgui imgproc videoio freetype)

message(STATUS "OpenCL libraries found: ${OpenCL_LIBRARIES}")
message(STATUS "OpenCL include dir: ${OpenCL_INCLUDE_DIRS}")
message(STATUS "OpenCV libraries found: ${OpenCV_LIBS}")

include_directories(
    ${OpenCV_INCLUDE_DIRS}
    ${OpenCL_INCLUDE_DIRS}
)

add_executable(matrixifier_opencl main_opencl.cpp)

# This command copies Fonts and the kernel file to the build directory
add_custom_command(TARGET matrixifier_opencl POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
    "${CMAKE_CURRENT_SOURCE_DIR}/Fonts"
    "$<TARGET_FILE_DIR:matrixifier_opencl>/Fonts"
    COMMENT "Copying Fonts directory..."
)
add_custom_command(TARGET matrixifier_opencl POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy
    "${CMAKE_CURRENT_SOURCE_DIR}/ascii_kernel.cl"
    "$<TARGET_FILE_DIR:matrixifier_opencl>/ascii_kernel.cl"
    COMMENT "Copying OpenCL kernel..."
)


# Link against OpenCV and OpenCL
target_link_libraries(matrixifier_opencl 
    ${OpenCV_LIBS} 
    ${OpenCL_LIBRARIES}
)
