cmake_minimum_required(VERSION 3.10)
project(matrixifier)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find OpenCV and all required components, including freetype
find_package(OpenCV REQUIRED COMPONENTS core highgui imgproc videoio freetype)

# Find Threads for the multi-threaded version
find_package(Threads REQUIRED)

message(STATUS "OpenCV libraries found: ${OpenCV_LIBS}")

include_directories(${OpenCV_INCLUDE_DIRS})

add_executable(matrixifier main.cpp)

# This command will copy the Fonts directory to the build directory after the executable is built.
add_custom_command(TARGET matrixifier POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
    "${CMAKE_CURRENT_SOURCE_DIR}/Fonts"
    "$<TARGET_FILE_DIR:matrixifier>/Fonts"
    COMMENT "Copying Fonts directory to build directory..."
)

# Link against OpenCV and Threads
target_link_libraries(matrixifier ${OpenCV_LIBS} Threads::Threads)
