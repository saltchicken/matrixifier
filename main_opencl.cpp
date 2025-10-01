// main_opencl.cpp
#define CL_HPP_TARGET_OPENCL_VERSION 200
#include <CL/cl2.hpp> // Using the C++ wrapper for OpenCL

#include <iostream>
#include <string>
#include <vector>
#include <fstream>
#include <opencv2/opencv.hpp>
#include <opencv2/freetype.hpp>

// --- SETTINGS ---
const int WIDTH = 1920;
const int HEIGHT = 1080;

const int RESIZED_WIDTH = 240;
const int RESIZED_HEIGHT = 135;
const double ROW_SPACING = static_cast<double>(HEIGHT) / RESIZED_HEIGHT;
const int CAP_INPUT = 0;

const std::string ASCII_CHARS = " .,':;clxokXOdO0KN";

// Helper function to load kernel source from file
std::string loadKernelSource(const std::string& filename) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "ERROR: Could not open kernel file: " << filename << std::endl;
        exit(1);
    }
    return std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
}

int main() {
    // --- OPENCL SETUP ---
    cl::Platform platform = cl::Platform::getDefault();
    std::vector<cl::Device> devices;
    platform.getDevices(CL_DEVICE_TYPE_GPU, &devices);
    if (devices.empty()) {
        std::cerr << "No GPU devices found. Check OpenCL installation." << std::endl;
        return -1;
    }
    cl::Device device = devices.front();
    std::cout << "Using OpenCL device: " << device.getInfo<CL_DEVICE_NAME>() << std::endl;

    cl::Context context(device);
    cl::CommandQueue queue(context, device);

    // Load and build the kernel
    std::string kernel_source = loadKernelSource("ascii_kernel.cl");
    cl::Program program(context, kernel_source);
    if (program.build({device}) != CL_SUCCESS) {
        std::cerr << "Error building kernel: " << program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(device) << std::endl;
        return -1;
    }
    cl::Kernel kernel(program, "convert_to_ascii");

    // --- OPENCV & FONT SETUP ---
    cv::VideoCapture cap(CAP_INPUT);
    if (!cap.isOpened()) {
        std::cerr << "ERROR: Could not open camera." << std::endl;
        return -1;
    }

    cv::Ptr<cv::freetype::FreeType2> ft2;
    try {
        ft2 = cv::freetype::createFreeType2();
        ft2->loadFontData("./Fonts/ANDALEMO.ttf", 0);
    } catch (const cv::Exception& e) {
        std::cerr << "ERROR: Could not load font. Make sure ./Fonts/ANDALEMO.ttf exists." << std::endl;
        return -1;
    }
    int font_height_pixels = static_cast<int>(ROW_SPACING);

    // --- OPENCL BUFFERS ---
    // These buffers live on the GPU. We only create them once.
    size_t image_size_bytes = RESIZED_WIDTH * RESIZED_HEIGHT * sizeof(unsigned char);
    size_t text_size_bytes = RESIZED_WIDTH * RESIZED_HEIGHT * sizeof(char);

    cl::Buffer image_in_buf(context, CL_MEM_READ_ONLY, image_size_bytes);
    cl::Buffer ascii_map_buf(context, CL_MEM_READ_ONLY, ASCII_CHARS.size());
    cl::Buffer text_out_buf(context, CL_MEM_WRITE_ONLY, text_size_bytes);

    // Copy the ASCII character map to the GPU once, as it never changes.
    queue.enqueueWriteBuffer(ascii_map_buf, CL_TRUE, 0, ASCII_CHARS.size(), ASCII_CHARS.c_str());

    // Set constant kernel arguments
    kernel.setArg(1, ascii_map_buf);
    kernel.setArg(2, static_cast<int>(ASCII_CHARS.length()));
    kernel.setArg(3, RESIZED_WIDTH);
    kernel.setArg(4, text_out_buf);

    // --- MAIN LOOP ---
    cv::namedWindow("Matrixifier OpenCL", cv::WINDOW_AUTOSIZE);
    cv::Mat frame, resized, gray;
    std::vector<char> ascii_result(RESIZED_WIDTH * RESIZED_HEIGHT);

    while (true) {
        if (!cap.read(frame) || frame.empty()) {
            std::cout << "Video stream ended." << std::endl;
            break;
        }

        // 1. Pre-process frame on CPU
        cv::resize(frame, resized, cv::Size(RESIZED_WIDTH, RESIZED_HEIGHT));
        cv::cvtColor(resized, gray, cv::COLOR_BGR2GRAY);

        // 2. Send data to GPU and run kernel
        queue.enqueueWriteBuffer(image_in_buf, CL_TRUE, 0, image_size_bytes, gray.data);
        kernel.setArg(0, image_in_buf);
        
        // Execute the kernel for each pixel
        queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(RESIZED_WIDTH * RESIZED_HEIGHT), cl::NullRange);

        // 3. Read results back from GPU
        queue.enqueueReadBuffer(text_out_buf, CL_TRUE, 0, text_size_bytes, ascii_result.data());
        
        // 4. Render the output frame on CPU
        cv::Mat outputFrame = cv::Mat::zeros(HEIGHT, WIDTH, CV_8UC3);
        for (int i = 0; i < RESIZED_HEIGHT; ++i) {
            // Extract one row of ASCII characters from the flat result vector
            std::string row_str(ascii_result.begin() + i * RESIZED_WIDTH, ascii_result.begin() + (i + 1) * RESIZED_WIDTH);
            cv::Point textOrg(0, static_cast<int>((i + 1) * ROW_SPACING));
            ft2->putText(outputFrame, row_str, textOrg, font_height_pixels, cv::Scalar(0, 255, 0), -1, cv::LINE_AA, true);
        }

        cv::imshow("Matrixifier OpenCL", outputFrame);

        if (cv::waitKey(1) == 27) { // ESC key
            break;
        }
    }

    // --- CLEANUP ---
    cap.release();
    cv::destroyAllWindows();
    return 0;
}
