// main.cpp
#include <iostream>
#include <string>
#include <vector>
#include <thread>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <opencv2/opencv.hpp>
#include <opencv2/freetype.hpp>

// --- SETTINGS ---
const int WIDTH = 1920;
const int HEIGHT = 1080;
const int FPS = 30;

const int RESIZED_WIDTH = 240;
const int RESIZED_HEIGHT = 135;
const double ROW_SPACING = static_cast<double>(HEIGHT) / RESIZED_HEIGHT;
const int CAP_INPUT = 0;

const std::string ASCII_CHARS = " .,':;clxokXOdO0KN";

// --- A SIMPLE THREAD-SAFE QUEUE ---
template<typename T>
class ThreadSafeQueue {
public:
    void push(T value) {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_queue.push(std::move(value));
        m_cond.notify_one();
    }

    bool try_pop(T& value) {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_queue.empty()) {
            return false;
        }
        value = std::move(m_queue.front());
        m_queue.pop();
        return true;
    }

private:
    std::queue<T> m_queue;
    std::mutex m_mutex;
    std::condition_variable m_cond;
};

// --- ASCII CONVERSION LOGIC ---
std::string convertRowToAscii(const cv::Mat& row) {
    std::string asciiRow;
    asciiRow.reserve(row.cols);
    // Iterate backwards to mimic Python's [::-1] horizontal flip.
    for (int j = row.cols - 1; j >= 0; --j) {
        int intensity = row.at<uchar>(0, j);
        int index = static_cast<int>(intensity / (255.0 / (ASCII_CHARS.length() - 1)));
        asciiRow += ASCII_CHARS[index];
    }
    return asciiRow;
}

std::vector<std::string> convertToAscii(const cv::Mat& grayImage) {
    std::vector<std::string> asciiArt;
    asciiArt.reserve(grayImage.rows);
    for (int i = 0; i < grayImage.rows; ++i) {
        asciiArt.push_back(convertRowToAscii(grayImage.row(i)));
    }
    return asciiArt;
}

// --- WORKER THREAD FUNCTION ---
void worker(ThreadSafeQueue<cv::Mat>& input_queue, ThreadSafeQueue<cv::Mat>& output_queue, std::atomic<bool>& running) {
    cv::Ptr<cv::freetype::FreeType2> ft2;
    try {
        ft2 = cv::freetype::createFreeType2();
        ft2->loadFontData("./Fonts/ANDALEMO.ttf", 0);
    } catch (const cv::Exception& e) {
        std::cerr << "ERROR: Could not load font. Make sure ./Fonts/ANDALEMO.ttf exists." << std::endl;
        std::cerr << "OpenCV Error: " << e.what() << std::endl;
        running = false;
        return;
    }

    // This is the font height in pixels we will pass to putText.
    int font_height_pixels = static_cast<int>(ROW_SPACING);
    
    cv::Mat grayFrame;

    // CORRECTED LOOP CONDITION: Only check the running flag.
    while (running) {
        if (input_queue.try_pop(grayFrame)) {
            std::vector<std::string> asciiRows = convertToAscii(grayFrame);

            cv::Mat outputFrame = cv::Mat::zeros(HEIGHT, WIDTH, CV_8UC3);
            for (int i = 0; i < asciiRows.size(); ++i) {
                cv::Point textOrg(0, static_cast<int>((i + 1) * ROW_SPACING));
                ft2->putText(outputFrame, asciiRows[i], textOrg, font_height_pixels, cv::Scalar(0, 255, 0), -1, cv::LINE_AA, true);
            }
            output_queue.push(outputFrame);
        } else {
            // If the queue is empty, wait a moment to prevent this thread from consuming 100% CPU.
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }
}


int main() {
    // --- SETUP ---
    cv::VideoCapture cap(CAP_INPUT);
    if (!cap.isOpened()) {
        std::cerr << "ERROR: Could not open camera." << std::endl;
        return -1;
    }
    
    unsigned int num_threads = std::max(1u, std::thread::hardware_concurrency() - 2);
    std::cout << "Spawning " << num_threads << " worker threads." << std::endl;

    ThreadSafeQueue<cv::Mat> input_queue;
    ThreadSafeQueue<cv::Mat> output_queue;
    std::atomic<bool> running(true);
    std::vector<std::thread> worker_threads;

    for (unsigned int i = 0; i < num_threads; ++i) {
        worker_threads.emplace_back(worker, std::ref(input_queue), std::ref(output_queue), std::ref(running));
    }

    cv::namedWindow("Matrixifier C++", cv::WINDOW_AUTOSIZE);
    cv::Mat frame, resized, gray, finalFrame;
    
    // --- MAIN PRODUCER LOOP ---
    auto producer = std::thread([&](){
        while (running) {
            if (!cap.read(frame) || frame.empty()) {
                std::cout << "Video stream ended." << std::endl;
                running = false;
                break;
            }
            cv::resize(frame, resized, cv::Size(RESIZED_WIDTH, RESIZED_HEIGHT));
            cv::cvtColor(resized, gray, cv::COLOR_BGR2GRAY);
            input_queue.push(gray);
        }
    });

    // --- DISPLAY CONSUMER LOOP ---
    while (running) {
        if (output_queue.try_pop(finalFrame)) {
            cv::imshow("Matrixifier C++", finalFrame);
        } else {
             // If there's no frame to display, wait a tiny bit.
             std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        if (cv::waitKey(1) == 27) { // ESC key
            running = false; // This will signal all threads to stop.
            break;
        }
    }

    // --- CLEANUP ---
    std::cout << "Shutting down..." << std::endl;
    producer.join();
    for (auto& t : worker_threads) {
        t.join();
    }
    
    cap.release();
    cv::destroyAllWindows();

    return 0;
}
