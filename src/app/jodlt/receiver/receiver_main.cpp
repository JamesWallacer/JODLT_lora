/*************************************************************************************************************************
 * Copyright 2025 WS
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
 * documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
 * WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
 * COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
 * OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *************************************************************************************************************************/

#include "lora_receiver.h"
#include <iostream>
#include <signal.h>
#include <csignal>
#include <chrono>
#include <thread>

std::atomic<bool> g_running{true};

void signal_handler(int signal)
{
    std::cout << "\nReceived signal " << signal << ", shutting down..." << std::endl;
    g_running = false;
}

void print_statistics(const LoRaReceiver& receiver)
{
    std::cout << "\n=== LoRa Receiver Statistics ===" << std::endl;
    std::cout << "Total frames received: " << receiver.getTotalFrames() << std::endl;
    std::cout << "Total packets received: " << receiver.getTotalPackets() << std::endl;
    std::cout << "Lost packets: " << receiver.getLostPackets() << std::endl;
    std::cout << "Corrupted frames: " << receiver.getCorruptedFrames() << std::endl;
    std::cout << "================================" << std::endl;
}

int main(int argc, char* argv[])
{
    // 设置信号处理
    signal(SIGINT, signal_handler);
    signal(SIGTERM, signal_handler);
    
    // 默认参数
    std::string device = "/dev/ttyTHS1";
    int baudrate = 115200;
    std::string output_dir = "./received_data";
    
    // 解析命令行参数
    if (argc >= 2) device = argv[1];
    if (argc >= 3) baudrate = std::stoi(argv[2]);
    if (argc >= 4) output_dir = argv[3];
    
    std::cout << "LoRa Receiver Starting..." << std::endl;
    std::cout << "Device: " << device << std::endl;
    std::cout << "Baudrate: " << baudrate << std::endl;
    std::cout << "Output directory: " << output_dir << std::endl;
    std::cout << "Press Ctrl+C to stop" << std::endl;
    
    try
    {
        LoRaReceiver receiver(device, baudrate, output_dir);
        receiver.start();
        
        // 主循环 - 定期打印统计信息
        auto last_stats_time = std::chrono::steady_clock::now();
        const auto stats_interval = std::chrono::seconds(10);
        
        while (g_running)
        {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            
            auto now = std::chrono::steady_clock::now();
            if (now - last_stats_time >= stats_interval)
            {
                print_statistics(receiver);
                last_stats_time = now;
            }
        }
        
        std::cout << "Stopping receiver..." << std::endl;
        receiver.stop();
        receiver.join();
        
        // 最终统计
        print_statistics(receiver);
        
    }
    catch (const std::exception& e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    
    std::cout << "LoRa Receiver stopped." << std::endl;
    return 0;
}
