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
#pragma once

#include <string>
#include <vector>
#include <map>
#include <memory>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <termios.h>
#include <unistd.h>
#include <fcntl.h>
#include <cerrno>
#include <cstring>
#include <iostream>
#include <fstream>
#include <chrono>

class LoRaReceiver
{
public:
    struct FrameInfo {
        uint8_t uav_id;
        uint32_t total_length;
        uint16_t total_packets;
        std::chrono::steady_clock::time_point timestamp;
    };

    struct PacketData {
        std::vector<uint8_t> data;
        bool received;
    };

    LoRaReceiver(const std::string &device, int baudrate, const std::string &output_dir = "./received_data");
    ~LoRaReceiver();

    void start();
    void stop();
    void join();

    // 统计信息
    int getTotalFrames() const { return total_frames_; }
    int getTotalPackets() const { return total_packets_; }
    int getLostPackets() const { return lost_packets_; }
    int getCorruptedFrames() const { return corrupted_frames_; }

private:
    void receiver_thread();
    bool read_packet(std::vector<uint8_t> &packet_out);
    void process_packet(const std::vector<uint8_t> &packet);
    void save_complete_frame(const FrameInfo &frame_info, const std::vector<uint8_t> &frame_data);
    speed_t to_baud_flag(int baudrate);
    bool validate_packet(const std::vector<uint8_t> &packet, size_t packet_len);
    void cleanup_old_frames();

    // 流式解析
    bool read_into_stream_buffer(int timeout_ms);
    bool extract_one_packet_from_stream(std::vector<uint8_t> &packet_out);

private:
    std::string device_;
    int baudrate_;
    std::string output_dir_;
    int fd_{-1};
    
    std::thread receiver_thread_;
    std::atomic<bool> running_{false};
    
    // 分片重组
    std::map<std::string, std::map<uint16_t, PacketData>> pending_frames_;
    std::mutex frames_mutex_;
    
    // 统计
    std::atomic<int> total_frames_{0};
    std::atomic<int> total_packets_{0};
    std::atomic<int> lost_packets_{0};
    std::atomic<int> corrupted_frames_{0};
    
    // 缓冲区
    std::vector<uint8_t> buffer_;
    static const size_t BUFFER_SIZE = 8192;
    static const size_t MAX_FRAME_SIZE = 1024 * 1024; // 1MB max frame
    static const int FRAME_TIMEOUT_SECONDS = 30; // 30秒超时

    // 流式缓冲
    std::vector<uint8_t> stream_buffer_;
    static const size_t STREAM_BUFFER_LIMIT = 2 * 1024 * 1024; // 2MB
};
