/*************************************************************************************************************************
 * Copyright 2025 WS
 * ...license omitted for brevity...
 *************************************************************************************************************************/
#pragma once

#include "common/package_land_station.h"
#include "framework/data_producer.h"
#include "utils/logger.h"
#include "utils/threadsafe_queue.h"
#include "utils/serial_operation.h"
#include "utils/cuda_unified_allocator.h"

#include <opencv2/opencv.hpp>
#include <memory>
#include <thread>
#include <vector>
#include <atomic>
#include <chrono>

#define UAVID 0x00
#define LORA_HEADER_SIZE 13
#define LORA_TAIL_SIZE 2
#define LORA_MAX_PAYLOAD 128
#define LORA_PACKET_SIZE (LORA_HEADER_SIZE + LORA_MAX_PAYLOAD + LORA_TAIL_SIZE)

namespace GryFlux
{
    class LandStreamCenter : public DataProducer
    {
    private:
        std::string serial_device_;
        int baudrate_;
        int cpu_id_;

        int frame_count_;

        std::atomic<uint64_t> total_raw_bytes_{0};      // 串口读到的原始字节数（read() 返回）
        std::atomic<uint64_t> total_payload_bytes_{0};  // 解析出的有效载荷字节数（packet_size 累加）
        std::chrono::steady_clock::time_point speed_last_ts_{};
        uint64_t speed_last_raw_bytes_     = 0;
        uint64_t speed_last_payload_bytes_ = 0;
        static constexpr int SPEED_LOG_INTERVAL_MS = 1000; // 每 1s 打印一次

        // —— 速度打印侧线程（新增）——
        std::thread          speed_thread_;
        std::atomic<bool>    speed_thread_running_{false};

    public:
        LandStreamCenter(StreamingPipeline &pipeline, std::atomic<bool> &running, CUDAUnifiedAllocator *allocator,
                         const std::string &serial_device, int baudrate, int cpu_id = 0)
            : DataProducer(pipeline, running, allocator), serial_device_(serial_device), baudrate_(baudrate),
              cpu_id_(cpu_id), frame_count_(0)
        {
            serial_ = new SerialOperation(serial_device_, baudrate_);
            serial_->create_port();
            packet_queue_ = new threadsafe_queue<std::shared_ptr<uint8_t>>();
            ReceiveBuffer_ = (void *)malloc(135 * 160 * 4);
        }

        ~LandStreamCenter()
        {
            free(ReceiveBuffer_);
            delete serial_;
            delete packet_queue_;
        }

    protected:
        void run() override;

    private:
        SerialOperation *serial_;
        threadsafe_queue<std::shared_ptr<uint8_t>> *packet_queue_ = nullptr;

        std::shared_ptr<DataPackage> tmp_package_ = std::make_shared<DataPackage>();
        void *ReceiveBuffer_ = nullptr;

        // —— per-frame 状态（新增，与 cpp 对齐）——
        std::vector<bool> received_packets_;
        std::vector<uint8_t> frame_buffer_;
        uint32_t current_stream_len_ = 0;
        uint16_t current_total_packets_ = 0;
        uint32_t received_count_ = 0;
        bool frame_active_ = false;

        // 线程（新增）
        std::thread reader_thread_;

        // 宽限窗口（新增）
        std::chrono::steady_clock::time_point last_tail_seen_ts_{};
        static constexpr int GRACE_WINDOW_MS = 250; // ms

    private:
        void read_serial_data();

        // 帧生命周期辅助（新增声明）
        void begin_new_frame(uint32_t stream_len, uint16_t total_packets);
        void finalize_frame(bool timeout_or_incomplete, size_t &lost_packet_count);
    };
}
