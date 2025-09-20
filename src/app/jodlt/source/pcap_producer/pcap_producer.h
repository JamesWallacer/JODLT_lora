/*************************************************************************************************************************
 * Copyright 2025 Grifcc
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

#include "common/package.h"
#include "framework/data_producer.h"
#include "utils/logger.h"
#include "udp_receiver/UDPReassembler.h"

#include "utils/cuda_unified_allocator.h"

#include <opencv2/opencv.hpp>
#include <memory>

#define UAVID 0x00
namespace GryFlux
{
    class PcapImageProducer : public DataProducer
    {
    private:
        std::string eth_name_;
        int cpu_id_;

        int frame_count_;

        uint64_t last_processed_timestamp_ = 0; // 上次处理的时间戳

    public:
    PcapImageProducer(StreamingPipeline &pipeline, std::atomic<bool> &running, CUDAUnifiedAllocator *allocator,
                          const std::string &eth_name, int cpu_id = 0)
            : DataProducer(pipeline, running, allocator), eth_name_(eth_name),
              cpu_id_(cpu_id), frame_count_(0)
        {

            ethPcapture = new EthPcapture(eth_name_, cpu_id);
            reassembler = new UDPReassembler();
            packet_queue_ = new threadsafe_queue<std::vector<uint8_t>>();
            reassembler->setPacketQueue(packet_queue_);
            ethPcapture->pcapSetHandler(&UDPReassembler::packet_handler);
        }
        ~PcapImageProducer()
        {
            ethPcapture->pcapClose();

            delete ethPcapture;
            delete reassembler;
            for (size_t i = 0; i < packet_queue_->size(); i++)
            {
                /* code */
                // packet_queue_->try_pop(packet_queue_->front());
            }
            delete packet_queue_;
        }

    protected:
        void run() override;

    private:
        EthPcapture *ethPcapture;
        UDPReassembler *reassembler;
        threadsafe_queue<std::vector<uint8_t>> *packet_queue_ = nullptr;

        cv::Mat tmp_rgb_ = cv::Mat::zeros(1080, 1920, CV_8UC1);
        std::shared_ptr<DataPackage> tmp_package_ = std::make_shared<DataPackage>();
        std::unordered_map<uint8_t, void *> UnfiedBuffer;

        // std::unordered_map<uint8_t, DataPackage> current_packages;
        std::unordered_map<uint8_t, bool> receive_all_;
        std::unordered_map<uint8_t, std::vector<bool>> received_packets_map;

        static void packet_handler(u_char *param, const struct pcap_pkthdr *header, const u_char *pkt_data)
        {
            UDPReassembler *reassembler = reinterpret_cast<UDPReassembler *>(param);
            reassembler->processPacket(header, pkt_data);
        }

        uint64_t extract_timestamp(const std::vector<uint8_t> &buffer);
        void get_imu(unsigned char *buffer, CameraMatrix &cm);
        void process_packet_data(const std::vector<uint8_t> &buffer, uint8_t *ptr, int packet_id, const ImageSize &image_size, uint32_t data_length);
    };
}
