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

#include "common/package_land_station.h"
#include "framework/data_producer.h"
#include "utils/logger.h"
#include "utils/threadsafe_queue.h"
#include "utils/eth_pcap.h"
#include "utils/cuda_unified_allocator.h"

#include <opencv2/opencv.hpp>
#include <memory>

#define UAVID 0x00
#define IPHEADER 20
#define UDPHEADER 8
#define ETHHEADER 14

namespace GryFlux
{
    class LandStreamCenter : public DataProducer
    {
    private:
        std::string eth_name_;
        std::string ip_;
        int port_;
        int cpu_id_;

        int frame_count_;

    public:
        LandStreamCenter(StreamingPipeline &pipeline, std::atomic<bool> &running, CUDAUnifiedAllocator *allocator,
                     const std::string &eth_name, std::string ip, int port, int cpu_id = 0)
            : DataProducer(pipeline, running, allocator), eth_name_(eth_name), ip_(ip), port_(port),
              cpu_id_(cpu_id), frame_count_(0)
        {

            ethPcapture = new EthPcapture(eth_name_, cpu_id);
            packet_queue_ = new threadsafe_queue<std::shared_ptr<uint8_t>>();
            ethPcapture->pcapSetHandler(LandStreamCenter::packet_handler);
            ReceiveBuffer_ = (void *)malloc(135 * 160 * 4);
        }
        ~LandStreamCenter()
        {
            ethPcapture->pcapClose();
            free(ReceiveBuffer_);

            delete ethPcapture;
            delete packet_queue_;
        }

    protected:
        void run() override;

    private:
        EthPcapture *ethPcapture;
        threadsafe_queue<std::shared_ptr<uint8_t>> *packet_queue_ = nullptr;

        std::shared_ptr<DataPackage> tmp_package_ = std::make_shared<DataPackage>();
        void *ReceiveBuffer_ = nullptr;

        std::vector<bool> received_packets_;

        static void packet_handler(u_char *param, const struct pcap_pkthdr *header, const u_char *pkt_data)
        {
            threadsafe_queue<std::shared_ptr<uint8_t>> *packet_queue = reinterpret_cast<threadsafe_queue<std::shared_ptr<uint8_t>> *>(param);
            const u_char *buffer = pkt_data + ETHHEADER + IPHEADER + UDPHEADER;
            if (buffer[0] == 0xEB && buffer[1] == 0x90)
            {
                std::shared_ptr<uint8_t> packet = std::shared_ptr<uint8_t>(new uint8_t[1037], std::default_delete<uint8_t[]>());
                memcpy(packet.get(), buffer, 1037);
                packet_queue->push(packet);
            }
        };
    };
}
