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

#include "land_stream_center.h"
namespace GryFlux
{
    void LandStreamCenter::run()
    {
        LOG.info("[LandStreamCenter] Producer start");

        int lost_packet_count = 0;
        // 模拟从摄像头或其他源获取图像
        std::string filter_exp = "src host " + ip_ + " and (udp port " + std::to_string(port_) + " or (ip[6:2] & 0x3FFF != 0 and ip[9] = 17))";
        LOG.info("[LandStreamCenter] Filter expression: %s", filter_exp.c_str());
        std::thread([&]()
                    { ethPcapture->openCapture(filter_exp.c_str(),
                                               reinterpret_cast<uint8_t *>(this->packet_queue_)); })
            .detach();
        received_packets_ = std::vector<bool>(255, false);

        while (true)
        {
            std::shared_ptr<uint8_t> shared_buffer;
            this->packet_queue_->wait_and_pop(shared_buffer);
            uint8_t *buffer = shared_buffer.get();
            try
            {
                if (!(buffer[0] == 0xEB && buffer[1] == 0x90))
                {
                    LOG.error("Invalid packet header, skipping...");
                    continue;
                }
                uint8_t packet_id = buffer[3];
                uint8_t total_packets = buffer[4];
                uint16_t packet_size = buffer[5] | (buffer[6] << 8);
                uint32_t stream_len = buffer[7] | (buffer[8] << 8) | (buffer[9] << 16) | (buffer[10] << 24);

                if (!received_packets_[packet_id])
                {
                    if (packet_id >= total_packets)
                    {
                        LOG.error("Invalid packet ID, skipping...");
                        continue;
                    }
                    memcpy((uint8_t *)ReceiveBuffer_ + packet_id * 1024, buffer + 11, packet_size);
                    received_packets_[packet_id] = true;
                    if (packet_id == total_packets - 1)
                    {
                        if (!std::all_of(received_packets_.begin(), received_packets_.begin() + total_packets, [](bool v)
                                         { return v; }))
                        {
                            lost_packet_count++;
                            lost_packet_count += std::count_if(received_packets_.begin(), received_packets_.begin() + total_packets, [](bool v)
                                                               { return !v; });
                        }

                        auto input_data = std::make_shared<DataPackageLandStation>();
                        input_data->set_stream(reinterpret_cast<uint8_t *>(ReceiveBuffer_), stream_len);
                        input_data->parse_stream();

                        // 添加到处理管道
                        if (!addData(input_data))
                        {
                            LOG.error("[LandStreamCenter] Failed to add input data to pipeline");
                            break;
                        }

                        frame_count_++;
                        LOG.debug("[LandStreamCenter] Frame %d produce", frame_count_);
                        LOG.debug("[LandStreamCenter] Lost packet detected! Total lost packets: %d", lost_packet_count);
                        std::fill(received_packets_.begin(), received_packets_.end(), false);
                    }
                }
            }
            catch (const std::exception &e)
            {
                std::cerr << "Error processing packet: " << e.what() << std::endl;
            }
        }
        this->stop();
        LOG.info("[LandStreamCenter] Producer finished, generated %d frames", frame_count_);
    }
}
