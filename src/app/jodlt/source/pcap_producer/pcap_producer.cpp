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

#include "pcap_producer.h"
namespace GryFlux
{
    void PcapImageProducer::run()
    {
        LOG.info("[PcapImageProducer] Producer start");

        int lost_packet_count = 0;
        // 模拟从摄像头或其他源获取图像
        char filter_exp[] = "src host 192.168.0.123 and (udp port 50000 or (ip[6:2] & 0x3FFF != 0 and ip[9] = 17))";
        std::thread([&]()
                    { ethPcapture->openCapture(filter_exp,
                                               reinterpret_cast<uint8_t *>(this->reassembler)); })
            .detach();

        UnfiedBuffer[0x00] = allocator->malloc(640 * 512);
        UnfiedBuffer[0x01] = allocator->malloc(1080 * 1280);
        UnfiedBuffer[0x02] = allocator->malloc(1024 * 768);

        receive_all_ = {
            {0x00, false},
            {0x01, false},
            {0x02, false},
        };
        received_packets_map = {
            {0x00, std::vector<bool>(IMAGE_SIZES[0].total_packets, false)},
            {0x01, std::vector<bool>(IMAGE_SIZES[1].total_packets, false)},
            {0x02, std::vector<bool>(IMAGE_SIZES[2].total_packets, false)}};

        while (true)
        {
            std::vector<uint8_t> buffer;
            this->packet_queue_->wait_and_pop(buffer);

            try
            {
                if (!(buffer[0] == 0xEB && buffer[1] == 0x90 && buffer[2] == 0xAA && buffer[3] == 0x55))
                {
                    LOG.error("Invalid packet header, skipping...");
                    continue;
                }

                uint8_t image_type = buffer[4];
                const ImageSize &image_size = get_image_size(image_type);

                int packet_id = buffer[8];
                if (packet_id < 0 || packet_id >= image_size.total_packets)
                {
                    LOG.error("Invalid packet ID, skipping...");
                    continue;
                }

                uint32_t data_length = (buffer[12] | (buffer[13] << 8) | (buffer[14] << 16) | (buffer[15] << 24));

                std::vector<bool> &received_packets = received_packets_map[image_type];

                if (packet_id == 0 && image_type == 0x01)
                {
                    tmp_package_->set_timestamp(extract_timestamp(buffer));
                    CameraMatrix cm;
                    get_imu(buffer.data(), cm);
                    tmp_package_->set_camera_info(UAVID, image_type, cm.data);
                    float distance = static_cast<float>(static_cast<unsigned short>(buffer.data()[25 + 8 * 9 + 1]) * 256 + buffer.data()[25 + 8 * 9 + 2]) +
                        static_cast<float>(buffer.data()[25 + 8 * 9 + 3]) / 100;
                    tmp_package_->set_laser_distance(distance);
                }

                if (!received_packets[packet_id])
                {
                    if (image_type != 0x01)
                    {
                        process_packet_data(buffer, (uint8_t *)UnfiedBuffer[image_type], packet_id, image_size, data_length);
                    }
                    else
                    {
                        process_packet_data(buffer, tmp_rgb_.data, packet_id, image_size, data_length);
                    }
                    received_packets[packet_id] = true;
                    if (packet_id == image_size.total_packets - 1)
                    {
                        if (!std::all_of(received_packets.begin(), received_packets.end(), [](bool v)
                                         { return v; }))
                        {
                            lost_packet_count++;
                            lost_packet_count += std::count_if(received_packets.begin(), received_packets.end(), [](bool v)
                                                               { return !v; });
                        }
                        receive_all_[image_type] = true;
                        if (image_type == 0x00)
                        {
                            tmp_package_->set_ir(cv::Mat(512, 640, CV_8UC1, UnfiedBuffer[image_type]));
                        }
                        else if (image_type == 0x01)
                        {
                            cv::Mat roi = cv::Mat(1080, 1280, CV_8UC1, UnfiedBuffer[image_type]);
                            tmp_rgb_(cv::Rect(320, 0, 1280, 1080)).copyTo(roi);
                            tmp_package_->set_rgb(roi);
                        }
                        else if (image_type == 0x02)
                        {
                            tmp_package_->set_lowlight(cv::Mat(768, 1024, CV_8UC1, UnfiedBuffer[image_type]));
                        }

                        if (receive_all_[0x01] && (receive_all_[0x00] || receive_all_[0x02])) // 电视必须有，其他两个任意一个
                        {
                            auto input_data = std::make_shared<DataPackage>();
                            input_data->set_timestamp(tmp_package_->get_timestamp());
                            input_data->set_camera_info(UAVID, 0x01, tmp_package_->get_camera_matrix().data);
                            input_data->set_rgb(tmp_package_->get_rgb());
                            input_data->set_ir(tmp_package_->get_ir());
                            input_data->set_lowlight(tmp_package_->get_lowlight());

                            // 滤除时间间隔较小的帧以应对“跳动问题”
                            uint64_t current_timestamp = tmp_package_->get_timestamp(); // 记录当前时间戳
                            bool should_process = true; // 标志位，表示是否需要将当前帧加入处理管道

                            if (last_processed_timestamp_ > 0 )
                            {
                                uint64_t time_diff = current_timestamp - last_processed_timestamp_;
                                if (time_diff < 15)
                                {
                                    should_process = false;
                                    LOG.debug("[PcapImageProducer] Frame skipped, time diff too small: %llu us", time_diff);
                                }
                            }

                            // 时间间隔大于15ms
                            if (should_process)
                            {
                                // 添加到处理管道
                                if (!addData(input_data))
                                {
                                    LOG.error("[PcapImageProducer] Failed to add input data to pipeline");
                                    break;
                                }

                                // 更新最后处理的时间戳
                                last_processed_timestamp_ = current_timestamp;
                                frame_count_++;
                            }

                            if (receive_all_[0x00])
                            {
                                UnfiedBuffer[0x00] = allocator->malloc(640 * 512);
                            }

                            if (receive_all_[0x01])
                            {
                                UnfiedBuffer[0x01] = allocator->malloc(1080 * 1280);
                            }

                            if (receive_all_[0x02])
                            {
                                UnfiedBuffer[0x02] = allocator->malloc(1024 * 768);
                            }

                            receive_all_[0x00] = false;
                            receive_all_[0x01] = false;
                            receive_all_[0x02] = false;

                            tmp_package_->clear();
                            LOG.debug("[PcapImageProducer] Frame %d produce", frame_count_);
                        }
                        LOG.debug("[PcapImageProducer] Lost packet detected! Total lost packets: %d", lost_packet_count);
                        std::fill(received_packets.begin(), received_packets.end(), false);
                    }
                }
            }
            catch (const std::exception &e)
            {
                std::cerr << "Error processing packet: " << e.what() << std::endl;
            }
        }
        this->stop();
        LOG.info("[PcapImageProducer] Producer finished, generated %d frames", frame_count_);
    }

    uint64_t PcapImageProducer::extract_timestamp(const std::vector<uint8_t> &buffer)
    {

        uint64_t totalMs = 0;
        int years = static_cast<int>(buffer[TIMESTAMPPOSITION + 1] + buffer[TIMESTAMPPOSITION + 0] * 256);
        int months = static_cast<int>(buffer[TIMESTAMPPOSITION + 2]);                                              // month
        int days = static_cast<int>(buffer[TIMESTAMPPOSITION + 3]);                                                // day
        int hours = static_cast<int>(buffer[TIMESTAMPPOSITION + 4]);                                               // hour
        int minutes = static_cast<int>(buffer[TIMESTAMPPOSITION + 5]);                                             // minute
        int seconds = static_cast<int>(buffer[TIMESTAMPPOSITION + 6]);                                             // second
        int milliseconds = static_cast<int>((buffer[TIMESTAMPPOSITION + 8] << 8) + buffer[TIMESTAMPPOSITION + 7]); // millisecond

        totalMs += static_cast<uint64_t>(years) * 365 * 24 * 60 * 60 * 1000;
        totalMs += static_cast<uint64_t>(months) * 30 * 24 * 60 * 60 * 1000;
        totalMs += static_cast<uint64_t>(days) * 24 * 60 * 60 * 1000;
        totalMs += static_cast<uint64_t>(hours) * 60 * 60 * 1000;
        totalMs += static_cast<uint64_t>(minutes) * 60 * 1000;
        totalMs += static_cast<uint64_t>(seconds) * 1000;
        totalMs += static_cast<uint64_t>(milliseconds);

        return totalMs;
    }

    void PcapImageProducer::get_imu(unsigned char *buffer, CameraMatrix &cm)
    {
        // char* data = new char[500];

        cm.member.x = *reinterpret_cast<double *>(buffer + 25 + 8 * 0);
        cm.member.y = *reinterpret_cast<double *>(buffer + 25 + 8 * 1);
        cm.member.z = *reinterpret_cast<double *>(buffer + 25 + 8 * 2);

        // imu
        cm.member.roll = *reinterpret_cast<double *>(buffer + 25 + 8 * 4);
        cm.member.pitch = *reinterpret_cast<double *>(buffer + 25 + 8 * 5);
        cm.member.yaw = *reinterpret_cast<double *>(buffer + 25 + 8 * 6);

        // si fu
        // float fangwei = *reinterpret_cast<float *>(buffer + 25 + 8 * 8);
        // float fuyang = *reinterpret_cast<float *>(buffer + 25 + 8 * 8 + 4);

        // unsigned char distance_flag = buffer[25 + 8 * 9];
        // float distance = static_cast<float>(static_cast<unsigned short>(buffer[25 + 8 * 9 + 1]) * 256 + buffer[25 + 8 * 9 + 2]) +
        //                 static_cast<float>(buffer[25 + 8 * 9 + 3]) / 100;

        // double lat_obj = *reinterpret_cast<double *>(buffer + 25 + 8 * 10);
        // double lon_obj = *reinterpret_cast<double *>(buffer + 25 + 8 * 11);
        // double alt_obj = *reinterpret_cast<double *>(buffer + 25 + 8 * 12);

        // TODO: 需要合并为WGS坐标
    }

    void PcapImageProducer::process_packet_data(const std::vector<uint8_t> &buffer, uint8_t *ptr, int packet_id, const ImageSize &image_size, uint32_t data_length)
    {
        int start_idx = packet_id * DATASIZE;
        int copy_size = (packet_id == image_size.total_packets - 1) ? (data_length - start_idx) : DATASIZE;
        std::memcpy(ptr + start_idx, buffer.data() + HEADERSIZE, copy_size);
    }
};
