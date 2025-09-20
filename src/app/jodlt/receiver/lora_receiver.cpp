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
 * OTHERWISE, ARISING FROM OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *************************************************************************************************************************/

#include "lora_receiver.h"
#include <filesystem>
#include <sstream>
#include <iomanip>

LoRaReceiver::LoRaReceiver(const std::string &device, int baudrate, const std::string &output_dir)
    : device_(device), baudrate_(baudrate), output_dir_(output_dir)
{
    buffer_.resize(BUFFER_SIZE);
    
    // 创建输出目录
    std::filesystem::create_directories(output_dir_);
}

LoRaReceiver::~LoRaReceiver()
{
    stop();
    if (fd_ >= 0)
        close(fd_);
}

speed_t LoRaReceiver::to_baud_flag(int baudrate)
{
    switch (baudrate)
    {
    case 9600:
        return B9600;
    case 19200:
        return B19200;
    case 38400:
        return B38400;
    case 57600:
        return B57600;
    case 115200:
        return B115200;
    default:
        return B115200;
    }
}

void LoRaReceiver::start()
{
    // 打开串口
    fd_ = open(device_.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd_ < 0)
    {
        throw std::runtime_error("Failed to open serial device: " + device_ + ", errno=" + std::to_string(errno));
    }

    // 配置串口
    termios tio;
    memset(&tio, 0, sizeof(tio));
    if (tcgetattr(fd_, &tio) != 0)
    {
        close(fd_);
        fd_ = -1;
        throw std::runtime_error("tcgetattr failed, errno=" + std::to_string(errno));
    }

    cfmakeraw(&tio);
    cfsetispeed(&tio, to_baud_flag(baudrate_));
    cfsetospeed(&tio, to_baud_flag(baudrate_));

    tio.c_cflag |= (CLOCAL | CREAD);
    tio.c_cflag &= ~PARENB; // 8N1
    tio.c_cflag &= ~CSTOPB;
    tio.c_cflag &= ~CSIZE;
    tio.c_cflag |= CS8;

    tio.c_cc[VTIME] = 0;
    tio.c_cc[VMIN] = 0;

    if (tcsetattr(fd_, TCSANOW, &tio) != 0)
    {
        close(fd_);
        fd_ = -1;
        throw std::runtime_error("tcsetattr failed, errno=" + std::to_string(errno));
    }

    // 关闭非阻塞模式
    int flags = fcntl(fd_, F_GETFL, 0);
    fcntl(fd_, F_SETFL, flags & ~O_NONBLOCK);

    running_ = true;
    receiver_thread_ = std::thread(&LoRaReceiver::receiver_thread, this);
    
    std::cout << "LoRa Receiver started on " << device_ << " @ " << baudrate_ << " baud" << std::endl;
}

void LoRaReceiver::stop()
{
    running_ = false;
    if (receiver_thread_.joinable())
    {
        receiver_thread_.join();
    }
}

void LoRaReceiver::join()
{
    if (receiver_thread_.joinable())
    {
        receiver_thread_.join();
    }
}

void LoRaReceiver::receiver_thread()
{
    std::vector<uint8_t> packet_buffer;
    packet_buffer.reserve(256);
    stream_buffer_.reserve(8192);
    
    while (running_)
    {
        // 先将串口数据读入流缓冲
        read_into_stream_buffer(50);
        // 从流缓冲提取尽可能多的数据包
        while (extract_one_packet_from_stream(packet_buffer))
        {
            process_packet(packet_buffer);
        }
        
        // 定期清理超时的帧
        cleanup_old_frames();
        
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

bool LoRaReceiver::read_packet(std::vector<uint8_t> &packet_out)
{
    if (fd_ < 0) return false;
    
    // 查找帧头 0xEB 0x90
    uint8_t byte;
    while (running_)
    {
        ssize_t n = read(fd_, &byte, 1);
        if (n <= 0)
        {
            if (errno == EAGAIN || errno == EWOULDBLOCK)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }
            return false;
        }
        
        if (byte == 0xEB)
        {
            // 检查下一个字节是否为 0x90
            n = read(fd_, &byte, 1);
            if (n <= 0) continue;
            if (byte == 0x90)
            {
                // 找到帧头，开始读取完整数据包
                std::vector<uint8_t> packet;
                packet.push_back(0xEB);
                packet.push_back(0x90);
                
                // 读取剩余头部信息（11字节）：
                // [2]=UAV, [3..4]=seq(LE16), [5..6]=curr_len(LE16), [7..10]=total_len(LE32), [11..12]=total_pkts(LE16)
                uint8_t header[11];
                int header_bytes = 0;
                while (header_bytes < 11 && running_)
                {
                    n = read(fd_, header + header_bytes, 11 - header_bytes);
                    if (n <= 0)
                    {
                        if (errno == EAGAIN || errno == EWOULDBLOCK)
                        {
                            std::this_thread::sleep_for(std::chrono::milliseconds(1));
                            continue;
                        }
                        return false;
                    }
                    header_bytes += n;
                }
                if (header_bytes != 11) return false;
                
                // 添加到数据包
                packet.insert(packet.end(), header, header + 11);
                
                // 解析头字段
                uint8_t uav_id = header[0];
                uint16_t pkt_seq = header[1] | (header[2] << 8);
                uint16_t data_len = header[3] | (header[4] << 8);
                uint32_t total_len = header[5] | (header[6] << 8) | (header[7] << 16) | (header[8] << 24);
                uint16_t pkt_total = header[9] | (header[10] << 8);

                // 调试输出
                std::cout << "Debug: header bytes: ";
                for (int i = 0; i < 11; i++) {
                    std::cout << (int)header[i] << " ";
                }
                std::cout << "data_len=" << data_len << std::endl;
                
                if (data_len > 200) // 安全检查
                {
                    std::cout << "Warning: Invalid data length: " << data_len << std::endl;
                    continue;
                }
                
                // 读取数据部分
                std::vector<uint8_t> data(data_len);
                int data_bytes = 0;
                while (data_bytes < data_len && running_)
                {
                    n = read(fd_, data.data() + data_bytes, data_len - data_bytes);
                    if (n <= 0)
                    {
                        if (errno == EAGAIN || errno == EWOULDBLOCK)
                        {
                            std::this_thread::sleep_for(std::chrono::milliseconds(1));
                            continue;
                        }
                        return false;
                    }
                    data_bytes += n;
                }
                
                if (data_bytes != data_len) return false;
                
                // 添加到数据包
                packet.insert(packet.end(), data.begin(), data.end());
                
                // 读取帧尾 0xCD 0xDE
                // 读取帧尾 0xCD 0xDE，带简单重同步
                uint8_t tail[2];
                int tail_bytes = 0;
                int tail_retry = 0;
                while (tail_bytes < 2 && running_)
                {
                    n = read(fd_, tail + tail_bytes, 2 - tail_bytes);
                    if (n <= 0)
                    {
                        if (errno == EAGAIN || errno == EWOULDBLOCK)
                        {
                            std::this_thread::sleep_for(std::chrono::milliseconds(1));
                            if (++tail_retry > 5) break;
                            continue;
                        }
                        return false;
                    }
                    tail_bytes += n;
                }
                
                if (tail_bytes != 2 || tail[0] != 0xCD || tail[1] != 0xDE)
                {
                    std::cout << "Tail mismatch or timeout, bytes=" << tail_bytes << std::endl;
                    continue;
                }
                
                // 添加到数据包
                packet.push_back(0xCD);
                packet.push_back(0xDE);

                // 调试：校验长度与尾
                size_t expected_len = 13 + static_cast<size_t>(data_len) + 2; // 头部变为13字节：2字节魔数 + 11字节头
                if (packet.size() != expected_len)
                {
                    std::cout << "Validate fail: size mismatch, have=" << packet.size()
                              << ", expect=" << expected_len << std::endl;
                }
                else if (packet[packet.size()-2] != 0xCD || packet[packet.size()-1] != 0xDE)
                {
                    std::cout << "Validate fail: tail mismatch got ["
                              << std::hex << (int)packet[packet.size()-2] << " "
                              << (int)packet[packet.size()-1] << std::dec << "]" << std::endl;
                }
                
                // 验证数据包
                if (validate_packet(packet, packet.size()))
                {
                    packet_out.swap(packet);
                    return true;
                }
            }
        }
    }
    return false;
}

bool LoRaReceiver::read_into_stream_buffer(int timeout_ms)
{
    if (fd_ < 0) return false;
    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(fd_, &rfds);
    struct timeval tv;
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    int ret = select(fd_ + 1, &rfds, nullptr, nullptr, &tv);
    if (ret <= 0) return false;
    uint8_t buf[4096];
    ssize_t n = read(fd_, buf, sizeof(buf));
    if (n > 0)
    {
        if (stream_buffer_.size() + static_cast<size_t>(n) > STREAM_BUFFER_LIMIT)
        {
            stream_buffer_.clear();
        }
        stream_buffer_.insert(stream_buffer_.end(), buf, buf + n);
        return true;
    }
    return false;
}

bool LoRaReceiver::extract_one_packet_from_stream(std::vector<uint8_t> &packet_out)
{
    const uint8_t HEAD0 = 0xEB, HEAD1 = 0x90, TAIL0 = 0xCD, TAIL1 = 0xDE;
    // 寻找头部
    size_t i = 0;
    while (i + 1 < stream_buffer_.size())
    {
        if (stream_buffer_[i] == HEAD0 && stream_buffer_[i + 1] == HEAD1)
            break;
        i++;
    }
    if (i > 0) stream_buffer_.erase(stream_buffer_.begin(), stream_buffer_.begin() + i);
    if (stream_buffer_.size() < 13) return false; // 还不足头部

    // 读取11字节头
    if (stream_buffer_.size() < 13) return false;
    uint8_t *header = stream_buffer_.data() + 2; // 指向UAV位置
    uint16_t curr_len = header[3] | (header[4] << 8);
    size_t needed = 13 + static_cast<size_t>(curr_len) + 2; // 头+数据+尾
    if (stream_buffer_.size() < needed) return false;

    // 校验尾
    if (stream_buffer_[needed - 2] != TAIL0 || stream_buffer_[needed - 1] != TAIL1)
    {
        // 丢弃一个字节重同步
        stream_buffer_.erase(stream_buffer_.begin());
        return false;
    }

    // 取出完整包
    packet_out.assign(stream_buffer_.begin(), stream_buffer_.begin() + needed);
    stream_buffer_.erase(stream_buffer_.begin(), stream_buffer_.begin() + needed);
    return true;
}

bool LoRaReceiver::validate_packet(const std::vector<uint8_t> &packet, size_t packet_len)
{
    if (packet_len < 13) return false; // 最小包长度
    
    // 检查帧头和帧尾
    if (packet[0] != 0xEB || packet[1] != 0x90) return false;
    if (packet[packet_len-2] != 0xCD || packet[packet_len-1] != 0xDE) return false;
    
    // 检查数据长度一致性
    uint16_t declared_len = packet[5] | (packet[6] << 8);
    size_t expected_len = 13 + declared_len + 2; // 新格式：头13 + 数据 + 尾2
    if (packet_len != expected_len) return false;
    
    return true;
}

void LoRaReceiver::process_packet(const std::vector<uint8_t> &packet)
{
    if (packet.size() < 13) return;
    
    // 解析包头（与发送端一致）
    // 新格式：[0xEB][0x90][UAV_ID][seq(LE16)][curr_len(LE16)][total_len(LE32)][total_pkts(LE16)]
    uint8_t uav_id = packet[2];
    uint16_t packet_seq = packet[3] | (packet[4] << 8);
    uint16_t data_len = packet[5] | (packet[6] << 8);
    uint32_t total_length = packet[7] | (packet[8] << 8) | (packet[9] << 16) | (packet[10] << 24);
    uint16_t total_packets = packet[11] | (packet[12] << 8);
    
    // 调试：打印关键字段
    std::cout << "Process packet: uav=" << (int)uav_id
              << ", seq=" << (int)packet_seq
              << "/" << (int)total_packets
              << ", data_len=" << data_len
              << ", total_len=" << total_length << std::endl;
    
    // 生成帧ID：使用 UAV_ID + total_length + 分片总数 组合，避免不同帧冲突
    std::string frame_id = std::to_string(uav_id) + "_" + std::to_string(total_length) + "_" + std::to_string(total_packets);
    
    std::lock_guard<std::mutex> lock(frames_mutex_);
    
    // 检查是否是新帧
    if (pending_frames_.find(frame_id) == pending_frames_.end())
    {
        pending_frames_[frame_id] = std::map<uint16_t, PacketData>();
        for (uint16_t i = 0; i < total_packets; i++)
        {
            pending_frames_[frame_id][i].received = false;
        }
    }
    
    // 存储数据包
    if (packet_seq < total_packets)
    {
        auto &frame_packets = pending_frames_[frame_id];
        // 仅在未接收时写入，避免重复数据覆盖
        if (!frame_packets[packet_seq].received)
        {
            // 新格式：数据从索引13开始
            frame_packets[packet_seq].data.assign(packet.begin() + 13, packet.end() - 2);
            frame_packets[packet_seq].received = true;
            total_packets_++;
        }
        
        // 检查是否收齐所有分片
        bool complete = true;
        for (uint16_t i = 0; i < total_packets; i++)
        {
            if (!frame_packets[i].received)
            {
                complete = false;
                break;
            }
        }
        
        // 调试：打印当前帧收包进度
        if (!complete)
        {
            int got = 0;
            for (uint16_t i = 0; i < total_packets; i++) if (frame_packets[i].received) got++;
            std::cout << "Frame " << frame_id << " progress: " << got << "/" << (int)total_packets << std::endl;
        }
        
        if (complete)
        {
            // 重组完整帧
            std::vector<uint8_t> frame_data;
            for (uint8_t i = 0; i < total_packets; i++)
            {
                frame_data.insert(frame_data.end(), 
                                 frame_packets[i].data.begin(), 
                                 frame_packets[i].data.end());
            }
            
            // 验证长度
            if (frame_data.size() == total_length)
            {
                FrameInfo frame_info;
                frame_info.uav_id = uav_id;
                frame_info.total_length = total_length;
                frame_info.total_packets = total_packets;
                frame_info.timestamp = std::chrono::steady_clock::now();
                
                save_complete_frame(frame_info, frame_data);
                total_frames_++;
                
                std::cout << "Frame completed: UAV=" << (int)uav_id 
                         << ", Length=" << total_length 
                         << ", Packets=" << (int)total_packets << std::endl;
            }
            else
            {
                std::cout << "Frame length mismatch: expected " << total_length 
                         << ", got " << frame_data.size() << std::endl;
                corrupted_frames_++;
            }
            
            // 移除已完成的帧
            pending_frames_.erase(frame_id);
        }
    }
}

void LoRaReceiver::save_complete_frame(const FrameInfo &frame_info, const std::vector<uint8_t> &frame_data)
{
    // 生成文件名
    auto now = std::chrono::system_clock::now();
    auto time_t = std::chrono::system_clock::to_time_t(now);
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()) % 1000;
    
    std::stringstream filename;
    filename << output_dir_ << "/frame_uav" << (int)frame_info.uav_id 
            << "_" << std::put_time(std::localtime(&time_t), "%Y%m%d_%H%M%S")
            << "_" << std::setfill('0') << std::setw(3) << ms.count()
            << "_" << frame_info.total_length << "bytes.bin";
    
    // 保存到文件
    std::ofstream file(filename.str(), std::ios::binary);
    if (file.is_open())
    {
        file.write(reinterpret_cast<const char*>(frame_data.data()), frame_data.size());
        file.close();
        std::cout << "Saved frame to: " << filename.str() << std::endl;
    }
    else
    {
        std::cout << "Failed to save frame to: " << filename.str() << std::endl;
    }
}

void LoRaReceiver::cleanup_old_frames()
{
    auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(frames_mutex_);
    
    auto it = pending_frames_.begin();
    while (it != pending_frames_.end())
    {
        // 简单的超时检查（这里可以根据需要实现更复杂的逻辑）
        if (pending_frames_.size() > 100) // 限制最大待处理帧数
        {
            std::cout << "Cleaning up old frame: " << it->first << std::endl;
            it = pending_frames_.erase(it);
            lost_packets_++;
        }
        else
        {
            ++it;
        }
    }
}
